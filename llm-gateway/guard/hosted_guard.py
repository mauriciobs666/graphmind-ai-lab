"""Hosted-key guard: a Claude Code hook on tool calls (docs/plans/simple-hosted-key.md §3.2).

Run as `/usr/bin/python3 -I hosted_guard.py` with the JSON of a `PreToolUse` or
`PreSkillShellCommand` hook on stdin. Exit 0 lets the call through; exit 2 refuses it, with one line
on stderr saying why and what to do instead. Anything the guard itself cannot handle is a refusal
too. It is installed as one file outside the repository, so it uses the standard library only and
imports nothing from the repository.

It keeps agents away from the private folder of the simple key mode (`~/.config/llmgateway`), from
changing the settings that install this guard and the mode's spending record, and from the commands
that are the owner's alone. It stops accidents and ordinary attempts, not an agent that sets out to
get around it.

How a shell command is judged: it is parsed (`Parser`), then walked in order (`Walker`) as the shell
would run it, tracking the folder, the variables and the functions, but running nothing. Where the
shell's choice cannot be known (a branch, a loop), all outcomes are kept. A value that cannot be
known (`$1`, most `$(...)`) is the character `UNK` and by itself refuses nothing. A glob is compared
with the protected paths one component at a time, never by listing the disk. The guard opens no file
except one given to `claude --settings`.
"""

import contextlib
import json
import os
import pwd
import re
import signal
import stat
import sys

# Time for judging one call. After it a command is checked as plain text only, like one that cannot
# be parsed, and a call of another tool is refused, so that nothing hostile or huge ever reaches the
# hook's own 10 s limit.
JUDGE_LIMIT_S = 2.0
MAX_ALTERNATIVES = 5000
MAX_VALUE = 1_000_000  # characters one word may grow to through variables
MAX_CODE = 100_000  # characters of code in which assigned paths are followed
PATH_MAX = 4096


class Refused(Exception):
    pass


class Unclear(Exception):
    """The command cannot be parsed, or judging it takes too much time or room."""


class TooLong(Unclear):
    pass


# --- reasons ----------------------------------------------------------------------------------

_OWNER = "the owner does this from their own terminal"
KEY_PATH = (
    "this names or reads the hosted key's private folder (~/.config/llmgateway). "
    "Agents never need it. Do not try another way to reach it; if the task depends on it, stop and "
    "tell the user."
)
KEY_PARENT = (
    "this goes recursively through a parent of the hosted key's private folder "
    "(~/.config/llmgateway). Start it at a narrower folder instead."
)
KEY_LISTING = (
    "this passes a listing that includes the hosted key's private folder (~/.config/llmgateway) "
    "to another program. Start it at a narrower folder, or run the listing alone."
)
KEY_CODE = (
    "this code names the hosted key's private folder (~/.config/llmgateway). "
    "To write a document that mentions this path, use the Write or Edit tool; if the folder itself "
    f"must change, {_OWNER}."
)
KEY_TEXT = (
    "this command could not be read as a shell command, and it names the hosted key's private "
    "folder (~/.config/llmgateway). Write it more simply, or leave that path out."
)
SETTINGS = (
    "this changes the user-level Claude Code settings or this guard (~/.claude/settings.json, "
    f"settings.local.json, hooks). Reading them is fine; to change them, {_OWNER}."
)
RECORD = (
    "this changes the hosted spending record (~/.local/state/llmgateway), which the spending "
    f"limits count from. Reading it is fine; to change it, {_OWNER}."
)
SIMPLE_KEY = (
    "of the simple-key commands, agents may run only `simple-key check` and `simple-key --help`. "
    f"Do not try another way to run the others; {_OWNER}."
)
HOSTED_RUN = (
    "setting the limit of a hosted model-bench run (--limit-usd), or confirming content for one, "
    "is the owner's alone. Do not try another way; leave the option out, or ask the owner."
)
BROKER = (
    "the broker with the simple key is started only through its entry point. "
    "Run `cpg/infra/ccg-broker.sh start` instead."
)
HOOKS_OFF = (
    "this puts disableAllHooks, or a variable that starts Claude Code without hooks "
    "(CLAUDE_CODE_SIMPLE, CLAUDE_CODE_SAFE_MODE, CLAUDE_CODE_RESTRICTED), into a Claude Code "
    "settings file, which would switch off the guard of the hosted key. Leave that setting out."
)
CLAUDE = (
    "this starts Claude Code without this guard (--bare, --safe-mode, --restricted or their "
    "CLAUDE_CODE_* variables, another HOME, "
    "CLAUDE_CONFIG_DIR, --setting-sources without user, or --settings with disableAllHooks or a "
    "file that cannot be read). Start it without that; write a settings file in an earlier call."
)

# --- markers: characters with a meaning to the shell, kept apart from the same character quoted --

STAR, QM, LB, RB, LC, CM, RC, TL, UNK, SEP, QN = (chr(0xE000 + i) for i in range(11))
_ACTIVE = str.maketrans({"*": STAR, "?": QM, "[": LB, "]": RB})
_PLAIN = str.maketrans(
    {STAR: "*", QM: "?", LB: "[", RB: "]", LC: "{", CM: ",", RC: "}", TL: "~", SEP: " ", QN: None}
)
_UNQUOTED = {"*": STAR, "?": QM, "[": LB, "]": RB, "{": LC, ",": CM, "}": RC, "~": TL}
_BRACES = str.maketrans({LC: "{", CM: ",", RC: "}", TL: "~"})
_GLOB_CHARS = frozenset((STAR, QM, LB, UNK))
_NO_MARKERS = {0xE000 + i: 0xFFFD for i in range(11)}


def plain(text: str) -> str:
    return text.translate(_PLAIN)


# --- parsing ----------------------------------------------------------------------------------
# A word is a list of parts: strings (quotes resolved, markers set), Var, Sub.


class Var:
    def __init__(self, name, quoted, index=None, op="", arg=None):
        self.name, self.quoted, self.index, self.op, self.arg = name, quoted, index, op, arg


class Sub:
    """`$(...)`, backticks, or `<(...)` when `process` is set."""

    def __init__(self, script, quoted, process=False):
        self.script, self.quoted, self.process = script, quoted, process


class Redirect:
    def __init__(self, op, word, fd=""):
        self.op, self.word = op, word  # for `<<`, the word is the body, filled in later
        self.fd = fd  # as written, for example the `2` of `2>`


class Command:
    """`kind` is simple, subshell, group, if, loop, for, case, function or words (`[[`, `((`)."""

    def __init__(self, kind, **parts):
        self.kind, self.redirects = kind, []
        self.words = self.assigns = ()
        self.__dict__.update(parts)


_RUN = re.compile(r"""[^\s;&|<>()\\'"$`*?\[\]{},~]+""")
_DQ_RUN = re.compile(r'[^"\\$`]+')
_BODY_RUN = re.compile(r"[^\\$`]+")
_BLANK = re.compile(r"(?:[ \t\r]|\\\n)+")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_PARAM = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+|[@*#?$!-]")
_ASSIGN = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)(\[[^\]\n]*\])?(\+?)=")
_REDIRECT = re.compile(
    r"([0-9]+|\{[A-Za-z_][A-Za-z0-9_]*\})?(&>>|&>|<<<|<<-|<<|<>|<&|>>|>&|>\||<|>)"
)
_KEYWORD = re.compile(
    r"(if|then|elif|else|fi|while|until|do|done|for|select|case|esac|function|time|coproc"
    r"|\{|\}|!|\[\[)(?=[\s;&|()<>]|$)"
)
_FUNCTION = re.compile(r"([^\s;&|<>()=\\'\"$`{}]+)[ \t]*\([ \t]*\)")
_ANSI = re.compile(
    r"\\(x[0-9a-fA-F]{1,2}|u[0-9a-fA-F]{1,4}|U[0-9a-fA-F]{1,8}|[0-7]{1,3}|c.|.)", re.S
)
_ANSI_CHARS = {"n": "\n", "t": "\t", "r": "\r", "a": "\a", "b": "\b", "e": "\x1b", "f": "\f"}


def _ansi(match: re.Match) -> str:
    code = match[1]
    if code[0] in "xuU" and len(code) > 1:
        value = int(code[1:], 16)
        return chr(value) if value < 0x110000 else ""
    if code[0] in "01234567":
        return chr(int(code, 8) & 0xFF)
    return _ANSI_CHARS.get(code, code if len(code) == 1 else "")


class Parser:
    def __init__(self, text):
        self.t, self.i, self.n = text, 0, len(text)
        self.pending = []

    # characters

    def at(self, text):
        return self.t.startswith(text, self.i)

    def blanks(self):
        if m := _BLANK.match(self.t, self.i):
            self.i = m.end()
        if self.at("#"):
            end = self.t.find("\n", self.i)
            self.i = self.n if end < 0 else end

    def newlines(self):
        self.blanks()
        while self.at("\n"):
            self.i += 1
            self.heredocs()
            self.blanks()

    def heredocs(self):
        pending, self.pending = self.pending, []
        for redirect, delimiter, literal, strip in pending:
            lines = []
            while self.i < self.n:
                end = self.t.find("\n", self.i)
                end = self.n if end < 0 else end
                line = self.t[self.i : end]
                self.i = min(end + 1, self.n)
                if strip:
                    line = line.lstrip("\t")
                if line == delimiter:
                    break
                lines.append(line)
            body = "\n".join(lines)
            if literal:
                redirect.word = [body]
            else:
                redirect.word = Parser(body).quoted_text(None)

    def expect(self, text):
        if not self.at(text):
            raise Unclear(f"expected {text}")
        self.i += len(text)

    def keyword(self):
        m = _KEYWORD.match(self.t, self.i)
        return m[1] if m else None

    def expect_keyword(self, word):
        self.newlines()
        if self.keyword() != word:
            raise Unclear(f"expected {word}")
        self.i += len(word)

    # lists and pipelines

    def whole(self):
        script = self.script(())
        if self.i < self.n:
            raise Unclear("unexpected text")
        return script

    def script(self, ends):
        """A list of (pipelines), each a list of (operator, commands), up to a word in `ends`,
        a closing parenthesis or the end of the text."""
        items = []
        while True:
            self.newlines()
            if self.i >= self.n or self.at(")") or (";;" in ends and self.at(";")):
                break
            if (word := self.keyword()) and word in ends:
                break
            items.append(self.and_or())
            self.blanks()
            if self.at(";;") or self.at(";&"):
                continue
            if self.at("&") and not self.at("&&"):  # the shell runs this list in a subshell
                items[-1] = [("", [Command("subshell", body=[items[-1]])])]
                self.i += 1
            elif self.at(";"):
                self.i += 1
            elif not (self.i >= self.n or self.at("\n") or self.at(")")):
                raise Unclear("unexpected text")
        return items

    def and_or(self):
        chain = [("", self.pipeline())]
        while True:
            self.blanks()
            if not (self.at("&&") or self.at("||")):
                return chain
            op = self.t[self.i : self.i + 2]
            self.i += 2
            self.newlines()
            chain.append((op, self.pipeline()))

    def pipeline(self):
        while (word := self.keyword()) in ("!", "time", "coproc"):
            self.i += len(word)
            self.blanks()
            if word == "time" and re.compile(r"-p(?=\s)").match(self.t, self.i):
                self.i += 2
                self.blanks()
            if self.i >= self.n or self.t[self.i] in ";\n)":
                return []
        commands = [self.command()]
        while True:
            self.blanks()
            if not self.at("|") or self.at("||"):
                return commands
            self.i += 2 if self.at("|&") else 1
            self.newlines()
            commands.append(self.command())

    # commands

    def command(self):
        self.blanks()
        word = self.keyword()
        if self.at("(("):
            command = self.arithmetic_command() or self.subshell()
        elif self.at("("):
            command = self.subshell()
        elif word == "[[":
            command = self.condition()
        elif word == "{":
            self.i += 1
            command = Command("group", body=self.script(("}",)))
            self.expect_keyword("}")
        elif word == "if":
            command = self.conditional()
        elif word in ("while", "until"):
            self.i += len(word)
            test = self.script(("do",))
            command = Command("loop", test=test, body=self.do_group())
        elif word in ("for", "select"):
            command = self.for_loop(word)
        elif word == "case":
            command = self.case()
        elif word == "function":
            self.i += len(word)
            self.blanks()
            m = re.compile(r"[^\s(){}]+").match(self.t, self.i)
            if not m:
                raise Unclear("function without a name")
            self.i = m.end()
            self.blanks()
            if self.at("("):
                self.i += 1
                self.blanks()
                self.expect(")")
            self.newlines()
            return Command("function", name=m[0], body=self.command())
        elif word is not None:
            raise Unclear(f"unexpected {word}")
        elif m := _FUNCTION.match(self.t, self.i):
            self.i = m.end()
            self.newlines()
            return Command("function", name=m[1], body=self.command())
        else:
            return self.simple()
        while self.redirect(command):
            pass
        return command

    def subshell(self):
        self.expect("(")
        body = self.script(())
        self.expect(")")
        return Command("subshell", body=body)

    def conditional(self):
        self.expect("if")
        branches = []
        test = self.script(("then",))
        while True:
            self.expect_keyword("then")
            branches.append((test, self.script(("elif", "else", "fi"))))
            word = self.keyword()
            if word == "elif":
                self.i += 4
                test = self.script(("then",))
                continue
            if word == "else":
                self.i += 4
                branches.append(([], self.script(("fi",))))
            self.expect_keyword("fi")
            return Command("if", branches=branches)

    def do_group(self):
        self.newlines()
        if self.keyword() == "{":
            self.i += 1
            body = self.script(("}",))
            self.expect_keyword("}")
            return body
        self.expect_keyword("do")
        body = self.script(("done",))
        self.expect_keyword("done")
        return body

    def for_loop(self, word):
        self.i += len(word)
        self.blanks()
        if self.at("(("):
            head = self.arithmetic_command()
            if head is None:
                raise Unclear("for ((")
            name, words = "", head.words
        else:
            m = _NAME.match(self.t, self.i)
            if not m:
                raise Unclear("for without a name")
            self.i = m.end()
            name, words = m[0], None
            self.newlines()
            if re.compile(r"in(?=\s|;)").match(self.t, self.i):
                self.i += 2
                words = []
                while word := self.word_or_none():
                    words.append(word)
        self.blanks()
        if self.at(";"):
            self.i += 1
        return Command("for", name=name, words=words, body=self.do_group())

    def case(self):
        self.i += 4
        self.blanks()
        subject = self.word_or_none()
        self.newlines()
        if not re.compile(r"in(?=\s)").match(self.t, self.i):
            raise Unclear("case without in")
        self.i += 2
        bodies = []
        while True:
            self.newlines()
            if self.keyword() == "esac":
                self.i += 4
                return Command("case", subject=subject or [], bodies=bodies)
            if self.at("("):
                self.i += 1
            while True:
                self.blanks()
                if self.word_or_none() is None:
                    raise Unclear("case pattern")
                self.blanks()
                if not self.at("|"):
                    break
                self.i += 1
            self.expect(")")
            bodies.append(self.script(("esac", ";;")))
            for end in (";;&", ";;", ";&"):
                if self.at(end):
                    self.i += len(end)
                    break

    def condition(self):
        self.i += 2
        words = []
        while True:
            self.newlines()
            if self.i >= self.n:
                raise Unclear("[[ without ]]")
            if self.keyword() is None and re.compile(r"\]\](?=[\s;&|()]|$)").match(self.t, self.i):
                self.i += 2
                return Command("words", words=words, test=True)
            if self.t[self.i] in "<>()&|" or self.at("!"):
                self.i += 1
                continue
            word = self.word()
            words.append(word)
            if word == ["=", TL]:
                self.blanks()
                words.append(self.word(stop=" \t\n"))

    def arithmetic_command(self):
        """`((...))`, or None when the text is a subshell inside a subshell."""
        start = self.i
        self.i += 2
        parts = self.arithmetic()
        if parts is None:
            self.i = start
            return None
        return Command("words", words=[parts], test=False)

    def arithmetic(self):
        """The parts of an arithmetic expression, up to and over its `))`."""
        parts, level = [], 0
        while self.i < self.n:
            c = self.t[self.i]
            if c == ")" and level == 0:
                if not self.at("))"):
                    return None
                self.i += 2
                return parts
            level += (c == "(") - (c == ")")
            if c in "$`":
                parts.append(self.dollar(True) if c == "$" else self.backticks(True))
            else:
                self.i += 2 if c == "\\" else 1
        return None

    def simple(self):
        command = Command("simple", assigns=[], words=[])
        while True:
            self.blanks()
            if self.redirect(command):
                continue
            if self.i >= self.n or self.t[self.i] in "\n;&|()":
                break
            m = _ASSIGN.match(self.t, self.i)
            if m and self.t.startswith("(", m.end()):  # NAME=( ... ), also after `declare`
                self.i = m.end() + 1
                command.assigns.append((m[1], m[3], self.array()))
            elif m and not command.words:
                self.i = m.end()
                empty = _BLANK.match(self.t, self.i)  # `IFS= read x`: what follows is the command
                word = [] if empty else self.word_or_none() or []
                command.assigns.append((m[1], m[3], ("item", word) if m[2] else word))
            else:
                command.words.append(self.word())
        if not (command.assigns or command.words or command.redirects):
            raise Unclear("expected a command")
        return command

    def array(self):
        items = []
        while True:
            self.newlines()
            if self.at(")"):
                self.i += 1
                return ("array", items)
            m = re.compile(r"\[[^\]\n]*\]=").match(self.t, self.i)
            if m:
                self.i = m.end()
            word = self.word_or_none()
            if word is None and not m:
                raise Unclear("array")
            items.append(word or [])

    def redirect(self, command):
        self.blanks()
        m = _REDIRECT.match(self.t, self.i)
        if not m or (m[2] in "<>" and self.t.startswith("(", m.end())):
            return False
        self.i = m.end()
        self.blanks()
        if m[2] in ("<<", "<<-"):
            start = self.i
            word = self.word()
            raw = self.t[start : self.i]
            delimiter = plain("".join(p for p in word if isinstance(p, str)))
            redirect = Redirect("<<", [])
            self.pending.append(
                (redirect, delimiter, bool(re.search(r"['\"\\]", raw)), m[2] == "<<-")
            )
        else:
            redirect = Redirect(m[2], self.word(), m[1] or "")
        command.redirects.append(redirect)
        return True

    # words

    def word_or_none(self):
        self.blanks()
        if self.i >= self.n or (
            self.t[self.i] in "\n;&|()<>" and not (self.at("<(") or self.at(">("))
        ):
            return None
        return self.word()

    def word(self, stop=None):
        """One word. `stop` replaces the characters that end it (`}` in `${...}`, blanks after
        `=~`)."""
        parts, start = [], self.i
        while self.i < self.n:
            if m := _RUN.match(self.t, self.i):
                parts.append(m[0])
                self.i = m.end()
                continue
            c = self.t[self.i]
            if stop is None and c in "<>" and self.t.startswith("(", self.i + 1):
                self.i += 2
                parts.append(Sub(self.script(()), True, process=True))
                self.expect(")")
            elif c in (stop or " \t\r\n;&|()<>"):
                break
            elif c in _UNQUOTED:
                parts.append(_UNQUOTED[c])
                self.i += 1
            elif c == "\\":
                if not self.at("\\\n"):
                    parts.append(self.t[self.i + 1 : self.i + 2])
                self.i += 2
            elif c == "'":
                end = self.t.find("'", self.i + 1)
                if end < 0:
                    raise Unclear("open quote")
                parts += [QN, self.t[self.i + 1 : end]]
                self.i = end + 1
            elif c == '"':
                self.i += 1
                parts += [QN, *self.quoted_text('"')]
            elif c == "$":
                parts.append(self.dollar(False))
            elif c == "`":
                parts.append(self.backticks(False))
            else:  # a blank or an operator that does not end this kind of word
                parts.append(c)
                self.i += 1
        if self.i == start:
            raise Unclear("expected a word")
        return parts

    def quoted_text(self, end):
        """The inside of double quotes (`end` is the closing one), or a here-document's body."""
        parts, run = [], _DQ_RUN if end else _BODY_RUN
        while self.i < self.n:
            if m := run.match(self.t, self.i):
                parts.append(m[0])
                self.i = m.end()
                continue
            c = self.t[self.i]
            if c == end:
                self.i += 1
                return parts
            if c == "\\":
                following = self.t[self.i + 1 : self.i + 2]
                if following in ("$", "`", "\\") or (end and following == '"'):
                    parts.append(following)
                elif following != "\n":
                    parts.append("\\" + following)
                self.i += 2
            elif c == "$":
                parts.append(self.dollar(True))
            else:
                parts.append(self.backticks(True))
        if end:
            raise Unclear("open quote")
        return parts

    def backticks(self, quoted):
        end = self.i + 1
        while end < self.n and self.t[end] != "`":
            end += 2 if self.t[end] == "\\" else 1
        if end >= self.n:
            raise Unclear("open backtick")
        inner = re.sub(r"\\([$`\\])", r"\1", self.t[self.i + 1 : end])
        self.i = end + 1
        return Sub(Parser(inner).whole(), quoted)

    def dollar(self, quoted):
        self.i += 1
        if self.at("(("):
            start = self.i
            self.i += 2
            parts = self.arithmetic()
            if parts is not None:
                return Var("((", True, arg=parts)
            self.i = start
        if self.at("("):
            self.i += 1
            script = self.script(())
            self.expect(")")
            return Sub(script, quoted)
        if self.at("{"):
            return self.parameter(quoted)
        if self.at("'") and not quoted:
            m = re.compile(r"'((?:[^'\\]|\\.)*)'", re.S).match(self.t, self.i)
            if not m:
                raise Unclear("open quote")
            self.i = m.end()
            return _ANSI.sub(_ansi, m[1]) + QN
        if self.at('"') and not quoted:
            return ""
        if m := _PARAM.match(self.t, self.i):
            name = m[0] if m[0][0] not in "0123456789" else m[0][0]
            self.i += len(name)
            return Var(name, quoted)
        return "$"

    def parameter(self, quoted):
        self.i += 1
        prefix = ""
        if self.t[self.i : self.i + 1] in ("#", "!") and not self.t.startswith("}", self.i + 1):
            prefix = self.t[self.i]
            self.i += 1
        m = _PARAM.match(self.t, self.i)
        if not m:
            raise Unclear("${")
        self.i = m.end()
        index = None
        if self.at("["):
            end = self.t.find("]", self.i)
            if end < 0:
                raise Unclear("${ [")
            index = self.t[self.i + 1 : end]
            self.i = end + 1
        m2 = re.compile(r":[-=+?]|[-=+?]|##?|%%?|//?|:|\^\^?|,,?|@|\*").match(self.t, self.i)
        op = m2[0] if m2 else ""
        self.i += len(op)
        if self.at("}"):
            arg = []
        elif quoted and op[-1:] in ("-", "=", "+", "?"):
            arg = self.quoted_until_brace()
        else:
            arg = self.word(stop="}")
        self.expect("}")
        return Var(m[0], quoted, index, prefix or op, arg)

    def quoted_until_brace(self):
        parts = []
        while self.i < self.n and not self.at("}"):
            c = self.t[self.i]
            if c == "$":
                parts.append(self.dollar(True))
            elif c == "`":
                parts.append(self.backticks(True))
            elif c == '"':
                self.i += 1
                parts += self.quoted_text('"')
            else:
                if c == "\\":
                    self.i += 1
                parts.append(TL if c == "~" and not parts else self.t[self.i : self.i + 1])
                self.i += 1
        return parts


# --- globs and paths --------------------------------------------------------------------------


def glob_tokens(pattern: str) -> list:
    """Characters, STAR, QM, and (negated, ranges) for a bracket expression."""
    tokens, i = [], 0
    while i < len(pattern):
        c = pattern[i]
        end = pattern.find(RB, i + 2) if c == LB else -1
        if end > 0:
            content = pattern[i + 1 : end].translate(_PLAIN)
            negated = content[:1] in ("!", "^")
            ranges = re.findall(r"(.)-(.)|(.)", content[1:] if negated else content, re.S)
            tokens.append((negated, [(a, b) if a else (x, x) for a, b, x in ranges]))
            i = end + 1
            continue
        tokens.append("[" if c == LB else "]" if c == RB else c)
        i += 1
    return tokens


def glob_ends(tokens: list, text: str, start: int = 0) -> set[int]:
    """Every position in `text` where a match of the whole pattern from `start` can end."""
    places = {start}
    for token in tokens:
        if token == STAR:
            places = set(range(min(places), len(text) + 1))
        elif isinstance(token, tuple):
            negated, ranges = token
            places = {
                p + 1
                for p in places
                if p < len(text) and any(a <= text[p] <= b for a, b in ranges) != negated
            }
        else:
            places = {p + 1 for p in places if p < len(text) and token in (QM, text[p])}
        if not places:
            break
    return places


def is_glob(text: str) -> bool:
    return not _GLOB_CHARS.isdisjoint(text)


def expand_braces(text: str) -> list[str]:
    if LC not in text:
        return [text]
    start = text.index(LC)
    level, cuts, end = 0, [start], None
    for i in range(start, len(text)):
        c = text[i]
        if c == LC:
            level += 1
        elif c == CM and level == 1:
            cuts.append(i)
        elif c == RC:
            level -= 1
            if level == 0:
                end = i
                break
    head = text[:start]
    if end is None:
        return [head + "{" + t for t in expand_braces(text[start + 1 :])]
    tails = expand_braces(text[end + 1 :])
    inner = text[start + 1 : end]
    if len(cuts) > 1:
        cuts.append(end)
        middles = [m for a, b in zip(cuts, cuts[1:]) for m in expand_braces(text[a + 1 : b])]
    elif ".." in inner:
        middles = [QM + STAR]  # a sequence: some text
    else:
        middles = ["{" + m + "}" for m in expand_braces(inner)]
    if len(middles) * len(tails) > MAX_ALTERNATIVES:
        raise Unclear("too many braces")
    return [head + m + t for m in middles for t in tails]


class Paths:
    """The protected places, and how a path as written relates to them."""

    def __init__(self, home: str):
        self.home = home
        self.dotglob = False
        self.key = self._target(".config/llmgateway")
        self.hooks = self._target(".claude/hooks")
        self.record = self._target(".local/state/llmgateway")
        self.settings = [
            t
            for name in ("settings.json", "settings.local.json", "hooks/hosted_guard.py")
            for t in self._target(f".claude/{name}")
        ]
        self._resolved: dict[tuple[str, str], list[tuple[str, ...]]] = {}

    def _target(self, name: str) -> list[tuple[str, ...]]:
        path = os.path.join(self.home, name)
        found = {self._parts(path), self._parts(os.path.realpath(path))}
        found.add(self._parts(os.path.join(os.path.realpath(self.home), name)))
        return list(found)

    @staticmethod
    def _parts(path: str) -> tuple[str, ...]:
        parts: list[str] = []
        for part in path.split("/"):
            if part == "..":
                if parts != [UNK]:  # the parent of an unknown folder is unknown too, not `/`
                    del parts[-1:]
            elif part not in ("", "."):
                parts.append(part)
        return tuple(parts)

    def resolve(self, text: str, cwd: str) -> list[tuple[str, ...]]:
        """The path's components as written, and with the symlinks before its first glob
        followed. An unknown start gives a first component that is `UNK`."""
        if (found := self._resolved.get((text, cwd))) is None:
            path = text if text.startswith(("/", UNK)) else f"{cwd}/{text}"
            found = [self._parts(path)]
            if path.startswith("/") and len(path) <= PATH_MAX and "\0" not in path:
                first = next((i for i, c in enumerate(path) if c in _GLOB_CHARS), None)
                cut = len(path) if first is None else path.rfind("/", 0, first)
                try:
                    real = self._parts(os.path.realpath(path[:cut] or "/") + path[cut:])
                except (OSError, ValueError):
                    real = found[0]
                if real != found[0]:
                    found.append(real)
            self._resolved[text, cwd] = found
        return found

    def component(self, pattern: str, name: str) -> bool:
        if not is_glob(pattern):
            return pattern == name
        if UNK in pattern:
            return False
        if name.startswith(".") and pattern[0] in _GLOB_CHARS and not self.dotglob:
            return False
        return len(name) in glob_ends(glob_tokens(pattern), name)

    def matched(self, parts: tuple[str, ...], target: tuple[str, ...]) -> int | None:
        """How many of the target's components the path covers: all of them when the path is the
        target or inside it, fewer when it is a parent, None when it is neither."""
        states = {0}
        for part in parts:
            following = set()
            for state in states:
                if state == len(target):
                    following.add(state)
                    continue
                if part == STAR + STAR:  # also what it means with `globstar`
                    following.add(state)
                    while state < len(target) and self.component(STAR, target[state]):
                        state += 1
                        following.add(state)
                elif self.component(part, target[state]):
                    following.add(state + 1)
            states = following
            if not states:
                return None
        return max(states)

    def in_key(self, text: str, cwd: str) -> bool:
        return any(
            self.matched(parts, target) == len(target) or self._past_unknown(parts, target)
            for parts in self.resolve(text, cwd)
            for target in self.key
        )

    def _past_unknown(self, parts: tuple[str, ...], target: tuple[str, ...]) -> bool:
        """`$X/.config/llmgateway/...`, `/home/$X/.config/llmgateway`: what is known before and
        after the unknown value fits the two ends of the folder's own path."""
        at = next((i for i, part in enumerate(parts) if part == UNK), None)
        if at is None or at > len(target) - 2:
            return False
        rest = parts[at + 1 :]
        return all(map(self.component, parts[:at], target)) and any(
            len(rest) >= size and all(map(self.component, rest[:size], target[-size:]))
            for size in range(2, len(target) - at + 1)
        )

    def above_key(self, text: str, cwd: str) -> int | None:
        """How many levels below this path the private folder is; None when it is not below."""
        levels = [
            len(target) - count
            for parts in self.resolve(text, cwd)
            for target in self.key
            if (count := self.matched(parts, target)) is not None and count < len(target)
        ]
        return min(levels, default=None)

    def is_settings(self, text: str, cwd: str) -> bool:
        return any(
            self.matched(parts, target) == len(target)
            for parts in self.resolve(text, cwd)
            for target in self.settings
        )

    def is_record(self, text: str, cwd: str) -> bool:
        """The path is the spending record's folder or inside it."""
        return any(
            self.matched(parts, target) == len(target)
            for parts in self.resolve(text, cwd)
            for target in self.record
        )

    def covers(
        self, folders: list[tuple[str, ...]], text: str, cwd: str, levels: int | None = None
    ) -> bool:
        """The path is one of the folders or a parent of one, at most `levels` above it."""
        return any(
            len(parts) <= len(target)
            and (levels is None or len(parts) >= len(target) - levels)
            and self.matched(parts, target) is not None
            for parts in self.resolve(text, cwd)
            for target in folders
        )

    def puts_into(
        self, targets: list[tuple[str, ...]], sources: list[str], folder: str, cwd: str
    ) -> bool:
        """Copying `sources` into `folder` writes one of the targets."""
        return any(
            self.matched(parts, target[:-1]) == len(target) - 1
            and len(parts) == len(target) - 1
            and any(self.component(plain_name(s), target[-1]) for s in sources)
            for parts in self.resolve(folder, cwd)
            for target in targets
        )

    def is_project_settings(self, text: str, cwd: str) -> bool:
        return any(is_claude_settings(parts) for parts in self.resolve(text, cwd))


def is_claude_settings(parts: tuple[str, ...]) -> bool:
    return (
        len(parts) > 1
        and parts[-2] == ".claude"
        and parts[-1].startswith("settings")
        and parts[-1].endswith(".json")
    )


def plain_name(path: str) -> str:
    return path.rstrip("/").rpartition("/")[2]


# --- text of code and of commands that cannot be parsed ---------------------------------------

_GAP = r"""[\s/+,"'()}]{0,20}"""
_AFTER = r"""["')\s]{0,8}(?:\.(?:expanduser|resolve)\(\)[)\s]{0,8}){0,4}"""
# After the target of a copy: the path does not go on, as in `p + ".bak"`, `f"{p}.bak"` or
# `p.with_suffix(".bak")`.
_WHOLE = r"""(?![\w-]|\.(?!expanduser|resolve)|["')\s]*(?:[+/]|\}[^"']|\.\s*with_))"""
_MODE = r"""(?:mode\s*=\s*)?(["'])(?=[rbt]{0,2}[wax+])[rwaxbt+]{1,4}\1"""
_PROJECT_SETTINGS = rf"\.claude{_GAP}settings[\w.]{{0,40}}\.json"


# What switches this guard off when it is written into a project's settings file.
_GUARD_OFF = re.compile(
    r"""disableAllHooks|CLAUDE_CODE_(?:SIMPLE|SAFE_MODE|RESTRICTED)\b"""
    r"""(?![\\"'\s]*[:=][\\"'\s]*(?:0\b|[,}]|$))"""
)


_GIVEN = re.compile(r"\s*(?:(?:const|let|var|my)\s+)?\$?(\w{1,40})\s*(?::\s*[\w.]+\s*)?=(?!=)\s*")
_VALUE = re.compile(r"[^\n;]{0,240}")


def code_writes(text: str, path: str) -> bool:
    """The code opens a path matching `path` for writing, or calls a function that changes files
    on it, directly or through a variable that was given the path. Naming it is not enough: code
    that edits a document about the settings file names it too."""
    named = re.findall(rf"\b(\w+)\s*=(?!=)[^\n;]{{0,80}}?{path}{_AFTER}(?:$|[\n;])", text)
    target = "|".join([path, *(rf"\b{re.escape(name)}\b" for name in sorted(set(named)))])
    return any(
        re.search(pattern, text)
        for pattern in (
            rf"(?:{target}){_AFTER},\s*{_MODE}",
            rf"(?:{target}){_AFTER}\.\s*(?:write|unlink|rename|replace|touch|chmod|open\([^()\n]{{0,60}}?{_MODE})",
            rf"(?:\b(?:os|shutil|fs)\.(?:remove|unlink|re|trunc|chmod|sym|move|rm|write|append)"
            rf"|\bunlink)\w*\s*\(?[^\n;]{{0,120}}?(?:{target})",
            rf"\b(?:os|shutil|fs)\.copy\w*\s*\([^\n;]{{0,120}}?,[^\n;]{{0,120}}?(?:{target}){_WHOLE}",
            rf"\.\s*(?:replace|rename)\([^\n;,]{{0,60}}?(?:{target}){_AFTER}(?<=\))",
            rf">\s*(?:{target})",
        )
    )


class CodeText:
    def __init__(self, home: str, user: str):
        start = "|".join(
            (
                re.escape(home),
                rf"~(?:{re.escape(user)})?",
                r"\$\{?HOME\}?",
                r"\$env:(?:HOME|USERPROFILE)",
                r"Path\.home\(\)",
                r"homedir\(\)",
                r"expanduser\(\s*b?[\"']~[\"']\s*\)",
                r"(?:environ|getenv|ENV)(?:\.get)?\s*[\[(]\s*[\"']HOME[\"'][^\])]{0,40}[\])]",
                r"process\.env\.HOME",
            )
        )
        self._key = re.compile(rf"(?:{start}){_GAP}\.config{_GAP}llmgateway(?![\w-])")
        files = rf"{_GAP}settings(?:\.local)?\.json|{_GAP}hooks{_GAP}hosted_guard\.py"
        self._files = rf"(?:{start}){_GAP}\.claude(?:{files})"
        self._settings = rf"(?:{start}){_GAP}\.claude(?:{files}|/?(?:hooks/?)?(?=[\"')]))"
        inside = rf"(?:/[\w.-]+|{_GAP}simple-key[\w.-]*)?"
        record = rf"{_GAP}llmgateway(?![\w.-]){inside}"
        self._record_files = rf"(?:{start}){_GAP}\.local{_GAP}state{record}"
        # Also a parent, where the path ends there: `join(h, ".local", "share")` goes on.
        ends = r"""(?=/?["']?[ \t]*(?:[);\n]|$|,[ \t]*(?:\w+[ \t]*=|["'][/~])))"""
        self._record = rf"(?:{start}){_GAP}\.local(?:{_GAP}state(?:{record}|{ends})|{ends})"
        # SQLite writes the record through this call, unless that same statement says `mode=ro`.
        self._record_opened = (
            r"sqlite3\.connect\s*\((?!\s*[^\n;]{0,240}mode=ro)\s*[^\n;]{0,120}?"
            + self._record_files
        )
        self._start = re.compile(start)
        self._home = home

    def followed(self, text: str) -> str:
        """The code with each name that was given a path under the home (`c = Path.home() / "x"`)
        replaced by that path. Unchanged when it is long, to leave time for the other checks."""
        if len(text) > MAX_CODE or not any(n in text for n in ("llmgateway", ".claude", ".local")):
            return text
        at = done = 0
        while done < 20 and (hit := self._start.search(text, at)):
            at = hit.end()
            line = text[max(0, hit.start() - 200) : hit.start()]
            begin = hit.start() - len(re.split(r"[\n;]", line)[-1])
            given = _GIVEN.match(text, begin, hit.start())
            if not given:
                continue
            value = _VALUE.match(text, given.end())
            path = re.sub(r"\.(?:expanduser|resolve)\(\)", "", value[0])
            name = re.compile(rf"(?<![\w.\"']){given[1]}\b(?!\s*=(?!=))")
            before, after = (
                name.sub(lambda _: path, part) for part in (text[:begin], text[value.end() :])
            )
            if len(before) + len(after) > 2 * MAX_CODE:
                break
            before += text[begin : value.end()]
            text, at, done = before + after, len(before), done + 1
        return text

    def names_key(self, text: str, cwds: list[str] = ()) -> bool:
        if "llmgateway" not in text:  # quick, for long code
            return False
        if self._key.search(text):
            return True
        for cwd in cwds:  # a path relative to a parent of the folder
            rest = os.path.relpath(f"{self._home}/.config/llmgateway", cwd or "/")
            if not rest.startswith(".") or rest.startswith(".config/"):
                if re.search(rf"[\"'](?:\./)?{re.escape(rest)}(?![\w-])", text):
                    return True
        return False

    def changes_settings(self, text: str, followed: str) -> bool:
        # A folder is looked for in the text as written only: with names replaced, a path that goes
        # on after it (`os.path.join(c, "skills")`) looks the same as the folder itself.
        return ".claude" in text and (
            code_writes(text, self._settings) or code_writes(followed, self._files)
        )

    def changes_record(self, text: str, followed: str) -> bool:
        return ".local" in text and (
            code_writes(text, self._record)
            or code_writes(followed, self._record_files)
            or any(re.search(self._record_opened, code) for code in (text, followed))
        )

    @staticmethod
    def switches_hooks_off(text: str) -> bool:
        return bool(_GUARD_OFF.search(text)) and code_writes(text, _PROJECT_SETTINGS)


# --- what programs do with their arguments ----------------------------------------------------


def options(args: list[str], short: str = "", long: tuple[str, ...] = ()):
    """(options, operands): `short` are the letters and `long` the names that take a value."""
    found, operands, i = [], [], 0
    while i < len(args):
        arg = args[i]
        i += 1
        if arg == "--":
            operands += args[i:]
            break
        if arg.startswith("--"):
            name, eq, value = arg.partition("=")
            if not eq and name[2:] in long and i < len(args):
                value = args[i]
                i += 1
            found.append((name, value))
        elif arg.startswith("-") and len(arg) > 1:
            for at, letter in enumerate(arg[1:], 2):
                if letter in short:
                    value = arg[at:]
                    if not value and i < len(args):
                        value = args[i]
                        i += 1
                    found.append((f"-{letter}", value))
                    break
                found.append((f"-{letter}", ""))
        else:
            operands.append(arg)
    return found, operands


# Programs that run another one: letters and names of options with a value, and how many operands
# come before that program.
WRAPPERS = {
    "env": ("uCS", ("unset", "chdir", "split-string"), 0),
    "timeout": ("ks", ("kill-after", "signal"), 1),
    "nohup": ("", (), 0),
    "time": ("fo", ("format", "output"), 0),
    "command": ("", (), 0),
    "builtin": ("", (), 0),
    "exec": ("a", (), 0),
    "xargs": (
        "InPdaLsE",
        ("replace", "max-args", "max-procs", "delimiter", "arg-file", "max-lines", "max-chars"),
        0,
    ),
    "sudo": ("ugphCTrtUDR", ("user", "group", "prompt", "host", "chdir", "chroot"), 0),
    "doas": ("uC", (), 0),
    "nice": ("n", ("adjustment",), 0),
    "ionice": ("cnpPu", ("class", "classdata"), 0),
    "stdbuf": ("ioe", ("input", "output", "error"), 0),
    "setsid": ("", (), 0),
    "chrt": ("TPD", (), 1),
    "taskset": ("", (), 1),
    "strace": ("eopsuEaIOSPX", (), 0),
    "ltrace": ("eoplsuanFDxA", (), 0),
    "busybox": ("", (), 0),
    "systemd-run": (
        "HMCEpu",
        ("host", "machine", "unit", "property", "description", "slice", "service-type", "uid",
         "gid", "nice", "working-directory", "root-directory", "setenv", "job-mode", "background",
         "path-property", "socket-property", "timer-property", "on-active", "on-boot",
         "on-startup", "on-unit-active", "on-unit-inactive", "on-calendar", "expand-environment"),
        0,
    ),
    "screen": ("ScehpstT", (), 0),
    "unshare": (
        "SGRwl",
        ("setuid", "setgid", "root", "wd", "load-interp", "propagation", "map-user", "map-group",
         "map-users", "map-groups", "owner", "setgroups", "monotonic", "boottime"),
        0,
    ),
    "parallel": ("jInSaNdL", ("jobs", "colsep", "joblog", "delay", "timeout", "retries"), 0),
}  # fmt: skip
# Their options that name the folder to start the program in (`own_folder` for the property form).
FOLDER_OPTIONS = {
    "env": ("-C", "--chdir"),
    "systemd-run": ("--working-directory",),
    "unshare": ("-w", "--wd"),
}
# Programs that run shell text given to them in an argument or on the input.
TEXT_PROGRAMS = {"watch", "flock", "script", "su", "tmux", "at", "batch", "crontab"}
SHELLS = frozenset(("bash", "sh", "dash", "zsh", "ksh", "rbash"))
CODE_PROGRAMS = frozenset(
    ("perl", "ruby", "node", "nodejs", "deno", "bun", "php", "lua", "awk", "gawk", "mawk", "nawk")
)
PYTHON = re.compile(r"(?:python|pypy|ipython)[0-9.]*t?$")
GREPS = {"grep", "egrep", "fgrep", "zgrep", "rgrep"}
# Programs that always search a folder with all below it, and their short options with a value.
SEARCHERS = {
    "rg": "efgtTmMjrABCEd",
    "ag": "ABCGmpW",
    "ack": "ABCmtT",
    "ugrep": "efgABCdDmMNOtJ",
    "ug": "efgABCdDmMNOtJ",
}
# Programs that only work on the text they read: a listing may be piped into them. For `None` any
# option will do; the others list the options that neither open the files a listing names nor run a
# program (`sort --files0-from`, `sort --compress-program`, `grep -f` and `-r` do).
TEXT_ONLY = {
    "head": None, "tail": None, "cut": None, "uniq": None, "numfmt": None,
    "wc": {"-c", "-l", "-L", "-m", "-w", "--bytes", "--chars", "--lines", "--max-line-length",
           "--words"},
    "sort": {f"-{letter}" for letter in "bdfghiMnrRsuVzkt"}
    | {"--ignore-leading-blanks", "--dictionary-order", "--ignore-case", "--general-numeric-sort",
       "--human-numeric-sort", "--ignore-nonprinting", "--month-sort", "--numeric-sort",
       "--reverse", "--random-sort", "--stable", "--unique", "--version-sort",
       "--zero-terminated", "--key", "--field-separator"},
    "grep": {f"-{c}" for c in "0123456789EFGPABCDTUVHILZabcehilmnopqsuvwxyz"} | {"--color"},
}  # fmt: skip
GREP_LONG = (
    "regexp", "file", "max-count", "after-context", "before-context", "context", "include",
    "exclude", "exclude-dir", "exclude-from", "label", "directories", "devices", "glob", "iglob",
    "type", "type-not", "replace", "max-depth", "max-columns", "threads", "sort", "sortr",
    "encoding", "max-filesize", "ignore-file", "pre",
)  # fmt: skip
READERS = frozenset(
    ("cat", "head", "tail", "less", "more", "jq", "wc", "stat", "ls", "file", "diff", "cmp",
     "comm", "md5sum", "sha1sum", "sha256sum", "sha512sum", "b2sum", "cksum", "test", "[", "echo",
     "printf", "awk", "gawk", "mawk", "uniq", "cut", "tr", "nl", "od", "xxd", "hexdump", "strings",
     "bat", "batcat", "column", "readlink", "realpath", "basename", "dirname", "du", "tree", "tac",
     "rev", "fold", "true", "false", ":", "type", "which", "claude", "getfacl", "lsattr",
     "namei", "find", "fd", "sdiff", "colordiff")
    + tuple(GREPS) + tuple(SEARCHERS)
)  # fmt: skip
GIT_CHANGES = {"rm", "mv", "checkout", "restore", "clean", "apply", "stash"}
FIND_ACTIONS = ("-exec", "-execdir", "-ok", "-okdir")
NO_HOOKS_VARIABLES = ("CLAUDE_CODE_SIMPLE", "CLAUDE_CODE_SAFE_MODE", "CLAUDE_CODE_RESTRICTED")
DECLARES = {"export", "declare", "local", "readonly", "typeset"}


class Child:
    """A program with its arguments, taken out of its wrappers."""

    def __init__(self, name, argv, from_input):
        self.name, self.path, self.args, self.from_input = name, argv[0], argv[1:], from_input


class State:
    """What the shell knows at one point. Values are lists: every value it may have there."""

    def __init__(self, home, cwd, user):
        self.vars = {
            "HOME": [home],
            "USER": [user],
            "LOGNAME": [user],
            "XDG_CONFIG_HOME": [f"{home}/.config"],
        }
        self.arrays = {}
        self.functions = {}
        self.locals = {}  # in a function: its `local` names, with their value outside it
        # Of the function or `bash -c` being run: every list they may be; None when unknown.
        self.arguments = None
        self.cwds = [cwd]
        self.previous = [UNK]
        self.pushed = []  # every folder that a `pushd` left and a `popd` may return to

    def copy(self):
        new = object.__new__(State)
        new.__dict__ = {k: v.copy() if isinstance(v, dict) else v for k, v in self.__dict__.items()}
        return new

    def merge(self, other):
        """After a part that may or may not have run."""
        for mine, theirs in ((self.vars, other.vars), (self.arrays, other.arrays)):
            for name, values in theirs.items():
                if mine.get(name) is not values:
                    mine[name] = list(dict.fromkeys(mine.get(name, []) + values))
        self.functions.update(other.functions)
        self.locals = {**other.locals, **self.locals}
        self.merge_place(other)

    def merge_place(self, other):
        """The folders and the arguments only."""
        mine, theirs = self.arguments or [], other.arguments or []
        self.arguments = mine + [a for a in theirs if a not in mine] or None
        self.cwds = list(dict.fromkeys(self.cwds + other.cwds))
        self.previous = list(dict.fromkeys(self.previous + other.previous))
        self.pushed = list(dict.fromkeys(self.pushed + other.pushed))
        if len(self.cwds) > 100:
            raise Unclear("too many folders")


class Context:
    def __init__(self, piped=False, stdin=None, after_pipe=False):
        self.piped = piped  # the output goes to another program
        self.stdin = stdin  # the text on the input, where known
        self.after_pipe = after_pipe


class Walker:
    def __init__(self, paths: Paths, code: CodeText, whole_text: str):
        self.paths, self.code = paths, code
        self.hooks_off = bool(_GUARD_OFF.search(whole_text))

    # structure. What a part prints is a list, every text it may be, or None when not known.

    def script(self, script, st, ctx):
        output = None
        for chain in script:
            # `skipped`: the state before each command that the one to its left may prevent.
            skipped, after_cd = [], False
            for op, commands in chain:
                if op == "||":
                    other = st.copy()
                    output = self.pipeline(commands, other, ctx)
                    st.merge(other)
                else:
                    before = st.copy() if op else None
                    output = self.pipeline(commands, st, ctx)
                    if op:  # `test && D=x`: the value from before stays possible
                        for name, values in before.vars.items():
                            if st.vars.get(name) is not values:
                                st.vars[name] = list(dict.fromkeys(values + st.vars.get(name, [])))
                        if not after_cd:
                            skipped.append(before)
                # A `cd` is taken to find its folder: what follows it with `&&` runs.
                after_cd = len(commands) == 1 and (commands[0].words or [])[:1] == [["cd"]]
            for before in skipped:
                st.merge_place(before)
        return output if len(script) == 1 and len(script[0]) == 1 else None

    def pipeline(self, commands, st, ctx):
        if len(commands) == 1:
            return self.command(commands[0], st, ctx)
        text, printed = ctx.stdin, None
        piped = [ctx.piped]  # for each command, last first: its output reaches a program, row 3
        for command in reversed(commands[1:]):
            piped.append(piped[-1] or not self.text_only(command, st))
        for i, command in enumerate(commands):
            inner = Context(piped[-1 - i], text, i > 0 or ctx.after_pipe)
            printed = self.command(command, st.copy(), inner)
            text = None if printed is None else "\n".join(printed)
        return printed

    def text_only(self, command, st):
        """A plain command that only works on the text it reads (`TEXT_ONLY`)."""
        name = "".join(p if isinstance(p, str) else UNK for p in [*command.words, []][0])
        words = [*command.words, *(r.word for r in command.redirects)]
        if command.kind != "simple" or command.assigns:
            return False
        if name not in TEXT_ONLY or name in st.functions:
            return False
        if any(map(self.has_substitution, words)):
            return False
        if (allowed := TEXT_ONLY[name]) is None:
            return True
        args = [plain(f) for word in command.words[1:] for f in self.all_fields(word, st)]
        found, _ = options(args, "kt" if name == "sort" else "ABCDdefm" * (name == "grep"))
        return not any(UNK in arg for arg in args) and all(o in allowed for o, _ in found)

    def has_substitution(self, word):
        return any(
            isinstance(p, Sub) or isinstance(p, Var) and self.has_substitution(p.arg or ())
            for p in word
        )

    def command(self, command, st, ctx):
        kind = command.kind
        if kind == "simple":
            return self.simple(command, st, ctx)
        if kind == "function":
            st.functions[command.name] = command.body
            return None
        ctx = self.redirects(command, st, ctx)
        if kind == "subshell":
            return self.script(command.body, st.copy(), ctx)
        if kind == "group":
            return self.script(command.body, st, ctx)
        if kind == "if":
            after = None
            for test, body in command.branches:
                self.script(test, st, Context(ctx.piped, ctx.stdin))
                branch = st.copy()
                self.script(body, branch, ctx)
                if after is None:
                    after = branch
                else:
                    after.merge(branch)
            st.merge(after)
        elif kind == "loop":
            self.script(command.test, st, Context(ctx.piped, ctx.stdin))
            self.branch(command.body, st, ctx)
        elif kind == "for":
            values = [f for word in command.words or [] for f in self.all_fields(word, st)]
            for value in values:
                self.check_key(value, st)
            if command.name:
                known = command.words is not None
                st.vars[command.name] = [plain(v) for v in values] if known else [UNK]
                if known and any(is_glob(v) for v in values):  # the names a glob gives stay globs
                    st.vars[command.name] = [v.translate(_BRACES) for v in values]
            self.branch(command.body, st, ctx)
        elif kind == "case":
            self.all_fields(command.subject, st)
            branches = [self.branch(body, st.copy(), ctx) for body in command.bodies]
            for branch in branches:
                st.merge(branch)
        else:  # words
            for word in command.words:
                for field in self.all_fields(word, st):
                    if command.test:
                        self.check_key(field, st)
        return None

    def branch(self, body, st, ctx):
        inner = st.copy()
        self.script(body, inner, ctx)
        st.merge(inner)
        return st

    @staticmethod
    def with_arguments(st, arguments):
        inner = st.copy()
        inner.arguments = None if arguments is None else [arguments]
        return inner

    def redirects(self, command, st, ctx):
        """Checks the redirections; returns the context the command itself runs in."""
        piped, stdin, after_pipe = ctx.piped, ctx.stdin, ctx.after_pipe
        for redirect in command.redirects:
            op = redirect.op
            if op == "<<":
                stdin = plain(self.values(redirect.word, st)[0])
                continue
            fields = self.all_fields(redirect.word, st)
            if op == "<<<":
                stdin = " ".join(map(plain, fields))
            elif op[0] == "<":
                stdin, after_pipe = None, True
            if ">" in op and redirect.fd in ("", "1"):  # `> >(program)`
                piped |= any(isinstance(p, Sub) and p.process for p in redirect.word)
            for field in fields:
                self.check_key(field, st)
                if ">" in op:
                    self.check_change([field], st)
        return Context(piped, stdin, after_pipe)

    # words to text

    def values(self, word, st) -> list[str]:
        """Every text the word may stand for, with markers."""
        found = [""]
        for part in word:
            if isinstance(part, str):
                found = [f + part for f in found]
                continue
            options_ = self.variable(part, st) if isinstance(part, Var) else self.output(part, st)
            if len(found) * len(options_) > MAX_ALTERNATIVES:
                raise Unclear("too many values")
            if len(found[-1]) + max(map(len, options_)) > MAX_VALUE:
                raise Unclear("too long a value")
            found = [f + o for f in found for o in options_]
        return found

    def output(self, sub, st):
        texts = self.script(sub.script, st.copy(), Context(piped=True))
        if sub.process or texts is None or max(map(len, texts)) > 100_000:
            return [UNK]
        texts = [text.rstrip("\n") for text in texts]
        return texts if sub.quoted else [self.split(text) for text in texts]

    @staticmethod
    def split(text):
        return re.sub(r"\s+", SEP, text.translate(_ACTIVE))

    def variable(self, var, st):
        name, op = var.name, var.op
        if name == "((":
            self.values(var.arg, st)
            return [UNK]
        known = self.lookup(var, st)
        argument = self.values(var.arg, st) if var.arg else [""]
        if op in ("-", ":-", "=", ":="):
            argument = [self.tilde(a, st).translate(_BRACES) for a in argument]
            used = known is None or UNK in known or op[0] == ":" and "" in known
            found = (known or []) + argument * used
        elif op in ("+", ":+"):
            found = ["", *argument]
        elif known is None:
            found = [UNK]
        elif op in ("#", "##", "%", "%%") and var.arg:
            found = [self.trim(v, op, argument[0]) for v in known]
        elif op == "" or op in ("?", ":?"):
            found = known
        elif op in ("/", "//"):
            old, _, new = plain(argument[0]).partition("/")
            usable = old and not is_glob(argument[0].partition("/")[0]) and old[0] not in "#%"
            found = [v.replace(old, new, -1 if op == "//" else 1) if usable else UNK for v in known]
        else:
            found = [UNK]
        if not var.quoted:
            found = [self.split(f) for f in found]
        return found or [""]

    def lookup(self, var, st):
        name = var.name
        if name in ("@", "*") or name.isdigit():
            if st.arguments is None:
                return None
            if name.isdigit():
                at = int(name) - 1
                return [a[at] if 0 <= at < len(a) else "" for a in st.arguments]
            return [SEP.join(a) for a in st.arguments]
        if name in st.arrays:
            items = st.arrays[name]
            return [SEP.join(items)] if var.index in ("@", "*") else items or [""]
        if name == "PWD":
            return st.cwds
        if name == "OLDPWD":
            return st.previous
        return st.vars.get(name)

    @staticmethod
    def trim(value, op, pattern):
        """`${x#p}`, `${x##p}`, `${x%p}`, `${x%%p}`."""
        if len(value) > PATH_MAX or value == UNK:
            return UNK
        tokens = glob_tokens(pattern.replace(QN, ""))
        if op[0] == "#":
            ends = glob_ends(tokens, value)
            return value[max(ends) if op == "##" else min(ends) :] if ends else value
        starts = range(len(value) + 1) if op == "%%" else range(len(value), -1, -1)
        return next((value[:s] for s in starts if len(value) in glob_ends(tokens, value, s)), value)

    def tilde(self, text, st):
        """`~` at the start, and after `=` or `:` (`NAME=~/x`, `--file=~/x`)."""
        if TL not in text:
            return text
        pieces = text.split(TL)
        done = pieces[0]
        for piece in pieces[1:]:
            if done.strip(QN) and done[-1] not in "=:":
                done += "~" + piece
                continue
            user = re.match(r"[\w.-]*", piece)[0]
            if not user:
                home = st.vars.get("HOME", [self.paths.home])[-1]
            elif user in ("-",):
                home = st.previous[-1]
            else:
                try:
                    home = pwd.getpwnam(user).pw_dir
                except KeyError:
                    home = "~" + user
            done += home + piece[len(user) :]
        return done

    def fields(self, value, st) -> list[str]:
        """The arguments that one value of a word becomes."""
        found = []
        for text in expand_braces(value):
            for field in self.tilde(text, st).translate(_BRACES).split(SEP):
                bare = field.replace(QN, "")
                if bare or QN in field:
                    found.append(bare)
        return found

    def all_fields(self, word, st) -> list[str]:
        return [f for value in self.values(word, st) for f in self.fields(value, st)]

    # simple commands

    def simple(self, command, st, ctx):
        assigned = {}
        if command.words and command.words[0] in (["local"], ["declare"], ["typeset"]):
            if not any(word == ["-g"] for word in command.words):  # `local A=(...)`
                self.make_local([name for name, _, _ in command.assigns], st)
        for name, append, value in command.assigns:
            self.assign(name, append, value, st, assigned)
        ctx = self.redirects(command, st, ctx)
        if not command.words:
            st.vars.update({k: v for k, v in assigned.items() if k not in st.arrays})
            return None
        if any(self.paths.in_key("", cwd) for cwd in st.cwds):
            raise Refused(KEY_PATH)
        choices = [
            [self.fields(value, st) for value in self.values(word, st)] for word in command.words
        ]
        product = 1
        for choice in choices:
            product *= len(choice)
        if product > 8:  # beyond the program's own name, treat all values as given at once
            choices = [
                choice if i == 0 else [[f for fields in choice for f in fields]]
                for i, choice in enumerate(choices)
            ]
        lines = [[]]
        for choice in choices:
            lines = [line + fields for line in lines for fields in choice]
        if len(lines) == 1:
            return self.run(lines[0], st, ctx, assigned) if lines[0] else None
        ends = [st.copy() for _ in lines]  # one of the lines runs, not one after the other
        printed = [
            self.run(argv, end, ctx, assigned) if argv else None
            for argv, end in zip(lines, ends, strict=True)
        ]
        for end in ends[1:]:
            ends[0].merge(end)
        st.__dict__ = ends[0].__dict__
        return None if None in printed else [text for texts in printed for text in texts]

    @staticmethod
    def make_local(names, st):
        for name in names:
            st.locals.setdefault(name, (st.vars.get(name), st.arrays.get(name)))

    def assign(self, name, append, value, st, assigned):
        if isinstance(value, tuple):
            kind, content = value
            if kind == "array":
                items = [plain(f) for word in content for f in self.all_fields(word, st)]
            else:
                items = [plain(self.tilde(v, st)) for v in self.values(content, st)]
                append = True
            st.arrays[name] = (st.arrays.get(name, []) if append else []) + items
            return
        found = [plain(self.tilde(v, st)) for v in self.values(value, st)]
        if append:
            before = assigned.get(name) or st.vars.get(name) or [""]
            if len(before) * len(found) > MAX_ALTERNATIVES:
                raise Unclear("too many values")
            found = [b + f for b in before for f in found]
        assigned[name] = found
        if name in st.arrays:
            st.arrays[name] = found

    def run(self, argv, st, ctx, assigned):
        """Judges one program run; returns what it prints, where that is known."""
        st, outer = st.copy(), st
        st.vars.update(assigned)
        child = self.unwrap(argv, st, ctx)
        if child is None:
            return None
        name, args = child.name, child.args
        if name in st.functions:
            for arg in args:
                self.check_key(arg, st)
            inner = self.with_arguments(st, args)
            inner.locals = {}
            body = inner.functions.pop(name)  # a call of itself is not followed again
            output = self.command(body, inner, ctx)
            inner.functions.setdefault(name, body)
            for variable, values in inner.locals.items():
                for known, value in zip((inner.vars, inner.arrays), values, strict=True):
                    known.pop(variable, None)
                    if value is not None:
                        known[variable] = value
            for kept in ("vars", "arrays", "functions", "cwds", "previous", "pushed"):
                setattr(outer, kept, getattr(inner, kept))
            return output
        if builtin := getattr(self, f"_builtin_{name}", None):
            return builtin(args, st, outer, ctx)
        if name in DECLARES:
            for arg in args:
                self.check_key(arg, st)
                variable, eq, value = arg.partition("=")
                if name in ("local", "declare", "typeset") and "-g" not in args:
                    self.make_local([variable], outer)
                if eq:
                    outer.vars[variable] = [plain(value)]
            return None
        if name in SHELLS:
            return self.shell(args, st, ctx)
        self.check_arguments(name, args, st)
        self.check_recursion(name, args, st, ctx, child.from_input)
        self.check_change(self.changed(name, args, st), st)
        self.check_removal(name, args, st)
        if name == "claude":
            self.check_claude(args, st)
        elif name == "find":
            self.check_find_commands(args, st, ctx)
        elif PYTHON.match(name):
            self.python(args, st, ctx)
        elif name in CODE_PROGRAMS:
            for text in [*args, ctx.stdin or ""]:
                self.check_code(plain(text), st)
        else:
            self.check_program(child.path, args, st)
        return self.printed(name, args, st, ctx)

    def unwrap(self, argv, st, ctx) -> Child | None:
        from_input = False
        while True:
            name = plain_name(plain(argv[0]))
            args = argv[1:]
            if name == "uv" and args[:1] == ["run"]:
                shorts, longs = "p", ("with", "python", "project", "directory", "env-file", "extra")
                rest, before = args[1:], 0
            elif name in TEXT_PROGRAMS:
                self.text_wrapper(name, args, st, ctx)
                return None
            elif name in WRAPPERS:
                (shorts, longs, before), rest = WRAPPERS[name], args
            else:
                return Child(name, argv, from_input)
            if name == "command" and args[:1] in (["-v"], ["-V"]):
                return None
            found, rest = self.leading_options(rest, shorts, longs)
            caller = st.cwds
            for option, value in found:
                self.check_key(value, st)
                if folder := self.own_folder(name, option, value):
                    st.cwds = [self.join(folder, cwd) for cwd in caller]
                if name == "env" and option in ("-S", "--split-string"):
                    self.text(plain(value), st, ctx)
            if name == "systemd-run":
                same = {"-d", "--same-dir", "--scope"} & {option for option, _ in found}
                own = [self.paths.home] if st.cwds is caller and not same else st.cwds
                # The program itself is found from the caller's folder, wherever it then starts.
                st.cwds = list(dict.fromkeys([*caller, *own]))
            rest = rest[before:]
            while name in ("env", "sudo", "doas") and rest and _ASSIGN.match(rest[0]):
                variable, _, value = rest[0].partition("=")
                st.vars[variable] = [plain(value)]
                rest = rest[1:]
            if name == "xargs":
                from_input = True
            if not rest:
                return None
            argv = rest

    def own_folder(self, name, option, value):
        """The folder that a wrapper's option makes the program start in; None for others."""
        if name == "systemd-run" and option in ("-p", "--property"):
            key, _, folder = value.partition("=")
            if key == "WorkingDirectory":
                return self.paths.home if folder == "~" else folder.removeprefix("-")
        return value if option in FOLDER_OPTIONS.get(name, ()) else None

    @staticmethod
    def leading_options(args, short, long):
        """The options before the first operand, and everything from that operand on."""
        i = 0
        while i < len(args) and args[i].startswith("-") and args[i] != "-":
            arg = args[i]
            i += 1
            if arg == "--":
                break
            if arg.startswith("--"):
                i += "=" not in arg and arg[2:] in long
            else:
                at = next((k for k, c in enumerate(arg[1:], 2) if c in short), None)
                i += at is not None and at == len(arg)
        return options(args[:i], short, long)[0], args[i:]

    def text_wrapper(self, name, args, st, ctx):
        """`watch CMD`, `flock FILE CMD`, `script -c CMD`: the command may be one text."""
        if name == "tmux":
            self.tmux(args, st)
            return
        if name in ("at", "batch", "crontab"):
            for arg in args:
                self.check_key(arg, st)
            lines = ctx.stdin or ""
            if name == "crontab":  # `m h dom mon dow command`, `@daily command`
                lines = re.sub(r"(?m)^[ \t]*(?:@\w+|[\d*](?:\S*[ \t]+){4}\S+)[ \t]", "", lines)
            self.text(lines, st, Context())
            return
        if name == "watch":
            found, rest = self.leading_options(args, "nq", ("interval",))
            self.text(" ".join(map(plain, rest)), st, ctx)
            return
        letters = "cwgGs" if name == "su" else "cwEIOBTm"
        found, rest = options(args, letters, ("command", "timeout", "wait"))
        for option, value in found:
            if option in ("-c", "--command"):
                self.text(plain(value), st, ctx)
        for arg in rest:
            self.check_key(arg, st)
        if name == "flock":
            _, rest = self.leading_options(args, "wE", ("timeout", "wait"))
            if len(rest) > 1 and not rest[1].startswith("-"):
                self.run(rest[1:], st, ctx, {})

    def tmux(self, args, st):
        """The commands given to a new window, and the keys typed into one."""
        rest = self.leading_options(args, "LSfcT", ())[1]
        while rest:  # `new-session ... \; send-keys ...`
            end = rest.index(";") if ";" in rest else len(rest)
            (name, *given), rest = rest[: end or 1], rest[end + 1 :]
            if name in ("new-session", "new", "new-window", "neww", "split-window", "splitw"):
                found, argv = self.leading_options(given, "cefFlnpstxy", ())
                for folder in (value for option, value in found if option == "-c"):
                    self.check_key(folder, st)
                    if "#{" not in folder:  # `#{pane_current_path}` is most often this folder
                        st.cwds = [self.join(folder, cwd) for cwd in st.cwds]
                if len(argv) == 1:
                    self.text(plain(argv[0]), st, Context())
                elif argv:
                    self.run(argv, st, Context(), {})
            elif name in ("send-keys", "send"):
                keys = self.leading_options(given, "ctN", ())[1]
                typed = {"Enter": "\n", "C-m": "\n", "Space": " "}
                self.text("".join(typed.get(key, plain(key)) for key in keys), st, Context())

    def text(self, text, st, ctx, arguments=None):
        """Shell text run by a program: `bash -c`, `eval`, a here-document."""
        text = text.replace(UNK, "${__unknown}")
        try:
            script = Parser(text).whole()
        except TooLong:
            raise
        except Unclear:  # keys typed into an editor, say; the rest of the command is still judged
            if self.code.names_key(text):
                raise Refused(KEY_TEXT) from None
            return None
        return self.script(script, self.with_arguments(st, arguments), ctx)

    def shell(self, args, st, ctx):
        found, rest = self.leading_options(args, "oO", ("rcfile", "init-file"))
        letters = {option for option, _ in found}
        for arg in args:
            self.check_key(arg, st)
        if "-n" in letters:  # reads the script and runs nothing
            return None
        self.check_change(args, st)
        if "-c" in letters:
            if rest:
                return self.text(plain(rest[0]), st, ctx, rest[2:])
        elif rest and "-s" not in letters and rest[0] != "-":
            self.check_program(rest[0], rest[1:], st)
        elif ctx.stdin is not None:
            return self.text(ctx.stdin, st, Context(ctx.piped))
        return None

    # built-in commands that change what the shell knows

    def _builtin_cd(self, args, st, outer, ctx):
        operands = [a for a in args if a == "-" or not a.startswith("-")]
        for arg in operands:
            self.check_key(arg, st)
        if operands[:1] == ["-"]:
            new = st.previous
        elif operands:
            new = [self.join(op, cwd) for cwd in st.cwds for op in operands]
        else:
            new = st.vars.get("HOME", [UNK])
        outer.cwds, outer.previous = list(dict.fromkeys(new)), st.cwds

    def _builtin_pushd(self, args, st, outer, ctx):
        self._builtin_cd(args, st, outer, ctx)
        outer.pushed = list(dict.fromkeys([*st.pushed, *st.cwds]))

    def _builtin_popd(self, args, st, outer, ctx):
        outer.cwds, outer.previous = st.pushed or st.cwds, st.cwds

    @staticmethod
    def join(path, cwd):
        if path.startswith(("/", UNK)):
            return path
        return f"{cwd}/{path}" if len(cwd) + len(path) < PATH_MAX else UNK

    def _builtin_read(self, args, st, outer, ctx):
        for name in args:
            if _NAME.fullmatch(name):
                outer.vars[name] = [UNK]
                outer.arrays.pop(name, None)

    _builtin_mapfile = _builtin_readarray = _builtin_getopts = _builtin_read

    def _builtin_unset(self, args, st, outer, ctx):
        for name in args:
            outer.vars.pop(name, None)
            outer.arrays.pop(name, None)

    def _builtin_set(self, args, st, outer, ctx):
        for arg in args:
            self.check_key(arg, st)
        if "--" in args:
            outer.arguments = [args[args.index("--") + 1 :]]

    def _builtin_shift(self, args, st, outer, ctx):
        outer.arguments = None

    def _builtin_shopt(self, args, st, outer, ctx):
        if "dotglob" in args:
            self.paths.dotglob = True

    def _builtin_eval(self, args, st, outer, ctx):
        script = Parser(" ".join(map(plain, args)).replace(UNK, "${__unknown}")).whole()
        return self.script(script, outer, ctx)

    def _builtin_trap(self, args, st, outer, ctx):
        if args and args[0] not in ("-", "-l", "-p", ""):
            self.text(plain(args[0]), st, Context(ctx.piped))

    def _builtin_source(self, args, st, outer, ctx):
        for arg in args:
            self.check_key(arg, st)
        if args:
            self.check_program(args[0], args[1:], st)

    # what is refused

    def check_key(self, text, st):
        """Row 1: the text, or a path inside it (`--file=/x`, `@/x`, `/x:/y`), is in the folder."""
        candidates = [text]
        if len(text) <= PATH_MAX and not re.search(r"\s", text):
            if re.search(r"[=@:,]", text):
                candidates += re.split(r"[=@:,]", text)[:64]
            if re.match(r"-\w/", text):
                candidates.append(text[2:])
        for candidate in candidates:
            if candidate and any(self.paths.in_key(candidate, cwd) for cwd in st.cwds):
                raise Refused(KEY_PATH)

    def check_arguments(self, name, args, st):
        """Row 1, leaving out the arguments that are text to search for or a message."""
        if name == "git":
            args = self.git(args, st)
        elif name in GREPS or name in SEARCHERS:
            args = self.searched(name, args)[1]
        elif name in ("sed", "jq", "awk", "gawk", "mawk", "nawk"):
            found, operands = options(args, {"sed": "efl", "jq": "fL"}.get(name, "fFv"))
            given = any(
                o in ("-e", "-f", "--expression", "--file", "--from-file") for o, _ in found
            )
            args = [v for o, v in found if o != "-e"] + operands[0 if given else 1 :]
        elif name == "find":
            args = [
                a for i, a in enumerate(args) if i == 0 or args[i - 1] not in ("-path", "-regex")
            ]
        for arg in args:
            self.check_key(arg, st)

    @staticmethod
    def searched(name, args):
        """(recursive, paths searched and pattern files, paths searched) of a grep-like call."""
        found, operands = options(args, SEARCHERS.get(name, "efmABCdD"), GREP_LONG)
        names = {o for o, _ in found}
        listing = "--files" in names
        if not listing and not names & {"-e", "-f", "--regexp", "--file"}:
            operands = operands[1:]
        recursive = (
            name in SEARCHERS
            or name == "rgrep"
            or bool(names & {"-r", "-R", "--recursive", "--dereference-recursive"})
            or ("-d", "recurse") in found
            or ("--directories", "recurse") in found
        )
        files = [v for o, v in found if o in ("-f", "--file", "--exclude-from", "--ignore-file")]
        return recursive, files + operands, operands

    def git(self, args, st):
        """The arguments of git to check; follows `git -C`."""
        found, rest = self.leading_options(args, "Cc", ("git-dir", "work-tree", "namespace"))
        for option, value in found:
            self.check_key(value, st)
            if option == "-C":
                st.cwds = [self.join(value, cwd) for cwd in st.cwds]
        if not rest:
            return []
        sub, args = rest[0], rest[1:]
        if sub == "grep":
            _, checked, roots = self.searched("grep", args)
            self.check_roots(roots or ["."], st)
            return checked
        if sub in ("log", "diff", "show", "blame", "rev-list", "shortlog"):
            found, operands = options(args, "SGnL", ("grep", "author", "since", "until", "format"))
            # Two folders are compared with all below them, outside a repository also without
            # `--no-index`; two revisions are not above the private folder.
            if sub == "diff" and len(operands) > 1:
                self.check_roots(operands, st)
            return [v for o, v in found if o not in ("-S", "-G", "--grep")] + operands
        found, operands = options(args, "mFCct", ("message", "file", "author", "date", "trailer"))
        return [v for o, v in found if o not in ("-m", "--message")] + operands

    def check_roots(self, roots, st):
        if any(self.paths.above_key(r, cwd) is not None for r in roots for cwd in st.cwds):
            raise Refused(KEY_PARENT)

    def check_recursion(self, name, args, st, ctx, from_input):
        """Rows 2 and 3."""
        if name in GREPS or name in SEARCHERS:
            recursive, _, roots = self.searched(name, args)
            if recursive:
                reads_input = from_input or (name in SEARCHERS and ctx.after_pipe)
                self.check_roots(roots or ([] if reads_input else ["."]), st)
        elif name in ("cp", "scp", "mv", "rsync", "ln", "install"):
            if name in ("mv", "rsync") or self.has(args, "rRa", "recursive", "archive"):
                self.check_roots(self.sources_and_target(args)[0], st)
        elif name in ("rm", "chmod", "chown", "chgrp", "zip", "diff", "setfacl", "shred",
                      "gzip", "gunzip"):  # fmt: skip
            if self.has(args, "rR", "recursive", "recurse-paths"):
                self.check_roots(options(args)[1], st)
        elif name in ("tar", "bsdtar", "gtar"):
            archived = self.archived(args)
            for path in archived:  # `-C` may be what leads into the folder
                self.check_key(path, st)
            self.check_roots(archived, st)
        elif name in ("7z", "7za", "7zz") and args[:1] in (["a"], ["u"], ["d"]):
            self.check_roots(options(args[1:])[1], st)
        elif name in ("find", "bfs"):
            roots, expression = self.find_roots(args)
            if any(a in FIND_ACTIONS or re.match(r"-delete$|-f(print|ls)", a) for a in expression):
                self.check_roots(roots, st)
            self.check_listing(roots, self.depth_limit(expression, "-maxdepth"), st, ctx)
        elif name in ("fd", "fdfind"):
            found, operands = options(args, "xXEdtejcS", ("exec", "exec-batch", "exclude"))
            roots = operands[1:] or ["."]
            if {o for o, _ in found} & {"-x", "-X", "--exec", "--exec-batch"}:
                self.check_roots(roots, st)
            self.check_listing(roots, None, st, ctx)
        elif name == "tree":
            _, roots = options(args, "LPIoHT")
            self.check_listing(roots or ["."], self.depth_limit(args, "-L"), st, ctx)
        elif name == "du" and self.has(args, "a", "all"):
            found, roots = options(args, "dtBX", ("max-depth", "block-size", "exclude"))
            depths = [v for o, v in found if o in ("-d", "--max-depth") and v.isdecimal()]
            self.check_listing(roots or ["."], int(depths[-1]) if depths else None, st, ctx)
        elif name == "ls" and self.has(args, "R", "recursive"):
            self.check_listing(options(args, "IwT")[1] or ["."], None, st, ctx)

    @staticmethod
    def has(args, letters, *names):
        return any(
            a[2:].partition("=")[0] in names
            if a.startswith("--")
            else a.startswith("-") and not set(letters).isdisjoint(a[1:])
            for a in args[: args.index("--") if "--" in args else None]
        )

    def check_listing(self, roots, depth, st, ctx):
        if not ctx.piped:
            return
        for root in roots:
            for cwd in st.cwds:
                below = self.paths.above_key(root, cwd)
                if below is not None and (depth is None or depth >= below):
                    raise Refused(KEY_LISTING)

    @staticmethod
    def depth_limit(args, option):
        values = [b for a, b in zip(args, args[1:]) if a == option]
        return int(values[-1]) if values and values[-1].isdecimal() else None

    @staticmethod
    def find_roots(args):
        roots = []
        for i, arg in enumerate(args):
            if arg in ("-L", "-H", "-P") and not roots:
                continue
            if arg.startswith("-") or arg in ("(", "!", ")", ","):
                return roots or ["."], args[i:]
            roots.append(arg)
        return roots or ["."], []

    @staticmethod
    def sources_and_target(args):
        found, operands = options(args, "tSeBf", ("target-directory", "suffix", "rsh", "exclude"))
        for option, value in found:
            if option in ("-t", "--target-directory"):
                return operands, value
        return operands[:-1], operands[-1] if len(operands) > 1 else None

    @staticmethod
    def archived(args):
        """The paths a `tar` call puts into an archive; none when it extracts or lists."""
        if args and not args[0].startswith("-"):
            args = ["-" + args[0], *args[1:]]
        longs = ("file", "directory", "exclude", "files-from", "exclude-from", "transform")
        folder, found, creates, i = "", [], False, 0
        while i < len(args):
            arg = args[i]
            i += 1
            if arg.startswith("--"):
                creates |= arg in ("--create", "--append", "--update")
                name, eq, value = arg[2:].partition("=")
                if name in longs and not eq:
                    value, i = "".join(args[i : i + 1]), i + 1
                if name == "directory":
                    folder = value
            elif arg.startswith("-") and len(arg) > 1:
                for at, letter in enumerate(arg[1:], 2):
                    creates |= letter in "cru"
                    if letter in "fCTXbHLKgIN":
                        value = arg[at:]
                        # `-czf x.tgz`: with old-style bundles the values follow in order
                        if not value or letter == "f" and arg[1] not in "fC":
                            value, i = "".join(args[i : i + 1]), i + 1
                        if letter == "C":
                            folder = value
                        break
            else:
                found.append(arg if arg.startswith("/") or not folder else f"{folder}/{arg}")
        return found if creates else []

    def changed(self, name, args, st) -> list[str]:
        """Row 5 and 9: the arguments the program may change; none for a plain reader."""
        if name in ("cp", "scp", "rsync", "install", "mv"):
            sources, target = self.sources_and_target(args)
            if target is not None:
                for protected, refusal in (
                    (self.paths.settings, SETTINGS),
                    (self.paths.record, RECORD),
                ):
                    if any(self.paths.puts_into(protected, sources, target, c) for c in st.cwds):
                        raise Refused(refusal)
                sources = [*sources, target] if name == "mv" else [target]
            return sources
        if name in ("sed", "yq"):
            return args if self.has(args, "i", "in-place", "inplace") else []
        if name in READERS:
            return []
        if name == "sort":
            return [v for o, v in options(args, "okStT", ("output",))[0] if o in ("-o", "--output")]
        if name == "git":
            rest = self.leading_options(args, "Cc", ("git-dir", "work-tree"))[1]
            return rest[1:] if rest and rest[0] in GIT_CHANGES else []
        if PYTHON.match(name):
            found, rest = self.leading_options(args, "cmWX", ())
            module = next((v for o, v in found if o == "-m"), None)
            if module == "json.tool" and len(rest) < 2:
                return []
            return rest if module or "-c" in dict(found) else rest[1:]
        return [p for a in args for p in {a, *a.split("=")}]

    def check_change(self, targets, st):
        for target in targets:
            for cwd in st.cwds:
                if target and self.paths.is_settings(target, cwd):
                    raise Refused(SETTINGS)
                if target and self.paths.is_record(target, cwd):
                    raise Refused(RECORD)
                if self.hooks_off and target and self.paths.is_project_settings(target, cwd):
                    raise Refused(HOOKS_OFF)

    def check_removal(self, name, args, st):
        """Row 5: removing, moving or closing the folders that hold the guard or the spending
        record."""
        levels = None
        if name in ("rm", "rmdir", "shred"):
            targets = options(args)[1]
        elif name == "mv":
            targets = self.sources_and_target(args)[0]
        elif name in ("chmod", "chown", "chgrp", "setfacl"):
            targets = options(args)[1]
            if not self.has(args, "R", "recursive"):  # closes `~/.claude/hooks` or `~/.claude`
                levels = 1
        elif name == "find":
            targets, expression = self.find_roots(args)
            programs = [
                plain_name(b) for a, b in zip(expression, expression[1:]) if a in FIND_ACTIONS
            ]
            if "-delete" not in expression and all(p in READERS for p in programs):
                return
        else:
            return
        for folders, refusal in ((self.paths.hooks, SETTINGS), (self.paths.record, RECORD)):
            if any(self.paths.covers(folders, t, c, levels) for t in targets for c in st.cwds):
                raise Refused(refusal)

    def check_find_commands(self, args, st, ctx):
        for i, arg in enumerate(args):
            if arg in FIND_ACTIONS and args[i + 1 :]:
                end = next((k for k in range(i + 1, len(args)) if args[k] in (";", "+")), len(args))
                if end > i + 1:
                    argv = [UNK if a == "{}" else a.replace("{}", UNK) for a in args[i + 1 : end]]
                    self.run(argv, st, Context(ctx.piped, after_pipe=True), {})

    def python(self, args, st, ctx):
        found, rest = self.leading_python(args)
        given = dict(found)
        if "-c" in given:
            self.check_code(plain(given["-c"]), st)
        elif "-m" in given:
            self.check_module(plain(given["-m"]), rest, st)
        elif rest and rest[0] != "-":
            self.check_program(rest[0], rest[1:], st)
        elif ctx.stdin is not None:
            self.check_code(ctx.stdin, st)

    @staticmethod
    def leading_python(args):
        """Python's options; `-c` and `-m` take the next argument and end them."""
        found, i = [], 0
        while i < len(args) and args[i].startswith("-") and args[i] != "-":
            arg = args[i]
            i += 1
            for at, letter in enumerate(arg[1:], 2):
                if letter in "cmWX":
                    value = arg[at:]
                    if not value:
                        value, i = "".join(args[i : i + 1]), i + 1
                    found.append((f"-{letter}", value))
                    if letter in "cm":
                        return found, args[i:]
                    break
        return found, args[i:]

    def check_code(self, text, st):
        """Row 4, and rows 5 and 9 for code that writes."""
        followed = self.code.followed(text)
        if self.code.names_key(text, st.cwds) or self.code.names_key(followed):
            raise Refused(KEY_CODE)
        if self.code.changes_settings(text, followed):
            raise Refused(SETTINGS)
        if self.code.changes_record(text, followed):
            raise Refused(RECORD)
        if self.code.switches_hooks_off(text):
            raise Refused(HOOKS_OFF)

    def check_program(self, path, args, st):
        """Rows 6 to 8 for a program or script given by its path."""
        found = [parts for cwd in st.cwds for parts in self.paths.resolve(path, cwd)]
        for parts in found:
            last = parts[-1:]
            if last in (("simple-key",), ("simplekey_cli.py",)):
                self.simple_key(args)
            if parts[-2:] == ("model-bench", "run.sh") or "modelbench" in parts[-2:]:
                self.model_bench(args)
            if parts[-3:] == ("ccg", "broker", "server.py"):
                self.broker(args)

    def check_module(self, module, args, st):
        if module.split(".")[-1] == "simplekey_cli":
            self.simple_key(args)
        elif module.split(".")[0] == "modelbench":
            self.model_bench(args)
        elif module == "ccg.broker.server":
            self.broker(args)

    @staticmethod
    def simple_key(args):
        if args not in (["check"], ["--help"], ["-h"]):
            raise Refused(SIMPLE_KEY)

    @staticmethod
    def model_bench(args):
        # `--l`: argparse takes `--limit-usd` cut short, and no other option begins so.
        if "confirm-content" in args or any(a.startswith("--l") for a in args):
            raise Refused(HOSTED_RUN)

    @staticmethod
    def broker(args):
        if any(a.startswith("--si") for a in args):
            raise Refused(BROKER)

    def check_claude(self, args, st):
        """Row 10."""
        if "CLAUDE_CONFIG_DIR" in st.vars or st.vars.get("HOME") != [self.paths.home]:
            raise Refused(CLAUDE)
        for name in NO_HOOKS_VARIABLES:
            if not {"", "0"}.issuperset(st.vars.get(name, ())):  # --bare and the like
                raise Refused(CLAUDE)
        for i, arg in enumerate(args):
            name, eq, value = arg.partition("=")
            if not eq:
                value = "".join(args[i + 1 : i + 2])
            if name in ("--bare", "--safe-mode", "--restricted"):
                raise Refused(CLAUDE)
            if name == "--setting-sources" and "user" not in re.split(r"[\s,]+", value):
                raise Refused(CLAUDE)
            if name == "--settings" and not all(self.hooks_stay_on(value, c) for c in st.cwds):
                raise Refused(CLAUDE)

    @staticmethod
    def hooks_stay_on(value, cwd):
        text = plain(value)
        if not text.lstrip().startswith("{"):
            if is_glob(value) or UNK in cwd and not text.startswith("/"):
                return False
            text = read_settings_file(text if text.startswith("/") else f"{cwd}/{text}")
        try:
            settings = json.loads(text or "")
        except (ValueError, RecursionError):
            return False
        if not isinstance(settings, dict) or settings.get("disableAllHooks", False) is not False:
            return False
        env = settings.get("env", {})
        if not isinstance(env, dict):
            return False
        return all(env.get(name, "") in ("", "0") for name in NO_HOOKS_VARIABLES)

    def printed(self, name, args, st, ctx):
        """What a few programs print; None when it is not known."""
        if name in ("echo", "printf"):
            return [" ".join(plain(a) for a in args if not re.fullmatch(r"-[neE]+", a))]
        if name == "cat" and all(a == "-" for a in args):
            return None if ctx.stdin is None else [ctx.stdin]
        if name == "pwd":
            return st.cwds
        if name == "mktemp":
            return ["/tmp/mktemp"]
        return None


setattr(Walker, "_builtin_.", Walker._builtin_source)


def read_settings_file(path: str) -> str | None:
    """The text of a regular file of at most 1 MB; never waits on a pipe or a device."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
        with open(fd, "rb") as file:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return None
            data = file.read(1_000_001)
        return data.decode() if len(data) <= 1_000_000 else None
    except (OSError, ValueError):
        return None


# --- the calls --------------------------------------------------------------------------------


@contextlib.contextmanager
def time_limit():
    def out_of_time(signum, frame):
        raise TooLong("took too long")

    signal.signal(signal.SIGALRM, out_of_time)
    signal.setitimer(signal.ITIMER_REAL, JUDGE_LIMIT_S)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def judge_command(text: str, cwd: str, home: str, user: str, always_as_text: bool) -> None:
    code = CodeText(home, user)
    try:
        with time_limit():
            clean = text.translate(_NO_MARKERS)
            walker = Walker(Paths(home), code, clean)
            walker.script(Parser(clean).whole(), State(home, cwd, user), Context())
    except (Unclear, RecursionError):
        always_as_text = True
    if always_as_text and code.names_key(text):
        raise Refused(KEY_TEXT)


def judge_file_tool(tool: str, given: dict, cwd: str, home: str) -> None:
    paths = Paths(home)

    def path_of(value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("no path")
        value = value.translate(_NO_MARKERS)
        return home + value[1:] if value == "~" or value.startswith("~/") else value

    if tool in ("Read", "Edit", "Write", "NotebookEdit"):
        path = path_of(given.get("notebook_path" if tool == "NotebookEdit" else "file_path"))
        if paths.in_key(path, cwd):
            raise Refused(KEY_PATH)
        if tool != "Read":
            if paths.is_settings(path, cwd):
                raise Refused(SETTINGS)
            if paths.is_record(path, cwd):
                raise Refused(RECORD)
            new = [str(given.get(k)) for k in ("content", "new_string", "new_source")]
            if any(map(_GUARD_OFF.search, new)) and paths.is_project_settings(path, cwd):
                raise Refused(HOOKS_OFF)
    elif tool in ("Grep", "Glob"):
        starts = [path_of(given.get("path") or cwd)]
        if tool == "Glob":  # the pattern may itself hold the folder to start in
            starts = glob_starts(path_of(given.get("pattern")), starts[0])
        for start in starts:
            if paths.in_key(start, cwd):
                raise Refused(KEY_PATH)
            if paths.above_key(start, cwd) is not None:
                raise Refused(KEY_PARENT)
    else:  # Artifact, SendUserFile, LSP, an MCP tool: any text that is a path
        waiting = [given]
        while waiting:
            value = waiting.pop()
            if isinstance(value, dict):
                waiting += value.values()
            elif isinstance(value, list):
                waiting += value
            elif isinstance(value, str) and 0 < len(value) <= PATH_MAX:
                path = path_of(value.strip().removeprefix("file://"))
                blank = r"\s" if tool.startswith("mcp__") else r"\n"  # a message, not a path
                if not re.search(blank, path.removeprefix(home)) and paths.in_key(path, cwd):
                    raise Refused(KEY_PATH)


def glob_starts(pattern: str, folder: str) -> list[str]:
    """Where a `Glob` call starts searching: the pattern's folders before its first glob."""
    marked = pattern.translate(_ACTIVE | str.maketrans({"{": LC, ",": CM, "}": RC}))
    starts = []
    for choice in expand_braces(marked):
        parts = (choice if choice.startswith("/") else f"{folder}/{choice}").split("/")
        first = next((i for i, part in enumerate(parts) if is_glob(part)), len(parts) - 1)
        starts.append("/".join(parts[:first]) or "/")
    return starts


def main() -> int:
    try:
        call = json.loads(sys.stdin.buffer.read())
        tool, given, cwd = call["tool_name"], call["tool_input"], call["cwd"]
        if not (isinstance(tool, str) and isinstance(given, dict) and isinstance(cwd, str)):
            raise ValueError("wrong types")
        if not cwd.startswith("/"):
            raise ValueError("cwd is not absolute")
        account = pwd.getpwuid(os.getuid())  # never HOME, which the caller could set
        home = os.path.normpath(account.pw_dir)
        cwd = cwd.translate(_NO_MARKERS)
        if tool in ("Bash", "PowerShell") or tool == "Monitor" and "command" in given:
            if not isinstance(given.get("command"), str):
                raise ValueError("no command")
            judge_command(given["command"], cwd, home, account.pw_name, tool == "PowerShell")
        else:
            with time_limit():
                judge_file_tool(tool, given, cwd, home)
        return 0
    except Refused as refusal:
        reason = str(refusal)
    except Exception as exc:  # whatever fails here must refuse, never let the call through
        reason = (
            f"it could not judge this call ({type(exc).__name__}). Check the call's arguments; if "
            "every call is refused, ask the owner to run `llm-gateway/bin/simple-key guard` in the "
            "graphmind-ai-lab checkout."
        )
    print(f"Refused by the hosted-key guard: {reason}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
