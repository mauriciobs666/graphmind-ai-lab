"""Whether a reply has an expected text, in any spelling that means the same: "Six engineers" has
"6 engineers". Used by `scoring/grounding.py`; the rule is in docs/DESIGN.md §6.5: where in doubt, a
reply does not have the text.

Text becomes tokens, and a key matches where its tokens stand in the reply in one run. Whole tokens
are compared, so "3%" is not in "13%".
"""

from __future__ import annotations

import re
from collections.abc import Iterator

_ONES = "zero one two three four five six seven eight nine".split()
_TEENS = (
    "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
)
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_NUMBER_WORDS = {
    **{word: n for n, word in enumerate(_ONES + _TEENS)},
    **{word: 10 * n for n, word in enumerate(_TENS, 2)},
}
_COMPOUND_NUMBER_RE = re.compile(rf"\b({'|'.join(_TENS)})(?:\s+|-)({'|'.join(_ONES[1:])})\b")

#: Read as a unit only right after a number: alone, "s" and "min" are something else.
_UNIT_ABBREVIATIONS = {
    "ms": "millisecond", "s": "second", "sec": "second", "secs": "second", "min": "minute",
    "mins": "minute", "h": "hour", "hr": "hour", "hrs": "hour",
}  # fmt: skip
UNITS = frozenset("millisecond second minute hour day week month year %".split())
_CURRENCY_SIGNS = frozenset("$€£")
_SCALE_WORDS = frozenset("hundred thousand million billion k m bn".split())

_DASHES_RE = re.compile("[\u2010-\u2015\u2212]")
_TOKEN_RE = re.compile(
    r"""
      (?P<version> v\d+(?:\.\d+)*[^\W_]* )
    | (?P<number>  (?:(?<!\S)-)?                      # a sign only after a space
                   (?: \d{1,3}(?:,\d{3})+(?!\d)(?:\.\d+)?
                     | (?<![\w.])\.\d+
                     | \d+(?:[./]\d+)* ) )            # 3.5, and one token for 1/2 and 1.2.3
    | (?P<word>    [^\W\d_]+(?:\d[^\W_]*)? )          # also p99
    | (?P<sign>    (?<=[\d%])-(?=[$€£]?\d) | (?<=\s)-(?=\s) | [$€£%] )
    """,
    re.VERBOSE,
)


def plain(text: str) -> str:
    """`text` with straight quotes, one kind of dash and no markup. Keeps the case."""
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    return re.sub(r"[*_`]", "", _DASHES_RE.sub("-", text))


def is_number(token: str) -> bool:
    return token[-1:].isdigit() and (token[0].isdigit() or token[0] == "-")


def _number(digits: str) -> str:
    digits = digits.replace(",", "")
    if digits.lstrip("-").startswith("."):
        digits = digits.replace(".", "0.")
    if digits.count(".") == 1 and "/" not in digits:
        digits = digits.rstrip("0").rstrip(".")
    return digits


def singular(word: str) -> str:
    """The word without its plural ending. Not always the dictionary's singular, but the same for
    both forms of a word."""
    if len(word) <= 3:
        return word
    if word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "xes", "sses", "zes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    text = re.sub(r"'s\b", "", plain(text).casefold())
    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r"\bversion\s+(?=\d)", "v", text)
    text = _COMPOUND_NUMBER_RE.sub(
        lambda found: str(_NUMBER_WORDS[found[1]] + _NUMBER_WORDS[found[2]]), text
    )
    tokens: list[str] = []
    for found in _TOKEN_RE.finditer(text):
        token = found[0]
        after_number = bool(tokens) and is_number(tokens[-1])
        if found.lastgroup == "number":
            tokens.append(_number(token))
        elif found.lastgroup != "word":
            tokens.append(token)
        elif token in _NUMBER_WORDS:
            tokens.append(str(_NUMBER_WORDS[token]))
        elif token == "percent":
            tokens.append("%")
        elif after_number and token in _UNIT_ABBREVIATIONS:
            tokens.append(_UNIT_ABBREVIATIONS[token])
        elif after_number and token in ("dollar", "dollars"):
            tokens.insert(-1, "$")
        else:
            tokens.append(singular(token))
    return tokens


def _matches(key: list[str], reply: list[str]) -> Iterator[int]:
    if key:
        for start in range(len(reply) - len(key) + 1):
            if reply[start : start + len(key)] == key:
                yield start


def _counts(key: list[str], reply: list[str], start: int) -> bool:
    """Whether the match at `start` states the key's own value, not a denied one, a part of a
    longer number, another kind of quantity or one end of a range."""

    def at(place: int) -> str:
        return reply[place] if 0 <= place < len(reply) else ""

    def range_end(low: int) -> int | None:
        """The place of the number that ends the range starting with the number at `low`, as in
        "1 to 2", "3% or 5%" and "$4-$5"; `None` when none starts there."""
        if not is_number(at(low)):
            return None
        before = at(low - 2) if at(low - 1) in _CURRENCY_SIGNS else at(low - 1)
        joints = {"-", "or"}
        if before != "from":  # "from 1 to 2" is a change
            joints.add("to")
        if before == "between":
            joints.add("and")
        unit = "" if at(low + 1) in joints else at(low + 1)
        joint = low + 2 if unit else low + 1
        high = joint + 2 if at(joint + 1) in _CURRENCY_SIGNS else joint + 1
        same_unit = not unit or at(high + 1) == unit
        return high if at(joint) in joints and is_number(at(high)) and same_unit else None

    before, last = start - 1, start + len(key) - 1
    if at(before - 1 if at(before) == "exactly" else before) in ("not", "never"):
        return False
    for place in range(start, last + 1):
        reaches_out = (range_end(place) or 0) > last
        # a range that ends here starts at most four tokens before: 4 million to $ 5
        if reaches_out or any(range_end(low) == place for low in range(place - 4, start)):
            return False
    if is_number(key[0]):
        scaled = at(before) in _SCALE_WORDS or (
            at(before) == "and" and at(before - 1) in _SCALE_WORDS  # one hundred and four
        )
        if scaled or at(before) in _CURRENCY_SIGNS or at(before) == "point":
            return False
    if is_number(key[-1]):
        if at(last + 1) in _SCALE_WORDS or at(last + 1) in UNITS:
            return False
    return True


def mentions(key: str, reply: str) -> bool:
    """The reply has the text `key`, whatever it says about it."""
    return any(True for _ in _matches(tokenize(key), tokenize(reply)))


def states(key: str, reply: str) -> bool:
    """The reply has the text `key`, at least once in a way that counts as saying it."""
    wanted, said = tokenize(key), tokenize(reply)
    return any(_counts(wanted, said, start) for start in _matches(wanted, said))
