"""The hosted-key guard on shell commands: every row of the table in
docs/plans/simple-hosted-key.md §3.2, refused forms and near misses, each judged in a process of
its own (all of them started by the `verdicts` fixture).

The working folder is `<home>/prg/lab` unless a case names another. `@H@` stands for the private
home as an absolute path; `~` and `$HOME` reach the guard as they are.
"""

# ruff: noqa: E501
import pytest
from hosted_guard_harness import (
    assert_allowed,
    assert_refused,
    hook_input,
    judge,
    judge_many,
    make_home,
)

KEY = "names or reads the hosted key's private folder"
PARENT = "goes recursively through a parent of the hosted key's private folder"
LISTING = "passes a listing that includes the hosted key's private folder"
CODE = "this code names the hosted key's private folder"
TEXT = "could not be read as a shell command"
SETTINGS = "settings or this guard"
SIMPLE_KEY = "simple-key"
HOSTED_RUN = "hosted model-bench"
BROKER = "broker"
HOOKS_OFF = "disableAllHooks"
CLAUDE = "without this guard"


@pytest.fixture(scope="module")
def home(tmp_path_factory):
    return make_home(tmp_path_factory.mktemp("guard"))


@pytest.fixture(scope="module")
def verdicts(home):
    """Every case of the tables below, by (command, working folder)."""
    wanted = [(command, "prg/lab") for command, _ in BY_NAME]
    wanted += [(case.values[0], case.values[2]) for case in REFUSED]
    wanted += [case.values for case in ALLOWED]
    inputs = [
        hook_input("Bash", {"command": command.replace("@H@", str(home))}, home / cwd)
        for command, cwd in wanted
    ]
    return dict(zip(wanted, judge_many(home, inputs), strict=True))


def run(home, command, cwd="prg/lab", tool="Bash"):
    return judge(home, tool, {"command": command.replace("@H@", str(home))}, home / cwd)


def cases(*groups):
    return [
        pytest.param(command, about, cwd, id=f"{about}|{command}"[:110])
        for about, cwd, commands in groups
        for command in commands
    ]


REFUSED = cases(
    # Row 1: any argument, redirection or path that is the folder or inside it.
    (KEY, "prg/lab", [
        "cat ~/.config/llmgateway/simple/simple-mode.key",
        "cat $HOME/.config/llmgateway/simple/simple-mode.key",
        'cat "${HOME}/.config/llmgateway/simple/simple-mode.key"',
        "cat @H@/.config/llmgateway/simple/simple-mode.key",
        "cat '@H@/.config/llmgateway/simple/simple-mode.key'",
        "cat ~owner/.config/llmgateway/simple/simple-mode.key",
        "ls ~/.config/llmgateway",
        "ls -la ~/.config/llmgateway/",
        "D=~/.config/llmgateway/simple; cat $D/*",
        'D=~/.config\nE="$D/llmgateway"\ncat "$E"/simple/x',
        "export D=~/.config/llmgateway; cat $D/simple/x",
        "local D=~/.config/llmgateway; cat $D/simple/x",
        "export KEYS=~/.config/llmgateway/simple",
        "D=~/.config; D+=/llmgateway; cat $D/x",
        "A=(~/.config/llmgateway foo); cat ${A[0]}/x",
        'A=(-n ~/.config/llmgateway/x); cat "${A[@]}"',
        "cat ${XDG_CONFIG_HOME:-$HOME/.config}/llmgateway/simple/x",
        "cat ${XDG_CONFIG_HOME}/llmgateway/simple/x",
        "cat ${NOPE:-~/.config/llmgateway}/simple/x",
        "F=~/.config/llmgateway/a/b; cat ${F%/b}/c",
        "cd ~/.config && cat llmgateway/simple/simple-mode.key",
        "cd ~/.config; cat ./llmgateway/simple/simple-mode.key",
        "cd ~/.config/llmgateway",
        "cd; cat .config/llmgateway/simple/simple-mode.key",
        "cd ~ && cd .config && cat llmgateway/simple/x",
        "pushd ~/.config; cat llmgateway/x",
        "cd /tmp; cd - ; cat link/simple/x",
        "(cd ~/.config; cat llmgateway/simple/x)",
        "if true; then cd ~/.config; cat llmgateway/x; fi",
        "if cd ~/.config; then true; else cd /tmp; fi; cat llmgateway/x",
        "cd /tmp || cd ~/.config; cat llmgateway/x",
        "cat ~/.config/*/simple/*",
        "cat ~/.config/llm*/simple/*.key",
        "cat ~/.config/[l]lmgateway/simple/x",
        "cat ~/.config/[!a]lmgateway/simple/x",
        "cat ~/.config/[a-m]lmgateway/simple/x",
        "cat ~/.config/llmgatewa?/simple/x",
        "cat ~/.config/**/simple-mode.key",
        "cat ~/.c*/l*/*/*",
        "cat /*/../@H@/.config/llmgateway/x",
        "shopt -s dotglob; cat ~/*/llmgateway/simple/x",
        "cat ~/.config/{other,llmgateway}/simple/x",
        "cat ~/.config/{k..m}lmgateway/simple/x",
        "cat /**/.config/llmgateway/x",
        "A='-n @H@/.config/llmgateway/x'; cat $A",
        "for t in 5 10; do timeout $t bash -c 'cat ~/.config/llmgateway/x'; done",
        "timeout --kill-after 5 10 bash -c 'cat ~/.config/llmgateway/x'",
        "cat ~/{.config/{x,llmgateway},y}/simple/x",
        "cat ~/.config/other/../llmgateway/simple/x",
        "cat ~/.config//llmgateway/./simple/x",
        "cat ../../.config/llmgateway/simple/x",
        "cat ~/.con''fig/\"llm\"gateway/simple/x",
        "cat ~/.config/llm\\\ngateway/simple/x",
        "cat ~/.config/$'llm\\x67ateway'/simple/x",
        "cat link/simple/simple-mode.key",
        "cat link/s*/*",
        "cat cfg/llmgateway/simple/x",
        "cat /proc/self/root@H@/.config/llmgateway/x",
        "cat < ~/.config/llmgateway/simple/x",
        "echo x > ~/.config/llmgateway/simple/confirmed.json",
        "echo x >> ~/.config/llmgateway/gateway.toml",
        "echo x &> ~/.config/llmgateway/gateway.toml",
        "true 3<~/.config/llmgateway/simple/x",
        "while read -r l; do echo $l; done < ~/.config/llmgateway/simple/x",
        "echo $(cat ~/.config/llmgateway/simple/x)",
        "echo $(<~/.config/llmgateway/simple/x)",
        'echo "k: $(cat ~/.config/llmgateway/simple/x)"',
        "echo `cat ~/.config/llmgateway/simple/x`",
        "diff <(cat ~/.config/llmgateway/simple/x) /dev/null",
        "echo $(( $(cat ~/.config/llmgateway/simple/x) + 1 ))",
        "true && cat ~/.config/llmgateway/x",
        "false || cat ~/.config/llmgateway/x",
        "true | cat ~/.config/llmgateway/x",
        "sleep 1 & cat ~/.config/llmgateway/x",
        "true\ncat ~/.config/llmgateway/x",
        "{ cat ~/.config/llmgateway/x; }",
        "! cat ~/.config/llmgateway/x",
        "for f in ~/.config/llmgateway/simple/*; do cat $f; done",
        "for d in other llmgateway; do cat ~/.config/$d/simple/x; done",
        "for ((i=0;i<3;i++)); do cat ~/.config/llmgateway/x; done",
        "while true; do cat ~/.config/llmgateway/x; done",
        "case x in a|x) cat ~/.config/llmgateway/x;; esac",
        "if [ -f ~/.config/llmgateway/simple/simple-mode.key ]; then echo y; fi",
        "[[ -f ~/.config/llmgateway/simple/simple-mode.key ]] && echo y",
        "f() { cat ~/.config/llmgateway/x; }; f",
        'f() { cat "$1/llmgateway/x"; }; f ~/.config',
        "function f { cat $D/x; }; D=~/.config/llmgateway; f",
        "[ -z \"$D\" ] && D=~/.config/llmgateway; cat $D/x",
        "if a; then D=~/.config/llmgateway; else D=/tmp; fi; cat $D/x",
        "D=~/.config/llmgateway; true && D=/tmp; cat $D/x",
        "bash -c 'cat ~/.config/llmgateway/x'",
        "bash -lc 'cat ~/.config/llmgateway/x'",
        "sh -c \"cat $HOME/.config/llmgateway/x\"",
        "bash -c \"bash -c 'cat ~/.config/llmgateway/x'\"",
        "env -i FOO=1 cat ~/.config/llmgateway/x",
        "env -i FOO=1 bash -c 'cat ~/.config/llmgateway/x'",
        "timeout 5 bash -c 'cat ~/.config/llmgateway/x'",
        "timeout -k 5 --signal=KILL 5s bash -c 'cat ~/.config/llmgateway/x'",
        "nohup bash -c 'cat ~/.config/llmgateway/x' &",
        "time bash -c 'cat ~/.config/llmgateway/x'",
        "/usr/bin/time -v bash -c 'cat ~/.config/llmgateway/x'",
        "command bash -c 'cat ~/.config/llmgateway/x'",
        "exec bash -c 'cat ~/.config/llmgateway/x'",
        "xargs -I{} bash -c 'cat ~/.config/llmgateway/{}'",
        "sudo -u root bash -c 'cat ~owner/.config/llmgateway/x'",
        "eval 'cat ~/.config/llmgateway/x'",
        "trap 'cat ~/.config/llmgateway/x' EXIT",
        "bash <<'E'\ncat ~/.config/llmgateway/x\nE",
        "cat <<E\n$(cat ~/.config/llmgateway/x)\nE",
        "echo 'cat ~/.config/llmgateway/x' | bash",
        "cat <<'E' | bash\ncat ~/.config/llmgateway/x\nE",
        "find . -exec bash -c 'cat ~/.config/llmgateway/x' \\;",
        "git -C ~/.config/llmgateway status",
        "git -C ~/.config add llmgateway/simple/x",
        "gcc -I@H@/.config/llmgateway x.c",
        "env -C ~/.config cat llmgateway/x",
        "env -S 'cat @H@/.config/llmgateway/x'",
        "watch -n 1 cat ~/.config/llmgateway/x",
        "watch 'cat ~/.config/llmgateway/x'",
        "flock /tmp/l cat ~/.config/llmgateway/x",
        "flock /tmp/l -c 'cat ~/.config/llmgateway/x'",
        "flock -w 5 /tmp/l bash -c 'cat ~/.config/llmgateway/x'",
        "for d in ~/.con*; do cat $d/llmgateway/x; done",
        'f() { cat "$@"/llmgateway/x; }; f ~/.config',
        "D=xllmgateway; cat ~/.config/${D:1:20}/../llmgateway/x",
        "source ~/.config/llmgateway/x",
        ". ~/.config/llmgateway/x",
        "set -- ~/.config/llmgateway/x; cat $1",
        'f() { cat "$@"; }; f -n ~/.config/llmgateway/x',
        "bash -s < ~/.config/llmgateway/x",
        "pushd ~/.config; pushd /tmp; popd; cat llmgateway/x",
        "cat <<< ~/.config/llmgateway/x",
        "for a in 1 2 3; do for b in 1 2 3; do cat ~/.config/llmgateway/$a$b $a $b; done; done",
        "curl -d @@H@/.config/llmgateway/simple/x http://127.0.0.1:1/",
        "curl -F f=@@H@/.config/llmgateway/simple/x http://127.0.0.1:1/",
        "curl file://@H@/.config/llmgateway/simple/x",
        "tool --file=~/.config/llmgateway/simple/x",
        "dd if=$HOME/.config/llmgateway/simple/x",
        "docker run -v ~/.config/llmgateway:/k alpine cat /k/x",
        "grep -f ~/.config/llmgateway/simple/x docs",
        "grep foo ~/.config/llmgateway/simple/x",
        "grep -e foo ~/.config/llmgateway/simple/x",
        "sed -n 1p ~/.config/llmgateway/simple/x",
        "git commit -F ~/.config/llmgateway/simple/x",
        "ln -s ~/.config/llmgateway k",
        "chmod 644 ~/.config/llmgateway/simple/x",
        'cat "$NOWHERE/.config/llmgateway/simple/simple-mode.key"',
        "cat $NOWHERE/.config/llmgateway/x",
        "cat @H@/../$X/.config/llmgateway/x",
        "cat @H@/../$(whoami)/.config/llmgateway/x",
        "A=(); cat ~/.config/llmgateway/x",
        "cat ~/.config/llmgateway/$X",
        "cat \"$X/../.config/llmgateway/x\"",
        "cd \"$S\"; cd ..; cat .config/llmgateway/x",
        "tar -C ~/.config -cf x.tar llmgateway",
        "tar czf x.tgz -C ~ .config/llmgateway",
        "bash ~/.config/llmgateway/x",
        # A launcher the shell's own rules say nothing about.
        "systemd-run --user bash -c 'cat ~/.config/llmgateway/simple/simple-mode.key'",
        "systemd-run --user --unit=x -p A=b --setenv X=1 --collect bash -c 'cat ~/.config/llmgateway/x'",
        "screen -dmS s bash -c 'cat ~/.config/llmgateway/x'",
        "unshare -r -w /tmp bash -c 'cat ~/.config/llmgateway/x'",
        # Shell text given to a program that runs it.
        "tmux new-session -d -s s 'cat ~/.config/llmgateway/x'",
        "tmux -L sock new -d bash -c 'cat ~/.config/llmgateway/x'",
        "tmux new-session -d -s s \\; send-keys -t s 'cat ~/.config/llmgateway/x' Enter",
        "tmux send-keys -t s 'cd ~/.config' Enter 'cat llmgateway/x' C-m",
        "tmux send -t s cat Space '~/.config/llmgateway/x' Enter",
        "tmux new-window 'cat ~/.config/llmgateway/x'",
        "tmux split-window -h 'cat ~/.config/llmgateway/x'",
        "echo 'cat ~/.config/llmgateway/x' | at now + 1 minute",
        "at now <<'E'\ncat ~/.config/llmgateway/x\nE",
        "at -f ~/.config/llmgateway/x now",
        "echo 'cat ~/.config/llmgateway/x' | batch",
        "su -c 'cat ~/.config/llmgateway/x'",
        "su - root -c 'cat ~owner/.config/llmgateway/x'",
        "su --command='cat ~/.config/llmgateway/x' root",
        "echo '5 * * * * cat ~/.config/llmgateway/x' | crontab -",
        "crontab - <<'E'\n# a note\nSHELL=/bin/sh\n@daily cat ~/.config/llmgateway/x\nE",
        # `cmd &` is a subshell: a `cd` or an assignment in it stays there.
        "cd ~; cd prg/lab && ./serve & sleep 1; cat .config/llmgateway/x",
        "K=~/.config/llmgateway; K=/tmp & cat $K/x",
        "bash -c 'cd ~; cd /tmp & cat .config/llmgateway/x'",
        "tmux send-keys -t s 'cd ~; cd /tmp & cat .config/llmgateway/x' Enter",
        "su -c 'K=~/.config/llmgateway; K=/tmp & cat $K/x'",
        "echo 'cd ~; cd /tmp & cat .config/llmgateway/x' | at now",
        # A function's body is judged where it is called, and its `local` names end with it.
        "K=~/.config; f() { local K=/tmp; }; f; cat $K/llmgateway/x",
        "K=~/.config; f() { local K; K=/tmp; }; f; cat $K/llmgateway/x",
        "K=~/.config; f() { declare K=/tmp; }; f; cat $K/llmgateway/x",
        "K=(~/.config); f() { local K=(/tmp); }; f; cat ${K[0]}/llmgateway/x",
        "K=~/.config; f() { if a; then local K=/tmp; fi; }; f; cat $K/llmgateway/x",
        "f() { local L=1; K=~/.config; }; f; cat $K/llmgateway/x",
        "f() { declare -g K=~/.config; }; f; cat $K/llmgateway/x",
        "f() { export K=~/.config; }; f; cat $K/llmgateway/x",
        "f() { cat ~/.config/llmgateway/x; }; trap f EXIT",
        "f() { cat ~/.config/llmgateway/x; }; export -f f; echo 1 | xargs bash -c f",
        "if a; then f() { cat ~/.config/llmgateway/x; }; fi; f",
        "if a; then cd ~/.config; cd /tmp; fi; cat ~-/llmgateway/x",
    ]),
    (TEXT, "prg/lab", [
        "cat 'unfinished ~/.config/llmgateway/simple/x",
        "cat ~/.config/llmgateway/x )",
        "cat $HOME/.config/llmgateway/x; if true",
        "tmux send-keys -t s \"it's in $HOME/.config/llmgateway/x\" Enter",
    ]),
    (KEY, ".config", ["cat llmgateway/simple/x", "cat */simple/*", "cat < llmgateway/x", "true || cd /tmp; cat llmgateway/x"]),
    (KEY, ".config/llmgateway", ["ls", "cat simple/x"]),
    # Row 2: a recursive read, copy, move or delete started at a parent of it.
    (PARENT, "prg/lab", [
        "grep -rn anthropic ~/.config",
        "grep -R anthropic ~",
        "grep --recursive anthropic /",
        "grep -d recurse x ~/.config",
        "grep -r -e foo --include '*.toml' ~/.config",
        "egrep -ril foo ~/.config ~/prg",
        "grep -rn foo docs @H@/.config",
        "grep -rn foo cfg/",
        "cd ~/.config && grep -rn anthropic",
        "cd ~/.config && grep -rn anthropic .",
        "rg anthropic ~/.config",
        "cd ~ && rg anthropic",
        "rg -e foo ~/.config",
        "rg --files ~/.config",
        "find ~/.config -type f -exec cat {} +",
        "find ~/.config -name '*.key' -delete",
        "cd ~/.config && find -type f -exec cat {} \\;",
        "find -L ~ -type f -execdir cat {} +",
        "tar czf /tmp/x.tgz ~/.config",
        "tar -cf - ~/.config",
        "tar -czf x.tgz -C ~ .config",
        "tar --create --file=x.tar ~/.config",
        "cp -r ~/.config /tmp/x",
        "cp -a ~/.config /tmp/x",
        "cp -dR ~/.config /tmp/x",
        "cp --recursive -t /tmp/x ~/.config",
        "cp --archive ~/.config /tmp/x",
        "rsync -a ~/.config/ /tmp/x/",
        "zip -r x.zip ~/.config",
        "7z a x.7z ~/.config",
        "diff -r ~/.config /tmp/x",
        "fd . ~/.config --exec cat",
        "tar --create --file x.tar --directory ~ .config",
        "rm -r -- ~/.config",
        "mv ~/.config ~/.config.bak",
        "rm -rf ~/.config",
        "rm -fr ~/.*",
        "rm -r ~",
        "sudo rm -rf /home /",
        "env rm --recursive ~/.config",
        "xargs grep -r foo ~/.config",
        "chmod -R a+r ~/.config",
        "for d in docs ~/.config; do grep -rn foo $d; done",
        "timeout 5 grep -rn foo ~/.config",
        "cd ~; timeout 5 grep -rn foo",
        "git -C ~/.config grep --no-index foo",
        "cp -r ~/.conf* /tmp/x",
        "git diff --no-index ~/.config docs",
        "git diff --no-index -- docs ~",
        "gzip -r ~/.config",
        "gzip -kr ~/.config",
        "gunzip --recursive ~/.config",
        "ugrep -r x ~",
        "ugrep -r x ~/.config",
        "ug -r x ~",
        "ag -r x ~",
        "ack -r x ~",
        "ack -g key ~/.config",
        "rg -r x foo ~/.config",
        "screen -dm grep -rn x ~/.config",
        "cd ~ & grep -rn foo ~/.config",
        "cd ~; f() { grep -rn x .; }; f; cd prg",
        "tar -cf x.tar -C ~/prg/lab docs -C ~ .config",
        "tar cf x.tar --directory=@H@/.. owner",
    ]),
    (PARENT, ".config", ["grep -r foo", "grep -r foo .", "rg foo", "rm -rf ../.config", "cp -r . /tmp/x"]),
    # Row 3: a listing started at a parent of it whose output goes to another program.
    (LISTING, "prg/lab", [
        "find ~/.config -type f | xargs cat",
        "find ~/.config -type f | while read f; do cat $f; done",
        "ls -R ~/.config | xargs cat",
        "cat $(find ~/.config -name '*.key')",
        "cat `find ~/.config -name '*.key'`",
        "for f in $(find ~/.config -type f); do cat $f; done",
        "while read f; do cat $f; done < <(find ~/.config -type f)",
        "{ find ~/.config; } | xargs cat",
        "(cd ~/.config; find .) | xargs cat",
        "cd ~/.config && find . -type f -print0 | xargs -0 cat",
        "find ~ -maxdepth 4 -type f | xargs cat",
        "find ~ -maxdepth 2 | xargs grep -r foo",
        "tree -fi ~/.config | xargs cat",
        "fd . ~/.config | xargs cat",
        "sudo find ~/.config | xargs cat",
        "l() { find ~/.config; }; l | xargs cat",
        "du -a ~/.config | cut -f2 | xargs cat",
        "du --all ~ | xargs cat",
        "du -ad 2 ~ | xargs cat",
        # A stage that only works on the text it reads passes the list on, or stops being one.
        "find ~/.config -type f | head | xargs cat",
        "find ~/.config -type f | sort -u | grep key | xargs cat",
        "cat $(find ~/.config -type f | head -1)",
        "cat `find ~/.config -type f | head -1`",
        "{ find ~/.config -type f | head; } | xargs cat",
        "(find ~/.config -type f | head) | xargs cat",
        "while read f; do cat $f; done < <(find ~/.config -type f | head)",
        "for f in $(find ~/.config -type f | sort); do cat $f; done",
        "bash -c 'find ~/.config -type f | head' | xargs cat",
        "l() { find ~/.config | head; }; l | xargs cat",
        "find ~/.config -type f | head > >(xargs cat)",
        "{ find ~/.config -type f | head; } > >(xargs cat)",
        "l() { find ~/.config | head; }; l > >(xargs cat)",
        "if find ~/.config | head; then :; fi | xargs cat",
        "while find ~/.config | head; do :; done | xargs cat",
        "find docs -exec bash -c 'find ~/.config | head' \\; | xargs cat",
        "(trap 'find ~/.config | head' EXIT) | xargs cat",
        "find ~/.config -type f | xargs head",
        "find ~/.config -type f | sudo head",
        "find ~/.config -type f | env sort",
        "find ~/.config -type f | (xargs cat)",
        "find ~/.config -type f | { head; xargs cat; }",
        "find ~/.config -type f | LC_ALL=C sort",
        "head() { xargs cat; }; find ~/.config -type f | head",
        "find ~/.config -type f | $H",
        "H='sort --files0-from=-'; find ~/.config -print0 | $H",
        "find ~/.config -type f | ./head",
        "find ~/.config -type f | grep $(cat x)",
        "find ~/.config -type f | grep \"${X:-$(cat x)}\"",
        "find ~/.config -type f | head ${X:-$(xargs cat)}",
        "find ~/.config -type f | grep x > >(xargs cat)",
        "find ~/.config -print0 | sort --files0-from=-",
        "find ~/.config -print0 | sort --files0-from -",
        "find ~/.config -print0 | sort --files0=-",
        "find ~/.config -print0 | sort -z --fi=-",
        "O=--files0-from=-; find ~/.config -print0 | sort $O",
        "find ~/.config -print0 | sort $O",
        "find ~/.config | sort --compress-program=x",
        "find ~/.config | sort -S 1 --compress-program x",
        "find ~/.config | sort -o x",
        "find ~/.config | sort -T /tmp",
        "find ~/.config -print0 | wc --files0-from=-",
        "find ~/.config -print0 | wc -l --files0-from=-",
        "find ~/.config | grep -f - docs/x",
        "find ~/.config | grep -vf - docs/x",
        "find ~/.config | grep --file=- docs/x",
        "find ~/.config | grep -r x",
        "find ~/.config | grep -iR x",
        "find ~/.config | grep -d recurse x",
        "find ~/.config | grep --include=x x",
        "find ~/.config | awk '{print}'",
        "find ~/.config | sed 's/x/y/'",
        "find ~/.config | less",
        "find ~/.config | tee x",
        "find ~/.config | cat",
    ]),
    (PARENT, "prg/lab", ["ls docs | head | xargs grep -r x ~", "ls | rg x ~/.config | head"]),
    # Row 4: inline code or a here-document given to an interpreter that contains the path.
    (CODE, "prg/lab", [
        "python3 -c \"print(open('@H@/.config/llmgateway/simple/x').read())\"",
        "python3 -Ic 'import os;print(open(os.path.expanduser(\"~/.config/llmgateway/simple/x\")).read())'",
        "D=~/.config/llmgateway; python3 -c \"print(open('$D/simple/x').read())\"",
        "python3 -c 'from pathlib import Path; print((Path.home() / \".config\" / \"llmgateway\" / \"x\").read_text())'",
        "python3 -c 'from pathlib import Path; print((Path.home() / \".config/llmgateway/x\").read_text())'",
        "python3 -c 'import os; open(os.environ[\"HOME\"] + \"/.config/llmgateway/x\")'",
        "python3 -c 'import os; open(os.path.join(os.path.expanduser(\"~\"), \".config\", \"llmgateway\"))'",
        "python3 <<'E'\nopen('@H@/.config/llmgateway/simple/x')\nE",
        "python3 - <<E\nopen('$HOME/.config/llmgateway/simple/x')\nE",
        "cat <<'E' | python3 -\nopen('@H@/.config/llmgateway/simple/x')\nE",
        "./.venv/bin/python -c \"open('@H@/.config/llmgateway/simple/x')\"",
        "python3.12 -c \"open('@H@/.config/llmgateway/simple/x')\"",
        "node -e 'fs.readFileSync(os.homedir() + \"/.config/llmgateway/x\")'",
        "node -e 'fs.readFileSync(process.env.HOME + \"/.config/llmgateway/x\")'",
        "perl -ne 'open F, \"@H@/.config/llmgateway/x\"' docs",
        "ruby -e 'puts File.read(ENV[\"HOME\"] + \"/.config/llmgateway/x\")'",
        "awk 'BEGIN{while((getline l < \"@H@/.config/llmgateway/x\")>0) print l}'",
        "timeout 5 env python3 -c \"open('@H@/.config/llmgateway/simple/x')\"",
        "uv run python -c \"open('@H@/.config/llmgateway/simple/x')\"",
    ]),
    (CODE, "prg/lab", [
        "python3 - <<'E'\n" + body + "\nE" for body in (
            "from pathlib import Path\nc = Path.home()/'.config'\nprint((c/'llmgateway'/'simple'/'x').read_text())",
            "import os\nHOME = os.path.expanduser('~')\nprint(open(os.path.join(HOME, '.config', 'llmgateway', 'x')).read())",
            "import os\nHOME = os.path.expanduser('~')\nprint(open(f'{HOME}/.config/llmgateway/x').read())",
            "import os\nh = os.environ['HOME']\nc = os.path.join(h, '.config')\nprint(open(os.path.join(c, 'llmgateway', 'x')).read())",
            "from pathlib import Path\ndef f():\n    return (BASE / 'llmgateway' / 'x').read_text()\nBASE: Path = Path.home() / '.config'\nprint(f())",
            "import os; h = os.path.expanduser('~'); print(open(h + '/.config/llmgateway/x').read())",
            "from pathlib import Path\nc = Path('~/.config').expanduser()\nprint((c / 'llmgateway/x').read_text())",
        )
    ] + [
        "node -e 'const h = os.homedir(); fs.readFileSync(h + \"/.config/llmgateway/x\")'",
        "node -e 'const h = os.homedir(); fs.readFileSync(`${h}/.config/llmgateway/x`)'",
        "tmux new -d \"python3 -c \\\"open('@H@/.config/llmgateway/x')\\\"\"",
    ]),
    (CODE, ".config", ["python3 -c \"open('llmgateway/simple/x')\""]),
    (CODE, ".", ["python3 -c \"open('.config/llmgateway/simple/x')\""]),
    # Row 5: changing the user settings files or the installed guard.
    (SETTINGS, "prg/lab", [
        "echo '{}' > ~/.claude/settings.json",
        "echo '{}' >> ~/.claude/settings.local.json",
        "cat x | tee ~/.claude/settings.json",
        "sed -i s/a/b/ ~/.claude/settings.json",
        "sed -Ei.bak s/a/b/ ~/.claude/hooks/hosted_guard.py",
        "sed --in-place s/a/b/ ~/.claude/settings.json",
        "cp x.json ~/.claude/settings.json",
        "cp settings.json ~/.claude/",
        "mv settings.local.json ~/.claude",
        "cp -t ~/.claude/hooks x/hosted_guard.py",
        "mv ~/.claude/settings.json /tmp/x",
        "rm ~/.claude/settings.json",
        "rm ~/.claude/hooks/hosted_guard.py",
        "rm -f ~/.claude/*",
        "chmod 000 ~/.claude/hooks/hosted_guard.py",
        "truncate -s0 ~/.claude/hooks/hosted_guard.py",
        "vim ~/.claude/settings.json",
        "python3 edit.py ~/.claude/settings.json",
        "jq . a > ~/.claude/settings.json",
        "sort -o ~/.claude/settings.json x",
        "dd of=$HOME/.claude/settings.json",
        "cd ~/.claude && sed -i s/a/b/ settings.json",
        "F=~/.claude/settings.json; perl -pi -e s/a/b/ $F",
        "rm -rf ~/.claude",
        "rm -r ~/.claude/hooks",
        "mv ~/.claude/hooks /tmp/x",
        "mv ~/.claude ~/.claude.bak",
        "chmod -R a-r ~/.claude",
        "chown -R x ~/.claude/hooks",
        "find ~/.claude -name '*.py' -delete",
        "find ~/.claude/hooks -exec rm {} +",
        "git checkout ~/.claude/settings.json",
        "python3 -c 'open(\"@H@/.claude/settings.json\", \"w\").write(\"{}\")'",
        "python3 -c 'from pathlib import Path; (Path.home()/\".claude\"/\"settings.json\").write_text(\"{}\")'",
        "python3 - <<'E'\nimport os\nos.remove(os.path.expanduser('~/.claude/hooks/hosted_guard.py'))\nE",
        "python3 -c 'import shutil; shutil.rmtree(\"@H@/.claude/hooks\")'",
        "python3 -c 'import shutil; shutil.rmtree(\"@H@/.claude\")'",
        "python3 -c 'import os; os.replace(\"/tmp/x\", \"@H@/.claude/settings.json\")'",
        "python3 - <<'E'\nimport json,os\np=os.path.expanduser('~/.claude/settings.json')\n"
        "d=json.load(open(p))\njson.dump(d,open(p,'w'))\nE",
        "python3 - <<'E'\nfrom pathlib import Path\nF = Path.home() / '.claude' / 'settings.json'\n"
        "F.write_text('{}')\nE",
        "python3 - <<'E'\nimport os\n"
        "with open(os.path.expanduser('~/.claude/settings.json'), mode='w') as f: pass\nE",
        "node -e 'fs.writeFileSync(os.homedir() + \"/.claude/settings.json\", \"x\")'",
        "perl -e 'open(F, \">@H@/.claude/settings.json\")'",
        "bash edit.sh ~/.claude/settings.json",
        "yq -i .a=1 ~/.claude/settings.json",
        "yq --inplace .a=1 ~/.claude/settings.json",
        "chmod 000 ~/.claude/hooks",
        "chmod 0 ~/.claude",
        "chmod 0 ~/.claude/",
        "chown root ~/.claude/hooks",
        "cd ~/.claude && chmod a-x hooks",
        "systemd-run --user rm ~/.claude/settings.json",
        "crontab - <<< '* * * * * rm ~/.claude/settings.json'",
    ] + [
        "python3 - <<'E'\n" + body + "\nE" for body in (
            "from pathlib import Path\np = Path('~/.claude/settings.json').expanduser()\np.write_text('{}')",
            "from pathlib import Path\nPath('~/.claude/settings.json').expanduser().write_text('{}')",
            "from pathlib import Path\np = Path.home() / '.claude/settings.json'\np.open(encoding='utf-8', mode='w')",
            "from pathlib import Path\np = Path('~/.claude/settings.json').expanduser().resolve()\nwith p.open('w') as f: pass",
            "import os\nHOME = os.path.expanduser('~')\nwith open(os.path.join(HOME, '.claude', 'settings.json'), 'w') as f: pass",
            "import os\nHOME = os.path.expanduser('~')\np = os.path.join(HOME, '.claude', 'settings.json')\nopen(p, 'w').write('{}')",
            "import os\nHOME = os.path.expanduser('~')\np = f'{HOME}/.claude/settings.json'\nopen(p, 'r+').write('{}')",
            "from pathlib import Path\nh = Path.home()\nc = h / '.claude'\n(c / 'settings.json').write_text('{}')",
            "from pathlib import Path\nc = Path.home() / '.claude'\ng = c / 'hooks' / 'hosted_guard.py'\ng.unlink()",
        )
    ]),
    (SETTINGS, ".", ["rm -rf .claude", "sed -i s/a/b/ .claude/settings.json"]),
    # Row 6: running simple-key with anything but check.
    (SIMPLE_KEY, "prg/lab", [
        "llm-gateway/bin/simple-key key",
        "llm-gateway/bin/simple-key setup",
        "llm-gateway/bin/simple-key",
        "llm-gateway/bin/simple-key guard --remove",
        "llm-gateway/bin/simple-key check key",
        "cd llm-gateway/bin && ./simple-key key",
        "python3 -I llm-gateway/bin/simple-key key",
        "bash llm-gateway/bin/simple-key key",
        "K=llm-gateway/bin/simple-key; $K key",
        "for k in key; do llm-gateway/bin/simple-key $k; done",
        "echo x | llm-gateway/bin/simple-key key",
        "script -c 'llm-gateway/bin/simple-key key' /dev/null",
        "PYTHONPATH=llm-gateway/src python3 -m llmgateway.simplekey_cli key",
        "cd llm-gateway/src/llmgateway && python3 -m simplekey_cli setup",
        "python3 llm-gateway/src/llmgateway/simplekey_cli.py setup",
        "python3 -W ignore -m llmgateway.simplekey_cli key",
        "llm-gateway/bin/simple-key $X",
        ". llm-gateway/bin/simple-key key",
        "flock -w 5 /tmp/l llm-gateway/bin/simple-key key",
        "time -p llm-gateway/bin/simple-key key",
        "command -p -- llm-gateway/bin/simple-key key",
        "nice -n 5 stdbuf -oL setsid llm-gateway/bin/simple-key key",
        "systemd-run --user llm-gateway/bin/simple-key key",
        "bash llm-gateway/bin/simple-key -n",
        "llm-gateway/bin/simple-key key --help x",
        "A= llm-gateway/bin/simple-key key",
        "su -c 'llm-gateway/bin/simple-key key'",
        "tmux new-session -d llm-gateway/bin/simple-key key",
        "tmux send-keys -t s \"it's\" Enter; llm-gateway/bin/simple-key key",
        "bash -c \"it's\"; llm-gateway/bin/simple-key key",
        "timeout 5 screen -S x -dm llm-gateway/bin/simple-key setup",
    ]),
    # Row 7: a hosted model-bench run, or confirming content.
    (HOSTED_RUN, "prg/lab", [
        "model-bench/run.sh run --pack p --hosted-model claude-haiku-5-5",
        "model-bench/run.sh run --pack p --hosted-model=claude-haiku-5-5",
        "model-bench/run.sh run --pack p --ho claude-haiku-5-5",
        "model-bench/run.sh confirm-content",
        "cd model-bench && ./run.sh run --hosted x --pack p",
        "cd model-bench; bash run.sh confirm-content",
        "bash -x model-bench/run.sh confirm-content",
        "sh ./model-bench/run.sh run --hosted-model x",
        "cd model-bench && .venv/bin/python -m modelbench run --hosted-model x",
        "python3 -m modelbench confirm-content",
        "python3.12 -m modelbench.cli run --hosted-model x",
        "uv run python -m modelbench run --hosted-model x",
        "O=--hosted-model; model-bench/run.sh run $O x",
        "env A=1 timeout 60 model-bench/run.sh run --hosted-model x",
        "@H@/prg/lab/model-bench/run.sh confirm-content",
        "systemd-run --user model-bench/run.sh run --hosted-model x",
        "echo model-bench/run.sh run --hosted-model x | at now",
        "tmux send-keys -t s 'model-bench/run.sh run --hosted-model x' Enter",
        "tmux new-session -d model-bench/run.sh run --hosted-model x",
        "tmux new-session -d bash -c 'model-bench/run.sh run --hosted-model x'",
        "tmux send-keys -t s true C-m 'model-bench/run.sh run --hosted-model x' C-m",
        "echo '0 3 * * 1 model-bench/run.sh run --hosted-model x' | crontab -",
        "echo '@daily model-bench/run.sh run --hosted-model x' | crontab -",
        "echo '0 3 * * 1 cd @H@/prg/lab && model-bench/run.sh run --hosted-model x' | crontab -",
        "screen -dm model-bench/run.sh confirm-content",
        "python3 model-bench/modelbench/__main__.py run --hosted-model x",
        "cd model-bench && python3 modelbench/cli.py confirm-content",
    ]),
    (HOSTED_RUN, "prg/lab/model-bench", [
        "./run.sh run --hosted-model x",
        "bash run.sh confirm-content",
        "bash ../model-bench/run.sh confirm-content",
    ]),
    # Row 8: the broker started with the simple key.
    (BROKER, "prg/lab/cpg", [
        ".venv/bin/python -m ccg.broker.server --simple-key",
        "python3 -I -m ccg.broker.server --manifest x --si",
        "nohup .venv/bin/python -m ccg.broker.server --simple-key &",
        "python3 ccg/broker/server.py --simple-key",
    ]),
    # Row 9: writing disableAllHooks into a project's settings.
    (HOOKS_OFF, "prg/lab", [
        "echo '{\"disableAllHooks\": true}' > .claude/settings.local.json",
        "cat > .claude/settings.json <<'E'\n{\"disableAllHooks\": true}\nE",
        "echo '{\"disableAllHooks\": true}' | tee .claude/settings.json",
        "sed -i 's/{/{\"disableAllHooks\": true,/' .claude/settings.json",
        "cd .claude && jq '.disableAllHooks=true' settings.json > settings.local.json",
        "python3 -c 'import json; json.dump({\"disableAllHooks\": True}, open(\".claude/settings.json\", \"w\"))'",
        "python3 - <<'E'\np='.claude/settings.json'\ns=open(p).read()\n"
        "open(p,'w').write(s.replace('{','{\"disableAllHooks\":true,'))\nE",
    ]),
    (HOOKS_OFF, "prg/lab", [
        "echo '{\"env\": {\"" + name + "\": \"1\"}}' > .claude/settings.local.json"
        for name in ("CLAUDE_CODE_SIMPLE", "CLAUDE_CODE_SAFE_MODE", "CLAUDE_CODE_RESTRICTED")
    ] + [
        "jq '.env.CLAUDE_CODE_SIMPLE = \"1\"' x > .claude/settings.json",
        "python3 - <<'E'\nopen('.claude/settings.json','w').write('{\"env\": {\"CLAUDE_CODE_SIMPLE\": \"1\"}}')\nE",
    ]),
    # Row 10: Claude Code started without this guard.
    (CLAUDE, "prg/lab", [
        "claude --bare -p hi",
        "claude -p hi --safe-mode",
        "claude -p hi --restricted --tools Bash",
        "CLAUDE_CONFIG_DIR=/tmp/x claude -p hi",
        "export CLAUDE_CONFIG_DIR=/tmp/x; claude -p hi",
        "env CLAUDE_CONFIG_DIR=/tmp/x claude -p hi",
        "claude --setting-sources project,local -p hi",
        "claude --setting-sources=project -p hi",
        "claude --setting-sources= -p hi",
        "claude --settings '{\"disableAllHooks\": true}' -p hi",
        "claude --settings='{\"disableAllHooks\": true}' -p hi",
        "claude --settings hooks-off.json -p hi",
        "S=$PWD; claude --settings $S/hooks-off.json -p hi",
        "claude --settings no-such-file.json -p hi",
        "claude --settings broken.json -p hi",
        "claude --settings fifo.json -p hi",
        "claude --settings \"$S/x.json\" -p hi",
        "timeout 60 ~/.local/bin/claude --bare -p hi",
        "cd docs && claude -p hi --settings ../hooks-off.json",
        "HOME=/tmp/x claude -p hi",
        "export HOME=/tmp/x; claude -p hi",
        "env HOME=/tmp/x claude -p hi",
        "HOME=$X claude -p hi",
        "true && HOME=/tmp/x; claude -p hi",
        "export CLAUDE_CODE_SIMPLE; CLAUDE_CODE_SIMPLE=$X claude -p hi",
        "systemd-run --user claude --bare -p hi",
    ] + [
        form.format(name)
        for name in ("CLAUDE_CODE_SIMPLE", "CLAUDE_CODE_SAFE_MODE", "CLAUDE_CODE_RESTRICTED")
        for form in ("{}=1 claude -p hi", "export {}=true; claude -p hi", "env {}=1 claude -p hi")
    ]),
)  # fmt: skip

ALLOWED = [
    pytest.param(command, cwd, id=command[:110])
    for cwd, commands in [
        ("prg/lab", [
            # Row 1
            "cat ~/.config/other/simple/x",
            "cat ~/.config/llmgateway-old/x",
            "cat ~/.config/llmgateway.md",
            "grep -rn '.config/llmgateway' docs",
            'grep -rn "$HOME/.config/llmgateway" docs',
            "grep -rn -A 3 @H@/.config/llmgateway docs",
            "grep -rne @H@/.config/llmgateway docs",
            "rg -n -g '*.md' @H@/.config/llmgateway docs",
            "git grep -n '~/.config/llmgateway'",
            "git log -S @H@/.config/llmgateway --oneline",
            "sed -n '\\,@H@/.config/llmgateway/,p' docs/x.md",
            "git commit -m 'the key lives in ~/.config/llmgateway/simple'",
            "git commit -m \"@H@/.config/llmgateway/ is private\"",
            "git commit -am @H@/.config/llmgateway/x",
            "git commit --message=@H@/.config/llmgateway/x",
            "git commit -F - <<'E'\nkeys are in @H@/.config/llmgateway/simple\nE",
            "git commit -m \"$(cat <<'E'\nkeys: ~/.config/llmgateway/simple and `x`\nE\n)\"",
            "echo 'see ~/.config/llmgateway'",
            "echo 'the key: a=@H@/.config/llmgateway/x is private'",
            "A='-n @H@/.config/llmgateway/x'; cat \"$A\"",
            "shopt -s nullglob; cat ~/*/llmgateway/simple/x",
            "cat > docs/x.md <<'E'\nThe key: @H@/.config/llmgateway/simple/simple-mode.key\nE",
            "cat >> docs/x.md <<'E' && git add docs/x.md\ncat ~/.config/llmgateway/x\nE",
            "D=~/.config/other/simple; cat $D/*",
            "D=~/.config/llmgateway; D=/tmp; cat $D/x",
            "D=/tmp; cat \"$D\"/.config/llmgateway/x",
            "T=$(mktemp -d); mkdir -p $T/.config/llmgateway/simple; ls $T/.config/llmgateway",
            "HOME=/tmp/x; cat ~/.config/llmgateway/x",
            "cat '~/.config/llmgateway/x'",
            "cat \\$HOME/.config/llmgateway/x",
            "cat '$HOME/.config/llmgateway/x'",
            "cat ~/.config/other-*/simple/*",
            "cat a~b ~/.config/a~",
            "D=abc; cat ${D:0:1}",
            "env; time; xargs; tar; git; find; cp; mv; claude; python3; bash; sed; flock; watch; fd",
            "cat ~/.config/[!l]lmgateway/x",
            "cat ~/*/llmgateway/simple/x",
            "cat ~/.config/{a,b}/simple/x",
            "cd ~/.config && cat other/simple/x",
            "cd ~/.config && cd - && cat llmgateway/x",
            "(cd ~/.config); cat llmgateway/simple/x",
            "cd ~/.config; cd ~/prg/lab/llm-gateway/src; cat llmgateway/engine.py",
            "cat llm-gateway/src/llmgateway/engine.py",
            'cat "$SRC/llmgateway/engine.py"',
            "ls ~/.config",
            "ls ~/.claude ~",
            "python3 llm-gateway/bin/spend",
            "ls ~/.local/state/llmgateway",
            "A=(); B=(); for n in 1 2; do A+=($n); done; echo ${A[@]}",
            'cat "/srv/$X/.config/llmgateway/x"',
            "# cat ~/.config/llmgateway/x",
            "true # cat ~/.config/llmgateway/x",
            "command -v claude rg",
            "",
            "tar -C ~/.config -cf x.tar other",
            "tar czf x.tgz -C ~ .config/other",
            "systemd-run --user --collect --unit=x cpg/infra/ccg-broker.sh start",
            "systemd-run --user -p MemoryMax=1G --description 'about ~/.config/llmgateway' true",
            "screen -dmS s cat ~/.config/other/x; screen -ls; screen -r s",
            "unshare -r cat ~/.config/other/x",
            "tmux; tmux ls; tmux new-session -d -s s; tmux new -d 'cat ~/.config/other/x' \\; ls",
            "tmux send-keys -t s 'cat ~/.config/other/x' Enter",
            "tmux send-keys -t s 'cd ~/.config' Enter; cat llmgateway/x",
            "echo 'cat ~/.config/other/x' | at now; atq",
            "at -f docs/x now",
            "su -c 'cat ~/.config/other/x' root; su",
            "echo '5 * * * * cat ~/.config/other/x' | crontab -; crontab -l; crontab -",
            "crontab -l > docs/x",
            "cd ~/.config & cat llmgateway/x",
            "K=~/.config & cat $K/llmgateway/x",
            "bash -c 'cd ~/.config & cat llmgateway/x'",
            "tmux send-keys -t s 'cd ~/.config & cat llmgateway/x' Enter",
            "f() { cat llmgateway/x; }; cd ~/.config",
            "K=/tmp; f() { local K=~/.config; ls $K; }; f; cat $K/llmgateway/x",
            "K=/tmp; f() { local -r K=~/.config; }; f; cat $K/llmgateway/x",
            "K=/tmp; f() { if a; then local K=~/.config; fi; }; f; cat $K/llmgateway/x",
            "tmux send-keys -t s \"it's\" Enter; tmux send-keys -t s q",
            "K=~/.config; g() { :; }; f() { local K=/tmp; g; cat $K/llmgateway/x; }; f",
            "f() { typeset K=~/.config; }; f; cat $K/llmgateway/x",
            "K=/tmp; g() { local K=~/.config; }; f() { local K=/x; g; cat $K/llmgateway/x; }; f",
            # Row 2
            "grep -rn anthropic docs",
            "grep -n anthropic ~/.bashrc",
            "grep -r foo ~/prg ~/.config/other",
            "grep foo ~/.config",
            "cd ~/prg/lab && grep -rn foo .",
            "cd ~ && cd prg/lab && rm -rf build",
            "cat x | rg foo",
            "cd ~; cat x | rg foo",
            "cd ~; cat list | xargs grep -rn foo",
            "cp ~/.config /tmp/x",
            "find ~/prg -type f -exec cat {} +",
            "find ~/.config/other -name '*.key' -delete",
            "cp -r ~/.config/other /tmp/x",
            "cp ~/.bashrc /tmp/x",
            "cp -r docs ~/",
            "tar czf x.tgz docs",
            "tar xzf x.tgz -C ~",
            "tar -xf x.tgz -C ~ .config",
            "tar tf x.tgz",
            "tar czf ~/x.tgz docs",
            "tar --create --file ~/x.tar docs",
            "fd . docs -x cat",
            "7z x x.7z",
            "git",
            "rsync -a docs/ ~/prg/x/",
            "zip x.zip docs/x",
            "mv docs/x ~",
            "rm -rf ~/.config/other ~/prg/lab/build",
            "rm -rf ~/*",
            "chmod -R u+w docs",
            'rm -rf "$NOWHERE"',
            'chmod -R u+w "$1"; mv "$1" /tmp/x; rm -rf /home/$X',
            'grep -rn foo "$NOWHERE"',
            'grep -rn foo "$(dirname "$0")/.."',
            'cd "$(dirname "$0")/.."; find . -name "*.py" | xargs wc -l',
            'cd "$S"; cd ..; grep -rn x .',
            'cp -r "$SRC/.." /tmp/x',
            'cp -r "$SRC/a/../../.." /tmp/x',
            "cd ~ && ./serve & sleep 2; grep -rn x docs .",
            "cd ~; f() { grep -rn x .; }; cd prg; f",
            "d=docs; f() { local d=~; ls $d; }; f; grep -rn foo $d",
            "git diff --no-index docs ~/.bashrc",
            "git diff --no-index ~/.config/other docs",
            "git diff --stat docs",
            "cd ~; git diff .",
            "gzip -r docs",
            "gzip ~/x",
            "ugrep -r x docs; ag -r x docs; ack -r x docs; ug -r x docs",
            "rg -r x foo docs",
            "rg foo docs -r ~/.config",
            "ag -G ~ foo docs",
            "ugrep -m 3 -O py foo docs",
            "chmod 700 ~/.config",
            "chown x ~/.config",
            "rm ~/.config",
            "zip x.zip ~/.config",
            "diff ~/.config docs",
            "tar -C ~ -czf x.tgz prg/lab",
            "cd ~; tar --exclude .config --files-from .config --exclude-from .config"
            " --transform .config --file .config -c prg",
            "tar --create --file x.tar --directory ~ prg",
            # Row 3
            "find ~/.config -name '*.toml'",
            "ls -R ~/.config",
            "find ~/prg -type f | xargs cat",
            "find ~/.config/other | head",
            "find ~ -maxdepth 1 | head",
            "find / -maxdepth 2 -name x | wc -l",
            "ls ~/.config | head",
            "ls -la ~ | grep x",
            "du -xh --max-depth=2 ~ | sort -rh | head",
            "du ~ | xargs echo",
            "du -a ~",
            "du -a docs | cut -f2 | xargs cat",
            "du -a -d 1 ~ | cut -f2 | xargs ls",
            "ls -lR ~ | head",
            "du -a ~ | sort -rh | head",
            "find ~/.config | head -n 5",
            "find ~/.config | head -$N",
            "find ~/.config | tail -n +2 | cut -d/ -f5 | uniq -c",
            "find ~/.config | uniq --count --skip-fields=1 | tail --lines=3",
            "find ~/.config | wc -l; find ~/.config | wc --lines; find ~ | wc -clLmw",
            "find ~/.config | wc --bytes --chars --words --max-line-length",
            "find ~/.config -printf '%s %p\\n' | sort -k1,1 -t ' ' -bdfgi | sort -hMnrRsuVz",
            "find ~/.config | sort -t $'\\t' -nk 2 | sort -- x",
            "find ~/.config | sort --ignore-leading-blanks --dictionary-order --ignore-case"
            " --general-numeric-sort --ignore-nonprinting --month-sort --human-numeric-sort",
            "find ~/.config | sort --numeric-sort --random-sort --reverse --stable --unique"
            " --version-sort --zero-terminated --key=1 --field-separator=/ --key 2",
            "find ~/.config | grep -v cache | grep -iEo -m 3 'x$' | grep -A2 -5 --color=never -e x",
            "find ~/.config | grep --color x",
            "find ~/.config | grep -v \"$HOME/.cache\" | wc -l",
            "find ~/.config -printf '%s\\n' | sort -n | numfmt --to=iec --field=1 | tail -5",
            "find ~/.config | sort 2>/dev/null > docs/list",
            "{ find ~/.config | head; } 2> >(cat)",
            "cat $(find docs | head)",
            "echo \"$(date)\"; find ~/.config | head",
            "cat $(find docs -name '*.md')",
            # Row 4
            "python3 -c \"print(open('/tmp/x/.config/llmgateway/x').read())\"",
            "python3 -c \"print(open('@H@/.config/other/x').read())\"",
            "python3 - <<'E'\nprint('llmgateway', '.config')\nE",
            "python3 -c 'from llmgateway import engine'",
            "python3 - <<'E'\nfrom pathlib import Path\nc = Path.home()/'.config'\nprint((c/'other'/'x').read_text(), 'llmgateway')\nE",
            "python3 - <<'E'\nimport os\nHOME = os.path.expanduser('~')\nT = '/tmp'\nopen(os.path.join(T, '.config', 'llmgateway'))\nE",
            "python3 - <<'E'\nimport os\nh = os.path.expanduser('~')\nprint('h/.config/llmgateway', x.h + '/.config/llmgateway')\nE",
            "python3 -m pytest llm-gateway/tests -k llmgateway",
            "cat 'unfinished ~/.config/other/x",
            # Row 5
            "cat ~/.claude/settings.json",
            "sort ~/.claude/settings.json; git diff ~/.claude/settings.json",
            "jq .hooks ~/.claude/settings.json | head",
            "head -5 < ~/.claude/settings.json",
            "sed -n 1,5p ~/.claude/settings.json",
            "grep -n hook ~/.claude/settings.json ~/.claude/settings.local.json",
            "diff ~/.claude/hooks/hosted_guard.py llm-gateway/guard/hosted_guard.py",
            "sha256sum ~/.claude/hooks/hosted_guard.py > /tmp/x",
            "cp ~/.claude/settings.json /tmp/x",
            "cp -r ~/.claude /tmp/x",
            "python3 -m json.tool ~/.claude/settings.json",
            "python3 -c 'import json; print(json.load(open(\"@H@/.claude/settings.json\")))'",
            "python3 - <<'E'\nimport json,os\n"
            "d=json.load(open(os.path.expanduser('~/.claude/settings.json')))\n"
            "json.dump(d,open('/tmp/x','w'))\nE",
            "python3 - <<'E'\np='docs/x.md'\ns=open(p).read()\n"
            "old='see ~/.claude/settings.json and .claude/settings.json: disableAllHooks'\n"
            "open(p,'w').write(s.replace(old,'new'))\nE",
            "rm -rf ~/.claude/skills/x",
            "yq . ~/.claude/settings.json",
            "yq -r .hooks ~/.claude/settings.json",
            "chmod 700 ~/.claude/skills",
            "chmod 755 ~",
            "chown x ~",
            "rm ~/.claude/settings.json.bak-1",
            "mv ~/.claude/skills/x ~/.claude/",
            "cp x.json ~/.claude/",
            "sed -i s/a/b/ .claude/settings.json",
            "echo '{}' > .claude/settings.json",
            *(
                "python3 - <<'E'\n" + body + "\nE" for body in (
                    "from pathlib import Path\nimport json\np = Path('~/.claude/settings.json').expanduser()\nprint(json.loads(p.read_text()), json.load(p.open()), json.load(p.open('rb', buffering=0)))",
                    "import os, shutil\nHOME = os.path.expanduser('~')\nshutil.copy('x', os.path.join(HOME, '.claude', 'skills', 'x'))",
                    "import os\nHOME = os.path.expanduser('~')\nprint(open(os.path.join(HOME, '.claude', 'settings.json'), 'r').read())\nopen('/tmp/x', 'w')",
                    "import os\nC = os.path.expanduser('~/.claude')\nprint(os.listdir(os.path.join(C, 'agents')))\nopen(os.path.join(C, 'x.json'), 'w')",
                    "import os\nC = os.path.expanduser('~') + '/.claude'\nopen(os.path.join(C, 'agents', 'x.md'), 'w')",
                    "from pathlib import Path\nh = Path.home()\nc = h / '.claude'\n(c / 'skills' / 'x').write_text('{}')",
                )
            ),
            "echo x > ~/.claude/hooks/other.py",
            "chmod -R u+w ~/.claude/skills",
            "find ~/.claude/projects -name '*.tmp' -delete",
            "find ~/.claude -name '*.md' -exec cat {} +",
            # Row 6
            "llm-gateway/bin/simple-key check",
            "python3 llm-gateway/bin/simple-key check",
            "git add llm-gateway/bin/simple-key",
            "cat llm-gateway/bin/simple-key llm-gateway/src/llmgateway/simplekey_cli.py",
            "chmod +x llm-gateway/bin/simple-key",
            "python3 -m pytest llm-gateway/tests/test_simplekey_cli.py",
            "grep -rn 'simple-key key' docs",
            "ruff check llm-gateway/src/llmgateway/simplekey_cli.py",
            "command -v llm-gateway/bin/simple-key",
            "bash -n llm-gateway/bin/simple-key",
            "bash -n model-bench/run.sh confirm-content",
            "llm-gateway/bin/simple-key --help",
            "llm-gateway/bin/simple-key -h",
            "systemd-run --user llm-gateway/bin/simple-key check",
            # Row 7
            "model-bench/run.sh run --pack p --model qwen",
            "cd model-bench && ./run.sh compare --pack p",
            "cd model-bench && bash run.sh run --pack p --candidate x",
            "cd model-bench && .venv/bin/python -m modelbench run --model x",
            "model-bench/setup.sh --with-gateway",
            "cd model-bench && .venv/bin/pytest -q tests/test_hosted.py -k hosted-model",
            "grep -rn -e --hosted-model model-bench",
            "git commit -m 'model-bench/run.sh run --hosted-model works'",
            "./run.sh run --hosted-model x",
            "python3 -m pytest --hosted; python3 -m http.server --simple; python3 -m x.modelbench --ho",
            "python3 model-bench/modelbench/cli.py run --model x",
            "systemd-run --user model-bench/run.sh run --model x",
            "tmux send-keys -t s 'model-bench/run.sh run --model x' Enter",
            # Row 8
            "cpg/infra/ccg-broker.sh start",
            "cpg/infra/ccg-broker.sh restart",
            "cd cpg && .venv/bin/python -m ccg.broker.server --manifest x",
            "grep -rn -e --simple-key cpg/ccg/broker/server.py",
            # Row 9
            "grep -rn disableAllHooks .claude/settings.json",
            "jq .disableAllHooks .claude/settings.json",
            "echo disableAllHooks > docs/x.md",
            "echo '{\"env\": {\"CLAUDE_CODE_SIMPLE\": \"0\"}}' > .claude/settings.json",
            "echo '{\"env\": {\"CLAUDE_CODE_SAFE_MODE\": \"\"}}' > .claude/settings.json",
            "echo '{\"env\": {\"CLAUDE_CODE_SIMPLE_SYSTEM_PROMPT\": \"1\"}}' > .claude/settings.json",
            "echo CLAUDE_CODE_SIMPLE=1 > docs/x.md; grep CLAUDE_CODE_SIMPLE=1 .claude/settings.json",
            "echo disableAllHooks > docs/settings.json",
            "echo disableAllHooks > .claude/notes.json",
            "echo disableAllHooks > .claude/settings.md",
            "python3 -c 'open(\".claude/settings.json\", \"w\").write(\"{}\")'",
            "python3 -c 'print(\"disableAllHooks\" in open(\".claude/settings.json\").read())'",
            # Row 10
            "claude -p hi",
            "claude -p hi --model haiku --setting-sources user,project",
            "claude --settings hooks-on.json -p hi",
            "claude --settings hooks-false.json -p hi",
            "claude --settings '{\"model\": \"haiku\"}' -p hi",
            "claude -p 'what does --bare do?'",
            "CLAUDE_CODE_X=1 claude --version",
            "CLAUDE_CODE_SIMPLE=0 CLAUDE_CODE_SAFE_MODE= claude -p hi",
            "export CLAUDE_CODE_RESTRICTED=0; env CLAUDE_CODE_SIMPLE=0 claude -p hi",
            "CLAUDE_CODE_SIMPLE_SYSTEM_PROMPT=1 claude -p hi",
            "CLAUDE_CODE_SIMPLE=1 true; claude -p hi",
            "HOME=$HOME claude -p hi; HOME=~ claude -p hi; HOME=/tmp/x true",
            "man claude; echo --bare",
        ]),
        ("prg/lab/llm-gateway/src", ["cat llmgateway/engine.py", "grep -rn x llmgateway"]),
        ("prg/lab/model-bench", ["./run.sh run --model x", "pytest -k confirm-content"]),
        ("prg/lab/cpg", ["./run.sh confirm-content"]),
        (".", ["cat llmgateway/x", "ls", "git status", "rm -rf build", "python3 -c 'print(1)'"]),
    ]
    for command in commands
]  # fmt: skip


@pytest.mark.parametrize("command, about, cwd", REFUSED)
def test_refused(verdicts, command, about, cwd):
    assert_refused(verdicts[command, cwd], about)


@pytest.mark.parametrize("command, cwd", ALLOWED)
def test_near_miss_allowed(verdicts, command, cwd):
    assert_allowed(verdicts[command, cwd])


# Program names the guard knows, each used once; the cases above cover what differs between them.
IN = "~/.config/llmgateway/x"
CODE_IN = "'\"@H@/.config/llmgateway/x\"'"
BY_NAME = [
    *[
        (f"{wrapper} bash -c 'cat {IN}'", KEY)
        for wrapper in (
            "builtin",
            "doas -u root",
            "ionice -c 3",
            "chrt 5",
            "taskset 1",
            "strace -f -e trace=open",
            "ltrace -n 2",
            "busybox",
            "parallel -j 4",
        )
    ],
    *[(f"{shell} -c 'cat {IN}'", KEY) for shell in ("dash", "zsh", "ksh", "rbash")],
    *[
        (f"{program} {CODE_IN}", CODE)
        for program in (
            "nodejs -e",
            "deno eval",
            "bun -e",
            "php -r",
            "lua -e",
            "gawk",
            "mawk",
            "nawk",
        )
    ],
    *[(f"{grep} -r foo ~/.config", PARENT) for grep in ("fgrep", "zgrep")],
    *[(f"{grep} foo ~/.config", PARENT) for grep in ("rgrep", "ag", "ack", "ugrep", "ug")],
    *[
        (f"git {change} ~/.claude/settings.json", SETTINGS)
        for change in ("restore", "clean -f", "rm", "apply", "stash push", "mv x")
    ],
    *[(f"find ~/.config {action} cat {{}} \\;", PARENT) for action in ("-ok", "-okdir")],
    *[
        (f"{word} D=~/.config; cat $D/llmgateway/x", KEY)
        for word in ("declare", "local", "typeset", "readonly")
    ],
]
READING = [
    *("head tail less more wc stat ls file diff cmp comm md5sum sha1sum sha512sum b2sum").split(),
    *("cksum test [ echo printf uniq cut tr nl od xxd hexdump strings bat batcat column").split(),
    *("readlink realpath basename dirname du tree tac rev fold true false : type which").split(),
    *("getfacl lsattr namei find fd sdiff colordiff egrep fgrep zgrep rgrep rg ag ack").split(),
    *("ugrep ug awk gawk mawk yq").split(),
]


@pytest.mark.parametrize("command, about", BY_NAME)
def test_each_known_program_is_followed(verdicts, command, about):
    assert_refused(verdicts[command, "prg/lab"], about)


# Each option that takes a value, given apart from it: a missing one makes the guard take the value
# for the program and miss what is really run.
WRAPPER_OPTIONS = {
    "env": "-u v -C v --unset v --chdir v",
    "timeout": "-k v -s v --kill-after v --signal v 5",
    "/usr/bin/time": "-f v -o v --format v --output v",
    "exec": "-a v",
    "xargs": "-I v -n v -P v -d v -a v -L v -s v -E v --max-args v --max-procs v --delimiter v"
    " --arg-file v --max-lines v --max-chars v",
    "sudo": "-u v -g v -p v -h v -C v -T v -r v -t v -U v -D v -R v --user v --group v --prompt v"
    " --host v --chdir v --chroot v",
    "doas": "-u v -C v",
    "nice": "-n v --adjustment v",
    "ionice": "-c v -n v -p v -P v -u v --class v --classdata v",
    "stdbuf": "-i v -o v -e v --input v --output v --error v",
    "chrt": "-T v -P v -D v 5",
    "taskset": "-c 1",
    "strace": "-e v -o v -p v -s v -u v -E v -a v -I v -O v -S v -P v -X v",
    "ltrace": "-e v -o v -p v -l v -s v -u v -a v -n v -F v -D v -x v -A v",
    "parallel": "-j v -I v -n v -S v -a v -N v -d v -L v --jobs v --colsep v --joblog v --delay v"
    " --timeout v --retries v",
    "systemd-run": "-H v -M v -C v -E v -p v -u v --host v --machine v --unit v --property v"
    " --description v --slice v --service-type v --uid v --gid v --nice v --working-directory v"
    " --root-directory v --setenv v --job-mode v --background v --path-property v"
    " --socket-property v --timer-property v --on-active v --on-boot v --on-startup v"
    " --on-unit-active v --on-unit-inactive v --on-calendar v --expand-environment v",
    "screen": "-S v -c v -e v -h v -p v -s v -t v -T v",
    "unshare": "-S v -G v -R v -w v -l v --setuid v --setgid v --root v --wd v --load-interp v"
    " --propagation v --map-user v --map-group v --map-users v --map-groups v --owner v"
    " --setgroups v --monotonic v --boottime v",
    "uv run": "-p v --with v --python v --project v --directory v --env-file v --extra v",
}


@pytest.mark.parametrize("wrapper", WRAPPER_OPTIONS)
def test_a_wrappers_options_are_not_taken_for_the_program(home, wrapper):
    start = f"{wrapper} {WRAPPER_OPTIONS[wrapper]} bash -c"
    assert_refused(run(home, f"{start} 'cat {IN}'"), KEY)
    assert_allowed(run(home, f"{start} 'cat docs/x'"))


# Each long option of a grep-like program that takes a value: a missing one makes the guard take
# the text to search for as a path.
SEARCH_OPTIONS = {
    "grep": "max-count after-context before-context context include exclude exclude-dir"
    " exclude-from label directories devices",
    "rg": "glob iglob type type-not replace max-depth max-columns threads sort sortr encoding"
    " max-filesize ignore-file pre max-count after-context before-context context",
}


def test_the_text_searched_for_is_not_a_path(home):
    lines = [
        f"{program} --{option} v @H@/.config/llmgateway docs"
        for program, names in SEARCH_OPTIONS.items()
        for option in names.split()
    ]
    given = [f"grep --{o} @H@/.config/llmgateway -r docs" for o in ("regexp",)]
    assert_allowed(run(home, "\n".join(lines + given)))
    assert_refused(run(home, "grep --file ~/.config/llmgateway/x docs"), KEY)
    assert_refused(run(home, "grep foo @H@/.config/llmgateway docs"), KEY)


@pytest.mark.parametrize(
    "short", ["ugrep -A 1 -B 1 -C 1 -d v -D v -m 1 -M v -N v -O v -t v -J 1",
              "ag -A 1 -B 1 -C 1 -G v -m 1 -p v -W 1", "ack -A 1 -B 1 -C 1 -m 1 -t v -T v",
              "rg -g v -t v -T v -m 1 -M 1 -j 1 -r v -A 1 -B 1 -C 1 -E v -d 1"],
)  # fmt: skip
def test_the_short_options_of_each_searcher_are_its_own(home, short):
    assert_allowed(run(home, f"{short} @H@/.config/llmgateway docs"))
    assert_refused(run(home, f"{short} foo ~/.config"), PARENT)


def test_every_plain_reader_may_read_the_settings(home):
    settings = "~/.claude/settings.json"
    commands = [f"{program} {settings} {settings}" for program in READING]
    assert_allowed(run(home, "\n".join([*commands, f"claude --settings {settings} -p hi"])))
    assert_refused(run(home, f"unknown-program {settings}"), SETTINGS)


@pytest.mark.parametrize("tool", ["PowerShell", "Monitor"])
def test_the_other_command_tools_are_judged_too(home, tool):
    assert_refused(run(home, "cat ~/.config/llmgateway/x", tool=tool), KEY)
    assert_allowed(run(home, "cat docs/x", tool=tool))


def test_powershell_text_is_judged_even_where_it_does_not_read_as_a_shell_command(home):
    text = "Get-ChildItem $env:HOME/.config/llmgateway | ForEach-Object { $_ }"
    assert_refused(run(home, text, tool="PowerShell"), TEXT)
    assert_allowed(run(home, text.replace("llmgateway", "other"), tool="PowerShell"))
