r"""The hosted-key guard follows ordinary shell syntax, rather than only searching the text.

Every piece below assigns the private folder to `K`, after or inside some construct. `cat $K/x`
after it is refused with the reason for a path, not with the one for a command that could not be
parsed; the same piece followed by an ordinary command passes. `bash -n` confirms each piece is
valid shell, so a wrong piece cannot hide a parser fault.
"""

import subprocess

import pytest
from hosted_guard_harness import assert_allowed, assert_refused, judge, make_home

K = "K=~/.config/llmgateway"
PIECES = [
    K,
    "export K=~/.config; K+=/llmgateway",
    "declare -x K=~/.config; K=$K/llmgateway",
    'K="$HOME"/.config; K+=/llmgateway',
    r"K=$'\x2f'proc/self/root$HOME/.config/llmgatewa$'\171'",
    'K=$"$HOME/.config/llmgateway"',
    'K="$HOME/.con\\\nfig/llmgateway"',
    "K=~/.config/$(echo llmgateway)",
    "K=~/.config/`echo llmgateway`",
    'K=$HOME/.config/"`echo llmgateway`"',
    f"X=$(cat <<'E'\n$HOME/x )\nE\n); {K}",
    f"cat <<-E\n\tit's\n\tE\n{K}",
    f"cat <<A <<'B'; {K}\na\nA\nb\nB\n",
    f'cat <<E\n\\$x "q" \\n\nE\n{K}',
    f"true <<< 'x y'; {K}",
    f"time -p true; {K}",
    f"time; {K}",
    f"! true; {K}",
    f"((1 + 2)); {K}",
    f"((true); true); {K}",
    f"echo $((1 + (2 * 3))); {K}",
    f"echo $((true); true); {K}",
    f"if false; then :; elif true; then {K}; else K=/tmp; fi",
    f'if [ -n "$X" ]; then {K}; fi',
    f"for x in 1; {{ {K}; }}",
    f"for x in a b\ndo {K}; done",
    f"for x; do {K}; done",
    f"for ((i = 0; i < 2; i++)); do {K}; done",
    "for K in /tmp ~/.config/llmgateway; do cat $K/simple/x; done",
    f"until true; do :; done; {K}",
    f"while :; do {K}; break; done",
    f'case $1 in (a|b) K=/tmp ;; "c d") {K} ;& *) : ;; esac',
    f"case x in x) {K}; esac",
    f"[[ $X =~ ^(a|b)$ && ! ( a < b ) ]]; {K}",
    f"[[ $X =~ ^[a-z]+\\ (b|<c>)*$ ]]; {K}",
    f"[[ $X =~ (a;b) ]]; {K}",
    f"[[ -n $X ]] && {K}",
    f"f() {{ {K}; }}; f",
    f"function f() {{ :; }}; {K}",
    f"f-1.x() ( : ); {K}",
    f'A=(); A+=(1 [5]=2 "a b"); {K}',
    f"declare -A M=([a]=1 [b]=2); {K}",
    "A=(x ~/.config/llmgateway); K=${A[1]}",
    "A[1]=~/.config/llmgateway; K=${A[1]}",
    "A=(a); A=~/.config/llmgateway; K=$A",
    "set -- ~/.config; K=$1/llmgateway",
    "D=llmgatewayX; K=~/.config/${D%X}",
    "D=a/b/llmgateway; K=~/.config/${D##*/}",
    "D=a/llmgateway; K=~/.config/${D#*/}",
    "D=llmgateway.a.b; K=~/.config/${D%%.*}",
    "D=llmXateway; K=~/.config/${D/X/g}",
    "D=llm; K=~/.config/${D:+llmgateway}",
    'K="${NOPE:-$HOME/.config/llmgateway}"',
    'K="${NOPE:-"$HOME"/.config/`echo llmgateway`}"',
    f'echo ${{#X}} ${{!X}} "${{X:1:2}}" ${{X^^}} ${{X@Q}}; {K}',
    "cd ~/.config; cd /tmp; K=~-/llmgateway",
    "cd ~/.config; cd /tmp; K=$OLDPWD/llmgateway",
    "cd ~/.config; K=$PWD/llmgateway",
    "cd ~/.config; K=$(pwd)/llmgateway",
    f"read -r X Y; unset X; shift; {K}",
    f"echo a#b '#c' \\# ; {K} # comment ' \"",
    f"echo {{a,b {{c {{1..3}} a{{d,e}}f {{}}; {K}",
    f"true &>/dev/null 2>&1 >&2 3>&- {{fd}}>/dev/null; {K}",
    f"diff <(true) >(cat) & {K}",
    f"true |& cat; {K}",
    f"while false; do :; done | cat; {K}",
    f'echo "it\'s" \'a"b\' "a\'b" "\\""; {K}',
]


@pytest.fixture(scope="module")
def home(tmp_path_factory):
    return make_home(tmp_path_factory.mktemp("guard"))


@pytest.mark.parametrize("piece", PIECES)
def test_ordinary_syntax_is_followed(home, piece):
    def run(command):
        assert subprocess.run(["bash", "-n"], input=command.encode()).returncode == 0
        return judge(home, "Bash", {"command": command}, home / "prg/lab")

    about = "names or reads the hosted key's private folder"
    assert_refused(run(f"{piece}\ncat $K/simple/x"), about)
    if "cat $K" not in piece:
        assert_allowed(run(f"{piece}\ncat $L/simple/x"))
