#!/usr/bin/env bash
# test_limits.sh — F1 (docs/reviews/connected-code-graph-p3-preview-security.md): the offline container's
# resource limits. Fast (seconds), needs Docker and the 8 MB `alpine` image for the real probes
# (probes are skipped, printed NOT RUN, exit 3, when Docker or the image is missing).
#   1  defaults: the container launcher carries --memory = --memory-swap, --cpus, --pids-limit and
#      a size= on both tmpfs mounts, and no --ulimit fsize (it breaks dotnetastgen) (library mode; no docker call)
#   2  every CCG_SBX_* override reaches the launcher; a malformed value is refused
#   3  the runner's re-exec under `env -i` keeps CCG_SBX_* (a bad value refuses with its own message)
#   4  real throwaway container ccg-limit-probe-<pid>-<n> (removed by exact name): a process past the
#      memory limit is killed (exit 137) and sbx_limit_verdict says so; a write past the tmpfs size fails
# Usage: cpg/sandbox/tests/test_limits.sh [--runner PATH]   (default ../offline-run.sh; mutants.sh sets it)
set -uo pipefail
PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNNER="$HERE/../offline-run.sh"
[ "${1:-}" = --runner ] && RUNNER=$2
PASS=0; FAIL=0; NOTRUN=0
ok() { PASS=$((PASS+1)); echo "ok   $1"; }
bad() { FAIL=$((FAIL+1)); echo "FAIL $1${2:+: $2}"; }
T=$(mktemp -d /tmp/ccg-limits-test.XXXXXX); CTRS=()
cleanup() { local c; for c in "${CTRS[@]}"; do docker rm -f "$c" >/dev/null 2>&1; done; rm -rf "$T"; }
trap cleanup EXIT

# Launcher argv in library mode: stubs stand in for everything the runner sets up before the call.
launch_argv() { # <env assignments...>  -> prints the launcher, one element per line
  env -i PATH="$PATH" HOME="$HOME" "$@" bash -c '
    . "$1"; SBX_AUDIT_ID=00000000-0000-4000-8000-000000000000; SBX_OVL=/nonexistent/ovl; SBX_IMAGE_ID=sha256:0
    SBX_IMG_PATH=/usr/bin; SBX_IMG_JAVA_HOME=/usr; SBX_LABEL_VALUE=s08
    sbx_container_argv /nonexistent/src /nonexistent/out "" "" -- true || { echo "ARGV-FAIL"; exit 1; }
    printf "%s\n" "${SBX_LAUNCHER[@]}"' _ "$RUNNER" 2>&1
}
has() { grep -qxF -- "$2" <<< "$1"; }
nxt() { grep -xF -A1 -- "$2" <<< "$1" | sed -n 2p; }   # the element after flag $2

A=$(launch_argv)
if [ "$(nxt "$A" --memory)" = 4g ] && [ "$(nxt "$A" --memory-swap)" = 4g ] && [ "$(nxt "$A" --cpus)" = 4 ] \
   && [ "$(nxt "$A" --pids-limit)" = 4096 ] && ! has "$A" --ulimit; then
  ok "1 defaults: memory=memory-swap=4g cpus=4 pids=4096, no ulimit"; else bad "1 defaults" "$A"; fi
if has "$A" "/tmp:rw,exec,nosuid,nodev,size=1g" && has "$A" "/home/ccg:rw,noexec,nosuid,nodev,size=128m,uid=$(id -u),gid=$(id -g)"; then
  ok "1 both tmpfs mounts carry size="; else bad "1 tmpfs size" "$A"; fi
[ "$(grep -c -x -e --pids-limit <<< "$A")" = 1 ] && ok "1 --pids-limit appears once" || bad "1 --pids-limit duplicated"

A=$(launch_argv CCG_SBX_MEMORY=3g CCG_SBX_CPUS=1.5 CCG_SBX_PIDS=99 CCG_SBX_TMP_SIZE=512m)
if [ "$(nxt "$A" --memory)" = 3g ] && [ "$(nxt "$A" --memory-swap)" = 3g ] && [ "$(nxt "$A" --cpus)" = 1.5 ] \
   && [ "$(nxt "$A" --pids-limit)" = 99 ] \
   && has "$A" "/tmp:rw,exec,nosuid,nodev,size=512m"; then ok "2 overrides reach the launcher"; else bad "2 overrides" "$A"; fi
for kv in CCG_SBX_MEMORY=0g CCG_SBX_MEMORY=4 'CCG_SBX_MEMORY=4g --privileged' CCG_SBX_CPUS=-1 CCG_SBX_PIDS=x CCG_SBX_TMP_SIZE=1k; do
  A=$(launch_argv "$kv"); if [ "$A" = ARGV-FAIL ]; then ok "2 malformed '$kv' is refused"; else bad "2 malformed '$kv' accepted" "$A"; fi
done

# 2b: cpus accepts a positive decimal, refuses zero
A=$(launch_argv CCG_SBX_CPUS=0.5); [ "$(nxt "$A" --cpus)" = 0.5 ] && ok "2 CCG_SBX_CPUS=0.5 accepted" || bad "2 cpus 0.5" "$A"
for kv in CCG_SBX_CPUS=0 CCG_SBX_CPUS=0.0; do A=$(launch_argv "$kv"); [ "$A" = ARGV-FAIL ] && ok "2 $kv refused" || bad "2 $kv accepted"; done
# 2c: the verdict line is for exit 137 on the container backend only
verdict() { env -i PATH="$PATH" HOME="$HOME" bash -c '. "$1"; SBX_BACKEND=$3; sbx_limits_resolve; sbx_limit_verdict "$2"' _ "$RUNNER" "$1" "$2" 2>&1; }
for rc in 0 1 124 143; do V=$(verdict $rc container); [ -z "$V" ] && ok "2 no verdict line for exit $rc" || bad "2 verdict for exit $rc" "$V"; done
V=$(verdict 137 namespace); [ -z "$V" ] && ok "2 no verdict line for exit 137 on the namespace backend" || bad "2 verdict on namespace" "$V"
V=$(verdict 137 container); grep -q "memory=4g" <<< "$V" && ok "2 verdict line for exit 137 on the container backend" || bad "2 verdict 137" "$V"

# 3: through the real runner (refused before any docker call): the value must survive the env -i re-exec.
mkdir -p "$T/src" "$T/audit"
R=$(env CCG_AUDIT_DIR="$T/audit" CCG_SBX_MEMORY=bogus "$RUNNER" --backend container --mode offline --frontend joern-parse --source "$T/src" --output "$T/out" -- /src 2>&1; echo "rc=$?")
if grep -q "CCG_SBX_MEMORY must be" <<< "$R" && grep -q "rc=64" <<< "$R" && grep -q '"refusalReason":"usage"' "$T/audit/sandbox.jsonl" 2>/dev/null; then
  ok "3 the runner refuses a malformed CCG_SBX_MEMORY (survives the re-exec; usage record)"; else bad "3 runner refusal" "$R"; fi

# 4: real probes.
if ! command -v docker >/dev/null || ! docker image inspect alpine:latest >/dev/null 2>&1; then
  echo "NOT RUN: 4 (needs docker and alpine:latest)"; NOTRUN=1
else
  n=0
  probe() { # <env assignments> -- <sh -c script>  -> sets PRC, POUT
    local -a e=(); while [ "$1" != -- ]; do e+=("$1"); shift; done; shift
    n=$((n+1)); local name="ccg-limit-probe-$$-$n"; CTRS+=("$name")
    POUT=$(env -i PATH="$PATH" HOME="$HOME" "${e[@]}" bash -c '
      . "$1"; SBX_BACKEND=container; sbx_limits_resolve || exit 99; shift
      docker run --rm --pull=never --name "$1" --network none "${SBX_LIMIT_ARGS[@]}" --tmpfs "/tmp:rw,size=$SBX_TMP_SIZE" alpine:latest sh -c "$2"
      rc=$?; sbx_limit_verdict "$rc"; exit "$rc"' _ "$RUNNER" "$name" "$1" 2>&1); PRC=$?
  }
  # a shell loop that appends to a variable until the cgroup kills it (no tmpfs involved)
  probe CCG_SBX_MEMORY=16m CCG_SBX_PIDS=64 -- 'x=a; while :; do x="$x$x"; done'
  if [ "$PRC" = 137 ] && grep -q "sandbox-limit: the tool was killed (exit 137).*memory=16m" <<< "$POUT"; then
    ok "4 a process past the memory limit is killed (137) and the verdict is printed"; else bad "4 memory kill" "rc=$PRC $POUT"; fi
  # the same loop with a roomy limit and a bounded loop exits 0: the limit, not the probe, kills
  probe CCG_SBX_MEMORY=256m -- 'x=a; i=0; while [ $i -lt 10 ]; do x="$x$x"; i=$((i+1)); done; echo fine'
  [ "$PRC" = 0 ] && grep -q fine <<< "$POUT" && ok "4 control: the same shape under a roomy limit passes" || bad "4 control" "rc=$PRC $POUT"
  # tmpfs size: 3 MB into a 1 MB /tmp fails (ENOSPC), 1 MB into 2 MB works
  probe CCG_SBX_MEMORY=64m CCG_SBX_TMP_SIZE=1m -- 'dd if=/dev/zero of=/tmp/f bs=1M count=3 2>&1; echo "dd=$?"; ls -l /tmp/f | tr -s " " | cut -d" " -f5'
  if grep -Eq "No space left" <<< "$POUT"; then ok "4 a write past the /tmp size= fails with ENOSPC"; else bad "4 tmpfs size" "$POUT"; fi
  left=$(docker ps -a --filter "name=ccg-limit-probe-$$" --format '{{.Names}}')
  [ -z "$left" ] && ok "4 no probe container left behind" || bad "4 leftover" "$left"
fi

echo "limits: $PASS ok, $FAIL failed${NOTRUN:+, not-run=$NOTRUN}"
[ "$FAIL" = 0 ] || exit 1
[ "$NOTRUN" = 0 ] || exit 3
exit 0
