#!/usr/bin/env bash
set -euo pipefail

# Starts FalkorDB in Docker.
# Ports: Redis/FalkorDB on ${FALKORDB_PORT:-6379}, web console on ${FALKORDB_WEB_PORT:-3000}.
# Published on this host's loopback only, plus Redis/FalkorDB (never the console) on Docker's
# bridge gateway, which is what `host.docker.internal:host-gateway` means to a container
# (cypher-mcp/docker-run.sh). Never on all interfaces: the instance has no password.
# ACCEPTED RISK (GAL-I01-D0006, falkor-chat/docs/BACKLOG.md): a device on the same network that adds
# a route to the bridge gateway address through this host can still connect to Redis/FalkorDB and
# read or write everything. Loopback ports are not exposed that way on Docker 28.0.0 or later.
# Override defaults with env vars:
#   FALKORDB_IMAGE, FALKORDB_PORT, FALKORDB_WEB_PORT, FALKORDB_CONTAINER_NAME,
#   FALKORDB_VOLUME (default falkordb-data; a scratch host dir for a dry run, never the live volume),
#   FALKORDB_ENV_FILE (default <falkor-chat>/config/falkordb.env), FALKORDB_THREAD_COUNT,
#   FALKORDB_MODULE_ARGS, FALKORDB_ARGS (a full module-arg string, used as-is; the rollback path)
#
# Module args (GRAPH.CONFIG at load time): composed as
#   "THREAD_COUNT $FALKORDB_THREAD_COUNT $FALKORDB_MODULE_ARGS" from config/falkordb.env, and
# passed as the image's FALKORDB_ARGS, which REPLACES the image's own string (it does not add to
# it). Values and sizing: falkor-chat/docs/plans/graph-config-defaults-graph.md.
#
# Data persistence: graphs are stored in a named Docker volume (falkordb-data)
# mounted at /var/lib/falkordb/data — the image's actual Redis `dir`
# (FALKORDB_DATA_PATH). NOTE: mounting at /data (the image's legacy VOLUME)
# persists NOTHING — live-verified 2026-07-04 on falkordb/falkordb:edge.
# The volume survives container restarts; remove it explicitly with:
#   docker volume rm falkordb-data   (after `docker rm falkordb-dev`, if an ended one is there)
#
# FALKORDB_LOG_DIR: set by default for the container falkordb-dev on the volume falkordb-data only,
# to ~/.local/state/graphmind-ai-lab/db-logs. With it (docs/plans/dev-environment-switch.md §3.2):
# the database saves itself 5 minutes after any change; an ended container stays until the next
# start, which first keeps its log there as <end>-<short id>-<exit code>.log and then removes it;
# and the start is refused while any container runs on the volume. Empty: the plain `docker run --rm`.

usage() {
  cat <<EOF
Usage: start_falkordb.sh [-d|--detach] [-h|--help]

  (no args)        run in the foreground, streaming logs (Ctrl+C to stop)
  -d, --detach     run headless in the background; prints how to stop
  -h, --help       show this help

Env overrides: FALKORDB_IMAGE, FALKORDB_PORT, FALKORDB_WEB_PORT, FALKORDB_CONTAINER_NAME,
               FALKORDB_VOLUME (default falkordb-data),
               FALKORDB_ENV_FILE (default <falkor-chat>/config/falkordb.env),
               FALKORDB_THREAD_COUNT, FALKORDB_MODULE_ARGS (override the env file's values),
               FALKORDB_ARGS (full module-arg string, used as-is; the env file is not read),
               FALKORDB_LOG_DIR (logs of ended runs, and saving every 5 minutes; default only
               for falkordb-dev on falkordb-data; empty: off)
EOF
}

DETACH=0
while [ $# -gt 0 ]; do
  case "$1" in
    -d|--detach) DETACH=1 ;;
    -h|--help)   usage; exit 0 ;;
    *)           echo "start_falkordb.sh: unknown option '$1'" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

# v4.18.11, by its content: a tag can point to another image later. cpg/infra/ccg-falkordb.sh names the same one.
FALKORDB_IMAGE="${FALKORDB_IMAGE:-falkordb/falkordb@sha256:2496643cabd67e87fd82458383400c049324daec1fe674ba0db4c5bdaca5d25f}"
FALKORDB_PORT="${FALKORDB_PORT:-6379}"
FALKORDB_WEB_PORT="${FALKORDB_WEB_PORT:-3000}"
FALKORDB_CONTAINER_NAME="${FALKORDB_CONTAINER_NAME:-falkordb-dev}"
FALKORDB_VOLUME="${FALKORDB_VOLUME:-falkordb-data}"
# Only the main database gets a log folder unasked; an empty value switches it off.
if [ "$FALKORDB_CONTAINER_NAME" = falkordb-dev ] && [ "$FALKORDB_VOLUME" = falkordb-data ]; then
  FALKORDB_LOG_DIR="${FALKORDB_LOG_DIR-${HOME:-}/.local/state/graphmind-ai-lab/db-logs}"
fi
FALKORDB_LOG_DIR="${FALKORDB_LOG_DIR:-}"
FALKORDB_ENV_FILE="${FALKORDB_ENV_FILE:-$(cd "$(dirname "$0")/.." && pwd)/config/falkordb.env}"

# Module args: a full FALKORDB_ARGS in the environment wins as-is (the rollback path). Otherwise
# compose it from the env file, where an already-set FALKORDB_THREAD_COUNT/FALKORDB_MODULE_ARGS wins.
# The file is parsed, not sourced: its values contain spaces. compose.yaml reads the same file under
# dotenv rules (quotes, inline `#`, `$`, trimming, last duplicate wins), so this reader accepts only
# the subset both read identically and refuses everything else: the two keys, once each, as
# KEY=value with a value of [A-Za-z0-9_.-] words separated by single spaces.
if [ -z "${FALKORDB_ARGS:-}" ]; then
  if [ ! -f "$FALKORDB_ENV_FILE" ] || [ ! -r "$FALKORDB_ENV_FILE" ]; then
    echo "start_falkordb.sh: env file '$FALKORDB_ENV_FILE' not found or not readable (set FALKORDB_ENV_FILE or FALKORDB_ARGS)" >&2
    exit 1
  fi
  value_re='^[A-Za-z0-9_.-]+( [A-Za-z0-9_.-]+)*$'
  seen=" "
  while IFS= read -r line || [ -n "$line" ]; do
    line="${line%$'\r'}"
    case "$line" in ''|'#'*) continue ;; esac
    key="${line%%=*}"
    value="${line#*=}"
    case "$key" in
      FALKORDB_THREAD_COUNT|FALKORDB_MODULE_ARGS) ;;
      *) echo "start_falkordb.sh: unknown key '$key' in $FALKORDB_ENV_FILE" >&2; exit 1 ;;
    esac
    if [ "$line" = "$key" ] || [[ ! "$value" =~ $value_re ]]; then
      echo "start_falkordb.sh: $key in $FALKORDB_ENV_FILE: write KEY=value, the value as words of letters, digits, '_', '.', '-' separated by single spaces (no quotes, comments, '\$' or '=')" >&2
      exit 1
    fi
    case "$seen" in *" $key "*)
      echo "start_falkordb.sh: duplicate key '$key' in $FALKORDB_ENV_FILE" >&2; exit 1 ;;
    esac
    seen="$seen$key "
    if [ -z "${!key+x}" ]; then printf -v "$key" '%s' "$value"; fi
  done < "$FALKORDB_ENV_FILE"
  FALKORDB_ARGS="THREAD_COUNT ${FALKORDB_THREAD_COUNT:?set in $FALKORDB_ENV_FILE} ${FALKORDB_MODULE_ARGS:?set in $FALKORDB_ENV_FILE}"
fi

# Every -p names a host address: a bare "port:port" publishes on all interfaces.
PUBLISH=(-p "127.0.0.1:${FALKORDB_PORT}:6379" -p "127.0.0.1:${FALKORDB_WEB_PORT}:3000")
# The gateway is bindable only where the engine shares this host's network (a native Linux
# engine). Docker Desktop and rootless keep it in their own VM or namespace, where binding it
# would fail the start; Desktop's host.docker.internal reaches the host's loopback anyway.
gateway="$(docker network inspect bridge --format '{{range .IPAM.Config}}{{println .Gateway}}{{end}}' 2>/dev/null \
  | grep -E '^[0-9]+(\.[0-9]+){3}$' | head -n1 || true)"
host_addrs="$(ip -4 -o addr show 2>/dev/null || true)"
if [ -n "$gateway" ] && [[ "$host_addrs" == *" inet $gateway/"* ]]; then
  PUBLISH+=(-p "${gateway}:${FALKORDB_PORT}:6379")
  containers_note="${gateway}:${FALKORDB_PORT} (host.docker.internal)"
else
  containers_note="loopback only"
  echo "start_falkordb.sh: NOTE: Docker bridge gateway '${gateway:-unknown}' is not an address of this host; publishing on 127.0.0.1 only." >&2
  echo "  Docker Desktop containers still connect through host.docker.internal; on any other engine they cannot." >&2
fi

echo "Starting FalkorDB container '${FALKORDB_CONTAINER_NAME}' (${FALKORDB_IMAGE})..."
echo "Redis/FalkorDB endpoint: localhost:${FALKORDB_PORT}"
echo "From containers:         ${containers_note}"
echo "Web console:             http://localhost:${FALKORDB_WEB_PORT}"
echo "Data volume:             ${FALKORDB_VOLUME} (persists across restarts)"
echo "Module args:             ${FALKORDB_ARGS}"

started_note() {
  if [ "$FALKORDB_CONTAINER_NAME" = falkordb-dev ]; then
    echo "Started in the background. Stop with the whole environment, saved first: dev-env/dev-env stop (repo root)"
  else
    echo "Started in the background. Stop with: docker exec ${FALKORDB_CONTAINER_NAME} redis-cli SHUTDOWN SAVE"
  fi
}

# Without a log folder (tests, throwaways, dry runs): the plain command, nothing kept.
if [ -z "$FALKORDB_LOG_DIR" ]; then
  if [ "$DETACH" -eq 1 ]; then mode=-d; else mode=-it; fi
  docker run \
    --name "${FALKORDB_CONTAINER_NAME}" \
    "${PUBLISH[@]}" \
    -e FALKORDB_ARGS="${FALKORDB_ARGS}" \
    -v "${FALKORDB_VOLUME}":/var/lib/falkordb/data \
    --rm "$mode" "${FALKORDB_IMAGE}"
  if [ "$DETACH" -eq 1 ]; then started_note; fi
  exit 0
fi

# ── With a log folder: the main database's own settings ───────────────────────
# Containers are only ever removed by id and never with --force: one that somebody started
# meanwhile is left alone. 125 is also what `docker run` exits with when it cannot start one.
SAVE_RULE="--save 300 1 60 10000"  # after 5 minutes with any change; the second pair is Redis's own

fail() { echo "start_falkordb.sh: $1" >&2; exit 125; }

# "<StartedAt> <FinishedAt> <exit code> <volume>:<mount point>... <address>:<port of 6379>..."
describe() {
  docker inspect --type container --format '{{.State.StartedAt}} {{.State.FinishedAt}} {{.State.ExitCode}}{{range .Mounts}} {{or .Name .Source}}:{{.Destination}}{{end}}{{range index .NetworkSettings.Ports "6379/tcp"}} {{.HostIp}}:{{.HostPort}}{{end}}' "$1"
}

refuse_running() {  # $1 id, $2 state, $3 name
  if [ "$2" = paused ]; then
    fail "container '$3' ($1) uses the volume $FALKORDB_VOLUME and is paused. Continue it with: docker unpause $1"
  fi
  if [ "$3" = "$FALKORDB_CONTAINER_NAME" ]; then
    case "$(describe "$1" 2>/dev/null || true) " in
      *" $FALKORDB_VOLUME:/var/lib/falkordb/data "*:"$FALKORDB_PORT "*) fail "'$3' is already running or starting ($1)" ;;
    esac
  fi
  fail "container '$3' ($1) is running on the volume $FALKORDB_VOLUME; two databases would damage it. Stop it, which saves first, then start again: docker stop -t 120 $1"
}

keep_log() {  # $1 id, $2 its end, $3 its exit code; prints the file
  (
    umask 077
    mkdir -p -- "$FALKORDB_LOG_DIR" || exit 1
    tmp="$(mktemp "$FALKORDB_LOG_DIR/.unfinished.XXXXXX")" || exit 1  # mode 0600
    trap 'rm -f -- "$tmp"' EXIT
    docker logs "$1" >"$tmp" 2>&1 || exit 1
    file="$FALKORDB_LOG_DIR/${2//:/}-${1:0:12}-$3.log"
    mv -f -- "$tmp" "$file" || exit 1
    printf '%s\n' "$file"
  )
}

drop_old_logs() {  # the 5 newest of failed ends and the last with exit code 0 stay
  local LC_ALL=C f failed=() ok=()
  for f in "$FALKORDB_LOG_DIR"/????-??-??T??????*Z-????????????-*.log; do
    case "$f" in *-0.log) ok+=("$f") ;; *) failed+=("$f") ;; esac
  done
  while [ "${#failed[@]}" -gt 5 ]; do rm -f -- "${failed[0]}" || true; failed=("${failed[@]:1}"); done
  while [ "${#ok[@]}" -gt 1 ]; do rm -f -- "${ok[0]}" || true; ok=("${ok[@]:1}"); done
}

# Refuses while a container runs on the volume, and frees the name. A container that never ran may
# be another start in progress: it gets 15 s.
clear_the_way() {
  local tries=0 logged= all id state name began ended code mounts file error=
  while :; do
    all="$(docker ps -a --no-trunc --filter "volume=$FALKORDB_VOLUME" --format '{{.ID}} {{.State}} {{.Names}}')" \
      || fail "Docker cannot say whether a container runs on the volume $FALKORDB_VOLUME; nothing was started"
    while read -r id state name; do
      case "$state" in running|paused|restarting) refuse_running "$id" "$state" "$name" ;; esac
    done <<<"$all"
    id="$(awk -v n="$FALKORDB_CONTAINER_NAME" '$3 == n { print $1 }' <<<"$all")"
    [ -n "$id" ] || return 0
    [ "$tries" -lt 20 ] || fail "container '$FALKORDB_CONTAINER_NAME' ($id) could not be removed: ${error:-it is still there}"
    tries=$((tries + 1))
    if read -r began ended code mounts < <(describe "$id" 2>/dev/null); then
      # Another mount point: not ours. `docker create` then names it as holding the name.
      case " $mounts " in *" $FALKORDB_VOLUME:/var/lib/falkordb/data "*) ;; *) return 0 ;; esac
      if [[ "$began" == 0001-* ]]; then
        if [ "$tries" -le 15 ]; then sleep 1; continue; fi
      elif [ "$logged" != "$id" ]; then
        logged="$id"
        if file="$(keep_log "$id" "$ended" "$code")"; then
          if [ "$code" = 0 ]; then
            echo "start_falkordb.sh: log of the last run: $file" >&2
          else
            echo "start_falkordb.sh: the last run ended at $ended with exit code $code; writes since its last save may be missing. Its log: $file" >&2
          fi
          drop_old_logs
        else
          echo "start_falkordb.sh: the log of the run that ended at $ended with exit code $code ($id) could not be kept in $FALKORDB_LOG_DIR and is lost; starting anyway" >&2
        fi
      fi
      if error="$(docker rm "$id" 2>&1)"; then continue; fi
    fi
    sleep 1
  done
}

clear_the_way
if [ "$DETACH" -eq 1 ]; then tty=() attach=(); else tty=(-it) attach=(-ai); fi
new="$(docker create \
  --name "${FALKORDB_CONTAINER_NAME}" \
  "${PUBLISH[@]}" \
  -e FALKORDB_ARGS="${FALKORDB_ARGS}" \
  -e REDIS_ARGS="${SAVE_RULE}" \
  -v "${FALKORDB_VOLUME}":/var/lib/falkordb/data \
  --log-opt max-size=5m --log-opt max-file=2 \
  "${tty[@]}" "${FALKORDB_IMAGE}")" || exit 125
rc=0
docker start "${attach[@]}" "$new" || rc=$?
if [ "$rc" -ne 0 ]; then
  case "$(describe "$new" 2>/dev/null || true)" in
    0001-*) docker rm "$new" >/dev/null 2>&1 || true; exit 125 ;;  # it never ran
  esac
  exit "$rc"
fi
if [ "$DETACH" -eq 1 ]; then started_note; fi
