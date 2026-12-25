#!/bin/bash -p
# ccg-broker.sh start|stop|restart|status: the one fixed way to run ccg's egress broker, for the owner, for agents and for
# the environment's start command (docs/plans/simple-hosted-key.md §3.6). It takes the verb and nothing else.
#
# Output: one line of name=value fields; a second line when something is to be done. Exit codes: 0 done or running,
# 3 not running (status), 4 not ready (start, restart), 5 still stopping (stop, restart), 64 wrong use.
#
# Nothing of the caller's environment reaches the program: `-p` above ignores BASH_ENV and exported functions, and
# `exec -c` starts Python with an empty environment. The work is done by cpg/ccg/broker/control.py.

case "$#:${1-}" in
  1:start | 1:restart) failed=4 state=not-ready ;;
  1:stop) failed=5 state=not-stopped ;;
  1:status) failed=3 state=not-running ;;
  *)
    echo "usage: ccg-broker.sh start|stop|restart|status" >&2
    exit 64
    ;;
esac

script=$(/usr/bin/readlink -e -- "${BASH_SOURCE[0]}")
cpg=${script%/infra/ccg-broker.sh}
python=$cpg/.venv/bin/python
if [[ $script != */infra/ccg-broker.sh || ! -x $python ]]; then
  echo "state=$state socket=- hosted=- reason=no-python open=- cut=- settings=- guard=-"
  echo "the Python environment cpg/.venv is missing: set it up as cpg/README.md says, then run \`cpg/infra/ccg-broker.sh $1\` again"
  exit "$failed"
fi
exec -c "$python" -I "$cpg/ccg/broker/control.py" "$1"
