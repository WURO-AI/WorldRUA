#!/usr/bin/env bash
# Start (or restart) the harness daemon for one episode.
#   bin/rsrd_start.sh <task> <seed> [port] [daemon args: --time-limit S --debug --platform NAME ...]
# Prints the daemon's "ready" line (with its run directory) once it can take commands.
set -euo pipefail
. "$(dirname "$0")/_env.sh"
TASK=${1:?task}; SEED=${2:-0}; PORT=${3:-5757}; shift $(( $# < 3 ? $# : 3 ))
pkill -f "rsr.daemon.*--port $PORT( |$)" 2>/dev/null || true
sleep 1
RUNS=${RSR_RUNS:-$R/runs}
RUN=${RSR_RUN_DIR:-$RUNS/${TASK}_s${SEED}_$(date +%m%d_%H%M%S)_p$PORT}
mkdir -p "$RUN"
if [ -n "${RSR_ENV_SETUP:-}" ]; then set +u; . "$RSR_ENV_SETUP"; set -u; fi
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
# Follow the daemon's platform selection without consuming any of its arguments.
platform=${RSR_PLATFORM:-robotwin}
previous=
for arg in "$@"; do
  if [[ "$previous" == --platform ]]; then
    platform=$arg
  elif [[ "$arg" == --platform=* ]]; then
    platform=${arg#--platform=}
  fi
  previous=$arg
done
if [[ "$platform" == robotwin ]]; then
  cd "${ROBOTWIN_ROOT:-$R}"
else
  cd "$R"
fi
PYTHONPATH="$R${PYTHONPATH:+:$PYTHONPATH}" nohup "${RSR_PYTHON:-python3}" -m rsr.daemon --task "$TASK" --seed "$SEED" --port "$PORT" --run "$RUN" "$@" > "$RUN/daemon.log" 2>&1 < /dev/null &
for i in $(seq 1 300); do
  if grep -q "\[rsrd\] ready" "$RUN/daemon.log" 2>/dev/null; then grep "\[rsrd\] ready" "$RUN/daemon.log"; mkdir -p "$RUNS"; echo "$RUN" > "$RUNS/.current_$PORT"; exit 0; fi
  if ! pgrep -f "rsr.daemon.*--port $PORT( |$)" >/dev/null; then echo "daemon died:"; tail -20 "$RUN/daemon.log"; exit 1; fi
  sleep 1
done
echo "timeout waiting for daemon"; tail -20 "$RUN/daemon.log"; exit 1
