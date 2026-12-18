#!/usr/bin/env bash
# Start the optional GraspGen proposal server if it is configured (RSR_GRASPGEN_PYTHON, GRASPGEN_MODELS) and not running.
. "$(dirname "$0")/_env.sh"
PORT=${RSR_GRASPGEN_PORT:-5601}
[ -z "${RSR_GRASPGEN_PYTHON:-}" ] && { echo "graspgen: not configured (optional)"; exit 0; }
(exec 3<>/dev/tcp/127.0.0.1/$PORT) 2>/dev/null && { echo "graspgen server already running on $PORT"; exit 0; }
mkdir -p "$R/.cache/logs"
# one start at a time: episodes launched together must not each load their own copy of the model
exec 9>"$R/.cache/logs/graspgen.lock"; flock 9
(exec 3<>/dev/tcp/127.0.0.1/$PORT) 2>/dev/null && { echo "graspgen server already running on $PORT"; exit 0; }
pgrep -f "server.py.*--port $PORT( |$)" >/dev/null && { echo "graspgen server is starting on $PORT"; exit 0; }
( cd "$R/services/graspgen"; [ -n "${RSR_GRASPGEN_SETUP:-}" ] && . "$RSR_GRASPGEN_SETUP"; nohup "$RSR_GRASPGEN_PYTHON" server.py --port "$PORT" --preload franka_panda > "$R/.cache/logs/graspgen_server.log" 2>&1 < /dev/null 9>&- & )
[ "${1:-}" = "--no-wait" ] && { echo "graspgen server launched"; exit 0; }
for i in $(seq 1 90); do (exec 3<>/dev/tcp/127.0.0.1/$PORT) 2>/dev/null && { echo "graspgen server ready on $PORT"; exit 0; }; sleep 1; done
echo "graspgen server did not come up (the harness runs without it)"; tail -5 "$R/.cache/logs/graspgen_server.log"; exit 0
