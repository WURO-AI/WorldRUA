#!/usr/bin/env bash
# Start the optional SAM2 segmentation server if it is configured (RSR_SAM2_PYTHON, SAM2_CHECKPOINTS) and not running.
. "$(dirname "$0")/_env.sh"
PORT=${RSR_SAM2_PORT:-7711}
[ -z "${RSR_SAM2_PYTHON:-}" ] && { echo "sam2: not configured (optional)"; exit 0; }
(exec 3<>/dev/tcp/127.0.0.1/$PORT) 2>/dev/null && { echo "sam2 server already running on $PORT"; exit 0; }
mkdir -p "$R/.cache/logs"
# one start at a time: episodes launched together must not each load their own copy of the model
exec 9>"$R/.cache/logs/sam2.lock"; flock 9
(exec 3<>/dev/tcp/127.0.0.1/$PORT) 2>/dev/null && { echo "sam2 server already running on $PORT"; exit 0; }
pgrep -f "server.py.*--port $PORT( |$)" >/dev/null && { echo "sam2 server is starting on $PORT"; exit 0; }
( cd "$R/services/sam2"; [ -n "${RSR_SAM2_SETUP:-}" ] && . "$RSR_SAM2_SETUP"; nohup "$RSR_SAM2_PYTHON" server.py --model ${RSR_SAM2_MODEL:-base_plus} --port "$PORT" > "$R/.cache/logs/sam2_server.log" 2>&1 < /dev/null 9>&- & )
[ "${1:-}" = "--no-wait" ] && { echo "sam2 server launched"; exit 0; }
for i in $(seq 1 90); do (exec 3<>/dev/tcp/127.0.0.1/$PORT) 2>/dev/null && { echo "sam2 server ready on $PORT"; exit 0; }; sleep 1; done
echo "sam2 server did not come up (the harness runs without it)"; tail -5 "$R/.cache/logs/sam2_server.log"; exit 0
