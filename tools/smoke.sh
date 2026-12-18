#!/usr/bin/env bash
# One real episode with a stand-in for the agent: the whole chain without a model (no API key, no cost).
# The runner starts the harness on the episode, tools/fake_agent.py plays the agent in the episode's folder
# (look, info, a short program that moves each arm a little, done), and this script checks what came out.
#
#   tools/smoke.sh robotwin [task] [seed]       default: open_microwave 100000
#   tools/smoke.sh libero   [task] [seed]       default: libero_10.0 0
#
# Needs the platform installed (python -m rsr.selfcheck --platform <p>) and room on a GPU. The episode is not
# expected to succeed; the check is that every part answers. Settings: RSR_SMOKE_OUT (where the episode goes;
# default a new directory under /tmp), RSR_SMOKE_PORT (default 5790), RSR_SMOKE_PYTHON (runs the runner; python3).
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd -P)
P=${1:?usage: tools/smoke.sh robotwin|libero [task] [seed]}
case $P in
  robotwin) TASK=${2:-open_microwave}; SEED=${3:-100000}; LIMIT=300;;
  libero)   TASK=${2:-libero_10.0};    SEED=${3:-0};      LIMIT=300;;
  *) echo "unknown platform: $P (robotwin or libero)"; exit 2;;
esac
BASE=${RSR_SMOKE_OUT:-$(mktemp -d /tmp/rsr_smoke_XXXXXX)}
OUT=$BASE/episode
PORT=${RSR_SMOKE_PORT:-5790}
PY=${RSR_SMOKE_PYTHON:-python3}
if [ -e "$OUT/result.json" ]; then      # the runner would skip a finished episode, and the checks would pass on the old one
  echo "[smoke] $OUT already holds a finished episode: give another RSR_SMOKE_OUT"; exit 2
fi
export RSR_AGENT_CLI="$R/tools/fake_agent.py" RSR_FAKE_PROGRAM="$R/tools/smoke_program.py"
echo "[smoke] $P $TASK seed $SEED on port $PORT -> $OUT"
"$PY" "$R/runner/run_episode.py" --bench "$P" --task "$TASK" --seed "$SEED" --instruction "smoke test" \
    --criteria off --time-limit "$LIMIT" --port "$PORT" --debug --out "$OUT" || true
"$PY" - "$OUT" <<'CHECK'
import json, os, sys
E = sys.argv[1]
bad = []
def need(ok, what):
    print(("[ok  ] " if ok else "[FAIL] ") + what)
    if not ok:
        bad.append(what)
rp = os.path.join(E, "result.json")
need(os.path.exists(rp), "result.json was written")
r = json.load(open(rp)) if os.path.exists(rp) else {}
need("error" not in r, "the episode ran" + (f" (error: {r.get('error')})" if "error" in r else ""))
print(f"       harness {r.get('harness')}, platform {r.get('platform')}, boot {r.get('boot_s')} s, commands {r.get('commands')}")
tr = os.path.join(E, "agent", "transcript.jsonl")
fake = os.path.exists(tr) and '"type": "fake"' in open(tr, errors="replace").read()
need(fake, "the stand-in played the agent" + ("" if fake else " (another agent CLI ran, or none: was RSR_AGENT_CLI "
     "set again after this script, e.g. by a Python wrapper that loads an environment file?)"))
tl = os.path.join(E, "robot", "timeline.jsonl")
rows = [json.loads(l) for l in open(tl)] if os.path.exists(tl) else []
by = {}
for x in rows:
    by.setdefault(x.get("cmd"), []).append(x)
need(any(x.get("ok") for x in by.get("look", [])), "look answered")
need(any(x.get("ok") for x in by.get("info", [])), "info answered")
runs = by.get("run", [])
need(bool(runs) and all(x.get("ok") for x in runs), "the program was rehearsed" +
     (f" (verdict {runs[-1].get('verdict')}, {runs[-1].get('ran_steps')} steps run for real)" if runs else ""))
need(any(x.get("ok") for x in by.get("done", [])), "the judge answered")
log = os.path.join(E, "robot", "daemon.log")
text = open(log, errors="replace").read() if os.path.exists(log) else ""
need(bool(text) and "Traceback" not in text, "the daemon's log has no traceback")
need(os.path.exists(os.path.join(E, "robot", "video.mp4")), "the episode's video was written")
print("\nsmoke passed" if not bad else f"\nsmoke FAILED: {len(bad)} check(s); the episode is in {E}")
sys.exit(1 if bad else 0)
CHECK
