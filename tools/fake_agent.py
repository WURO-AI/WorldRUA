#!/usr/bin/env python3
"""A stand-in for the agent, to check the whole chain without a model (no API key, no cost): the runner starts the
harness on a real episode, this script plays the agent in the episode's folder, the runner records the result.

    RSR_AGENT_CLI=$PWD/tools/fake_agent.py python runner/run_episode.py --bench robotwin --task open_microwave \\
        --seed 100000 --instruction "smoke" --criteria off --time-limit 300 --debug --out /tmp/rsr_smoke

(`tools/smoke.sh` does this for each platform and checks what came out.) The episode is not expected to succeed:
what is checked is that every part answers.

It accepts (and ignores) the agent CLI's arguments, runs in the episode's workspace like the agent would:
`./rsr look`, `./rsr info`, then optionally names entities (RSR_FAKE_DESCRIBE="e1:mic,e2:rack") and runs a fixed
program (RSR_FAKE_PROGRAM=/path/to/program.py, with --commit), then `./rsr done`, and prints a final result line in
the agent CLI's stream-json format.

With --scene (scene memory), the runner calls it once more after the task, to update NOTEBOOK.md: it then adds one
line to the notebook and stops, without touching the robot.
"""
import json, os, shutil, subprocess, sys


def rsr(*args):
    p = subprocess.run(["./rsr", *args], capture_output=True, text=True)
    print(json.dumps({"type": "fake", "cmd": args, "out": p.stdout[-2000:]}), flush=True)
    return p.stdout


print(json.dumps({"type": "system", "subtype": "init", "session_id": f"fake-{os.getpid()}"}), flush=True)
if any("The task is over" in arg for arg in sys.argv[1:]):      # the notebook turn after a task (runner --scene)
    if os.path.exists("NOTEBOOK.md"):
        with open("NOTEBOOK.md", "a") as f:
            f.write(f"- (stand-in agent) a task in this scene ended; resumed: {'--resume' in sys.argv}\n")
    print(json.dumps({"type": "result", "subtype": "success", "num_turns": 0, "total_cost_usd": 0,
                      "result": "notebook updated"}), flush=True)
    sys.exit(0)
rsr("look")
rsr("info")
for pair in filter(None, os.environ.get("RSR_FAKE_DESCRIBE", "").split(",")):
    ent, name = pair.split(":")
    rsr("describe", ent, "--name", name)
prog = os.environ.get("RSR_FAKE_PROGRAM")
if prog:
    shutil.copy(prog, "programs/fake.py")
    rsr("run", "programs/fake.py", "--commit")
out = rsr("done")
ok = '"success": true' in out
clock = out.split('"elapsed_s": ')[1].split(",")[0] if '"elapsed_s": ' in out else "none"
print(json.dumps({"type": "result", "subtype": "success", "num_turns": 0, "total_cost_usd": 0,
                  "result": f"fake agent done\nRESULT: success={'true' if ok else 'false'} clock={clock}"}), flush=True)
