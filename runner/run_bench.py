#!/usr/bin/env python3
"""Run a list of episodes and summarise them.

    python runner/run_bench.py --bench robotwin --episodes episodes.jsonl --parallel 2 [--debug]

The episode list is the evaluator's: a JSON list, or one JSON object per line, of
    {"task": "hanging_mug", "seed": 100000, "instruction": "...", "config": "demo_clean"}   (config optional)
with the benchmark's official seeds and the instruction its evaluation gives for each.

Each episode runs through run_episode.py in its own directory and on its own port. Episodes that already have a
result.json are skipped, so an interrupted run continues where it stopped. summary.json and summary.csv in the
output directory give per-task success rates and times. Incomplete batches return a nonzero exit code.
The summary includes every scheduled episode and withholds success rates for incomplete groups.

With --scene DIR the episodes are a session in one scene: they run one after another, in the order of the list, and
each starts from the world model and the notebook the one before it left in DIR (docs/GUIDE.md, Scene memory).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import os
import subprocess
import sys
import threading

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "runner"))
from run_episode import BENCHES, load_env  # noqa: E402


def read_episodes(path):
    text = open(path).read().strip()
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(l) for l in text.splitlines() if l.strip()]


RESULT_FIELDS = ("success", "success_at_clock_s", "elapsed_s", "timed_out", "agent_turns", "agent_cost_usd", "error")
ROW_FIELDS = ("task", "config", "seed", *RESULT_FIELDS, "status", "cached", "runner_exit_code")


def episode_row(job, *, cached=False, exit_code=None, launch_error=None):
    """Read a result only after the runner exits or the episode is skipped."""
    row = dict.fromkeys(ROW_FIELDS)
    row.update(task=job["task"], config=job["config"], seed=job["seed"],
               status="pending", cached=cached, runner_exit_code=exit_code)
    if launch_error is not None:
        row.update(status="missing", error=launch_error)
        return row
    if not cached and exit_code is None:
        return row
    try:
        with open(os.path.join(job["dir"], "result.json")) as f:
            result = json.load(f)
        if not isinstance(result, dict) or not isinstance(result.get("success"), bool):
            raise ValueError("result.json lacks a boolean success field")
        clock = result.get("success_at_clock_s")
        if clock is not None and not isinstance(clock, (int, float)):
            raise ValueError("invalid success_at_clock_s")
    except FileNotFoundError:
        row.update(status="missing", error="result.json was not written")
    except (OSError, ValueError) as exc:
        row.update(status="invalid", error=f"Cannot read result.json: {exc}")
    else:
        row.update({key: result[key] for key in RESULT_FIELDS if key in result})
        row["status"] = "runner_error" if exit_code or row["error"] else "completed"
        if exit_code and not row["error"]:
            row["error"] = f"Episode runner exited with code {exit_code}"
    return row


def counts(rows):
    completed = [r for r in rows if r["status"] == "completed"]
    n = len(completed)
    successes = sum(r["success"] for r in completed)
    complete = n == len(rows)
    return {"scheduled": len(rows), "episodes": n, "completed": n, "complete": complete,
            "pending": sum(r["status"] == "pending" for r in rows),
            "missing": sum(r["status"] == "missing" for r in rows),
            "invalid": sum(r["status"] == "invalid" for r in rows),
            "runner_errors": sum(r["status"] == "runner_error" for r in rows),
            "success": successes, "failed": n - successes,
            "success_rate": round(successes / n, 3) if complete and n else None}


def summarise(root, rows):
    per = {}
    for row in rows:
        per.setdefault(row["task"], []).append(row)
    summary = {}
    for task, group in sorted(per.items()):
        c = sorted(r["success_at_clock_s"] for r in group if r["status"] == "completed"
                   and r["success"] and r["success_at_clock_s"] is not None)
        summary[task] = counts(group)
        summary[task]["median_clock_s_of_successes"] = c[len(c) // 2] if c else None
    summary["_all"] = counts(rows)
    with open(os.path.join(root, "summary.json"), "w") as f:
        json.dump({"tasks": summary, "episodes": rows}, f, indent=1)
    with open(os.path.join(root, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ROW_FIELDS)
        w.writeheader()
        w.writerows(rows)
    return summary


def main():
    load_env()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", default="robotwin", choices=sorted(BENCHES))
    ap.add_argument("--episodes", required=True, help="the evaluator's episode list (see above)")
    ap.add_argument("--config", default=None, help="default configuration (RoboTwin: RSR_ROBOTWIN_CONFIG or demo_clean)")
    ap.add_argument("--parallel", type=int, default=1, help="episodes at once (each needs about 7 GB of GPU memory)")
    ap.add_argument("--port-base", type=int, default=5801)
    ap.add_argument("--time-limit", default=os.environ.get("RSR_TIME_LIMIT", "900"), help="seconds, or 'auto' (the platform's)")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--out", default=None)
    # the agent of every episode: passed on to run_episode.py only when given, so its own defaults stay in one place
    ap.add_argument("--model", default=None, help="the agent's model (default: run_episode.py's, RSR_AGENT_MODEL)")
    ap.add_argument("--effort", default=None, help="the agent's reasoning effort (default: run_episode.py's)")
    ap.add_argument("--agent-backend", default=None, choices=("cc", "codex"),
                    help="Claude Code (cc, the default) or the Codex CLI")
    ap.add_argument("--criteria", default=None, choices=("on", "off"),
                    help="include benchmark success criteria in each prompt (default off, see RSR_CRITERIA)")
    ap.add_argument("--scene", default=None, help="scene memory shared by the episodes, which then run one after "
                    "another in the order of the list (run_episode.py --scene)")
    a = ap.parse_args()
    if a.scene and a.parallel != 1:
        print(f"--scene: the episodes of a scene run one after another (--parallel {a.parallel} ignored)", flush=True)
        a.parallel = 1

    eps = read_episodes(a.episodes)
    root = os.path.abspath(a.out or os.path.join(os.environ.get("RSR_RUNS", os.path.join(REPO, "runs")), a.bench))
    os.makedirs(root, exist_ok=True)
    if a.config is None:
        a.config = os.environ.get("RSR_ROBOTWIN_CONFIG", "demo_clean") if a.bench == "robotwin" else BENCHES[a.bench]["config"]
    jobs = [dict(e, config=e.get("config", a.config),
                 dir=os.path.join(root, e.get("config", a.config), e["task"], f"seed{e['seed']}")) for e in eps]
    free_ports = list(range(a.port_base, a.port_base + max(1, a.parallel)))
    lock = threading.Lock()

    rows = [episode_row(job, cached=os.path.exists(os.path.join(job["dir"], "result.json"))) for job in jobs]
    summarise(root, rows)

    def run(index):
        job = jobs[index]
        if rows[index]["cached"]:
            return
        if os.path.exists(os.path.join(job["dir"], "result.json")):
            with lock:
                rows[index] = episode_row(job, cached=True)
            return
        with lock:
            port = free_ports.pop()
        try:
            cmd = [sys.executable, os.path.join(REPO, "runner", "run_episode.py"), "--bench", a.bench, "--task", job["task"],
                   "--seed", str(job["seed"]), "--instruction", job["instruction"], "--config", job["config"],
                   "--port", str(port), "--time-limit", str(a.time_limit), "--out", job["dir"]] + (["--debug"] if a.debug else [])
            for flag, value in (("--model", a.model), ("--effort", a.effort), ("--agent-backend", a.agent_backend),
                                ("--criteria", a.criteria), ("--scene", a.scene)):
                if value is not None:
                    cmd += [flag, value]
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
            except OSError as exc:
                message = f"Could not start episode: {exc}"
                row = episode_row(job, launch_error=message)
            else:
                row = episode_row(job, exit_code=r.returncode)
                message = (r.stdout.strip().splitlines() or [r.stderr.strip()[-300:]])[-1]
            print(f"[{job['task']} seed {job['seed']}] {message}", flush=True)
        finally:
            with lock:
                free_ports.append(port)
        with lock:
            rows[index] = row
            summarise(root, rows)

    with cf.ThreadPoolExecutor(max_workers=max(1, a.parallel)) as ex:
        list(ex.map(run, range(len(jobs))))
    s = summarise(root, rows)
    print(json.dumps(s, indent=1))
    print(f"summary: {os.path.join(root, 'summary.json')}")
    if not s["_all"]["complete"]:
        print("Incomplete batch. Check episode statuses in summary.json.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
