"""Scene memory, the runner's part: one episode at a time per scene, and the agent's notebook.

The scene's world model is the harness's to read and write (harness.py, store.py). Besides it, the runner keeps the
notebook in the scene:
- the agent reads it (NOTEBOOK.md in its folder) before it acts;
- once the task is over and the robot released, the agent updates it, off the task clock;
- the scene keeps the new notebook if it changed and is not too long, with a copy in its history.

Uses the standard library only, so the runner imports it without the harness's dependencies.
"""
from __future__ import annotations

import hashlib
import json
import os
import shlex
import signal
import subprocess
import time

PROMPT = (
    "\nThis scene has a memory of earlier tasks. The robot's model of the scene starts from the one the last task "
    "here ended with: entities marked `memory: not seen yet` carry a raised sigma until a look sees them again, and "
    "your looks report what they find of the rest (confirmed, moved and re-posed, measured again, gone). "
    "`NOTEBOOK.md` in this folder holds what agents of earlier tasks in this scene wrote down; read it before you "
    "start. It is advice from earlier tasks, not part of this task.\n")
NOTEBOOK_PROMPT = (
    "The task is over ({outcome}). The robot is no longer connected: do not run ./rsr. Update NOTEBOOK.md in this "
    "folder for the agents of later tasks in this same scene. They read it before they act and are judged on the "
    "task clock, so what helps them most is the quickest reliable way to work with what is here: the measurements "
    "they need not repeat, the motions and grips that worked at once, and what turned out slow or unnecessary, as "
    "well as what failed and why. Keep what is still right about this robot, its gripper, the cameras and the "
    "fixtures, correct what turned out wrong, and merge rather than append; keep the whole file under 40 lines. "
    "Write nothing about this task's goal. Then reply with one line saying what you changed.")
NOTEBOOK_EMPTY = "# Notebook of this scene\n\nNothing written yet: no earlier task in this scene has finished.\n"
NOTEBOOK_S = 300               # wall seconds the agent has for its notebook once the task is over
NOTEBOOK_MAX_BYTES = 16000     # a notebook longer than this is not kept (the previous one stays)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def agent_session(transcript):
    """The agent CLI's session id from its transcript (Claude Code: session_id, Codex: thread_id), or None."""
    sid = None
    try:
        with open(transcript) as f:
            for line in f:
                try:
                    m = json.loads(line)
                except ValueError:
                    continue
                if isinstance(m, dict):
                    sid = m.get("session_id") or m.get("thread_id") or sid
    except OSError:
        pass
    return sid


class SceneRun:
    """One episode's use of a scene directory, on the runner's side.

    `record` is what result.json keeps of it (its `scene`): the directory, the digest of the notebook the agent got,
    what the harness started from, what scene_save kept, and the notebook turn."""
    PROMPT = PROMPT        # the paragraph the agent's prompt gets

    def __init__(self, scene_dir):
        self.dir = os.path.abspath(os.path.expanduser(scene_dir))
        self.record = {"dir": self.dir}
        self.lock_file = None

    def lock(self):
        """One episode at a time per scene, through an exclusively locked file in it. Returns True when this episode
        now holds the scene, which lasts while this process lives or until release(). Returns False when another
        episode holds it."""
        import fcntl
        os.makedirs(self.dir, exist_ok=True)
        f = open(os.path.join(self.dir, ".lock"), "a+")
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            f.close()
            return False
        f.seek(0)
        f.truncate()
        f.write(f"{os.getpid()} {time.strftime('%F %T')}\n")
        f.flush()
        self.lock_file = f
        return True

    def release(self):
        if self.lock_file is not None:
            self.lock_file.close()
            self.lock_file = None

    def notebook_in(self, workspace):
        """The scene's notebook into the agent's folder as NOTEBOOK.md; returns the digest of what it got."""
        src = os.path.join(self.dir, "notebook.md")
        text = open(src).read() if os.path.exists(src) else NOTEBOOK_EMPTY
        with open(os.path.join(workspace, "NOTEBOOK.md"), "w") as f:
            f.write(text)
        self.record["notebook_before"] = digest(text)
        return self.record["notebook_before"]

    def harness_args(self):
        """For the harness's start script: the scene's world model is read and written there, at this path on the
        robot's machine."""
        return f" --scene {shlex.quote(self.dir)}"

    def started(self, ping):
        """What the harness started from, from its ping: the memory it read, or why it starts empty."""
        self.record["start"] = ping.get("scene")

    def save(self, robot, port):
        """Once the task is over, before the robot stops: the harness keeps the model this task ends with for the next
        task here. It does so through scene_save, a command the agent's token cannot reach."""
        try:
            saved = robot.cli(port, "scene_save", timeout=600)
            self.record["saved"] = {k: v for k, v in saved.items() if not k.startswith("_")}
        except Exception as e:
            self.record["saved"] = {"error": f"scene memory not saved: {e!r}"}

    def notebook_turn(self, workspace, agent_dir, result, *, agent, backend, env, instruction, report=None,
                      label="episode"):
        """Once the task is over and the robot released: the agent updates NOTEBOOK.md and the scene keeps it. This is
        not on the task clock.

        Claude Code resumes its own session, so it remembers the task. Codex sessions are ephemeral, so a new session
        of the same agent gets the task, the outcome and its own last report instead. `agent(prompt)` gives the agent
        CLI's argv for a prompt; `result` is the episode's result.

        Returns what happened and keeps it in record["notebook"]. `cost_usd` is the turn's own cost: a resumed Claude
        Code session reports its whole cost, task included, so the task's cost is taken off it."""
        outcome = ("the benchmark's check held: the task succeeded" if result.get("success") else
                   "its time ran out before it was done" if result.get("timed_out") else "it was not done")
        task_cost = result.get("agent_cost_usd")
        sid = agent_session(os.path.join(agent_dir, "transcript.jsonl")) if backend == "cc" else None
        prompt = NOTEBOOK_PROMPT.format(outcome=outcome)
        if sid:
            argv, how = agent(prompt) + ["--resume", sid], "resumed"
        else:
            prompt += (f"\n\nThe task was: {instruction}\nYour last report on it:\n{(report or '(none)')[-3000:]}\n"
                       "Read NOTEBOOK.md first.")
            argv, how = agent(prompt), "new session"
        out = {"how": how, "before": self.record.get("notebook_before")}
        t0 = time.time()
        with open(os.path.join(agent_dir, "notebook_transcript.jsonl"), "w") as tr, \
                open(os.path.join(agent_dir, "notebook_stderr.log"), "w") as er:
            p = subprocess.Popen(argv, cwd=workspace, stdout=tr, stderr=er, stdin=subprocess.DEVNULL, env=env,
                                 start_new_session=True)
            try:
                p.wait(timeout=NOTEBOOK_S)
            except subprocess.TimeoutExpired:
                out["timed_out"] = True
                os.killpg(p.pid, signal.SIGINT)
                try:
                    p.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
        out.update(wall_s=round(time.time() - t0, 1), exit=p.returncode)
        try:
            with open(os.path.join(agent_dir, "notebook_transcript.jsonl")) as f:
                for line in f:
                    try:
                        m = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(m, dict) and m.get("type") == "result":
                        out["cost_usd"] = m.get("total_cost_usd")
        except OSError:
            pass
        if how == "resumed" and isinstance(out.get("cost_usd"), (int, float)) and isinstance(task_cost, (int, float)):
            out["session_cost_usd"] = out["cost_usd"]
            out["cost_usd"] = round(max(0.0, out["cost_usd"] - task_cost), 6)
        path = os.path.join(workspace, "NOTEBOOK.md")
        text = open(path).read() if os.path.exists(path) else None
        if text is None or not text.strip():
            out.update(kept=False, why="NOTEBOOK.md is missing or empty: the previous notebook stays")
        elif len(text.encode()) > NOTEBOOK_MAX_BYTES:
            out.update(kept=False, why=f"NOTEBOOK.md has {len(text.encode())} bytes, more than {NOTEBOOK_MAX_BYTES}: "
                                       f"the previous notebook stays")
        elif digest(text) == out["before"]:
            out.update(kept=False, why="unchanged")
        else:
            tmp = os.path.join(self.dir, f".notebook.{os.getpid()}.tmp")
            with open(tmp, "w") as f:
                f.write(text)
            os.replace(tmp, os.path.join(self.dir, "notebook.md"))
            history = os.path.join(self.dir, "notebooks")
            os.makedirs(history, exist_ok=True)
            name = f"{time.strftime('%Y%m%d_%H%M%S')}_{label}.md"
            with open(os.path.join(history, name), "w") as f:
                f.write(text)
            out.update(kept=True, after=digest(text), bytes=len(text.encode()), history=name)
        self.record["notebook"] = out
        return out
