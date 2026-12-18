#!/usr/bin/env python3
"""Run one benchmark episode end to end: start the harness on the episode, let an agent do the task, record the result.

    python runner/run_episode.py --bench robotwin --task hanging_mug --seed 100000 \\
        --instruction "Hang the mug on the rack." [--config demo_clean] [--time-limit 900] [--debug]

The episode (seed, configuration, instruction) is the evaluator's: give the benchmark's official seed and the
instruction its evaluation produces for that seed.

The agent is Claude Code in headless mode (`claude -p`), working in a fresh folder that holds only the robot's
command (`./rsr`), the harness manual (CLAUDE.md) and the platform's memory (PLATFORM.md). It sees the scene only
through `./rsr`. The episode ends when the agent stops, or when the time limit on the task clock has passed (the
harness then refuses further commands), or at the latest after the time limit plus a grace period.

The robot (harness daemon and simulator) runs on this machine by default. With RSR_ROBOT_SSH it runs on another
one: RSR_ROBOT_SSH=host (or "host1,host2" for a jump through host1) and RSR_ROBOT_ROOT=<this repository there>.

Output, in the episode directory (default <runs>/<bench>/<config>/<task>/seed<seed>):
  result.json          outcome: success (the benchmark's own check held within the time limit), the clock at which it
                       first held, elapsed time, timed out, the agent's own report, model, harness version
  robot/video.mp4      the execution
  robot/actions.jsonl  every joint trajectory and gripper command sent to the robot
With --debug, also: robot/twin.mp4, robot/model/, robot/timings.jsonl, robot/run.rrd, robot/replies.jsonl,
robot/program_*.py, agent/transcript.jsonl (the agent's full session) and workspace/ (its programs and images).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from rsr.base.env import load_env as load_local_env  # noqa: E402
from rsr.cli import call  # noqa: E402  (stdlib only)

BENCHES = {
    # bench: platform backend, platform memory notebook, start script, daemon process (for pkill), default task
    # configuration, boot timeout (s), wall_factor: the agent's wall-time cap is time_limit * wall_factor + grace
    # (a simulator slower than real time spends wall time the task clock does not count)
    "robotwin": dict(platform="robotwin", memory="robotwin2_aloha-agilex", start="rsrd_start.sh", proc="rsr.daemon",
                     config="demo_clean", boot_s=900, wall_factor=1.0),
    "libero": dict(platform="libero", memory="libero_panda", start="rsrd_start.sh", proc="rsr.daemon",
                   config="libero_10_swap", boot_s=900, wall_factor=1.0),
}
KEEP = ("video.mp4", "actions.jsonl")          # what an episode keeps without --debug
# Settings forwarded to the robot's start script, including over SSH.
FORWARD = ("RSR_STUDY_VARIANT",)
UNCERTAINTY_ENV = ("RSR_K_CONF", "RSR_SIGMA_ROBOT_MM", "RSR_PEN_MM", "RSR_RANGE_PERCENTILE", "RSR_QUERY_SIGMA")
RELEASED = ".robot_released"     # written in the episode directory once the robot is free again (before the copy home)
EPISODE_MARK = ".rsr_episode"    # written first in every episode directory: what tells one from any other directory


def load_env():
    load_local_env(REPO)


SOURCE_DIRS = ("rsr", "runner", "agent", "bin", "robots", "platform_memory", "services")   # what decides behaviour


def source_fingerprint():
    """Twelve hex digits that name the exact code of this checkout: a hash over every file that decides what an
    episode does. Two results with the same fingerprint were produced by the same harness, with or without git."""
    import hashlib
    h = hashlib.sha256()
    for top in SOURCE_DIRS:
        for d, dirs, files in os.walk(os.path.join(REPO, top)):
            dirs[:] = sorted(x for x in dirs if x != "__pycache__")
            for f in sorted(files):
                if f.endswith(".pyc") or f == ".DS_Store":
                    continue
                p = os.path.join(d, f)
                h.update(os.path.relpath(p, REPO).encode() + b"\0")
                with open(p, "rb") as fh:
                    h.update(fh.read() + b"\0")
    return h.hexdigest()[:12]


def harness_version():
    """Identify the runner by package version and Git revision or source fingerprint."""
    try:
        from rsr import __version__ as version
    except Exception:
        version = "0"
    try:
        rev = subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        top = subprocess.run(["git", "-C", REPO, "rev-parse", "--show-toplevel"], capture_output=True, text=True).stdout.strip()
        if rev and top and os.path.realpath(top) == os.path.realpath(REPO):      # this checkout, not a repository around it
            dirty = subprocess.run(["git", "-C", REPO, "status", "--porcelain", "--untracked-files=no"],
                                   capture_output=True, text=True).stdout.strip()
            return f"{version}+g{rev}" + (".dirty" if dirty else "")
    except Exception:
        pass
    try:
        return f"{version}+src.{source_fingerprint()}"
    except Exception:
        return "unknown"


class Robot:
    """Where the harness daemon runs: here, or on another machine over ssh (RSR_ROBOT_SSH, RSR_ROBOT_ROOT).
    RSR_SSH_MUX=1: this runner's ssh calls share one connection per hop (ssh ControlMaster, private to this runner),
    instead of setting up every hop again for every call (seconds each on a slow link)."""

    def __init__(self):
        hops = [h for h in os.environ.get("RSR_ROBOT_SSH", "").split(",") if h]
        self.hops, self.root = hops, os.environ.get("RSR_ROBOT_ROOT", REPO) if hops else REPO
        self.mux = []
        if hops and os.environ.get("RSR_SSH_MUX", "0") == "1":
            tag = f"rsr{os.getpid()}"           # short: a control socket's path has a length limit
            self.mux = ["-o", "ControlMaster=auto", "-o", f"ControlPath=/tmp/{tag}-%C", "-o", "ControlPersist=120"]

    def _argv(self, command, hops):
        inner = command
        for h in reversed(hops[1:]):
            inner = f"ssh -o BatchMode=yes {' '.join(self.mux)} {h} {shlex.quote(inner)}"
        return ["ssh", "-o", "BatchMode=yes", *self.mux, hops[0], inner]

    def sh(self, command, timeout=None, binary=False, hops=None):
        """Run a shell command where the robot is (or, with hops, on the first of them only)."""
        if not self.hops:
            return subprocess.run(["bash", "-c", command], capture_output=True, text=not binary, timeout=timeout)
        return subprocess.run(self._argv(command, hops or self.hops), capture_output=True, text=not binary,
                              timeout=timeout)

    def cli(self, port, *args, timeout=120):
        if not self.hops:
            return call({"cmd": args[0]}, port=port, timeout=timeout)
        r = self.sh(f"{shlex.quote(self.root)}/bin/rsr_cli.sh {port} " + " ".join(map(shlex.quote, args)), timeout=timeout)
        return json.loads(r.stdout.strip().splitlines()[-1])

    def workspace_files(self, port):
        f = {".port": str(port)}
        if self.hops:
            f.update({".remote": self.hops[0], ".gpu": ",".join(self.hops[1:]), ".root": self.root})
        return f

    def agent_token(self, port):
        """What lets the agent's folder command the harness on this port, with the agent's commands only
        (rsr/base/access.py); read once the harness is up. A robot on another machine needs none here: the agent's
        command reaches it through bin/rsr_cli.sh --as-agent, which derives the token there."""
        if self.hops:
            return ""
        from rsr.base import access
        return access.agent_token(access.operator_token(port))

    def fetch(self, run_dir, dest, names=None):
        """Copy the episode's files from the robot's run directory into dest."""
        os.makedirs(dest, exist_ok=True)
        if not self.hops:
            if os.path.abspath(run_dir) != os.path.abspath(dest):
                for n in os.listdir(run_dir):
                    if names is None or n in names:
                        s = os.path.join(run_dir, n)
                        (shutil.copytree if os.path.isdir(s) else shutil.copy2)(s, os.path.join(dest, n))
            return
        sel = " ".join(map(shlex.quote, names)) if names else "."
        tar = f"cd {shlex.quote(run_dir)} && tar czf - --ignore-failed-read {sel} 2>/dev/null"
        hops = None
        if len(self.hops) > 1:      # the first hop may see the robot's disk (a shared one): one hop less to copy over
            try:
                if self.sh(f"test -d {shlex.quote(run_dir)} && echo yes", timeout=60, hops=self.hops[:1]).stdout.strip() == "yes":
                    hops = self.hops[:1]
            except Exception:
                pass
        r = self.sh(tar, timeout=600, binary=True, hops=hops)
        if r.stdout:
            tarfile.open(fileobj=io.BytesIO(r.stdout), mode="r:gz").extractall(dest)


def agent_argv(prompt: str, model: str | None, effort: str, backend="cc") -> list:
    """The headless agent: Claude Code with its file tools and a full shell; nothing prompts. What it may not touch
    (the simulator, its files, any ground truth) is stated in its instructions, not enforced here."""
    if backend == "codex":
        return [os.environ.get("RSR_CODEX_CLI", "codex"), "exec", "--ephemeral", "--json",
                "--skip-git-repo-check", "--sandbox", "workspace-write",
                "-c", "features.chronicle=false",
                "-c", "sandbox_workspace_write.network_access=true",
                "-c", 'approval_policy="never"',
                *(["-m", model] if model else []), "-c", f"model_reasoning_effort={json.dumps(effort or 'high')}", prompt]
    cmd = os.environ.get("RSR_AGENT_CLI", "claude")
    argv = [cmd, "-p", prompt,
            "--model", model,
            "--permission-mode", "dontAsk",                       # anything not allowed below is refused, never asked
            "--tools", "Read,Write,Edit,Glob,Grep,Bash",
            "--allowedTools", "Read,Write,Edit,Glob,Grep,Bash",
            "--setting-sources", "project,local",
            "--output-format", "stream-json", "--verbose"]
    if effort:
        argv += ["--effort", effort]
    return argv


def agent_env(episode_dir: str) -> dict:
    """The agent's environment. It always gets an empty Claude Code configuration directory, so the user's own
    configuration (global CLAUDE.md, memory, settings, hooks) stays out; it authenticates from the environment
    (ANTHROPIC_API_KEY or CLAUDE_CODE_OAUTH_TOKEN)."""
    env = dict(os.environ, DISABLE_UPDATES="1", CLAUDE_CODE_DISABLE_AUTO_MEMORY="1")
    # a robot program can take many minutes of wall time on a simulator slower than real time: the agent's shell
    # must be allowed to wait for it (Claude Code's own default is 2 min, at most 10)
    env.setdefault("BASH_DEFAULT_TIMEOUT_MS", "3600000")
    env.setdefault("BASH_MAX_TIMEOUT_MS", "7200000")
    # RSR_TOKEN is the operator's (the agent has its own, in its folder). The others are settings ./rsr would take
    # from the environment before the files the runner wrote into the agent's folder; RSR_GPU in particular means
    # the card to the LIBERO launcher and an ssh hop to ./rsr.
    for k in ("ANTHROPIC_AUTH_TOKEN", "RSR_PORT", "RSR_TOKEN", "RSR_REMOTE", "RSR_GPU", "RSR_ROOT"):
        env.pop(k, None)
    cfg = os.path.join(episode_dir, "agent", "claude_config")
    os.makedirs(cfg, exist_ok=True)
    env["CLAUDE_CONFIG_DIR"] = cfg
    return env


STUCK_S = 240      # an agent shell command older than this while the robot has been idle as long is stuck


def _procs():
    out = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,etime=,command="], capture_output=True, text=True).stdout
    rows = []
    for line in out.splitlines():
        f = line.split(None, 3)
        if len(f) < 4:
            continue
        d, _, hms = f[2].rpartition("-")
        s = 0
        for x in hms.split(":"):
            s = s * 60 + int(x)
        rows.append((int(f[0]), int(f[1]), s + 86400 * int(d or 0), f[3]))
    return rows


def _descendants(rows, root):
    kids = {}
    for pid, ppid, _, _ in rows:
        kids.setdefault(ppid, []).append(pid)
    out, todo = [], [root]
    while todo:
        for c in kids.get(todo.pop(), []):
            out.append(c)
            todo.append(c)
    return out


def stuck_tool_shell(agent_pid, older_than):
    """The oldest shell the agent CLI started for a tool call that has run longer than older_than seconds:
    (pid, age_s, process tree as text), or None. (Agents have waited on a shell command for 15-20 minutes after the
    robot had answered; the command never ended. The robot's own long programs are told apart by the caller.)"""
    try:
        rows = _procs()
    except Exception:
        return None
    by = {r[0]: r for r in rows}
    desc = set(_descendants(rows, agent_pid))
    shells = [by[c] for c in desc if c in by and os.path.basename(by[c][3].split()[0]).lstrip("-") in ("bash", "zsh", "sh")
              and os.path.basename(by.get(by[c][1], (0, 0, 0, "x"))[3].split()[0]).lstrip("-") not in ("bash", "zsh", "sh")]
    shells = [s for s in shells if s[2] > older_than]
    if not shells:
        return None
    s = max(shells, key=lambda r: r[2])
    tree = "\n".join(f"    {by[c][0]} {by[c][2]}s {by[c][3][:200]}" for c in [s[0]] + _descendants(rows, s[0]) if c in by)
    return s[0], s[2], tree


def kill_tree(pid):
    try:
        pids = [pid] + _descendants(_procs(), pid)
    except Exception:
        pids = [pid]
    for q in reversed(pids):
        try:
            os.kill(q, signal.SIGTERM)
        except OSError:
            pass


def main():
    load_env()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", default="robotwin", choices=sorted(BENCHES))
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, required=True, help="the benchmark's evaluation seed for this episode")
    ap.add_argument("--instruction", required=True, help="the task sentence the benchmark gives for this episode, or "
                    "'auto' to load the instruction from LIBERO")
    ap.add_argument("--criteria", choices=["on", "off"], default=os.environ.get("RSR_CRITERIA", "off"),
                    help="include the benchmark success criteria in the prompt (default off)")
    ap.add_argument("--config", default=None, help="benchmark task configuration (RoboTwin: demo_clean by default)")
    ap.add_argument("--port", type=int, default=5757)
    ap.add_argument("--time-limit", default=os.environ.get("RSR_TIME_LIMIT", "900"),
                    help="seconds on the task clock, or 'auto': the platform's limit for the task")
    ap.add_argument("--grace", type=float, default=600.0, help="extra wall time for the agent beyond the time limit")
    ap.add_argument("--debug", action="store_true", help="export everything (see above)")
    ap.add_argument("--model", help="override RSR_AGENT_MODEL (default: claude-opus-5-5 for cc, Codex CLI settings for codex)")
    ap.add_argument("--effort", default=os.environ.get("RSR_AGENT_EFFORT", "xhigh"))
    ap.add_argument("--out", default=None, help="episode directory")
    ap.add_argument("--agent-backend", choices=("cc", "codex"), default="cc")
    ap.add_argument("--verified-placement", action="store_true",
                    help="record verified_placement in the result. Placement cards are always available")
    ap.add_argument("--scene", default=None, help="scene memory: a directory that keeps, between the tasks of one "
                    "scene, the world model the harness ends a task with and the agent's notebook (docs/GUIDE.md, Scene "
                    "memory). Episodes that share one run one at a time. Without it every episode starts from nothing")
    a = ap.parse_args()
    if a.model is None:
        a.model = os.environ.get("RSR_AGENT_MODEL") or None
        if a.agent_backend == "cc":
            a.model = a.model or "claude-opus-5-5"
        elif a.model and a.model.lower().startswith("claude-"):
            # A shared deployment may set a Claude default for the other backend.
            print("[runner] ignoring Claude RSR_AGENT_MODEL for Codex. Use --model to override.", file=sys.stderr)
            a.model = None

    B = BENCHES[a.bench]
    platform, memory = B["platform"], B["memory"]
    if a.config is None:
        a.config = os.environ.get("RSR_ROBOTWIN_CONFIG", "demo_clean") if a.bench == "robotwin" else B["config"]
    auto_limit = str(a.time_limit).lower() == "auto"
    a.time_limit = None if auto_limit else float(a.time_limit)
    runs = os.environ.get("RSR_RUNS", os.path.join(REPO, "runs"))
    E = os.path.abspath(a.out or os.path.join(runs, a.bench, a.config, a.task, f"seed{a.seed}"))
    if os.path.exists(os.path.join(E, "result.json")):
        print(f"{E}: already done"); return 0
    scene = None
    if a.scene:          # scene memory (rsr/scene_memory): the scene is this episode's until it ends
        from rsr.scene_memory.runner import SceneRun
        scene = SceneRun(a.scene)
        if not scene.lock():
            print(f"{scene.dir}: another episode is using this scene's memory (a scene takes one episode at a time)")
            return 2
    if os.path.lexists(E):
        # An episode that did not finish is started again from nothing. Only a directory this runner marked as its
        # own when it made it is ever removed (an empty one is simply used): anything else at this path, a mistyped
        # --out for one, is left alone.
        ours = {"workspace", "agent", "robot", RELEASED, EPISODE_MARK}
        entries = set(os.listdir(E)) if os.path.isdir(E) and not os.path.islink(E) else None
        if entries is None or not entries <= ours or (entries and EPISODE_MARK not in entries):
            print(f"{E} exists and is not an unfinished episode directory of this runner (it has no {EPISODE_MARK} "
                  f"mark, or holds other files): choose another --out, or remove it yourself")
            return 2
        shutil.rmtree(E, ignore_errors=True)
        if os.path.lexists(E):
            print(f"{E}: the unfinished episode there could not be removed; remove it yourself")
            return 2
    os.makedirs(E, exist_ok=True)
    with open(os.path.join(E, EPISODE_MARK), "w") as mark:       # first, so that whatever follows is known as ours
        mark.write(f"{a.bench} {a.task} seed {a.seed}, started {time.strftime('%F %T')}\n")
    W, A, RB = os.path.join(E, "workspace"), os.path.join(E, "agent"), os.path.join(E, "robot")
    for d in (W, A, RB, os.path.join(W, "programs"), os.path.join(W, "out")):
        os.makedirs(d, exist_ok=True)
    robot = Robot()

    # ---- the agent's folder: the command, the manual, the platform memory; nothing else
    for f in ("rsr", "CLAUDE.md"):
        shutil.copy2(os.path.join(REPO, "agent", f), os.path.join(W, f))
    shutil.copy2(os.path.join(REPO, "platform_memory", memory + ".md"), os.path.join(W, "PLATFORM.md"))
    # experience gathered on this platform (advice, not platform facts): appended whenever the platform has some
    experience = os.path.join(REPO, "platform_memory", memory + ".experience.md")
    use_experience = os.path.exists(experience)
    if use_experience:
        with open(os.path.join(W, "PLATFORM.md"), "a") as f:
            f.write("\n" + open(experience).read())
    # the placement cards: suggested ways to place (the manual's Placing section says when each applies)
    shutil.copytree(os.path.join(REPO, "agent", "skills"), os.path.join(W, "skills"))
    if scene:            # what agents of earlier tasks in this scene wrote down (the world model is the harness's)
        scene.notebook_in(W)
    variant = os.environ.get("RSR_STUDY_VARIANT") or None
    study = None
    if variant is not None:      # load the optional variant's manual and prompt
        try:
            from ablation import variants
        except ModuleNotFoundError as e:
            if e.name != "ablation":
                raise
            raise ModuleNotFoundError("RSR_STUDY_VARIANT is set but the ablation package is not on PYTHONPATH") from e
        study = variants.get(variant)
        study.prepare_workspace(W)
    for k, v in robot.workspace_files(a.port).items():
        open(os.path.join(W, k), "w").write(v)

    # ---- the robot: optional helpers, then the daemon on this episode
    root = shlex.quote(robot.root)
    run_dir = RB if not robot.hops else f"{robot.root}/runs/_episodes/{a.task}_s{a.seed}_{time.strftime('%m%d_%H%M%S')}_p{a.port}"
    if study is not None:
        run_dir = study.robot_dir(run_dir)
    # optional helpers: launched (once, whoever comes first) but not waited for; the harness uses them once they answer
    robot.sh(f"{root}/bin/graspgen_start.sh --no-wait; {root}/bin/sam2_start.sh --no-wait", timeout=120)
    t0 = time.time()
    start = f"{root}/bin/{B['start']} {shlex.quote(a.task)} {a.seed} {a.port}"
    start += "" if a.time_limit is None else f" --time-limit {a.time_limit}"
    start += f" --platform {platform}"
    start += scene.harness_args() if scene else ""      # the scene's world model is the harness's to keep
    # Pass explicit values only. Unset settings use the robot's configuration.
    fwd = "".join(f"{k}={shlex.quote(os.environ[k])} " for k in FORWARD if os.environ.get(k))
    fwd += "".join(f"{k}={shlex.quote(os.environ[k])} " for k in UNCERTAINTY_ENV if k in os.environ)
    st = robot.sh(f"{fwd}RSR_RUN_DIR={shlex.quote(run_dir)} RSR_ROBOTWIN_CONFIG={shlex.quote(a.config)} {start}"
                  + (" --debug" if a.debug else ""), timeout=B["boot_s"])
    base = {"bench": a.bench, "config": a.config, "task": a.task, "seed": a.seed, "instruction": a.instruction,
            "criteria_mode": a.criteria}
    if scene:
        base["scene"] = scene.record      # filled in as the episode goes on
    if "[rsrd] ready" not in st.stdout:
        # a daemon still starting after the start script gave up would keep its simulator (and GPU memory) for nothing
        robot.sh(f"pkill -f '{B['proc']}.*--port {a.port}( |$)'", timeout=60)
        res = dict(base, success=False, error="the harness did not start", log=(st.stdout + st.stderr)[-2000:])
        json.dump(res, open(os.path.join(E, "result.json"), "w"), indent=1)
        print(json.dumps(res)); return 1
    boot_s = round(time.time() - t0, 1)
    # the harness is up and has made its token: the agent's folder gets the one that gives the agent's commands
    agent_token = robot.agent_token(a.port)
    if agent_token:
        token_path = os.path.join(W, ".token")
        with os.fdopen(os.open(token_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as tf:
            tf.write(agent_token + "\n")
    try:
        ping = robot.cli(a.port, "ping")
    except Exception as e:
        ping = {}
        print(f"[runner] ping failed: {e!r}", flush=True)
    if str(ping.get("error", "")).startswith("not authorised"):
        # The daemon is up but does not take this runner's token, so nothing the agent sent would reach it either:
        # stop here with the reason instead of letting an agent work against refusals until the time is up.
        robot.sh(f"pkill -f '{B['proc']}.*--port {a.port}( |$)'", timeout=60)
        res = dict(base, success=False, error="the harness refused this runner's token: the daemon and the runner must "
                   "read the same token file (same RSR_TOKEN_DIR and host name) or have the same RSR_TOKEN "
                   "(docs/GUIDE.md, Security)")
        json.dump(res, open(os.path.join(E, "result.json"), "w"), indent=1)
        print(json.dumps(res)); return 1
    if a.time_limit is None:       # the platform's own limit for this task, as the daemon has set it
        a.time_limit = float(ping.get("time_limit_s") or 900.0)
    if scene:                      # what the harness started from: the memory it read, or why it starts empty
        scene.started(ping)
    if a.instruction == "auto":    # the benchmark's own sentence for this episode
        a.instruction = (ping.get("instruction") or "").strip()
        base["instruction"] = a.instruction
        if not a.instruction:
            try:
                robot.cli(a.port, "shutdown", timeout=30)
            finally:
                robot.sh(f"pkill -f '{B['proc']}.*--port {a.port}( |$)'", timeout=60)
                error = dict(base, success=False, error="episode did not provide a task instruction")
                with open(os.path.join(E, "result.json"), "w") as result_file:
                    json.dump(error, result_file, indent=1)
                print(json.dumps(error))
            return 1

    # ---- the agent
    criteria = ""
    if a.criteria == "on":      # the benchmark's own success check in words (operator's choice; see docs/GUIDE.md)
        try:
            criteria = (robot.cli(a.port, "criteria").get("text") or "").strip()
        except Exception as e:
            print(f"[runner] no task criteria: {e!r}", flush=True)
    prompt = open(os.path.join(REPO, "agent", "prompt.md")).read().format(
        instruction=a.instruction, time_limit_min=round(a.time_limit / 60),
        criteria=("\n" + criteria + "\n") if criteria else "")
    prompt += ("\nFor placement on or inside a fixed support, read Placing in CLAUDE.md and the relevant card "
               "in skills/. Adapt the approach to the scene and use the checked release there. "
               "Use plain open() for a supported stack on a movable object, hanging, a handover or letting go of a handle.\n")
    if scene:
        prompt += scene.PROMPT
    if study is not None:
        prompt = study.agent_prompt(prompt, a.instruction, a.time_limit)
    base["criteria"] = criteria or None
    open(os.path.join(A, "prompt.txt"), "w").write(prompt)     # what the agent was told
    tr = open(os.path.join(A, "transcript.jsonl"), "w")
    er = open(os.path.join(A, "stderr.log"), "w")
    t1 = time.time()
    p = subprocess.Popen(agent_argv(prompt, a.model, a.effort, a.agent_backend), cwd=W, stdout=tr, stderr=er, stdin=subprocess.DEVNULL,
                         env=agent_env(E), start_new_session=True)
    killed = False
    try:
        # wait for the agent; it is stopped when the wall-time cap is reached, or once the task clock is two minutes
        # past the limit (the robot refuses commands by then; an agent still waiting for something wastes the machine)
        cap = time.time() + a.time_limit * B["wall_factor"] + a.grace
        while p.poll() is None:
            if time.time() > cap:
                raise subprocess.TimeoutExpired(p.args, a.time_limit * B["wall_factor"] + a.grace)
            try:
                p.wait(timeout=30)          # returns the moment the agent ends (not up to 30 s later)
                break
            except subprocess.TimeoutExpired:
                pass
            stuck = stuck_tool_shell(p.pid, STUCK_S)
            if stuck is not None:
                try:
                    pg = robot.cli(a.port, "ping", timeout=20)     # no answer: a program is running, the shell waits on it
                except Exception:
                    pg = None
                if pg and (pg.get("idle_s") or 0) > STUCK_S:
                    print(f"[runner] watchdog: an agent shell command has run {stuck[1]} s while the robot has had no command "
                          f"for {pg.get('idle_s')} s (clock {pg.get('elapsed_s')} s): stopping that command\n{stuck[2]}", flush=True)
                    kill_tree(stuck[0])
            if time.time() - t1 > a.time_limit:      # the clock cannot pass the limit before the wall does
                try:
                    clock = robot.cli(a.port, "ping", timeout=60).get("elapsed_s")
                except Exception:
                    clock = None
                if clock is not None and clock > a.time_limit + 120:
                    print(f"[runner] task clock {clock:.0f} s is past the {a.time_limit:.0f} s limit: stopping the agent", flush=True)
                    raise subprocess.TimeoutExpired(p.args, 0)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGINT)        # end the turn cleanly first, then insist
        killed = True
        try:
            p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
    tr.close(); er.close()
    agent_s = round(time.time() - t1, 1)

    try:
        # ---- the outcome, from the harness (the benchmark's own check), and the agent's own report
        try:
            out = robot.cli(a.port, "result")
        except Exception as e:
            out = {"success": False, "error": f"result unavailable: {e}"}
        if scene:      # the model this task ends with, kept for the next task in this scene (before the robot stops)
            scene.save(robot, a.port)
        report, cost, turns = None, None, None
        agent_usage, agent_errors = {}, []
        for line in open(os.path.join(A, "transcript.jsonl")):
            try:
                m = json.loads(line)
            except ValueError:
                continue
            if m.get("type") == "result":
                report = m.get("result")
                cost, turns = m.get("total_cost_usd"), m.get("num_turns")
            elif a.agent_backend == "codex":
                item = m.get("item") or {}
                if m.get("type") == "item.completed" and item.get("type") == "agent_message":
                    report = item.get("text")
                elif m.get("type") == "turn.completed":
                    turns = (turns or 0) + 1
                    for key, value in m.get("usage", {}).items():
                        if isinstance(value, (int, float)):
                            agent_usage[key] = agent_usage.get(key, 0) + value
                elif m.get("type") == "turn.failed":
                    agent_errors.append((m.get("error") or {}).get("message", "Codex turn failed"))
        rep = re.findall(r"RESULT:\s*success=(true|false)\s+clock=(\S+)", report or "")
        res = dict(base)
        res.update({k: v for k, v in out.items() if not k.startswith("_") and k not in base})
        res.update(agent_report={"success": rep[-1][0] == "true", "clock": rep[-1][1]} if rep else None,
                   agent_error=report if (report and not rep and len(report) < 300) else None,
                   agent_exit=p.returncode, agent_killed=killed, agent_wall_s=agent_s, boot_s=boot_s, agent_turns=turns,
                   agent_cost_usd=cost, model=a.model, effort=a.effort, time_limit_s=a.time_limit,
                   harness=harness_version(), debug=a.debug)
        res.update(study_variant=variant, agent_backend=a.agent_backend, verified_placement=a.verified_placement,
                   platform_experience=use_experience)
        if a.agent_backend == "codex":
            res["agent_usage"] = agent_usage
            if agent_errors:
                res["agent_error"] = agent_errors[-1]
        json.dump(res, open(os.path.join(E, "result.json"), "w"), indent=1)
    finally:
        # ---- stop the robot; bring home only what was asked for
        try:
            robot.cli(a.port, "shutdown", timeout=30)
        except Exception:
            pass
        time.sleep(2)
        robot.sh(f"pkill -f '{B['proc']}.*--port {a.port}( |$)'", timeout=60)
        # the robot (this port's daemon, and its GPU memory) is free from here on: a scheduler may start the next
        # episode on it while this one's files are still being copied home
        try:
            open(os.path.join(E, RELEASED), "w").write(f"{time.time():.1f}\n")
        except OSError:
            pass
    if scene:      # the robot is released: the agent writes down what this scene taught it, and the scene keeps it
        scene.notebook_turn(W, A, res, agent=lambda p: agent_argv(p, a.model, a.effort, a.agent_backend),
                            backend=a.agent_backend, env=agent_env(E), instruction=a.instruction, report=report,
                            label=f"{a.task}_s{a.seed}")
        json.dump(res, open(os.path.join(E, "result.json"), "w"), indent=1)
    robot.fetch(run_dir, RB, None if a.debug else list(KEEP))
    if not a.debug:
        shutil.rmtree(W, ignore_errors=True)
        shutil.rmtree(A, ignore_errors=True)
        for f in os.listdir(RB):
            if f not in KEEP:
                p_ = os.path.join(RB, f)
                shutil.rmtree(p_) if os.path.isdir(p_) else os.remove(p_)
    print(json.dumps({k: res.get(k) for k in ("task", "seed", "success", "success_at_clock_s", "elapsed_s", "timed_out")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
