# WorldRUA operator guide

This guide covers running an episode, writing agent programs and interpreting benchmark results.
See the [installation instructions](../INSTALL.md), [settings reference](SETTINGS.md) and [architecture guide](ARCHITECTURE.md).

## Installing and running

`INSTALL.md` has the full instructions for each benchmark. In short:

1. **Benchmark**: install it the way its own instructions say (RoboTwin 2.0 with its assets, LIBERO or LIBERO-PRO).
2. **Harness packages**, into the Python environment the harness runs in (pinned in `requirements.txt`; torch first,
   then these, then cuRobo **v0.7.8** from source: its `main` branch is a rewrite with a different API).
3. **The agent**: Claude Code (`ANTHROPIC_API_KEY` or `CLAUDE_CODE_OAUTH_TOKEN` in the environment) or the Codex CLI
   (with its own login).
4. **Settings**: `cp local.env.example local.env` and fill in the block of your benchmark. Every setting the code
   reads is listed in `docs/SETTINGS.md`.
5. **Check** the installation from the repository root with `python -m rsr.selfcheck --platform robotwin`
   or `bin/libero_python.sh -m rsr.selfcheck --platform libero`. Both load `local.env`.
   `tools/smoke.sh <platform>` then runs one real episode with a stand-in
   for the agent: no model, no cost.
6. **Run one episode** (seed and instruction come from the benchmark's evaluation):
   ```bash
   python runner/run_episode.py --bench robotwin --task hanging_mug --seed 100000 \
       --instruction "Hang the mug on the rack." [--config demo_clean] [--debug]
   python runner/run_episode.py --bench libero --task libero_10.0 --seed 0 --instruction auto \
       --agent-backend codex --model <model> --effort high
   ```
   **Run a list of episodes** (a JSON list or JSON lines of `{"task", "seed", "instruction", "config"}`):
   ```bash
   python runner/run_bench.py --bench robotwin --episodes examples/robotwin.jsonl --parallel 2 \
       [--agent-backend cc|codex] [--model M] [--effort E] [--criteria on|off]
   ```
   The runner itself needs only the standard library; it starts the harness with `RSR_PYTHON`. The robot can also
   run on another machine than the agent: `RSR_ROBOT_SSH=<host>` and `RSR_ROBOT_ROOT=<this repository there>`.

## Agent programs

The agent writes Python programs against `arms`, `geo`, `skills`, `look` and `inspect`; `agent/CLAUDE.md` is its
manual (the paper calls `geo` the model's queries). Two parts of it that matter before a first run:

### Before choosing a grasp

The agent works backward from the required object pose, including a tabletop regrasp when needed. The startup prompt
asks for it in the first grasp query. The decision table at the top of `agent/CLAUDE.md` shows when to use
each option. A simple grip on a fixed part still uses the ordinary query.

```python
# Each line is a separate example. Use geometry from the current observation.
choices = geo.grasps(item, into=target)
choices = geo.grasps(item, arm=left, handover_to=right)
choices = geo.grasps(item, goal=geo.fit(p, axis, destination, direction), preserve=feature)
```

For a loop that must sit above the body of a suspended object, use the measured loop and bar
dictionaries. When the first hand must set the object down for the second, pass the receiver too.

```python
goal = geo.goal(through=(loop, bar), above=(loop["hole_center"], body_center))
choices = geo.grasps(item, arm=giver, goal=goal, regrasp_by=taker, budget_s=10)
```

After pickup and observation, rebuild the goal and call `geo.solve_handover(item, giver, taker, goal=goal)`.
Check the returned plan and its `checked` flag. Observe the settled object, then ask for
`geo.grasps(item, arm=taker, goal=goal)` with fresh geometry. For an object already in its final grip,
use `geo.solve_place(item, **goal)`. Each motion still needs its own check.

Use one next operation per query. `preserve` can accompany any of them. To bind a measured target to one
object for subsequent queries in the same observation, use `geo.placement_target(support, mode, payload=item)`.
A look or change to the model invalidates this implicit binding. Explicit targets must have been issued in
the same run of the program. Rebuild them after observing again.

`g.future` on a constrained result describes how far the check went. A checked forecast still requires
an observation after lifting and normal motion checks. If no full forecast succeeds, the next best
candidates are labelled endpoint or unverified. Use `geo.grasp_note` to decide whether to inspect,
change the grip or provide a different approach. With `through`, `above` or `regrasp_by`, only candidates
with a matching endpoint are returned. A reserved region excludes grasps that cover it. When the
reserved loop is also the active insertion target the solver uses the measured insertion path instead.

For each `run`, the `path_search.lookahead` lists under `rehearsal` and `executed` in `robot/timeline.jsonl`
show actual queries. See `docs/ARCHITECTURE.md` for interpretation.

### Searching alternative paths within one episode

The main daemon checks independent routes in parallel, with up to four CPU workers by default.
For one target, use `arm.move(goal)`. It tries direct paths first. If needed it proposes lift-over paths at two
heights in parallel and can search two RRT endpoints together. The original planner checks and ranks each
candidate. A straight move stays straight. Wrist viewpoints, tilt axes, pickup and placement routes, corrections
and side entry also use the pool. Side entry checks that the arm can continue into the passage and lower the
load before choosing an approach. Contact still requires a fresh observation and guided motion.

When the program can supply several distinct free approaches, put the preferred path first.

```python
path = geo.find_path(arm, [[goal], [above, goal], [beside, goal]], budget_s=10)
if not path:
    raise Stop(str(geo.why))
for pose in path:
    arm.move(pose)
```

Each waypoint is a 4×4 TCP pose. The search issues no robot commands. The normal rehearsal and execution
checks still apply. Set `RSR_SEARCH_WORKERS=1` for serial search. The benchmark runner's `--parallel`
sets how many episodes run at once.

For each run, `robot/timeline.jsonl` stores `path_search` separately for rehearsal and execution.
`find_path_calls` and `find_path_found` count explicit searches and nonempty results. `batches` counts groups
that dispatched multiple candidates. `build_paths` covers automatic detours for ordinary moves and
`approach` covers side entry. A batch can stop early. `multiple_endpoints` flags three distinct endpoint
probes by the same arm within a step. Use the step trace to check what actually moved.

## Evaluation protocol

What holds for every benchmark:

- **Episodes** are the evaluator's: the benchmark's official seeds or initial states and, for each, the instruction
  the benchmark's evaluation produces. The runner takes them as arguments (or as a list for `run_bench.py`) and
  does not choose or filter episodes itself.
- **Success** is the benchmark's own check, latched: it counts if it held at any moment within the time limit.
  `result.json` also says whether the agent asked the judge and what the agent itself reported.
- **Time limit**: 15 minutes on the task clock by default (from the agent's first command to the robot); past it
  the harness takes no more commands and the episode counts as failed. Set it with `--time-limit` or
  `RSR_TIME_LIMIT`. The benchmark's step limit is not used.
- **The robot is commanded with joint trajectories planned by the harness**, not with the benchmark's default
  action interface.
- **Observations are RGB-D** (depth is part of the method), with sensor noise added to the depth.
- **What the agent is given**: the harness manual (`agent/CLAUDE.md`), the placement cards
  (`agent/skills/*.md`) and the platform's memory (`platform_memory/<platform>.md`: facts about the robot and
  cameras, no task hints). If you provide a `platform_memory/<platform>.experience.md` file, the runner
  appends it and records `platform_experience` in `result.json`.
- **`--criteria off` (default)** supplies the task instruction without the benchmark's success conditions.
  With `--criteria on` the runner requests a description of the conditions before the agent starts, where available.
  The benchmark evaluates success in either mode. Report the selected mode with the results.
- **The agent is told** not to access the simulator, its files or any ground truth, and to work only in its own
  folder. This is a rule given to the agent in its instructions (`agent/prompt.md`), not a sandbox: it has its file
  tools and a full shell (`runner/run_episode.py: agent_argv`). See "Security".
- **Agent**: Claude Code (`--agent-backend cc`, default model Claude Opus 5.5 at effort `xhigh`) or the Codex CLI
  (`--agent-backend codex`); `--model` and `--effort` choose the model. Results vary between runs of the same
  episode: report rates over several episodes.

### RoboTwin 2.0 (`--bench robotwin`)

- Episodes: the official seeds and configuration (`demo_clean`, `demo_randomized`).
- Success: `check_success()`, as in RoboTwin's evaluation.
- What differs from the benchmark's defaults: observations come from the same D435 cameras at 640x480 instead of
  320x240 (`RSR_ROBOTWIN_CAM=D435` for the benchmark's own resolution), plus a low `front` camera on the robot's
  side.
- Criteria text: thresholds, the side or arm the task chose, its target points and how far an object must still be
  turned (`rsr/platforms/robotwin_criteria.py`, captured at episode initialization and supplied to the agent only with `--criteria on`).

### LIBERO (`--bench libero`)

- Episodes: a task `<suite>.<task id>` (for example `libero_10.0`, or a LIBERO-PRO suite such as
  `libero_10_swap.9`) and a seed that is the index of the benchmark's initial state (0..49). The instruction is
  the task's own sentence (`--instruction auto`).
- Success: LIBERO's native predicate (`env.check_success()`), checked every 5 physics steps of 4 ms (50 Hz;
  LIBERO's evaluation checks at 20 Hz) and latched.
- What differs from LIBERO's evaluation, and should be stated with results:
  - **control**: joint trajectories tracked by a computed-torque loop writing the arm's torque actuators at the
    physics rate, instead of LIBERO's 20 Hz OSC end-effector controller. The gripper actuators get position
    targets as under LIBERO's own gripper action (which gives fully open or fully closed; the harness also commands
    openings in between);
  - **observations**: RGB-D at 640x480 from the benchmark's own cameras (`agentview` as `head`,
    `robot0_eye_in_hand` as `panda_wrist`) plus `frontview` as an extra fixed camera `front`;
  - **time**: the task clock instead of the step limit. The clock is wall time and includes physics stepping and
    the rendering of the cameras the agent looks through; the harness's own records (the video of the episode,
    the research images) are left out. `success_at_clock_s` is the clock at the end of the command during which
    the check first held;
  - **criteria**: there is no criteria text for LIBERO; the agent gets the task's sentence only.

## What an episode leaves behind

In `runs/<bench>/<config>/<task>/seed<seed>/`:

| file | always | with `--debug` |
|---|---|---|
| `result.json` (outcome, clock, agent's report, model, harness version) | ✓ | ✓ |
| `robot/video.mp4` (the execution, captioned with the step) | ✓ | ✓ |
| `robot/actions.jsonl` (every joint trajectory and gripper command sent) | ✓ | ✓ |
| `robot/twin.mp4` (the same execution in the harness's own model) | | ✓ |
| `robot/model/look_NNN.npz` (the reconstructed scene after every look) | | ✓ |
| `robot/timings.jsonl` (time of every command and program step) | | ✓ |
| `robot/run.rrd` (Rerun), `robot/replies.jsonl`, `robot/program_*.py` | | ✓ |
| `robot/images/` (research images, `events.jsonl` is the index; see below) | | ✓ |
| `agent/transcript.jsonl` (the agent's full session), `workspace/` (its programs, images) | | ✓ |
| `agent/notebook_transcript.jsonl` (with `--scene`: the agent's turn on its notebook after the task) | | ✓ |

The `harness` field in `result.json` identifies the runner's package version and Git revision or source fingerprint.
Keep the runner and daemon on the same revision when using `RSR_ROBOT_SSH` or starting a daemon manually.

**Research images** are written by the daemon under its run directory (`images/`): the initial state, every look
(what was seen and the model rendered after it), each rehearsal, before and after every executed motion and grip,
result and done. They are never shown to the agent and saving them is not on the task clock. They are on by
default and take about 130 MB per LIBERO episode; `RSR_IMAGES=0` turns them off.

`run_bench.py` writes one row per scheduled episode to `summary.json` and `summary.csv`.
Each row records its status, whether it reused a result (`cached`) and the episode runner's exit code
(`runner_exit_code`, null when no subprocess ran). A normal unsuccessful attempt counts as a completed
episode with `success=false`.

Check `tasks._all.complete` in `summary.json` before reporting a batch. The total and each task show
`scheduled`, `completed`, `success`, `failed`, `pending`, `missing`, `invalid` and `runner_errors`.
The `episodes` count equals `completed`. Missing or unreadable results, a runner error or a nonzero episode
exit code leave the affected group incomplete, with `success_rate=null`. An incomplete batch exits with code 1.
For complete groups, the success rate is the number of successes divided by the number of completed episodes.

## Scene memory

By default every episode starts from nothing: an empty world model, and from earlier episodes only what
`PLATFORM.md` holds (the platform's facts, `platform_memory/`). With `--scene DIR`
(`run_episode.py`, or `run_bench.py` for a list), the episodes that share `DIR` are tasks in one scene, one robot at
one workspace. They run one after another (`DIR/.lock`), and each starts from what the one before it left:

- **The world model.** Once a task is over the runner has the harness save the model it ends with (`scene_save`, a
  command the agent's token cannot reach) into `DIR/world.npz`: the entities with their names and points, with the
  range each point was seen from, and the table (`world.json` beside it is only for reading). Only what a fixed
  camera can see is kept: an entity outside every fixed view (seen by a wrist camera only) could never be checked by
  the next task and is left out, as is any point of the fused cloud that belongs to no entity. The next task starts
  from it, less what cannot be right: an entity the robot, as it stands, would be inside in its planner's model, and
  one no look has seen through two whole tasks. Until a look sees a remembered entity, it carries `SIGMA_RECALL` (20 mm, `rsr/scene_memory/harness.py`)
  on top of its sigma, so steps near it come out UNDECIDED and name it. A look that sees it compares the depth it
  measures with the remembered surface, shifted up to 12 cm across the table and turned up to 25 degrees about the
  vertical. If one pose explains the view, the entity keeps its remembered shape in that pose (`confirmed`, or
  `moved, re-posed`), and what remains of its memory uncertainty is one pixel of that view at its range. If none
  does, or a part of it has moved on its own (a door left open), it is measured again from the view (`measured
  again`, `moved, measured again`) or found `gone`. A view that cannot tell (the entity is hidden, or too little of
  what is remembered of it faces that camera) leaves it unchecked. The evidence rules are defined in
  `rsr/scene_memory/recall.py`. The daemon logs each verdict. The agent
  sees a `memory:` mark on each remembered entity and one line per look on what changed. A name the agent gives
  goes to what it names: a remembered entity not seen yet that held it goes back to its id, and the reply says so.
  The whole memory is set aside, and the task starts empty, when a fixed camera stands more than 1 cm or 1 degree
  from where it stood, when the table plane is more than 1 cm higher or lower, or when most remembered fixtures in a
  fixed camera's view are not where they were. Entities a hand holds at the end of a task are not kept.
- **The notebook.** `DIR/notebook.md` is in the agent's folder as `NOTEBOOK.md`. Once the task is over and the
  robot released, the agent updates it, off the task clock and within 5 minutes: Claude Code resumes its own
  session; the Codex CLI, whose sessions are ephemeral, gets a new session with the task and its own last report.
  The scene keeps the notebook if it changed and is under 16 kB, with a copy for each task in `DIR/notebooks/`.
- **The robot as it is** (the joint limits the check-up measured, `python -m rsr.cli checkup`) belongs to the
  platform and is used with or without a scene.

`result.json` records under `scene` what the harness started from, what it saved and what became of the notebook.
With a robot on another machine (`RSR_ROBOT_SSH`), the world model is kept in that path on the robot's machine and the
notebook in that path here. A benchmark builds its scene again for every episode, so between benchmark episodes a
memory mostly comes back moved or gone.
All of it is one module, `rsr/scene_memory/`, which is loaded only with `--scene`; its `__init__.py` lists the few
places where the rest of the code calls it. `python tools/scene_memory_check.py` checks all of this offline, on
synthetic frames.

## Security

Read this before running on a machine other people use.

- **The harness executes code it is sent.** The daemon listens on a local TCP port, and its `run` command runs
  the program it receives: that is its purpose. Every request must therefore carry the harness's token
  (`rsr/base/access.py`). The daemon makes the token when it starts and writes it to a file only its owner can read
  (`~/.rsr/tokens/<host>_<port>`, or under `RSR_TOKEN_DIR`); `rsr.cli` and the runner read it from there. Other
  users of the machine cannot.
- **Access tokens.** The operator can start and stop episodes, request criteria, run `checkup` and
  use diagnostic commands to inspect simulator state, export snapshots, update settings and reload modules.
  The agent token permits only `info`, `look`, `describe`, `split`, `name`, `view`, `run` and `done`.
- **The agent is not confined.** It runs as the same user with a shell, so it can read the token files, the
  simulator's files or anything else that user can, if it sets out to. What it must not touch is stated in its
  instructions; the transcript of every episode (`agent/transcript.jsonl`, with `--debug`) shows what it did, and
  results should be checked against it. Run agents under a separate account or in a container if that is not
  enough.
- **The token does not protect availability.** The daemon serves one connection at a time and reads a whole request
  before it checks the token, with no time limit and no size limit on that read. Another local user cannot command
  the harness, but can stall it by connecting to the port and sending nothing.
- **Forwarded ports.** When the simulator and the runner are on different machines and connected by a forwarded
  port, there is no token file on the runner's side: export the same `RSR_TOKEN` in the daemon's and the runner's
  environment. Anyone who can reach the forwarded port still needs the token. A token is sent as it is to whatever
  listens on the port, and with `RSR_TOKEN` every harness started with that value accepts it: if a daemon has gone
  and someone else on the machine takes its port, the next request hands them a token that is still good for the
  other harnesses. A token made by the daemon itself dies with that daemon. Use `RSR_TOKEN` only where you trust the
  machine's other users, and a fresh value for every run.
- **The helper servers** (SAM2, GraspGen) listen on local ports without a token. They only compute (masks, grasp
  proposals) from the arrays they are sent and run no code from requests, but any local user can use them.
- **`--out`**: the runner starts an unfinished episode again from nothing, and removes only a directory that
  carries its own mark (`.rsr_episode`, written first into every episode directory) and nothing but an episode's
  entries. Anything else at that path is refused, not deleted. It does not check that no other runner is still
  working in that directory: do not start the same episode twice at once.

## Known issues

- **Finger opening next to a wall.** Before a guided release the harness checks that the fingers can open and the
  hand can withdraw. That check runs without the receiving fixture's surface within 27 mm of the hand (meeting the
  fixture there is what a guided placement is), and the fingers travel less than that when they open: a wall right
  beside a finger cannot refuse an opening. What the fingers really reached is measured afterwards: a checked
  partial opening that is not reached stops the release sequence, and a full opening that stops short is reported
  in the step (`the fingers opened to .. mm, not the full .. mm`).
- **The daemon is single-threaded.** It cannot be reached while a program runs (an hour of wall time on a slow
  simulator), which is why the runner's watchdog reads the agent's process tree rather than asking the daemon.
- **Segmentation.** Objects in contact can appear as one entity. Use `./rsr split` when the images show separate objects.
- **Gripper limits.** LIBERO uses the declared limits until you measure the gripper with
  `bin/rsr_cli.sh <port> checkup`. The actual opening can be smaller than the model predicts.
- **Placement.** In narrow openings the fingers may lack clearance to open and withdraw. Only the intended contact
  surfaces are exempt from the uncertainty margin during guided contact.
- **Grasp stability.** An object held by a rim can swing or slip. The harness reports weak holds and stops the
  program if the fingers lose the object.
- **Run-to-run variation.** The agent is not deterministic, and neither are some GPU operations of the planner and
  the plane fit of the table. The same episode can succeed in one run and fail in the next: report rates.

## Layout

```
runner/                 run_episode.py, run_bench.py: the entry points
agent/                  what the agent gets: prompt.md (template), CLAUDE.md (manual), rsr (its robot command),
                        skills/*.md (one card per mechanism: container, drawer,
                        side opening, confined floor, surface)
rsr/                    the harness (nothing outside platforms/ knows a particular simulator or robot); a package
                        imports only packages listed below it: docs/ARCHITECTURE.md, checked by
                        `python tools/check_structure.py --strict`
  daemon.py cli.py        long-lived process that owns one episode (commands, task clock, result); thin client
  sdk.py                  what a program sees: arms (move), geo (only computes), skills (whole procedures), look,
                          inspect: facades over the packages below
  images.py               research images (see above)
  record.py               videos, action log, debug exports
  checkup.py              platform check-up: measures what the robot can really do, once per platform
  selfcheck.py            what is missing on this machine
  skills/                 the skill library, open: one file per packaged procedure (container.py, drawer.py,
                          stepwise.py, side_opening.py, seating.py) and placement/, the family they share
  scene_memory/           scene memory, loaded only with --scene: store.py (the world model kept between the tasks of
                          a scene), recall.py (what a view says of a remembered entity), harness.py (one task's memory
                          in the harness), runner.py (the runner's part: one episode per scene, the notebook)
  primitives/             what every program is made of, knowing no particular operation: arm.py (moving, gripping),
                          observe.py, geo.py, grasps.py with grasp.py and graspgen.py, transfer.py (solve_place,
                          tilting, hand-over), timing.py
  runtime/                program.py (rehearse, then run for real as far as certified), ctx.py (the context of a
                          run), steps.py (which step may run, the trace), search.py (parallel path checks)
  execution/              move.py and grip.py (a judged motion or grip, in the twin or on the robot), contact.py
                          (the contact primitive behind arm.guide)
  motion/                 twin.py (kinematic twin: FK, collision, path building), cuik.py and cuplan.py (cuRobo),
                          scene.py (the collision scene of a program), judge.py (verdicts with their margins)
  perception/             look.py, fuse.py (frames into the world model, segmentation), held.py (re-registration of
                          what a hand holds), evidence.py, features.py, side_cavity.py, segrefine.py (SAM2 client)
  state/                  world.py (the world model from RGB-D: entities, uncertainty), memory.py, snapshot.py
  base/                   geom.py, clock.py, config.py (paths and ports, all overridable from the environment /
                          local.env), errors.py, policy.py (run policy, constants of the uncertainty model),
                          media.py, access.py (the tokens: see "Security")
  platforms/              base.py: the interface a backend implements; robotwin.py: RoboTwin 2.0; libero.py: LIBERO;
                          robotwin_criteria.py: optional success conditions for RoboTwin
platform_memory/        per platform: <platform>.md (facts, given to the agent) and <platform>.json (measured profile)
robots/                 robot descriptions for cuRobo (templates filled with the benchmark's asset paths)
services/               the optional helper servers (SAM2, GraspGen)
bin/                    start scripts (daemon, helpers, libero_python.sh); bin/rsr_cli.sh talks to a running daemon
tools/                  checks and setup helpers
assets/                 project figures
docs/                   user guide, architecture and settings
examples/               episode lists for the batch runner
licenses/               the licence texts of the third-party files this repository derives from (THIRD_PARTY_NOTICES.md)
LICENSE                 Apache License 2.0 for WorldRUA's own code
NOTICE                  attribution and third-party licensing summary
```

### Extension point: study variants

`RSR_STUDY_VARIANT` names a variant of the system for controlled comparisons (for example one that never looks
actively, or one that executes without rehearsal). The variants are not part of this repository: when the variable
is set, `rsr/daemon.py` and `runner/run_episode.py` import a package named `ablation` from `PYTHONPATH`, which
supplies the variant's harness, policy and prompt; with the variable unset nothing of the kind is loaded and the
full system runs. The names such a package may rely on are listed in `tools/structure_map.py` (`COMPAT_NAMES`) and
kept by the structure check.

## Adding a platform

The harness core is independent of where the robot is; a platform supplies a device interface and a robot
description. Every platform provides RGB-D frames with intrinsics and camera pose, a `head` camera, one wrist
camera per arm (`<arm>_wrist`), joint readings, execution of joint trajectories, a gripper per arm and the task's
verdict; anything else (a third-person view, more fixed cameras) is an extra the platform declares.

1. `rsr/platforms/<name>.py`: a class implementing `rsr.platforms.base.Platform`; register it in
   `rsr/platforms/__init__.py`.
2. `robots/<robot>/`: one cuRobo robot file per arm (collision spheres, self-collision ignore list), referring to
   the benchmark's URDF through a `${...}` placeholder that the backend fills (`config.render`). The daemon refuses
   to start if cuRobo's kinematics and the URDF disagree at the home pose.
3. Run the check-up once on a live episode with a mostly clear table: `bin/rsr_cli.sh <port> checkup`. It sweeps
   every joint with the contact guard on and stores the stops the model cannot explain as the robot's real limits
   in `platform_memory/<platform>.json`; every later start on that platform loads them.
4. `platform_memory/<platform>.md`: what is true of this platform whatever the task (where the robot stands,
   reach, gripper size and strength, what each camera sees, how the judge behaves). No task hints.
5. Add the benchmark to `BENCHES` in `runner/run_episode.py`.

Nothing in `rsr/` outside `platforms/` should need to change. If it does, that is a leak of platform knowledge
into the core: move it into the backend's `spec()`.

## Licence and third-party software

`THIRD_PARTY_NOTICES.md` lists the software this harness runs with and the files here that derive from it, with
their licences.

- **The harness needs cuRobo v0.7.8, which the NVIDIA License limits to non-commercial use** (research or evaluation
  only). The optional GraspGen helper is under the same licence, and one file here (`robots/panda/curobo.yml`)
  derives from cuRobo and stays under it (`licenses/NVIDIA-License-cuRobo-0.7.txt`). As it stands, the harness can
  be used for research and evaluation only, whatever licence its own code has.

WorldRUA's own code is under the [Apache License 2.0](../LICENSE). Third-party components retain their
own terms as described in [NOTICE](../NOTICE) and the [third-party notices](../THIRD_PARTY_NOTICES.md).
