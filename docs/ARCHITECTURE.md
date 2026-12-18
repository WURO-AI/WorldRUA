# Architecture

## What happens in an episode

1. The runner (`runner/run_episode.py`) starts the daemon (`rsr/daemon.py`) on one episode of a benchmark and an
   agent in a fresh folder that holds only the robot's command (`./rsr`), the manuals and the platform's memory.
2. The agent looks (`./rsr look`): the daemon captures RGB-D frames, fuses them into the world model and segments
   it into entities, each with an uncertainty.
3. The agent writes a program and sends it (`./rsr run x.py [--commit]`). The daemon runs it twice:
   - **rehearsal** in the twin (a kinematic model of the robot in the world model): every step gets a verdict,
     `FEASIBLE` (clear of everything by more than the model's uncertainty), `UNDECIDED` (clearance smaller than the
     uncertainty margin) or `INFEASIBLE`;
   - **for real**, with `--commit`, as far as the rehearsal certified: the first step that is not `FEASIBLE` stops
     it. A `look()` inside the program is where new knowledge arrives: steps after it are forecasts in rehearsal and
     are judged again on the real state.
4. The agent asks the judge (`./rsr done`). The benchmark's own check is latched throughout.
5. With `--scene` (`docs/GUIDE.md`, "Scene memory"; all of it is in `rsr/scene_memory/`), the harness starts from the model
   the last task in the scene saved (`store.py`). Until a look sees a remembered entity it carries `SIGMA_RECALL`,
   and the look re-poses it or measures it again (`recall.py`, `harness.py`). Once the task is over the runner has
   the model saved (`scene_save`) and the agent updates the scene's notebook (`runner.py`).

A touch adds uncertainty to the model, a look removes it, and nothing runs on the robot whose verdict is undecided.
A memory from an earlier task is uncertainty of the same kind: a look removes it.

## Layers

The package is divided by how general a piece of code is, not by kind of action. The lower part is a skeleton that
knows no particular operation or object; operations live above it.

| layer | what it is | where |
|---|---|---|
| cards | teach the agent what to choose and in which order | `agent/CLAUDE.md`, `agent/skills/*.md` |
| skill library | whole packaged procedures, open: one file per procedure. Placement is its largest family | `rsr/skills/`, the family in `rsr/skills/placement/` |
| scene memory | what the tasks of one scene keep between them, and how looks check it; loaded only with `--scene` | `rsr/scene_memory/` |
| program interface | what a program sees (`arms`, `geo`, `skills`, `look`, `inspect`): facades only | `rsr/sdk.py` |
| primitives | the general vocabulary: look, compute, move | `rsr/primitives/` |
| runtime | a program runs twice; which step may run; the trace; `Ctx`, the one entry for the code above | `rsr/runtime/` |
| execution | a judged motion or grip, in the twin or on the robot; guided motion in contact | `rsr/execution/` |
| motion | inverse kinematics, planning, the collision scene, verdicts and their margins | `rsr/motion/` |
| perception | frames into the world model; re-registration of what a hand holds; evidence queries | `rsr/perception/` |
| state | the world model, what the harness remembers within an episode, snapshots | `rsr/state/` |
| platforms | each benchmark's interface and facts | `rsr/platforms/`, `platform_memory/` |
| base | geometry, clock, configuration, errors, run policy, access tokens | `rsr/base/` |
| service | commands, the task clock, recording, research images | `rsr/daemon.py`, `record.py`, `images.py`, `cli.py` |

A module imports only modules below it:

```
base  <-  platforms, state  <-  perception, motion  <-  execution  <-  runtime  <-  primitives  <-  skills  <-  service files
```

Scene memory sits beside this line. It imports base, state and perception, and only the service files import it.
The runner also imports its `runner.py`, which needs nothing but the standard library.

## Rules

`python tools/check_structure.py --strict` checks four rules by parsing the source (it runs nothing of the package).
The layers and the exceptions are data in `tools/structure_map.py`.

1. **Import direction.** Each module imports only what `ALLOWED` lists for it. Two skills may import each other only
   if the pair is registered (`SKILL_LINKS`).
2. **No underscore members across modules**, including by string (`getattr(x, "_name")`).
3. **The skeleton names no particular operation or object.** A word list (`VOCAB`) is checked in identifiers and
   strings of base, state, perception, motion, execution, runtime, primitives and scene_memory. Messages the agent reads and
   keys of the platform spec are listed one by one (`VOCAB_ALLOW_TEXT`).
4. **Compat names exist**: what the runner, external packages and agent programs rely on (`COMPAT_NAMES`,
   `COMPAT_MEMBERS`, `AGENT_API`).

**The test for a new operation:** it may add a card, or a file in `rsr/skills/`. If it needs a change in the
primitives or below, what is missing is a general capability: add it as one, with no word of the operation in it.

## How the upper layers reach down without the lower ones reaching up

- `runtime.ctx.FACADES` and `NAMESPACE` are set by `rsr/sdk.py`: the runtime builds a program's namespace without
  importing the facades.
- `state.world.DESCRIBE` is set by `rsr/perception/__init__.py`.
- `ctx.slots` holds state a skill keeps for the length of one program; `state/memory.of(harness)` holds what lasts
  for the episode. Nothing is stored in an object's `__dict__` by name.
- A platform declares what is special about its fixtures in `spec()` (for example which surfaces stay in collision
  checks when touched); `base/policy.py` reads the declaration and knows no fixture by name.
- A look reaches scene memory through `Harness.scene_memory`, which the daemon sets with `--scene` and leaves None
  otherwise. `perception/look.py` calls the object's `check`, `settle` and `report`, and imports nothing of
  `rsr/scene_memory/`.

## Grasp forecasts

The SDK forwards the optional intent on `geo.grasps` to `skills/placement/intent.py`. All choices come from
the existing observed grasp sampler. The normal sampler may inspect a blind side. Forecast branches do no
sensing or actuation. They have a shared planning budget (default 6 s after ordinary grasp sampling).
A batch already in progress can finish after the budget. Direct checks use up to four distinct grasps. A tabletop change of grip uses the same pool and
checks complete chains in order of preference until one passes or its budget expires.

- `into` uses issued support geometry. Lateral targets use the same opening and pose generator as
  `skills.insert`. Other supports use the placement solver. A checked forecast includes a nominal pickup,
  lift, transport, approach, release geometry, finger opening and retreat. Staged deposits stop at the mouth.
- `goal=geo.fit(...)` asks for a feature alignment while still holding the object. `along=(u,v)` fixes
  spin by matching the projected tangents. The forecast ends at alignment. Release stays a separate decision.
- `geo.goal` encodes relationships on the object. `through` uses the measured bar from tip toward root,
  the smaller aperture diameter and the projected bar radius. By default the approach starts at least
  25 mm beyond the tip and the target is 40% along the segment. `above` rejects rotations with less than
  5 mm separation. The same rigid transform maps each eligible grasp to its required final wrist pose.
  Direct forecasts with these constraints include nominal opening and withdrawal. `solve_place` alone
  returns endpoint candidates. It does not verify the path.
- With `regrasp_by`, `skills/placement/backward.py` samples possible receiver contacts in the fitted
  object frame. The receiver must be able to reach both its approach and its final pose. At each sampled
  tabletop site, batched IK joins the two arms on a common object yaw. A worker predicts the first lift,
  carry, opening and retreat, then starts the receiver at that joint state with a copy of the object
  settled upright. The same solver works on a measured hold via `solve_handover(..., goal=...)`.
  The endpoint flag alone does not establish a connected motion. A checked chain still assumes a rigid
  grasp, an upright settling step and observed geometry. It cannot predict slipping or support after release.
- `handover_to` projects the grasp into the two arms' common reach. Candidate pairs must have distinct
  grip sites and compatible joints. The connected check includes the receiver's approach with the giver in
  position. `g.meeting` is a proposed object centre, or None. The separate `skills.handover` reobserves and
  refits the receiving grasp before releasing the giver. It leaves the giver closed on a narrow receiving grip.
- `preserve` tests a point, bar segment or a short line through a hole against a conservative hand envelope.
  For the final grip on the same loop, `through` replaces the line with the actual bar geometry.
  Otherwise this only screens local obstruction. No peg, force or dynamic stability is inferred.

In the per-query log, `checked`, `endpoint`, `clear` and `unverified` count the screened pool before truncation
to n results. An endpoint may have no completed path or a rejected path. A clear result only covers the
reserved feature. `close_rank` is the first matching returned pose at an attempted close (position within
8 mm and matching approach and finger axes). Similar poses can coincide. Confirm the actual grip and task
outcome separately from the close record. Normal certificates are never issued by a grasp forecast.

For constrained queries, `close_bearing_deg` is the projected angle from the low-to-high feature vector
to the nominal contact midpoint, relative to the low point, when both horizontal projections exceed
5 mm. `stage` is the best proposed set-down. `close_stage` refers to the actual matched choice.
`regrasp` records replanning from the measured hold and `terminal` records the top held endpoint.
These log predicted heights, not measurements of the released pose.

## Independent paths

`Ctx.search` evaluates alternatives in preference order using `runtime/search.py`. The main daemon starts a
bounded pool with `spawn`. Each process has its own CPU twin, collision scene and IK caches. Each search serializes
its planning inputs once to a private temporary file. Workers load a fresh copy per candidate. They receive
no simulator, recorder or agent program. A callback must be a module-level function. It plans without acting,
taking the context, candidate, shared deadline and extra inputs. For first-match search it returns a value
(or `None` on failure) and a diagnostic. Only the caller saves certificates and commands the robot.

The daemon batches simultaneous IK requests for the same arm, keeping a separate seed per pose. Its cuRobo trajectory
planner handles one scene at a time, using the requesting worker's scene for each plan.
A later candidate cannot displace an earlier feasible one. A deadline limits the set of completed candidates.
Late replies are discarded. A failed pool falls back to serial checks for the rest of the episode.
A single candidate takes the serial path. The external study hook keeps its own harness.

## Run policy

`rsr/base/policy.py: DEFAULT_POLICY` is the full system: active views on, undecided motions not executed, guided
releases on. The daemon loads the [uncertainty settings](SETTINGS.md#uncertainty-model) at startup.
For ordinary free motion, a clearance `h < PEN` is `INFEASIBLE`. Otherwise the check returns `FEASIBLE` when
`h >= K_CONF * (sigma + SIGMA_ROBOT + added_sigma)` and `UNDECIDED` below that margin. Only the payload
check adds the held object's uncertainty. With scene memory, `SIGMA_RECALL` (`rsr/scene_memory/harness.py`)
is part of a remembered entity's `sigma` until a look has seen it.

## Programs' errors

When a program raises, the agent is shown the lines of its own program the error came through and the error; the
whole call chain is kept beside it in the reply (`traceback`) for the record. `SystemExit` in a program ends the
program, not the daemon.
