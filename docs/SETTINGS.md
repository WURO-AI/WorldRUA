# Settings

Everything the code reads from the environment. Put deployment settings in `local.env`. The start scripts and the runners load them without overriding what the environment already has.
Secrets (API keys, `RSR_TOKEN`) belong in the environment, not in those files.

Command-line options of `runner/run_episode.py` override the settings marked *(option)*.

## Where things are

| setting | default | what it is |
|---|---|---|
| `RSR_PLATFORM` | `robotwin` | the daemon's backend: `robotwin` or `libero` (`--platform` on the daemon) |
| `RSR_PYTHON` | `python3` | the Python the start scripts run the harness with (for LIBERO: `bin/libero_python.sh`) |
| `RSR_ENV_SETUP` | none | a shell file sourced before the daemon and `bin/rsr_cli.sh` start (a venv, `LD_LIBRARY_PATH`) |
| `RSR_RUNS` | `<repo>/runs` | where episode directories go |
| `RSR_RUN_DIR` | made from task, seed, time and port | the daemon's run directory for one start (the runner sets it) |
| `RSR_CACHE` | `<repo>/.cache` | generated files: rendered robot descriptions, helper logs |
| `RSR_GPU` | `0` | LIBERO: the card of this process, as nvidia-smi numbers it (`bin/libero_python.sh`) |

## RoboTwin

| setting | default | what it is |
|---|---|---|
| `ROBOTWIN_ROOT` | `<repo>/third_party/RoboTwin` | the RoboTwin 2.0 checkout, with its assets |
| `RSR_ROBOTWIN_CONFIG` | `demo_clean` | task configuration (`--config`) *(option)* |
| `RSR_ROBOTWIN_CAM` | `Large_D435` | camera type: `Large_D435` is 640x480, `D435` the benchmark's own 320x240 |

## LIBERO

| setting | default | what it is |
|---|---|---|
| `RSR_RUNTIME_PYTHON` | required | the Python with torch, cuRobo and `requirements.txt` |
| `LIBERO_PRO_ROOT` | required | a LIBERO or LIBERO-PRO checkout; its `libero` package is imported from it |
| `LIBERO_CONFIG_PATH` | `~/.libero` | the directory of LIBERO's `config.yaml` (LIBERO reads this itself) |
| `LIBERO_SITE_OVERLAY` | none | a directory with LIBERO's own Python packages, put first on `PYTHONPATH` |
| `CUROBO_SOURCE` | none | cuRobo's `src` directory, when used from source |
| `RSR_CUROBO_CONTENT` | from the installed cuRobo | cuRobo's `content` directory (its Franka description) |
| `RSR_EGL_GPU_<n>` | `<n>` | the EGL device index of GPU n (`python tools/egl_devices.py` prints these) |
| `RSR_LIBERO_CAM_W`, `RSR_LIBERO_CAM_H` | `640`, `480` | camera resolution |

## Uncertainty model

Set any subset of the recommended planner defaults in `local.env` or export the
variables before starting the runner. These five settings take precedence over the same entries in
`local.env` when supplied in the environment. The runner forwards them to the robot over SSH. The daemon
reads them once at startup and reports the effective values in `result.json` under `uncertainty`.
Restart the daemon after changing a setting. For a new batch, choose a fresh `--out` directory because
`run_bench.py` skips episodes that already have a result file.

| Setting | Recommended default | Allowed values and effect |
|---|---|---|
| `RSR_K_CONF` | `1.0` | Positive finite multiplier. A larger value requires more clearance for the same uncertainty. The paper uses `2.0` in Eq. (1). |
| `RSR_SIGMA_ROBOT_MM` | `1.5` | Positive finite arm uncertainty in mm. Revisit this value when the robot or its calibration changes. |
| `RSR_PEN_MM` | `1.5` | Positive finite distance in mm. The ordinary clearance check treats smaller distances as contact. The same threshold is used for container clearance. |
| `RSR_RANGE_PERCENTILE` | `10` | A percentile from 0 to 100. The 10th percentile reduces the effect of a few unusually close points. Zero uses the minimum observed distance for Eq. (2). |
| `RSR_QUERY_SIGMA` | `combined` | `combined` reports entity plus payload uncertainty. `entity` reports the entity alone, subtracting the payload's contribution from its precision target (Eq. 3). |

For example, to compare the choices in the main paper, set these three lines in `local.env` and keep the
other two settings at their defaults.

```bash
RSR_K_CONF=2.0
RSR_RANGE_PERCENTILE=0
RSR_QUERY_SIGMA=entity
```

The planner uses a sampled, unsigned distance and a contact threshold. Fitted entities still use fit residuals,
and recalled entities carry extra uncertainty until observed. Changing the query format leaves the motion
verdict unchanged. For a payload clearance `h`, the combined target is `h/k - σ_robot` and the entity target is
`h/k - σ_robot - σ_held`. Displayed targets are floored at zero. The arm-only check uses zero payload uncertainty.

For instruction-only comparisons, use `--criteria off` and the time budgets in Section 4.1 of the paper.

| Benchmark | Runner options |
|---|---|
| RoboTwin 2.0 | `--bench robotwin --time-limit 1800 --criteria off` |
| LIBERO-PRO | `--bench libero --time-limit 2400 --criteria off` |

## The episode

| setting | default | what it is |
|---|---|---|
| `RSR_SEARCH_WORKERS` | `4` | Maximum CPU workers per main daemon for independent paths, capped by CPU affinity. Set to `1` for serial planning. With multiple episodes, budget this many cores per episode. |
| `RSR_TIME_LIMIT` | `900` | seconds on the task clock before an episode counts as failed (`--time-limit`) *(option)* |
| `RSR_CRITERIA` | `off` | use `--criteria on` to add the benchmark's success conditions to the prompt where available *(option)* |
| `RSR_IMAGES` | `1` | research images under the run directory; `0` turns them off |
| `RSR_DEBUG_EXPORT` | unset | `1`: the daemon exports as with `--debug` (scene, timings, twin video, replies) |
| `RSR_STUDY_VARIANT` | unset | a study variant supplied by an external `ablation` package (`docs/GUIDE.md`, "Extension point: study variants") |
| `--scene DIR` (runner only, no variable) | unset | scene memory: the world model and the agent's notebook kept in `DIR` between the tasks of one scene; unset, every episode starts from nothing (`docs/GUIDE.md`, "Scene memory") |

## The agent

| setting | default | what it is |
|---|---|---|
| `RSR_AGENT_CLI` | `claude` | the Claude Code binary (`--agent-backend cc`) |
| `RSR_CODEX_CLI` | `codex` | the Codex CLI binary (`--agent-backend codex`) |
| `RSR_AGENT_MODEL` | `claude-opus-5-5` for Claude Code, CLI configuration for Codex | `--model` takes priority. Codex ignores a `claude-` model inherited from this variable. *(option)* |
| `RSR_AGENT_EFFORT` | `xhigh` | reasoning effort (`--effort`) *(option)* |
| `ANTHROPIC_API_KEY` or `CLAUDE_CODE_OAUTH_TOKEN` | none | how Claude Code authenticates; read by the CLI itself |

## A robot on another machine

| setting | default | what it is |
|---|---|---|
| `RSR_ROBOT_SSH` | unset | `host`, or `host1,host2` for a jump through host1: the daemon runs there |
| `RSR_ROBOT_ROOT` | this repository | this repository's path on that machine |
| `RSR_SSH_MUX` | `0` | `1`: the runner's ssh calls share one connection per hop |

## Access

| setting | default | what it is |
|---|---|---|
| `RSR_TOKEN_DIR` | `~/.rsr` | where each harness keeps its token (`tokens/<host>_<port>`), shared by the daemon and runner |
| `RSR_TOKEN` | unset | the token itself, for a harness reached through a forwarded port: the same value in the daemon's and the runner's environment |

## Helper servers

| setting | default | what it is |
|---|---|---|
| `RSR_SAM2_PYTHON`, `SAM2_CHECKPOINTS`, `RSR_SAM2_SETUP` | none | the SAM2 environment's Python, its checkpoints, an optional file sourced first |
| `RSR_SAM2_MODEL` | `base_plus` | which SAM2 checkpoint the server loads |
| `RSR_SAM2_PORT` | `7711` | its port (also where the harness looks for a server started elsewhere) |
| `RSR_GRASPGEN_PYTHON`, `GRASPGEN_MODELS`, `RSR_GRASPGEN_SETUP` | none | the same for GraspGen |
| `RSR_GRASPGEN_PORT` | `5601` | its port |

## Clients and tools

| setting | default | what it is |
|---|---|---|
| `RSR_PORT` | `5757` | the daemon port `python -m rsr.cli` talks to (`bin/rsr_cli.sh <port>` sets it) |
| `RSR_CLI_TIMEOUT` | `7200` | seconds a client waits for a reply (a program can run long on a slow simulator) |
| `RSR_DEBUG` | unset | set: the agent's `./rsr` also prints timings |
| `RSR_FAKE_PROGRAM`, `RSR_FAKE_DESCRIBE` | unset | what `tools/fake_agent.py` runs and names (`tools/smoke.sh` sets the first) |
| `RSR_SMOKE_OUT`, `RSR_SMOKE_PORT`, `RSR_SMOKE_PYTHON` | a new `/tmp` directory, `5790`, `python3` | where `tools/smoke.sh` puts its episode, its port, the Python that runs the runner |
