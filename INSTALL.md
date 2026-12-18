# Installing WorldRUA

The harness runs in a Python environment of its own choice next to a benchmark; the agent (a CLI) and two optional
helper servers run outside it. Python 3.10 or 3.11 (`scipy==1.10.1` does not support 3.12).

After any of the installations below:

```bash
cp local.env.example local.env                      # fill in the block of your benchmark
python -m rsr.selfcheck --platform <platform>       # reads local.env before checking the platform
tools/smoke.sh <platform>                           # one real episode with a stand-in for the agent (no model)
```

## 1. The harness's own packages

Into the environment the harness will run in (for RoboTwin: the same environment as RoboTwin, which must be
importable from the harness):

```bash
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
git clone --branch v0.7.8 https://github.com/NVlabs/curobo
pip install -e curobo --no-build-isolation
```

- cuRobo must be **v0.7.8**: its `main` branch is a rewrite with a different API. It may also be used from source
  without installing it (`CUROBO_SOURCE=<curobo>/src` for LIBERO, see below).
- `warp-lang` must be a release that still has `warp.torch` (cuRobo v0.7.8 calls it): 1.11.1 is pinned.
- `python -m rsr.selfcheck` reports differences from the package versions pinned in `requirements.txt`.
- `pip install -e .` (optional) makes `rsr` and `runner` importable from anywhere; the start scripts do not need it
  (they put the repository on `PYTHONPATH`). Editable only: the code reads `agent/`, `bin/`, `robots/` and
  `platform_memory/` from the repository, and a plain `pip install .` would leave them behind.

## 2. RoboTwin 2.0

1. Follow the official RoboTwin 2.0 installation instructions and download its assets.
2. `local.env`: `ROBOTWIN_ROOT=<the checkout>` and `RSR_PYTHON=<the environment's python>`.
3. On a machine with several GPUs, SAPIEN's Vulkan renderer opens every card unless the process is restricted to
   one; make `RSR_PYTHON` a wrapper that does so if cards are shared with other people.

The measured profile of the robot (`platform_memory/robotwin2_aloha-agilex.json`) is in the repository.

## 3. LIBERO

The backend drives one LIBERO task (robosuite 1.4 / MuJoCo) with its Franka Panda. It works with LIBERO itself and
with LIBERO-PRO, which adds perturbed suites.

1. **LIBERO or LIBERO-PRO checkout**, not pip-installed: the harness imports its `libero` package from the checkout.
   - LIBERO: https://github.com/Lifelong-Robot-Learning/LIBERO
   - LIBERO-PRO: https://github.com/Zxy-MLlab/LIBERO-PRO
   Two things a checkout needs before it works here:
   - an empty `libero/__init__.py` at the top of the checkout if it has none (so that `libero` is a package when the
     checkout is on `PYTHONPATH`);
   - with torch 2.6 or newer, `torch.load(init_states_path)` in `libero/libero/benchmark/__init__.py` must become
     `torch.load(init_states_path, weights_only=False)` (the initial states are pickled arrays).
2. **LIBERO's own Python packages**: `robosuite==1.4.0`, `mujoco` (3.3.2 was used), `bddl`, `gym==0.25.2`,
   `easydict`, `future`, `numba`, `PyOpenGL`. They can go into the harness's environment, or stay apart from it in a
   directory that `LIBERO_SITE_OVERLAY` names (put on `PYTHONPATH` before everything else; useful when the
   environment is shared with another benchmark whose pins differ).

   Suggested package versions include robosuite 1.4.0, mujoco 3.3.2, bddl 1.0.1, gym 0.25.2 (with gym-notices 0.1.0), easydict 1.13,
   future 1.0.0, numba 0.66.0 (llvmlite 0.48.0), PyOpenGL 3.1.10, glfw 2.10.0, absl-py 2.5.0, etils 1.13.0,
   importlib_resources 7.1.0, termcolor 2.5.0, zipp 4.1.0.

   **One change to robosuite, needed only where a card's EGL index differs from its nvidia-smi index** (step 5):
   robosuite 1.4.0 checks when it is imported that `MUJOCO_EGL_DEVICE_ID` is one of the ids in
   `CUDA_VISIBLE_DEVICES`, and `bin/libero_python.sh` sets the first to the EGL index and the second to the
   nvidia-smi index. In `robosuite/utils/binding_utils.py`, near the top, reduce that assertion to
   `assert MUJOCO_EGL_DEVICE_ID.isdigit()`. Where the two indices agree for the cards you use, unchanged robosuite
   works.
3. **LIBERO's config file**: a directory with a `config.yaml` naming where the checkout's files are, and
   `LIBERO_CONFIG_PATH` pointing at that directory. Without the file, importing `libero` stops to ask for the paths.
   ```yaml
   benchmark_root: /path/to/LIBERO-PRO/libero/libero
   bddl_files: /path/to/LIBERO-PRO/libero/libero/./bddl_files
   init_states: /path/to/LIBERO-PRO/libero/libero/./init_files
   datasets: /path/to/LIBERO-PRO/libero/libero/../datasets
   assets: /path/to/LIBERO-PRO/libero/libero/./assets
   ```
4. **`local.env`** (the LIBERO block of `local.env.example`):
   ```bash
   RSR_PLATFORM=libero
   RSR_PYTHON=/path/to/this/repository/bin/libero_python.sh
   RSR_RUNTIME_PYTHON=/path/to/env/bin/python
   LIBERO_PRO_ROOT=/path/to/LIBERO-PRO
   LIBERO_CONFIG_PATH=/path/to/libero_config
   # LIBERO_SITE_OVERLAY=...   CUROBO_SOURCE=...   RSR_EGL_GPU_<n>=...
   ```
   `bin/libero_python.sh` is the harness's Python for LIBERO on one card: it sets the import path, EGL rendering
   and one cache per card, and takes the card from `RSR_GPU` (nvidia-smi index).
   Use `bin/libero_python.sh -m rsr.selfcheck --platform libero` to check the same interpreter and import paths.
5. **EGL devices.** MuJoCo renders through EGL and chooses its card by EGL device index, which on a machine with
   several cards need not be the nvidia-smi index. `python tools/egl_devices.py` prints the `RSR_EGL_GPU_<n>=<index>`
   lines for `local.env`. Without them a render can land on another card than the one the process computes on.
6. **The robot description** is cuRobo's own Franka description (`robots/panda/curobo.yml` is derived from it); the
   backend finds cuRobo's `content` directory from the installed package, or from `RSR_CUROBO_CONTENT`.
7. **Measured profile** (optional, once): start an episode and run `bin/rsr_cli.sh <port> checkup`. It writes
   `platform_memory/libero_panda.json`; without it the declared joint limits are used.

**Tasks and suites.** A task is `<suite>.<task id>`, for example `libero_10.0`; the seed is the index of the
initial state (0..49). The suites are those the checkout registers in `libero/libero/benchmark/__init__.py`.
LIBERO-PRO's perturbed suites (position swap, object, language, ...) are generated by its own scripts
(`perturbation.py`, `evaluation_config.yaml`) into `bddl_files/<suite>/` and `init_files/<suite>/`; `libero_10_swap`
is the LIBERO-10 suite with object positions swapped.

## 4. The agent

Either of the two CLIs; the runner starts it in a fresh folder per episode.

- **Claude Code** (`--agent-backend cc`, the default): `curl -fsSL https://claude.ai/install.sh | bash`, and
  `ANTHROPIC_API_KEY` or `CLAUDE_CODE_OAUTH_TOKEN` in the runner's environment. The agent always gets an empty
  Claude Code configuration directory, so your own settings, memory and hooks stay out of the episode.
  `RSR_AGENT_CLI` names the binary if it is not `claude` on `PATH`.
- **Codex CLI** (`--agent-backend codex`), logged in the way that CLI wants. `RSR_CODEX_CLI` names the binary if it
  is not `codex` on `PATH`. Without a model override, Codex uses its CLI configuration. Pass `--model` to
  record an explicit model name in `result.json`. The model field is null when the CLI selects the model.

Keep keys in the environment, not in `local.env`.

## 5. Optional helper servers

Each runs as a small local server in its own environment (they pin their own torch); the harness runs without
them and simply does not consult them. `bin/sam2_start.sh` and `bin/graspgen_start.sh` start them when configured;
the runner calls both before every episode.

- **SAM2** (joins pieces of one object that point-cloud clustering split apart):
  ```bash
  git clone https://github.com/facebookresearch/sam2 && git -C sam2 checkout 2b90b9f
  pip install -e sam2            # Python 3.10+, torch 2.x with CUDA
  ```
  Checkpoints: `sam2.1_hiera_base_plus.pt` (and/or tiny, small, large) into a directory.
  `local.env`: `RSR_SAM2_PYTHON=<that env>/bin/python`, `SAM2_CHECKPOINTS=<the directory>`.
- **GraspGen** (a second opinion on grasps when the geometric sampler finds only weak ones):
  ```bash
  git clone https://github.com/NVlabs/GraspGen && git -C GraspGen checkout 2dd8852
  ```
  Follow its README (`pointnet2_ops` is compiled; torch 2.1 + CUDA 12.1 in its own environment). Checkpoints: the
  GraspGenModels release into a directory.
  `local.env`: `RSR_GRASPGEN_PYTHON=<that env>/bin/python`, `GRASPGEN_MODELS=<the directory>`.

`RSR_SAM2_PORT` (7711) and `RSR_GRASPGEN_PORT` (5601) move them, or point the harness at servers started elsewhere.

## 6. Access tokens

Nothing to install. A daemon writes its token to `~/.rsr/tokens/` when it starts and its runner reads it there; the
directory must be the same for both and readable by you only. `RSR_TOKEN_DIR` moves it (for example when the daemon
runs in a container with another home directory: set it in `local.env`, which both sides read). The file is named
after the machine's host name and the port, so a container must have the host's name (Docker gives it that with host
networking) or the two sides will look for different files; use `RSR_TOKEN` then. When the daemon and
the runner are on different machines and joined by a forwarded port there is no shared file: put the same value in
`RSR_TOKEN` in the environment of both. See "Security" in
`docs/GUIDE.md`.
