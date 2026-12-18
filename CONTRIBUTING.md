# Contributing to WorldRUA

Read the [architecture guide](docs/ARCHITECTURE.md) before changing the harness.
Add task-independent operations in `rsr/skills/` or document them in `agent/skills/`.
Keep the primitives general and keep task-specific hints out of the agent manual and platform profiles.

## Checks

- `python tools/check_structure.py --strict` checks import boundaries and interfaces.
- `python tools/scene_memory_check.py` checks scene memory with synthetic RGB-D data.
- `tools/smoke.sh <platform>` runs an episode with a stand-in agent on an installed benchmark and GPU.

Document new options in [Settings](docs/SETTINGS.md). Describe any changes to agent-facing messages.
For benchmark comparisons, include the task list, seeds, success rate, number of trials, model, effort,
time limit, criteria mode and software versions. See the [evaluation protocol](docs/GUIDE.md#evaluation-protocol).
