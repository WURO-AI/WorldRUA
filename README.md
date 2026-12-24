<div align="center">

# WorldRUA: Zero-Shot Robot-Use Agents with a Built-in World Model

Guangyang Wu<sup>1,2,*</sup>, Zhibin Qin<sup>2,*</sup>, Wenting Luan<sup>3,*</sup>, Xiufeng Song<sup>1</sup>, Wenzhen Li<sup>1</sup>, Xinchao Wang<sup>2</sup>, Yongbin Zheng<sup>3</sup>, Xiaohong Liu<sup>1,4,&dagger;</sup>

<sup>*</sup>Equal contribution &nbsp; <sup>&dagger;</sup>Corresponding author

<sup>1</sup>Shanghai Jiao Tong University &nbsp; <sup>2</sup>National University of Singapore &nbsp; <sup>3</sup>National University of Defense Technology &nbsp; <sup>4</sup>Shanghai Innovation Institute

[![arXiv](https://img.shields.io/badge/arXiv-2612.38306-b31b1b.svg)](https://arxiv.org/abs/2612.38306)
[![Project Page](https://img.shields.io/badge/Project-Page-2ea44f.svg)](https://wuro-ai.github.io/WorldRUA/)
[![Installation](https://img.shields.io/badge/Setup-Installation-2563eb.svg)](INSTALL.md)
[![Evaluation](https://img.shields.io/badge/Guide-Evaluation-16836b.svg)](docs/GUIDE.md#evaluation-protocol)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![WURO · World Understanding & Robotics](https://wuro-ai.github.io/badge/wuro.svg)](https://wuro-ai.github.io/)

</div>

<h2 align="center">One hand holds. The other looks.</h2>

<p align="center">With WorldRUA, an off-the-shelf LLM can operate a robot zero-shot:<br>the robot looks where it needs to and rehearses every move in its own world model before making it.</p>

- **Active perception.** When a rehearsal cannot decide, a camera goes to look. The LLM picks which camera, from which side and how close.
- **Rehearsal first.** Every program is rehearsed in a world model the robot builds from its own cameras, precise only where the next move needs it. Only what passes reaches the robot.
- **One harness, zero-shot.** No robot data and no demonstrations. The same harness and the same manual for every task.

<p align="center">
  <a href="https://wuro-ai.github.io/WorldRUA/"><img src="assets/hero_mug.webp" width="100%" alt="Hanging a mug on a rack, start to finish. The robot glances at the scene, looks at the mug up close, grasps it and passes it to the other hand. The rehearsal of the hang cannot decide, so the free hand's wrist camera looks at the rack. Rehearsed again in the world model, the move passes, and the mug goes on the hook."></a>
  <br>
  <a href="assets/worldrua.mp4?raw=true"><strong>▶ Watch all six tasks · 7:11</strong></a> &nbsp;·&nbsp; <a href="assets/six-tasks.jpg">Task gallery</a>
</p>

## 📢 News

- **2026-12** Paper on [arXiv](https://arxiv.org/abs/2612.38306), code released.

## ✨ Highlights

- **RoboTwin 2.0** · **90.6%** success vs 74.0% for OpenRUA with the same LLM, in **60% less time** per episode.
- **LIBERO-PRO** (LIBERO-10 position swap) · **82.0%** success vs 63.6% for OpenRUA with the same LLM, with **78% fewer environment steps** per episode.
- **Real robot** · the same harness runs a two-armed robot without change: **8 of 12** trials completed with no human intervention.

## 🔬 Under the hood

<p align="center">
  <img src="assets/pipeline.png" width="98%" alt="WorldRUA checks the clearance of a motion against the uncertainty of its world model and names the object that needs a closer look.">
</p>

When a rehearsal cannot decide whether a move fits, the harness names the object in doubt and how precisely it must be seen. The LLM can send a camera to look or revise the program. Only the steps that pass rehearsal reach the robot.

[Architecture](docs/ARCHITECTURE.md) · [Agent manual](agent/CLAUDE.md) · [Scene memory](docs/GUIDE.md#scene-memory)

## 📊 Benchmark results

Each pair compares OpenRUA and WorldRUA with the same LLM; the Highlights use Opus 5.5. These numbers are the paper's additional-baselines tables. The paper's main tables compare with ORA, which reaches 85.0% on RoboTwin 2.0 with Opus 5.5.

### RoboTwin 2.0

Each method runs 50 tasks with five seeds per task in both clean and randomized scenes. Mean success covers all 500 episodes.

| Agent model | Method | Clean ↑ | Randomized ↑ | Mean success ↑ | Min/episode ↓ |
|:---|:---|---:|---:|---:|---:|
| Opus 5.5 | OpenRUA | 82.4% | 65.6% | 74.0% | 20.0 |
| Opus 5.5 | **WorldRUA** | **96.4%** | **84.8%** | **90.6%** | **8.0** |
| DeepSeek | OpenRUA | 36.0% | 30.0% | 33.0% | 24.3 |
| DeepSeek | **WorldRUA** | **80.4%** | **73.6%** | **77.0%** | **9.5** |

### LIBERO-PRO

The LIBERO-10 position-swap suite covers ten tasks with 50 initial states each. Time, environment steps and model calls are averages over all 500 episodes.

| Agent model | Method | Success ↑ | Min/episode ↓ | Env. steps ↓ | Model calls ↓ |
|:---|:---|---:|---:|---:|---:|
| Opus 5.5 | OpenRUA | 63.6% | 31.1 | 4,452 | 106.5 |
| Opus 5.5 | **WorldRUA** | **82.0%** | **9.8** | **966** | **25.8** |
| DeepSeek | OpenRUA | 46.6% | 35.5 | 5,061 | 111.6 |
| DeepSeek | **WorldRUA** | **71.4%** | **12.9** | **1,061** | **54.9** |

### Real robot

A two-armed ARX X5 with one fixed and two wrist RGB-D cameras, driven by the same harness and manual as in simulation, with Opus 5.5. Each task has four stages and is run four times; a trial counts when all four stages succeed with no human intervention.

| Task | Trials completed ↑ |
|:---|---:|
| Pipetting | 3 of 4 |
| Egg placement | 2 of 4 |
| Block stacking | 3 of 4 |
| **All** | **8 of 12** |

Counted per stage, 43 of 48 succeed.

## 🛠️ Quick start

Follow the [installation guide](INSTALL.md) for Python 3.10 or 3.11, CUDA, cuRobo v0.7.8 and your benchmark. Configure Claude Code or the Codex CLI for agent runs. Read the [security guidance](docs/GUIDE.md#security) before giving an agent shell access.

For RoboTwin, copy the configuration template once, then set `ROBOTWIN_ROOT` and `RSR_PYTHON` in `local.env`.

```bash
cp local.env.example local.env
```

Check the installation, then try one episode with a stand-in agent.

```bash
python -m rsr.selfcheck --platform robotwin
tools/smoke.sh robotwin
```

Run one task with the configured agent or evaluate an [example batch](examples/robotwin.jsonl).

```bash
python runner/run_episode.py --bench robotwin --task hanging_mug --seed 100000 \
    --instruction "Hang the mug on the rack." --config demo_clean --out runs/mug

python runner/run_bench.py --bench robotwin --episodes examples/robotwin.jsonl --out runs/robotwin
```

For LIBERO, follow the [LIBERO setup](INSTALL.md#3-libero) and run the [example batch](examples/libero.jsonl).

```bash
bin/libero_python.sh -m rsr.selfcheck --platform libero
python runner/run_bench.py --bench libero --episodes examples/libero.jsonl --out runs/libero
```

**Evaluation settings.** The runner defaults to `--criteria off` and a 900-second time limit. The benchmark still judges success. For the benchmark protocol above, set `--time-limit 1800` on RoboTwin and `--time-limit 2400` on LIBERO-PRO.

The recommended planner defaults are configurable in `local.env`. See the [settings guide](docs/SETTINGS.md#uncertainty-model) for units and valid ranges.

| Clearance multiplier | Arm uncertainty | Contact threshold | Range percentile | Query uncertainty |
|:---:|:---:|:---:|:---:|:---:|
| `RSR_K_CONF` | `RSR_SIGMA_ROBOT_MM` | `RSR_PEN_MM` | `RSR_RANGE_PERCENTILE` | `RSR_QUERY_SIGMA` |
| 1.0 | 1.5 mm | 1.5 mm | 10 | `combined` |

Use a fresh `--out` directory when changing settings. Existing results are reused. Check `tasks._all.complete` in `summary.json` before reporting a batch. [Incomplete batches](docs/GUIDE.md#what-an-episode-leaves-behind) have a null overall success rate.

## 📖 Citation

```bibtex
@misc{wu2026worldrua,
  title         = {{WorldRUA}: Zero-Shot Robot-Use Agents with a Built-in World Model},
  author        = {Guangyang Wu and Zhibin Qin and Wenting Luan and
                   Xiufeng Song and Wenzhen Li and Xinchao Wang and
                   Yongbin Zheng and Xiaohong Liu},
  year          = {2026},
  eprint        = {2612.38306},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.38306},
}
```

## 📄 License

WorldRUA’s original code is licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) and the [third-party notices](THIRD_PARTY_NOTICES.md) for the terms covering dependencies and adapted files.

- **cuRobo v0.7.8** is required. Its NVIDIA License limits use to **non-commercial research or evaluation**. The [Panda configuration](robots/panda/curobo.yml) derived from cuRobo carries the same restriction.
- The optional GraspGen helper also uses software and weights subject to NVIDIA’s non-commercial terms.
- The adapted RoboTwin robot configurations retain their [MIT license](licenses/MIT-RoboTwin.txt). Benchmarks, simulators, datasets and model weights have their own licenses.
