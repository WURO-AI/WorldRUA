<div align="center">

# WorldRUA: Zero-Shot Robot-Use Agents with a Built-in World Model

Guangyang Wu, Wenting Luan, Zhibin Qin, Xiufeng Song, Wenzhen Li, Xinchao Wang, Yongbin Zheng, Xiaohong Liu

[![WURO](https://img.shields.io/badge/WURO-Research-171e22.svg)](https://github.com/WURO-AI)
[![Installation](https://img.shields.io/badge/Setup-Installation-2563eb.svg)](INSTALL.md)
[![Evaluation](https://img.shields.io/badge/Guide-Evaluation-16836b.svg)](docs/GUIDE.md#evaluation-protocol)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

</div>

<h2 align="center">Just enough world to act.</h2>

- **One harness.** An off-the-shelf LLM writes and runs robot programs through WorldRUA.
- **Active perception.** The LLM chooses where to look and when to move the camera closer.
- **On-demand modeling.** It refines the world model only where the next move demands precision.

<p align="center">
  <a href="assets/worldrua.mp4?raw=true"><img src="assets/hero/tasks.webp" width="100%" alt="Three tasks in rotation. The robot inspects a nearby moka pot, locates a clock button and identifies a red stapler. Each scene shows the robot beside its world model."></a>
  <br>
  <a href="assets/worldrua.mp4?raw=true"><strong>▶ Watch all six tasks · 7:11</strong></a> &nbsp;·&nbsp; <a href="assets/six-tasks.jpg">Task gallery</a>
</p>

## ✨ Highlights

- **RoboTwin 2.0** · **90.6%** success vs. 74.0% for OpenRUA, with **60% less time** per episode.
- **LIBERO-PRO** · **82.0%** success vs. 63.6% for OpenRUA, with **78% fewer steps** per episode.

## 🔬 Under the hood

<p align="center">
  <img src="assets/pipeline.png" width="98%" alt="WorldRUA checks motion clearance against uncertainty and identifies the surface that needs a closer look.">
</p>

If the harness cannot tell whether a move fits, it reports which surface is uncertain and how precisely it needs to be measured. The agent can inspect it or revise the program. The robot executes only the steps that pass rehearsal.

[Architecture](docs/ARCHITECTURE.md) · [Agent manual](agent/CLAUDE.md) · [Scene memory](docs/GUIDE.md#scene-memory)

## 📊 Benchmark results

Each pair compares OpenRUA and WorldRUA with the same agent model. The two benchmark comparisons in Highlights use Opus 5.5.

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
  title  = {{WorldRUA}: Zero-Shot Robot-Use Agents with a Built-in World Model},
  author = {Guangyang Wu and Wenting Luan and Zhibin Qin and Xiufeng Song and
            Wenzhen Li and Xinchao Wang and Yongbin Zheng and Xiaohong Liu},
  year   = {2026},
  url    = {https://github.com/WURO-AI/WorldRUA}
}
```

## 📄 License

WorldRUA’s original code is licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) and the [third-party notices](THIRD_PARTY_NOTICES.md) for the terms covering dependencies and adapted files.

- **cuRobo v0.7.8** is required. Its NVIDIA License limits use to **non-commercial research or evaluation**. The [Panda configuration](robots/panda/curobo.yml) derived from cuRobo carries the same restriction.
- The optional GraspGen helper also uses software and weights subject to NVIDIA’s non-commercial terms.
- The adapted RoboTwin robot configurations retain their [MIT license](licenses/MIT-RoboTwin.txt). Benchmarks, simulators, datasets and model weights have their own licenses.
