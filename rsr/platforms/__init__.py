"""Platform backends: the only code that knows a particular simulator or robot.

    from rsr.platforms import load
    world = load("robotwin")(task, seed=0)

To add a platform, write one module here with a class that implements rsr.platforms.base.Platform and add
it to REGISTRY. Nothing else in the harness changes.
"""
from __future__ import annotations

import importlib

REGISTRY = {
    "robotwin": ("rsr.platforms.robotwin", "RoboTwin"),      # RoboTwin 2.0 (SAPIEN), aloha-agilex dual arm
    "libero": ("rsr.platforms.libero", "Libero"),            # LIBERO (robosuite 1.4 / MuJoCo), Franka Panda
}


def load(name: str):
    if name not in REGISTRY:
        raise KeyError(f"unknown platform {name!r}; known: {sorted(REGISTRY)}")
    mod, cls = REGISTRY[name]
    return getattr(importlib.import_module(mod), cls)
