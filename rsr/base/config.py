"""Where things are on this machine. The only module that knows paths and service ports.

Everything can be set from the environment; `local.env` in the repository root (copied from `local.env.example`)
is read by the start scripts, so a deployment is described in one file and the code stays the same everywhere.
"""
from __future__ import annotations

import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # this checkout, wherever it is
CACHE = os.environ.get("RSR_CACHE", os.path.join(ROOT, ".cache"))                # generated files (robot configs, ...)
RUNS = os.environ.get("RSR_RUNS", os.path.join(ROOT, "runs"))                     # one directory per episode
ROBOTS = os.path.join(ROOT, "robots")                                              # robot descriptions shipped with us
SERVICES = os.path.join(ROOT, "services")                                          # optional model servers
PLATFORM = os.environ.get("RSR_PLATFORM", "robotwin")                              # default backend (rsr.platforms)
TIME_LIMIT_S = float(os.environ.get("RSR_TIME_LIMIT", "900"))                    # task clock limit; --time-limit overrides

GRASPGEN_PORT = int(os.environ.get("RSR_GRASPGEN_PORT", "5601"))                  # optional helpers; absent = not used
SAM2_PORT = int(os.environ.get("RSR_SAM2_PORT", "7711"))
SAM2_RPC_DIR = os.path.join(SERVICES, "sam2")


def render(template: str, out_name: str, **values) -> str:
    """Fill ${NAME} placeholders of a shipped template (e.g. a robot description that refers to a benchmark's
    assets) and write it under the cache. Returns the path of the filled file."""
    text = open(template).read()
    for k, v in values.items():
        text = text.replace("${" + k + "}", str(v))
    if "${" in text:
        raise ValueError(f"{template}: unfilled placeholder in {text[text.index('${'):text.index('${') + 40]!r}")
    path = os.path.join(CACHE, out_name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path) or open(path).read() != text:
        with open(path, "w") as f:
            f.write(text)
    return path
