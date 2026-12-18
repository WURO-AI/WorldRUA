"""Check that this machine can run the harness and the agent, and say what is missing.

    python -m rsr.selfcheck [--platform robotwin|libero]

Exit code 0 when everything required is in place (optional helpers may be absent).
"""
from __future__ import annotations

import argparse
import importlib
import os
import shutil
import socket
import sys

PINS = {"numpy": "1.26.4", "scipy": "1.10.1", "open3d": "0.18.0", "mplib": "0.2.1", "trimesh": "4.4.3",
        "warp": "1.11.1", "torch": "2.9.1"}
OK, BAD, OPT = "ok  ", "FAIL", "--  "


def line(state, what, detail=""):
    print(f"[{state}] {what}" + (f": {detail}" if detail else ""))
    return state != BAD


def version_of(mod):
    try:
        m = importlib.import_module(mod)
        return getattr(m, "__version__", "?")
    except Exception as e:
        return e


def main():
    from rsr.base.env import load_env

    load_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", default=os.environ.get("RSR_PLATFORM", "robotwin"),
                    help="robotwin or libero (default: RSR_PLATFORM or robotwin)")
    a = ap.parse_args()
    from rsr.base import config
    good = True

    def profile(name):
        """The platform's measured profile (joint ranges and gripper as the robot really has them)."""
        prof = os.path.join(config.ROOT, "platform_memory", name + ".json")
        line(OK if os.path.exists(prof) else OPT, "measured robot profile",
             prof if os.path.exists(prof) else "absent: the declared joint limits are used; run "
             "`bin/rsr_cli.sh <port> checkup` once on a live episode to measure them")

    good &= line(OK if sys.version_info >= (3, 10) else BAD, "python", sys.version.split()[0])
    for mod, want in PINS.items():
        v = version_of(mod)
        if isinstance(v, Exception):
            good &= line(BAD, mod, f"not importable ({v})")
        else:
            same = str(v).split("+")[0] == want
            line(OK if same else OPT, mod, v + ("" if same else f" (developed with {want})"))
    try:
        import torch
        good &= line(OK if torch.cuda.is_available() else BAD, "CUDA from torch",
                     torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU visible")
    except Exception as e:
        good &= line(BAD, "torch", str(e))
    try:
        import curobo
        from curobo.wrap.reacher.ik_solver import IKSolver  # noqa: F401  (the v0.7.x API the harness uses)
        good &= line(OK, "cuRobo", getattr(curobo, "__version__", "?"))
    except Exception as e:
        good &= line(BAD, "cuRobo (v0.7.8, v1 API)", f"{type(e).__name__}: {e}")
    try:
        import rerun  # noqa: F401
        line(OK, "rerun (recordings with --debug)")
    except Exception:
        line(OPT, "rerun", "absent: --debug runs will not write run.rrd")

    if a.platform == "robotwin":
        from rsr.platforms import robotwin
        root = robotwin.ROBOTWIN
        has = os.path.isdir(os.path.join(root, "envs")) and os.path.isdir(os.path.join(root, "assets", "embodiments", "aloha-agilex"))
        good &= line(OK if has else BAD, "RoboTwin", root + ("" if has else " (set ROBOTWIN_ROOT; run its asset download)"))
        if has:
            try:
                for arm in ("left", "right"):
                    p = config.render(os.path.join(config.ROBOTS, "aloha-agilex", f"curobo_{arm}.yml"),
                                      f"robots/aloha-agilex/curobo_{arm}.yml", ROBOTWIN_ROOT=root)
                    for key in ("urdf_path", "collision_spheres"):
                        val = [l.split(":", 1)[1].strip() for l in open(p) if l.strip().startswith(key)][0]
                        if not os.path.exists(val):
                            raise FileNotFoundError(val)
                line(OK, "robot description (cuRobo files for aloha-agilex)")
            except Exception as e:
                good &= line(BAD, "robot description", str(e))
        profile("robotwin2_aloha-agilex")
    elif a.platform == "libero":
        # importing libero without its config.yaml stops to ask where its files are: look for the file first
        cfg = os.path.join(os.environ.get("LIBERO_CONFIG_PATH") or os.path.expanduser("~/.libero"), "config.yaml")
        if not os.path.exists(cfg):
            good &= line(BAD, "LIBERO", f"no {cfg} (set LIBERO_CONFIG_PATH; INSTALL.md says what goes in it)")
        else:
            for mod in ("robosuite", "mujoco", "libero"):
                v = version_of(mod)
                good &= line(BAD if isinstance(v, Exception) else OK, mod, f"not importable ({v})" if isinstance(v, Exception) else str(v))
            try:
                from libero.libero import get_libero_path
                missing = [k for k in ("bddl_files", "init_states", "assets") if not os.path.isdir(get_libero_path(k))]
                good &= line(BAD if missing else OK, "LIBERO files", f"missing in {cfg}: {', '.join(missing)}" if missing else cfg)
            except Exception as e:
                good &= line(BAD, "LIBERO files", f"{type(e).__name__}: {e}")
        try:
            from rsr.platforms import libero
            franka = os.path.join(libero.curobo_content(), "configs", "robot", "franka.yml")
            good &= line(OK if os.path.exists(franka) else BAD, "robot description (cuRobo's Franka files)",
                         franka + ("" if os.path.exists(franka) else " not found (set RSR_CUROBO_CONTENT to cuRobo's content directory)"))
        except Exception as e:
            good &= line(BAD, "robot description", f"{type(e).__name__}: {e}")
        profile("libero_panda")
    else:
        good &= line(BAD, "platform", f"{a.platform!r} is not one of robotwin, libero")

    for name, port in (("SAM2 server", config.SAM2_PORT), ("GraspGen server", config.GRASPGEN_PORT)):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            line(OK, name, f"port {port}")
        except OSError:
            line(OPT, name, f"not running on port {port} (optional; bin/*_start.sh starts it if configured)")

    # the agent: either of the two the runner can start (--agent-backend cc | codex); one is enough
    cli = os.environ.get("RSR_AGENT_CLI", "claude")
    has_cli = shutil.which(cli)
    cred = next((k for k in ("ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN") if os.environ.get(k)), None)
    claude_ok = bool(has_cli and cred)
    line(OK if claude_ok else OPT, "agent: Claude Code (--agent-backend cc)",
         f"{has_cli}, authenticates with {cred}" if claude_ok else
         (f"{cli} not on PATH" if not has_cli else "neither ANTHROPIC_API_KEY nor CLAUDE_CODE_OAUTH_TOKEN is set"))
    codex = shutil.which(os.environ.get("RSR_CODEX_CLI", "codex"))
    line(OK if codex else OPT, "agent: Codex CLI (--agent-backend codex)",
         f"{codex} (its own login is not checked here)" if codex else "not on PATH (RSR_CODEX_CLI names it)")
    good &= line(OK if (claude_ok or codex) else BAD, "an agent the runner can start",
                 "" if (claude_ok or codex) else "set up one of the two above (where the runner runs: this line does "
                 "not matter on a machine or in a container that only hosts the daemon)")
    print("\nready" if good else "\nnot ready: fix the FAIL lines above")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
