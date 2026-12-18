"""Platform check-up: find out, once per robot, what it can really do, and keep that as the platform's profile.

A robot's description files say what its joints are allowed to do; they do not always say what happens when
they do it. An arm may meet itself, or stall, well inside its declared range. A planner that trusts the files
then plans to poses the arm cannot hold, and the task dead-locks on moves that "should" work.

The check-up drives every joint of every arm through its declared range from a few standing postures, with the
contact guard on, and notes where it stops. A stop that the harness's own model explains (its collision model
of the robot, the table, the scene it has just looked at) is not news. A stop it cannot explain is a limit of
the real machine that the description lacks: it goes into the profile and from then on bounds every plan.

The profile belongs to the platform (one robot on one platform), not to a task: it is stored next to the
platform memory and loaded whenever the harness starts on that platform.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from .base import config

CONTROL_DT = 1.0 / 250.0


def profile_path(platform: str) -> str:
    return os.path.join(config.ROOT, "platform_memory", platform.replace("/", "_") + ".json")


def load(platform: str):
    try:
        with open(profile_path(platform)) as f:
            return json.load(f)
    except OSError:
        return None


def apply(spec: dict, profile) -> list:
    """Tighten the declared joint limits with the measured ones. Returns what changed, for the log."""
    changed = []
    if not profile:
        return changed
    for name, (lo, hi) in profile.get("joint_limits", {}).items():
        dlo, dhi = spec["joint_limits"].get(name, (-np.inf, np.inf))
        nlo, nhi = max(lo, dlo), min(hi, dhi)
        if (nlo, nhi) != (dlo, dhi):
            spec["joint_limits"][name] = (nlo, nhi)
            changed.append(f"{name}: [{nlo:.2f}, {nhi:.2f}] (declared [{dlo:.2f}, {dhi:.2f}])")
    return changed


def _ramp(q_from, q_to, speed):
    n = int(max(2, np.abs(q_to - q_from).max() / (speed * CONTROL_DT)))
    s = np.linspace(0.0, 1.0, n)
    s = 3 * s ** 2 - 2 * s ** 3                      # ease in and out
    pos = q_from[None] + s[:, None] * (q_to - q_from)[None]
    return {"position": pos, "velocity": np.gradient(pos, CONTROL_DT, axis=0)}


def run(H, span=2.6, speed=0.6, err=0.10, margin=0.05):
    """Run the check-up on harness H (a daemon with a live episode whose table is mostly clear).
    Returns the profile and writes it to the platform's profile file."""
    tw, real, t0 = H.twin, H.real, time.time()
    H.look(list(H.fixed_cams))                       # so that "the table" and "the scene" are known
    table_z = H.model.table["z"] if H.model.table else -np.inf
    scene = H.model.static_points()
    from scipy.spatial import cKDTree
    scene_tree = cKDTree(scene) if len(scene) else None
    declared = H.spec["joint_limits"]
    prof = {"platform": H.spec["platform"], "measured": time.strftime("%Y-%m-%d"), "joint_limits": {},
            "sweeps": [], "gripper": {}, "notes": []}

    def explained(arm, q_full):
        """Does the harness's own model account for a stop at this posture?"""
        if tw.planner[arm].check_for_self_collision(q_full):
            return "robot's own collision model"
        pts = tw.moving_points(arm, q_full)
        if pts[:, 2].min() < table_z + 0.02:
            return "table"
        if scene_tree is not None and scene_tree.query(pts, k=1)[0].min() < 0.02:
            return "scene"
        return None

    def goto(arm, q_arm):
        now = real.qpos()[tw.arm_idx[arm]]
        if np.abs(now - q_arm).max() > 1e-3:
            real.execute({arm: _ramp(now, np.asarray(q_arm, dtype=float), 0.8)})

    for arm in tw.ARMS:
        idx, names = tw.arm_idx[arm], H.spec["arms"][arm]["joints"]
        home = np.asarray(H.home_q, dtype=float)[idx]
        bases = [home] + [np.asarray(q, dtype=float) for q in tw.ready_postures.get(arm, [])[:2]]
        found = {}                                   # (joint, sign) -> list of unexplained stop values
        for b, qb in enumerate(bases):
            for j, name in enumerate(names):
                lo, hi = declared.get(name, (-np.inf, np.inf))
                for sgn in (1, -1):
                    goto(arm, qb)
                    q_from = real.qpos()[idx]
                    q_to = q_from.copy()
                    q_to[j] = float(np.clip(q_from[j] + sgn * span, lo, hi))
                    if abs(q_to[j] - q_from[j]) < 0.05:
                        continue
                    ex = real.execute({arm: _ramp(q_from, q_to, speed)}, guard={"arm": arm, "err": err})
                    q_now = real.qpos()
                    val = float(q_now[idx][j])
                    rec = {"arm": arm, "joint": name, "base": b, "dir": sgn, "asked": round(float(q_to[j]), 3),
                           "reached": round(val, 3), "stopped": bool(ex["stopped"])}
                    if ex["stopped"]:
                        beyond = q_now.copy()
                        beyond[idx[j]] = val + sgn * 0.08
                        why = explained(arm, beyond) or explained(arm, q_now)
                        rec["explained_by"] = why
                        if why is None:
                            found.setdefault((j, sgn), []).append(val)
                    prof["sweeps"].append(rec)
        goto(arm, home)
        for (j, sgn), vals in found.items():
            name = names[j]
            lo, hi = prof["joint_limits"].get(name, list(declared.get(name, (-10.0, 10.0))))
            if sgn > 0:
                hi = min(hi, min(vals) - margin)     # the most cautious of the postures tried
            else:
                lo = max(lo, max(vals) + margin)
            prof["joint_limits"][name] = [round(float(lo), 3), round(float(hi), 3)]
            prof["notes"].append(f"{name} stops at {min(vals) if sgn > 0 else max(vals):+.2f} rad going "
                                 f"{'up' if sgn > 0 else 'down'} with nothing in the model in its way "
                                 f"(declared {'upper' if sgn > 0 else 'lower'} limit {declared.get(name, (0, 0))[sgn > 0]:+.2f})")
        closed = real.gripper(arm, 0.0)["gap"]
        opened = real.gripper(arm, 1.0)["gap"]
        prof["gripper"][arm] = {"closed_gap_m": round(float(closed), 4), "open_gap_m": round(float(opened), 4)}
    prof["took_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(profile_path(prof["platform"])), exist_ok=True)
    with open(profile_path(prof["platform"]), "w") as f:
        json.dump(prof, f, indent=1)
    return prof
