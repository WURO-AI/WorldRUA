"""Geometry a program asks for: a pixel as a point, what is reachable, aligning a held feature with a
target, a hinge from two faces. The functions take the program's geo object."""
from __future__ import annotations

from rsr.base import geom as G
from rsr.primitives.timing import timed
from rsr.base.clock import PlanningClock
from rsr.motion.judge import plan_route
import numpy as np


@timed
def side_cavity(geo, entity):
    """Fit a side opening and suggest wrist views when its floor or mouth is unconfirmed."""
    return geo.ctx.H.side_cavity(entity,retain=geo.ctx.mode=="real")


def point(geo, camera, u, v):
    from rsr.perception.evidence import observed_point
    return observed_point(geo.ctx.H,camera,u,v)


def reachable(geo, arm, T):
    name = arm if isinstance(arm, str) else arm.name
    ctx = geo.ctx
    ok, _, diag = ctx.H.twin.ik(name, T, ctx.q)
    # A loop can ask about the same pose twice (logging it and testing it).
    seen = ctx.slots.setdefault("endpoint_checks", {}).setdefault((name, ctx.i), set())
    if len(seen) < 3:
        seen.add(np.round(np.asarray(T, dtype=float), 5).tobytes())
    if len(seen) == 3:
        ctx.search_stats["multiple_endpoints"] = True
    return ok, diag


@timed
def find_path(geo, arm, paths, *, linear=False, budget_s=10.):
    """Return the first feasible free-motion route in preference order."""
    if not np.isfinite(budget_s) or budget_s <= 0:
        raise ValueError("budget_s must be finite and positive")
    ctx = geo.ctx
    ctx.search_stats["find_path_calls"] += 1
    name = arm if isinstance(arm, str) else arm.name
    clock = PlanningClock()
    deadline = clock.monotonic() + budget_s
    geo.why = []

    if name not in ctx.arms:
        raise ValueError(f"no arm named {name!r}")
    routes = [[(ctx.H.twin.valid_pose(pose), linear) for pose in route] for route in paths]
    if not routes or not all(routes):
        raise ValueError("provide nonempty paths, each a list of 4x4 TCP poses")
    for route, (motions, reason) in ctx.search(routes, plan_route, name, deadline=deadline):
        if motions:
            geo.why = []
            ctx.search_stats["find_path_found"] += 1
            ctx.save_certificates(motions)
            return [pose.copy() for pose, _ in route]
        geo.why.append(reason)
    if clock.monotonic() >= deadline and "path search budget reached" not in geo.why:
        geo.why.append("path search budget reached")
    return []


def align(geo, T_tcp, src_point, src_axis, dst_point, dst_axis, spin=0.0):
    """New TCP pose that carries a feature of the held object onto a target: after the motion,
    src_point lands on dst_point and src_axis points along dst_axis. spin rotates about dst_axis."""
    a, b = G.unit(src_axis), G.unit(dst_axis)
    v = np.cross(a, b)
    s, cth = np.linalg.norm(v), float(a @ b)
    if s < 1e-8:
        R = np.eye(3) if cth > 0 else G.rot(G.unit(np.cross(a, [1, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1, 0])), np.pi)
    else:
        R = G.rot(v / s, np.arctan2(s, cth))
    R = G.rot(b, spin) @ R
    T = np.eye(4)
    T[:3, :3] = R @ T_tcp[:3, :3]
    T[:3, 3] = R @ (T_tcp[:3, 3] - np.asarray(src_point, dtype=float)) + np.asarray(dst_point, dtype=float)
    return T


def hinge_from_planes(geo, plane_before, plane_after):
    """Hinge line of a door from its face before and after it moved a little: the line where
    the two planes meet. Returns (point, axis, angle_rad); axis points up when the hinge is vertical."""
    n1, c1 = G.unit(plane_before["normal"]), np.asarray(plane_before["center"], dtype=float)
    n2, c2 = G.unit(plane_after["normal"]), np.asarray(plane_after["center"], dtype=float)
    ax = np.cross(n1, n2)
    ang = float(np.arcsin(min(1.0, np.linalg.norm(ax))))
    if ang < 0.02:
        raise ValueError("the two faces are parallel: the door has not turned enough to locate its hinge")
    ax = G.unit(ax)
    A = np.stack([n1, n2, ax])
    pt = np.linalg.solve(A, np.array([n1 @ c1, n2 @ c2, ax @ (c1 + c2) / 2]))
    if ax[2] < 0:
        ax = -ax
    return pt, ax, ang


def held_points(geo, arm):
    """Current world points of what the arm holds (None if nothing)."""
    name = arm if isinstance(arm, str) else arm.name
    return geo.ctx.H.twin.held_points(name, geo.ctx.q)
