"""Where to hold a wrist camera to see something. The functions take the program's geo object."""
from __future__ import annotations

from rsr.base import geom as G
from rsr.primitives.timing import timed
import numpy as np
from rsr.base.policy import policy


@timed
def look_at(geo, arm, point, dist=0.25, direction=None, only_if_clear=False, *, favor_new_view=False):
    """TCP pose that aims the arm's wrist camera at `point` from `dist` metres away.
    direction: viewing direction (3-vector). A checked look can also search
    nearby distances and unobstructed viewing directions."""
    if not policy(geo.ctx.H, "active_views"):
        return None
    H, c = geo.ctx.H, geo.ctx
    name = arm if isinstance(arm, str) else arm.name
    T_tcp_cam = G.inv(H.twin.tcp(name, c.q)) @ H.twin.link_T(H.twin.camera_link[name], c.q)
    point = np.asarray(point, dtype=float)
    distances = [dist]
    if direction is not None:
        dirs = [G.unit(direction)]
    elif only_if_clear:
        vertical = np.array([0., 0., 1.])
        offset = point[:2] - H.twin.shoulder(name, c.q)[:2]
        toward = G.unit(np.r_[offset, 0.]) if np.linalg.norm(offset) > .03 else np.array([0., 1., 0.])
        side = np.cross(vertical, toward)
        dirs = [G.unit(d) for d in (
            .6 * toward - vertical, -vertical, toward - .65 * vertical,
            .65 * toward + .70 * side - vertical, .65 * toward - .70 * side - vertical,
            side - .60 * vertical, -side - .60 * vertical, -toward - vertical,
        )]
        distances.extend(d for d in (.82 * dist, 1.20 * dist) if .12 <= d <= .42)
    else:
        dirs = [G.unit(v) for v in ([0, .5, -.85], [0, 0., -1.], [0, .85, -.5], [.4, .4, -.8],
                                  [-.4, .4, -.8], [.6, .6, -.5], [-.6, .6, -.5], [0, 1., -.1])]
    views = []
    inverse_camera = G.inv(T_tcp_cam)
    for distance in distances:
        for i, d in enumerate(dirs):
            camera = point - d * distance
            base = G.frame(camera, d, z_hint=[0, 0, 1])
            for roll in (0.0, np.pi / 2, -np.pi / 2, np.pi):
                Tc = base.copy()
                Tc[:3, :3] = G.rot(d, roll) @ Tc[:3, :3]
                views.append((Tc @ inverse_camera, distance, i))
    poses = [(view, q) for view, q in zip(views, H.twin.ik_batch(name, [v[0] for v in views], c.q))
             if q is not None]
    if not only_if_clear:
        return poses[0][0][0] if poses else None
    if not poses:
        return None
    from scipy.spatial import cKDTree

    idx = H.twin.arm_idx[name]
    static = H.model.static_points()
    tree = cKDTree(static) if len(static) else None
    by_direction = {}
    occlusion = {}
    seen_dirs = [G.unit(point - c["cam2world"][:3, 3]) for c in getattr(H, "last_caps", {}).values()
                 if favor_new_view and "cam2world" in c]
    for view, q in poses:
        T, distance, index = view
        change = float(np.abs(q[idx] - c.q[idx]).max())
        key = (distance, index)
        if key not in occlusion:
            ray = point - np.linspace(.035, distance, 16)[:, None] * dirs[index]
            occlusion[key] = float(np.mean(tree.query(ray)[0] < .008)) if tree is not None else 0.
        score = change + 2. * occlusion[key] + 2. * abs(distance - dist)
        if seen_dirs:
            score += .85 * max(0., max(float(dirs[index] @ d) for d in seen_dirs) - .58)
        by_direction.setdefault(index, []).append((score, T, q))
    for group in by_direction.values():
        group.sort(key=lambda view: view[0])
    ordered = sorted(by_direction.values(), key=lambda group: group[0][0])
    shortlist = [group[k] for k in range(2) for group in ordered if k < len(group)]
    c.set_scene([])
    for (_, T, _), (motion, _) in c.search(shortlist, _check_view, name):
        if motion is not None:
            c.save_certificates([(name, T, c.q.copy(), False, c.arms[name].holding(), motion)])
            return T
    for _, T, _ in shortlist[:3]:
        if c.do_move(c.arms[name], T, False, None, (), None, False, "inspect", probe=True) == "FEASIBLE":
            return T
    return None


def _check_view(ctx, candidate, deadline, arm):
    _, _, q = candidate
    twin = ctx.H.twin
    motion = twin.checked_joint_connection(arm, ctx.q, q, steady=twin.held(arm) is not None)
    if motion["ok"] and ctx.judge_motion(
        arm, ctx.q, motion["position"], ctx.scene_trees(), ctx.protected_surfaces
    )[0] == "FEASIBLE":
        return motion, None
    return None, None
