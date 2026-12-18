"""Scene memory, checked by looking: what one view says about one remembered entity.

An entity kept from an earlier task in this scene (store.py) may have been moved since. Until a look sees it again it
carries SIGMA_RECALL on top of its own sigma (harness.py), so that steps near it come out UNDECIDED and name it: the
agent looks where a decision depends on it, and nowhere else. verdict() compares the depth a view measures with the
remembered surface, shifted and turned over the table plane to where it fits best:

- if a pose explains the view, the entity keeps its remembered shape in that pose (confirmed, or moved and
  re-posed), and what remains of its memory uncertainty is one pixel of that view at its range: no view tells a
  position more finely, and a closer view tells it more finely still;
- if none does (changed, a part of it moved on its own, moved further than the search follows, or no longer there),
  it is measured again from this view, or found gone;
- if the view cannot tell (it is hidden, or too little of it faces the camera), it stays as remembered, unchecked.

Evidence rules:
- only the remembered surfaces that face the camera are expected to be seen;
- a pixel another entity explains decides nothing about this one;
- seeing through where its surface was counts only inside its outline in the image (at the outline a pixel mixes it
  with what lies behind);
- a pose far from the remembered one is taken only if the view also sees through where it was;
- a fit must rest on a good part of what of it faces the camera.

Nothing here keeps state: what a task makes of its memory is harness.py's.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from rsr.base import geom as G
from rsr.state.world import VOXEL, liftable, sensor_bias

MIN_SEEN = 20           # points of an entity a view must reach to say anything about it
NEAR_M = 0.03           # a surface up to this much nearer than a remembered point may be the entity itself, moved, or
#                         something just beside it: that point decides nothing, but counts against a fit
AGREE = 0.8             # a pose explains the view when this share of the points it can be judged on agrees there
SEEN_SHARE = 0.3        # ... and they are at least this share of what of it faces the camera
SEEN_THROUGH = 0.05     # seeing through this share of the inside of its outline: it is not (all) there. Where it was
#                         remembered: it has moved or gone; even at the pose that fits best: a part of it has moved on
#                         its own (a door left open, closed again)
SMALL_M = 0.03          # a pose further than this from the remembered one is taken only if the view also sees through
#                         where it was: otherwise a hidden entity could be fitted onto whatever new surface lies within
#                         reach
REACH_M = 0.12          # the search follows a shift up to this far across the table...
REACH_DEG = 25.0        # ...and a turn up to this much about the vertical; a best pose beyond either is not trusted
#                         (on a flat object a wrong shift disagrees only along a thin edge, so the share cannot tell)
TURN_COST = 0.002       # per degree, in the search's mean disagreement: a turn is taken only when it clearly fits better
SEARCH = ((0.02, 6, None, 0), (0.005, 4, None, 0), (None, 0, 5.0, 6), (0.002, 3, None, 0), (None, 0, 1.0, 5),
          (0.0005, 4, None, 0))
#                         (step m, steps each way) shifts, or (deg, steps each way) turns, in turn: 12 cm, 2 cm,
#                         30 deg, 6 mm, 5 deg, 2 mm


def tolerance(z):
    """The depth difference a view at range z cannot tell from agreement."""
    return VOXEL + 2.0 * sensor_bias(z)


def in_view(model, caps):
    """Return IDs of entities with enough projected points in at least one fixed camera view."""
    ids = set()
    for cap in caps:
        W2C = np.linalg.inv(cap["cam2world"])
        H, W = cap["depth"].shape
        for e in model.entities.values():
            if e.id in ids or not len(e.pts):
                continue
            u, v, z, ok = _project(np.asarray(e.pts[:: max(1, len(e.pts) // 2000)], np.float64), W2C, cap["K"], H, W)
            if ok.sum() >= MIN_SEEN:
                ids.add(e.id)
    return ids


def drop_points(model, entities):
    """Take these entities' points out of the fused cloud (the entities stay in the model)."""
    if entities and len(model.cloud):
        d, _ = cKDTree(np.concatenate([e.pts for e in entities])).query(model.cloud, k=1, distance_upper_bound=1e-4)
        keep = ~np.isfinite(d)
        model.cloud, model.cols, model.rng = model.cloud[keep], model.cols[keep], model.rng[keep]


def drop(model, entities):
    """Take entities out of the model, with their points in the fused cloud."""
    if not entities:
        return
    drop_points(model, entities)
    for e in entities:
        model.entities.pop(e.id, None)
    model.version += 1


def movable(e):
    return bool(getattr(e, "handled", False) or liftable(e))


def move(model, e, T):
    """Move an entity, with its points in the fused cloud, by the rigid transform T (4x4)."""
    if len(model.cloud):
        d, _ = e.tree.query(model.cloud, k=1, distance_upper_bound=1e-5)
        on = np.isfinite(d)
        model.cloud[on] = (model.cloud[on] @ T[:3, :3].T + T[:3, 3]).astype(np.float32)
    e.set_points((e.pts @ T[:3, :3].T + T[:3, 3]).astype(np.float32))
    e.T = T @ e.T          # its fitted features, if any, go with it (Entity.f)
    model.version += 1


def _posed(P, c, shifts, turns):
    """P (N, 3) turned about the vertical through c and shifted, for each candidate: (C, N, 3)."""
    x, y = (P[:, 0] - c[0])[None, :], (P[:, 1] - c[1])[None, :]
    cs, sn = np.cos(turns)[:, None], np.sin(turns)[:, None]
    out = np.empty((len(shifts), len(P), 3))
    out[..., 0] = cs * x - sn * y + c[0] + shifts[:, 0:1]
    out[..., 1] = sn * x + cs * y + c[1] + shifts[:, 1:2]
    out[..., 2] = P[None, :, 2] + shifts[:, 2:3]
    return out


def _project(P, W2C, K, H, W):
    pc = P @ W2C[:3, :3].T + W2C[:3, 3]
    z = -pc[..., 2]
    zs = np.maximum(z, 1e-6)
    u = np.round(K[0, 0] * pc[..., 0] / zs + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * (-pc[..., 1]) / zs + K[1, 2]).astype(int)
    return u, v, z, (z > 0.03) & (u >= 0) & (u < W) & (v >= 0) & (v < H)


def owners(model, cap):
    """Which entity, if any, explains the depth the view measures at each pixel: the nearest entity one of whose
    points (or a pixel beside one) agrees with it. -1 where none does."""
    depth = cap["depth"]
    H, W = depth.shape
    W2C, K = np.linalg.inv(cap["cam2world"]), cap["K"]
    owner = np.full(H * W, -1, np.int64)
    best = np.full(H * W, np.inf)
    for e in model.entities.values():
        if e.missing or e.held_by is not None or not len(e.pts):
            continue
        P = np.asarray(e.pts[:: max(1, len(e.pts) // 3000)], np.float64)
        u, v, z, ok = _project(P, W2C, K, H, W)
        u, v, z = u[ok], v[ok], z[ok]
        for du in (-1, 0, 1):
            for dv in (-1, 0, 1):
                uu, vv = np.clip(u + du, 0, W - 1), np.clip(v + dv, 0, H - 1)
                dm = depth[vv, uu]
                good = (dm > 0) & (np.abs(dm - z) <= tolerance(z))
                idx = vv[good] * W + uu[good]
                closer = z[good] < best[idx]
                best[idx[closer]] = z[good][closer]
                owner[idx[closer]] = e.id
    return owner.reshape(H, W)


def _facing(P, cam):
    """Select points facing the camera using outward-oriented surface normals."""
    import open3d as o3d
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(16))
    n = np.asarray(pc.normals)
    n = n * np.where(np.einsum("ij,ij->i", n, P - P.mean(0)) < 0, -1.0, 1.0)[:, None]
    to = cam - P
    return np.einsum("ij,ij->i", n, to) > 0.15 * np.linalg.norm(to, axis=1)


def _score(Q, W2C, K, depth, owner=None, eid=None, inner=None):
    """For each candidate pose of the points, Q (C, N, 3): the mean disagreement with the view (0 agrees, 1 does
    not), and how many points agree, are seen through (the view measures beyond them), or have an unexplained surface
    just in front of them (NEAR_M), with the range of those that agree. Ignore points occluded by another entity or by a
    nearer surface outside the matching tolerance."""
    H, W = depth.shape
    u, v, z, inside = _project(Q, W2C, K, H, W)
    dm = np.zeros(z.shape)
    dm[inside] = depth[v[inside], u[inside]]
    other = np.zeros(z.shape, bool)
    if owner is not None:
        own = np.full(z.shape, -1, np.int64)
        own[inside] = owner[v[inside], u[inside]]
        other = (own >= 0) & (own != eid)
    d = dm - z
    tol = tolerance(z)
    valid = inside & (dm > 0)
    agree = valid & ~other & (np.abs(d) <= tol)
    beyond = valid & (d > tol) & (True if inner is None else inner[None, :])
    near = valid & ~other & (d < -tol) & (d >= -NEAR_M)
    off = np.where(agree, np.abs(d) / tol, 1.0)
    zr = np.where(agree, z, np.nan)
    return off.mean(1), agree.sum(1), beyond.sum(1), near.sum(1), zr


def verdict(e, cap, owner=None):
    """What one capture says about one remembered entity: whether it reaches enough of it, and the shift of its
    remembered front surface over the table plane that fits the view best, and how well. `owner` (from owners())
    says which pixels other entities explain."""
    out = {"seen": False, "changed": False}
    P = np.asarray(e.pts[:: max(1, len(e.pts) // 3000)], np.float64)
    W2C = np.linalg.inv(cap["cam2world"])
    K, depth = cap["K"], cap["depth"]
    H, W = depth.shape
    u, v, z, _ = _project(P, W2C, K, H, W)
    inside = (z > 0.03) & (u >= 1) & (u < W - 1) & (v >= 1) & (v < H - 1)
    if inside.sum() < MIN_SEEN:
        return out
    P, z, u, v = P[inside], z[inside], u[inside], v[inside]
    # its own front surface in this view: its points nearest the camera pixel by pixel (each point covers its 3x3
    # pixels, so that the gaps between points do not let its far side through)
    zbuf = np.full(H * W, np.inf)
    for du in (-1, 0, 1):
        for dv in (-1, 0, 1):
            np.minimum.at(zbuf, (v + dv) * W + (u + du), z)
    front = z <= zbuf[v * W + u] + tolerance(z)
    if len(P) >= MIN_SEEN:
        front &= _facing(P, np.asarray(cap["cam2world"], float)[:3, 3])
    P, u, v = P[front], u[front], v[front]
    if len(P) < MIN_SEEN:              # nothing of what is remembered of it faces this camera
        return out
    # the inside of its outline in this view, two pixels in from the edge: only there does seeing through where it
    # was say anything (at the outline a pixel mixes it with what lies behind)
    from scipy.ndimage import binary_erosion
    cover = np.zeros((H, W), bool)
    for du in range(-2, 3):
        for dv in range(-2, 3):
            cover[np.clip(v + dv, 0, H - 1), np.clip(u + du, 0, W - 1)] = True
    inner = binary_erosion(cover, iterations=4)[v, u]
    keep = slice(None, None, max(1, len(P) // 1500))
    P, inner = P[keep], inner[keep]
    c = P.mean(0)
    # the pose over the table plane that fits the view best: shifts, then turns about the vertical, then both finer
    # (of equal fits, the smaller move)
    t, a = np.zeros(3), 0.0
    for step, n, turn_deg, turns in SEARCH:
        if step is not None:
            g = np.arange(-n, n + 1) * step
            shifts = np.array([[t[0] + x, t[1] + y, 0.0] for x in g for y in g])
            angles = np.full(len(shifts), a)
        else:      # turns from where the shifts led, and from where it was (a turn in place misleads the shifts)
            angles = a + np.arange(-turns, turns + 1) * np.radians(turn_deg)
            starts = [t] if not np.any(t) else [t, np.zeros(3)]
            shifts = np.concatenate([np.repeat(s[None], len(angles), axis=0) for s in starts])
            angles = np.tile(angles, len(starts))
        cost = _score(_posed(P, c, shifts, angles), W2C, K, depth, owner, e.id)[0]
        # of equal fits, the smaller move; a turn must also earn its keep (a round object fits at any turn, and noise
        # would pick one)
        cost = cost + 1e-3 * np.linalg.norm(shifts, axis=1) / REACH_M + TURN_COST * np.degrees(np.abs(angles))
        k = int(np.argmin(cost))
        t, a = shifts[k], float(angles[k])
    _, agree, beyond, near, zr = _score(_posed(P, c, np.array([t, np.zeros(3)]), np.array([a, 0.0])), W2C, K, depth,
                                        owner, e.id, inner)
    judged = int(agree[0] + beyond[0] + near[0])
    judged_there = int(agree[1] + beyond[1] + near[1])
    # agree / seen through / just in front, at the best pose and where it was remembered (for the daemon's log)
    out["counts"] = {"best": [int(agree[0]), int(beyond[0]), int(near[0])],
                     "there": [int(agree[1]), int(beyond[1]), int(near[1])], "points": int(len(P)),
                     "shift_mm": round(float(np.linalg.norm(t)) * 1000, 1), "turn_deg": round(float(np.degrees(a)), 1)}
    # a fit must rest on a good part of what of it faces the camera: a few points of a small entity mostly hidden
    # behind another can be slid onto that other's surface
    fits = agree[0] >= max(MIN_SEEN, SEEN_SHARE * len(P)) and agree[0] >= AGREE * judged
    gone_there = beyond[1] >= max(MIN_SEEN, SEEN_THROUGH * judged_there)      # it is not (all) where it was
    part = beyond[0] >= max(MIN_SEEN, SEEN_THROUGH * judged)                    # ... nor where it fits best
    if fits and np.linalg.norm(t) > SMALL_M and not gone_there:
        fits = False                   # a far fit while nothing shows it has left its place: not to be trusted
    if fits and part:                  # the whole fits, but a part of it is seen through: that part has moved
        fits = False
    if not fits and not gone_there:    # hidden behind something, out of view, or not enough to tell
        return out
    out["seen"] = True
    shift, turn = float(np.linalg.norm(t)), float(np.degrees(a))
    if fits:
        rng = float(np.nanmedian(zr[0]))
        R = G.rot(np.array([0.0, 0.0, 1.0]), a)
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = R, c + t - R @ c
        out.update(range_m=round(rng, 3), misfit=round(1 - agree[0] / judged, 3), pose=pose.tolist(),
                   shift_mm=round(shift * 1000, 1), turn_deg=round(turn, 1), pixel_m=rng / float(K[0, 0]))
        if max(abs(t[0]), abs(t[1])) > REACH_M or abs(turn) > REACH_DEG:
            out.update(changed=True, action="measure", why="moved further than the search follows")
        else:
            out.update(changed=bool(shift > tolerance(rng) or abs(turn) > 3.0), action="repose")
    else:
        share = beyond[1] / max(1, judged_there)
        out.update(changed=True, action="measure", misfit=round(share, 3), shift_mm=None, turn_deg=None,
                   why=f"this view sees through {share:.0%} of it where it was, and no pose the search reaches "
                       f"explains what it sees" + (" without seeing through a part of it" if part else ""))
    return out
