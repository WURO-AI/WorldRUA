"""Parallel-jaw grasp candidates straight from an entity's points.

For every sampled anchor point, approach direction and closing axis we look at what
would sit between the open fingers (the "corridor"). A candidate survives if something
graspable is in the corridor and the open fingers themselves are in free space. Whole-
object grasps and thin-wall (rim) grasps both come out of the same test.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from ..base import geom as G


def _approaches():
    out = [("top", np.array([0, 0, -1.0]))]
    for k in range(12):
        a = 2 * np.pi * k / 12
        h = np.array([np.cos(a), np.sin(a), 0.0])
        out.append(("side", h))
        out.append(("tilt", G.unit(h * 0.7 + np.array([0, 0, -0.7]))))
    return out


def _rej(stats, why):
    if stats is not None:
        stats[why] = stats.get(why, 0) + 1


ROBUST_Q = 1.5     # percentile taken as a surface's position across the pads (single points scatter beyond it)
PRESHAPE_ROOM = 0.010   # a narrowed opening leaves this much room on each side of what the pads will meet ...
PRESHAPE_MIN = 0.006    # ... and never less than this beyond the width seen


def candidates(pts, table_z, gripper, others=None, n_anchor=28, n_roll=6, seed=0, approach=None, near=None, radius=0.06,
               is_free=None, stats=None, proposals=None, seen_free=None):
    """Returns a list of dicts: pose (TCP 4x4), pre (backed-off pose), width, kind, score, open (the finger opening to
    come in with: None for fully open; a smaller width where fully open fingers would meet a neighbour or another part
    of the object, as a hand narrows its fingers to reach between things).
    gripper: dict(max_gap, finger_len, finger_thick, finger_width).
    is_free: where the fingers may go (seen empty, or the thin shadow just behind a small object: a guess).
    seen_free: seen empty only. With it, each side of a pinch says whether a camera has seen past the surface the pad
    will meet ('sides_seen'): if not, the object may go on there, and its width across the pads is not known."""
    rng = np.random.default_rng(seed)
    P = np.asarray(pts, dtype=float)
    if len(P) > 2500:
        P = P[rng.choice(len(P), 2500, replace=False)]
    tree_o = cKDTree(np.asarray(others, dtype=float)) if others is not None and len(others) else None
    O = None
    if tree_o is not None:      # only what is near the object matters for the fingers
        O = np.asarray(others, dtype=float)
        O = O[np.all((O > P.min(0) - 0.12) & (O < P.max(0) + 0.12), axis=1)]
        if not len(O):
            O = None
    gap, L = gripper["max_gap"], gripper["finger_len"]
    ft, fw = gripper["finger_thick"], gripper["finger_width"]
    half = gap / 2 - 0.004
    centroid = P.mean(0)
    if near is not None:   # only grasp around this spot (a handle, a knob, an edge)
        near = np.asarray(near, dtype=float)
        loc = P[np.linalg.norm(P - near, axis=1) < radius]
        if len(loc) < 8:
            return []
        anchors = np.concatenate([loc[rng.choice(len(loc), min(n_anchor, len(loc)), replace=False)], [loc.mean(0)]])
        centroid = loc.mean(0)
    else:
        anchors = P[rng.choice(len(P), min(n_anchor, len(P)), replace=False)]
        anchors = np.concatenate([anchors, [centroid, (P.min(0) + P.max(0)) / 2]])
    res = []
    apps = _approaches()
    if approach is not None:
        a0 = G.unit(approach)
        apps = [(k, a) for k, a in apps if a @ a0 > 0.8] or [("user", a0)]
    def lanes():
        """Where to try a pinch: (kind, approach a, closing axis y, z, a point the fingers should straddle) plus the
        object's points along those axes. Either proposals from outside (a learned grasp generator) or a grid of
        approach directions, rolls and anchor points."""
        if proposals is not None:
            for a, y, anc, kind in proposals:
                a = G.unit(a)
                y = G.unit(np.asarray(y, dtype=float) - (np.asarray(y, dtype=float) @ a) * a)
                yield kind, a, y, np.cross(a, y), np.asarray(anc, dtype=float), P @ a, P @ y, P @ np.cross(a, y)
            return
        for kind, a in apps:
            ref = np.array([0, 0, 1.0]) if abs(a[2]) < 0.9 else np.array([0, 1.0, 0])
            y0 = G.unit(np.cross(ref, a))
            z0 = np.cross(a, y0)
            s_all = P @ a
            for k in range(n_roll):
                th = np.pi * k / n_roll
                y = np.cos(th) * y0 + np.sin(th) * z0
                z = np.cross(a, y)
                py, pz = P @ y, P @ z
                for anc in anchors:
                    yield kind, a, y, z, anc, s_all, py, pz

    for kind, a, y, z, anc, s_all, py, pz in lanes():
        ay, az = anc @ y, anc @ z
        lane = (np.abs(pz - az) < fw / 2 + 0.002) & (np.abs(py - ay) < half)
        if lane.sum() < 8:
            _rej(stats, 'no_points_between_fingers')
            continue
        s_in = np.sort(s_all[lane])
        s_front = s_in[min(len(s_in) - 1, max(0, int(0.02 * len(s_in))))]
        # what the fingers close on is the first layer along the approach; a second layer behind
        # it (a door behind its handle, the table under a rim) is a wall the tips must stop short of
        s_fwd = s_in[s_in >= s_front]
        jumps = np.where(np.diff(s_fwd) > 0.005)[0]
        s_end = s_fwd[jumps[0]] if len(jumps) else s_fwd[-1]
        # deep enough that the pads hold a wall firmly (a shallow pinch lets the object swing)
        depth = min(L - 0.012, max(0.010, s_end - s_front + 0.004))     # as deep as the object allows; the
        # free-space test below shortens it to what the cameras have seen to be empty
        if len(jumps):
            wall = s_fwd[jumps[0] + 1]
            depth = min(depth, wall - s_front - 0.002)
            if depth < 0.006:
                _rej(stats, 'wall_right_behind')
                continue
        if a[2] < -0.3:
            # height of the entry surface on this lane, and how far the tips may go before the table
            z_entry = float(P[lane][np.argmin(np.abs(s_all[lane] - s_front)), 2])
            room = (z_entry - (table_z + 0.007)) / (-a[2])
            if room >= 0.008:
                depth = min(depth, room)
        tip = s_front + depth
        # what the pads close on is only what lies along the inserted part of the fingers
        grip = lane & (s_all > s_front - 0.002) & (s_all < tip + 0.002)
        if grip.sum() < 8:
            _rej(stats, 'too_few_grip_points')
            continue
        # the rest of the fingers and the palm, behind the entry surface, must be in free space
        shaft = (np.abs(py - ay) < gap / 2 + ft) & (np.abs(pz - az) < fw / 2 + 0.004) & \
                (s_all > tip - L - 0.03) & (s_all < s_front - 0.004)
        if shaft.sum() > 3:
            _rej(stats, 'object_in_the_way_of_the_palm')
            continue
        if near is not None and np.mean(np.linalg.norm(P[grip] - near, axis=1) < radius) < 0.9:
            continue   # the fingers would close on something other than the requested spot
        gy = py[grip]
        # the surfaces the pads meet: robust extremes (depth noise scatters single points well beyond a surface)
        lo, hi = (np.percentile(gy, [ROBUST_Q, 100 - ROBUST_Q]) if len(gy) >= 40 else (gy.min(), gy.max()))
        rlo, rhi = float(gy.min()), float(gy.max())        # the same surfaces with their scatter
        w = float(hi - lo)
        # a curved wall seen across the width of the pads looks wider than what the pads meet:
        # trust the width measured along the pads' centre line
        core = grip & (np.abs(pz - az) < 0.005)
        if core.sum() >= 4:
            gyc = py[core]
            lc, hc = (np.percentile(gyc, [ROBUST_Q, 100 - ROBUST_Q]) if len(gyc) >= 40 else (gyc.min(), gyc.max()))
            if hc - lc < 0.7 * w:
                lo, hi, w = lc, hc, float(hc - lc)
                rlo, rhi = float(gyc.min()), float(gyc.max())
        # A side no camera has seen past may hide more of the body (the back half of a bottle). Take that edge as far as
        # the object's points reach across a taller band at the pads' depth, so the pinch is centred on the body and the
        # open finger does not come down on its hidden part.
        extended = [False, False]
        if seen_free is not None:
            dd0 = np.linspace(0.003, max(0.004, depth - 0.003), 3)
            band = (np.abs(pz - az) < fw / 2 + 0.03) & (s_all > s_front - 0.002) & (s_all < s_front + depth + 0.002) & \
                (np.abs(py - ay) < half)
            if band.sum() >= 8:
                for k, sg in enumerate((-1.0, 1.0)):
                    edge = lo if sg < 0 else hi
                    probe = np.array([a * (s_front + depth - d) + y * (edge + sg * 0.005) + z * (az + dz)
                                      for d in dd0 for dz in (-fw / 4, 0.0, fw / 4)])
                    if np.mean(seen_free(probe)) >= 0.6:
                        continue
                    # walk outward while the body continues (no gap over 8 mm: a cavity or another part is not body)
                    vals = np.sort(sg * (py[band] - edge))
                    vals = vals[vals > 0]
                    ext = 0.0
                    for v_ in vals:
                        if v_ - ext > 0.008:
                            break
                        ext = float(v_)
                    if ext > 0.004:
                        extended[k] = True
                        if sg < 0:
                            lo = edge - ext
                            rlo = min(rlo, lo)
                        else:
                            hi = edge + ext
                            rhi = max(rhi, hi)
                w = float(hi - lo)
        gy = np.array([lo, hi])
        if w < 0.002 or w > gap - 0.010:
            _rej(stats, 'too_wide_or_too_thin')
            continue
        # antipodal test: where each pad lands, the surface must face the pad. Squeezing a round
        # body off-centre, or a slanted face, makes the object squirt out instead of being held.
        # (something narrower than the pads cannot be squeezed off-centre)
        if w > 0.030:
            G3 = P[grip]
            ok_ap = True
            band = float(np.clip(0.12 * w, 0.002, 0.006))   # thin round things: only the rim of the contact counts
            for sel in (py[grip] < rlo + band, py[grip] > rhi - band):     # (where the pads first touch)
                E = G3[sel]
                if len(E) < 8:
                    continue
                _, sv, vt = np.linalg.svd(E - E.mean(0), full_matrices=False)
                if sv[2] < 0.6 * sv[1] and abs(vt[2] @ y) < 0.84:   # a clear surface, turned > 33 deg from the pad
                    ok_ap = False
                    break
            if not ok_ap:
                _rej(stats, 'surfaces_not_facing_the_pads')
                continue
        yc = (gy.max() + gy.min()) / 2
        tipc = a * tip + y * yc + z * az          # centre between the fingertips
        tcp = tipc - a * gripper.get("tip_x", 0.0)  # the TCP sits tip_x behind the fingertips
        # things the closing fingers would also catch must lie inside the corridor centred at yc
        in_s = (s_all > tip - L) & (s_all < tip + 0.001) & (np.abs(pz - az) < fw / 2 + 0.003)
        ps = py[in_s]

        def fingers(g):
            """Do open fingers g apart fit here? None if so, else why not."""
            # (beyond the scatter of the surfaces the pads meet, and within reach of the open fingers)
            if np.any(((ps < rlo - 0.003) & (ps > yc - g / 2 - ft)) | ((ps > rhi + 0.003) & (ps < yc + g / 2 + ft))):
                return 'open_finger_lands_on_object'      # an open finger would land on the object
            # nothing may sit in front of the palm deeper than the fingers reach
            if np.any((np.abs(py - yc) < g / 2 + ft) & (np.abs(pz - az) < fw) & (s_all < tip - L - 0.002)):
                return 'object_deeper_than_fingers'
            tp = np.array([tipc + y * (g / 2), tipc - y * (g / 2), tipc + y * (g / 2) - a * L, tipc - y * (g / 2) - a * L])
            if tp[:, 2].min() < table_z + 0.006:
                return 'fingertips_would_hit_the_table'
            if O is not None:
                # nothing else may sit where the fingers are or in the space they sweep when closing
                os_, oy, oz = O @ a, O @ y, O @ z
                if np.any((os_ > tip - L) & (os_ < tip + 0.004) & (np.abs(oz - az) < fw / 2 + 0.006) &
                          (np.abs(oy - yc) < g / 2 + ft + 0.004)):
                    return 'something_else_between_or_at_the_fingers'
            if tree_o is not None and tree_o.query(tp, k=1)[0].min() < 0.012:
                return 'fingers_hit_a_neighbour'
            return None

        why = fingers(gap)
        opening = None
        if why is not None:
            # a narrower opening, wide enough to come in around what the pads will meet (and its scatter) with room
            # to spare; the fingers then close until they stop, as always
            g_small = max(float(rhi - rlo) + 2 * PRESHAPE_ROOM, w + 2 * PRESHAPE_MIN)
            if g_small < gap - 0.010 and fingers(g_small) is None:
                opening = round(g_small, 4)
            else:
                _rej(stats, why)
                continue
        if is_free is not None:
            # The fingers go only where some camera has seen empty space (unseen = occupied): the pads are tested from
            # the entry surface inwards, and the grasp is as deep as that free space reaches (at least 1.5 cm).
            ds = np.arange(0.004, depth + 1e-6, 0.006)
            pad = np.concatenate([np.array([tipc + y * (w / 2 + ft / 2), tipc - y * (w / 2 + ft / 2)]) - a * (depth - d)
                                  for d in ds])
            ok = is_free(pad).reshape(len(ds), 2).all(1)
            reach = ds[np.argmin(ok)] - 0.006 if not ok.all() else depth
            if reach < min(depth, 0.015):
                if stats is not None:
                    stats["unseen"] = stats.get("unseen", 0) + 1
                continue
            if reach < depth:           # shallower, so that the fingertips stay in seen space
                back = depth - reach
                depth, tip, tipc, tcp = reach, tip - back, tipc - a * back, tcp - a * back
        # Has a camera seen past each surface the pads will meet? Then the object ends there and the width across the
        # pads is known. If not (the back of a body, the inside of a wall), it may go on: the width is a lower bound,
        # and only closing the fingers will tell (they stop where the object is).
        sides = [None, None]
        if seen_free is not None:
            dd_ = np.linspace(0.003, max(0.004, depth - 0.003), 3)
            for k, (sg, edge) in enumerate(((-1.0, lo), (1.0, hi))):
                probe = np.array([a * (tip - d) + y * (edge + sg * 0.005) + z * (az + dz)
                                  for d in dd_ for dz in (-fw / 4, 0.0, fw / 4)])
                sides[k] = bool(np.mean(seen_free(probe)) >= 0.6) and not extended[k]    # a guessed edge is not known
        T = G.make_T(tcp, np.stack([a, y, z], axis=1))
        off = float(np.linalg.norm(np.cross(centroid - tcp, a)))
        # deep pinches hold against swinging (a longer contact resists the turn about the closing axis)
        score = 1.0 - 4.0 * off + 1.0 * (depth / L) + (0.25 if kind == "top" else 0.0) - 0.3 * abs(w - 0.03) / 0.03 * 0.2
        if opening is not None:
            score -= 0.1         # coming in with narrowed fingers needs the opening right: second to a free pinch
        res.append({"pose": T, "pre": G.shift(T, dx=-0.08, local=True), "width": round(w, 4), "depth": round(float(depth), 4),
                    "sides_seen": sides, "open": opening,
                    "kind": kind, "score": float(score), "approach": a.round(3).tolist(),
                    "offset_from_centroid": round(off, 4)})
    res.sort(key=lambda r: -r["score"])
    # thin out near-duplicates
    kept = []
    for r in res:
        if all(np.linalg.norm(r["pose"][:3, 3] - k["pose"][:3, 3]) > 0.012 or
               G.rot_angle(r["pose"][:3, :3], k["pose"][:3, :3]) > 0.4 for k in kept):
            kept.append(r)
        if len(kept) >= 60:
            break
    return kept
