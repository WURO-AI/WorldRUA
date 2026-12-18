"""Carrying what a hand holds to where it should be: bringing a feature of it onto a feature of the
scene, tilting it, setting it down, handing it over. The functions take the program's geo object."""
from __future__ import annotations

import numpy as np
from rsr.base.errors import Found
from rsr.base import geom as G
from rsr.primitives.grasps import GraspCandidate
from rsr.base.errors import Stop
from rsr.primitives.timing import timed
from rsr.primitives.grasps import swing_lever
from rsr.base.clock import PlanningClock
from rsr.state import memory as _memory
time = PlanningClock()


class PlaceSolution:
    def __init__(self, arm, grasp, final, pre, spin, sign, clearance, drop=0.0, lever=0.0):
        self.arm, self.grasp, self.final, self.pre = arm, grasp, final, pre
        self.spin, self.sign, self.clearance, self.drop = spin, sign, clearance, drop
        self.lever = lever   # worst gravity lever arm about the pinch axis (at pick-up and at the target)

    def __repr__(self):
        p = self.final[:3, 3]
        return (f"Place(arm={self.arm}, grasp={self.grasp.kind}@[{self.grasp.pose[0, 3]:.3f},{self.grasp.pose[1, 3]:.3f},"
                f"{self.grasp.pose[2, 3]:.3f}] depth={getattr(self.grasp, 'depth', 0.0) * 1000:.0f}mm, final_tcp=[{p[0]:.3f},{p[1]:.3f},{p[2]:.3f}], spin={np.degrees(self.spin):.0f}deg, "
                f"hand_clearance={self.clearance * 1000:.0f}mm, object_centre_{abs(self.drop) * 1000:.0f}mm_"
                f"{'below' if self.drop > 0 else 'above'}_target, swing_lever={self.lever * 1000:.0f}mm"
                + (f", tilted {np.degrees(self.tilt):.0f}deg" if getattr(self, "tilt", 0.0) else "")
                + (f", arm re-folds {np.degrees(self.refold):.0f}deg" if getattr(self, "refold", 0.0) > 1.3 else "") + ")")


def solve_place(geo, entity, src_point, src_axis, dst_point, dst_axis, arms=None, back=0.06, n_spin=18,
                both_directions=True, at=None, max_grasps=10, n=5, axis_tol=0.0,
                approach_axis=None, grasp_kinds=None, budget_s=None, side_cavity=None,
                *, entry_rise=0.0, grasp_candidates=None, preferred_wrist_axis=None, along=None, above=None, through=None):
    """Find how to bring a feature of an entity onto a target feature.
    After the motion, src_point (on the entity, world coords now) lies on dst_point and src_axis
    points along dst_axis; the entity arrives moving along approach_axis (dst_axis by default) over the last `back` metres.
    grasp_kinds restricts candidate types. budget_s stops search between candidate batches; partial results can be returned.
    Searches arms, grasps and the spin about dst_axis. If the entity is already held, the grasp
    is the current one. at: evaluate as if the entity had first been moved by this rigid motion.
    Returns a list of solutions (best first) with .arm .grasp .final .pre .spin .clearance;
    geo.why holds the reasons when the list is empty."""
    H, c = geo.ctx.H, geo.ctx
    ent = H.model.get(entity)
    if ent.missing:
        raise Stop(f"{ent.name} is missing. Inspect its last observed area and confirm its identity before a new grasp.")
    at = np.eye(4) if at is None else np.asarray(at, dtype=float)
    sp = at[:3, :3] @ np.asarray(src_point, dtype=float) + at[:3, 3]
    sa = at[:3, :3] @ G.unit(src_axis)
    dp, da = np.asarray(dst_point, dtype=float), G.unit(dst_axis)
    travel = da if approach_axis is None else np.asarray(approach_axis, dtype=float)
    if travel.shape != (3,) or not np.isfinite(travel).all() or np.linalg.norm(travel) < 1e-9:
        raise ValueError("approach_axis must be a finite nonzero direction")
    travel = G.unit(travel)
    wrist_axis = G.unit(preferred_wrist_axis) if preferred_wrist_axis is not None else None
    wrist_heading = None
    if wrist_axis is not None and np.linalg.norm(wrist_axis[:2]) > 1e-6:
        wrist_heading = G.unit(wrist_axis[:2])
    # A second directed axis fixes spin in the plane normal to the primary axis.
    if along is not None:
        directions = np.asarray(along, dtype=float)
        if directions.shape != (2, 3) or not np.isfinite(directions).all():
            raise ValueError("along needs two finite direction vectors")
        u, v = at[:3, :3] @ directions[0], directions[1]
        if min(np.linalg.norm(np.cross(sa, u)), np.linalg.norm(np.cross(da, v))) < 1e-6:
            raise ValueError("along must have a component perpendicular to the alignment axis")
    vertical = None
    if above is not None:
        points = np.asarray(above, dtype=float)
        if points.shape != (2, 3) or not np.isfinite(points).all():
            raise ValueError("above needs two finite points on the object")
        vertical = at[:3, :3] @ (points[0] - points[1])
    constrained = vertical is not None or through is not None
    entry_offset = np.array([0., 0., entry_rise])
    pre_offset = entry_offset - back * travel
    kinds = (grasp_kinds,) if isinstance(grasp_kinds, str) else tuple(grasp_kinds or ())
    if any(kind not in ("top", "side", "tilt") for kind in kinds):
        raise ValueError("grasp_kinds must contain top, side or tilt")
    if budget_s is not None and (not np.isfinite(budget_s) or budget_s <= 0):
        raise ValueError("budget_s must be finite and positive")
    deadline = None if budget_s is None else time.monotonic() + budget_s

    def expired():
        return deadline is not None and time.monotonic() >= deadline

    arms = [a if isinstance(a, str) else a.name for a in (arms or H.twin.ARMS)]
    trees = c.scene_trees(exclude=[ent])
    scene = list(trees.items())
    lower = np.asarray([tree.mins for _, tree in scene]).reshape(-1, 3)
    upper = np.asarray([tree.maxes for _, tree in scene]).reshape(-1, 3)

    def box_distances(points):
        gap = np.maximum(lower - points.max(axis=0), points.min(axis=0) - upper)
        return np.linalg.norm(np.maximum(gap, 0.), axis=1)

    # the entity the target feature belongs to: contact with it is expected, but only at the feature
    onto = min((n for n in trees if n != "table"), key=lambda n: trees[n].query(dp)[0], default=None)
    tz = H.model.table["z"] if H.model.table else None
    if tz is not None and abs(dp[2] - tz) < 0.015 and (onto is None or trees[onto].query(dp)[0] > abs(dp[2] - tz)):
        onto = "table"       # the target is a spot on the table itself
    # a flat target (a table top, the top of a box, a floor): the object will rest on it with a whole face,
    # so everything of the object lying in the contact plane is expected contact, not collision
    flat_target = onto == "table"
    if onto not in (None, "table"):
        loc = trees[onto].data[trees[onto].query_ball_point(dp, 0.03)]
        flat_target = len(loc) >= 10 and float(np.ptp((loc - dp) @ da)) < 0.006
    obj_now = at[:3, :3] @ ent.pts[:: max(1, len(ent.pts) // 400)].T
    obj_now = obj_now.T + at[:3, 3]
    payload_center = obj_now.mean(0)
    if side_cavity:
        mouth = np.asarray(side_cavity["mouth_bottom"])
        width_axis = np.asarray(side_cavity["width_axis"])
    near_feature = np.linalg.norm(obj_now - sp, axis=1) < 0.045

    def blocked_side_cost(grasp_pose, final_pose):
        if wrist_heading is None:
            return 0.
        local_com = grasp_pose[:3, :3].T @ (payload_center - grasp_pose[:3, 3])
        wrist_offset = -(final_pose[:3, :3] @ local_com)[:2]
        # Prefer leaving the wrist on the exposed side of the payload.
        # The actual feasibility result still uses the full collision checks.
        return float(max(0., wrist_offset @ wrist_heading + .018))
    ck = ("place", ent.id, H.model.version, tuple(np.round(np.r_[sp, sa, dp, da, travel, c.q[:40]], 3)),
          tuple(arms), back, entry_rise, None if wrist_axis is None else tuple(wrist_axis),
          round(axis_tol, 2), kinds, max_grasps, n_spin, both_directions,
          bool(side_cavity), None if along is None else tuple(directions.ravel()))
    cache = _memory.of(H).setdefault("_solve_cache", {})
    if not constrained and grasp_candidates is None and ck in cache:
        geo.why = cache[ck][1]
        return Found(cache[ck][0][:n], f"placement of {ent.name}", cache[ck][1])
    exhausted = False
    sols, why = [], []
    for a in arms:
        if expired():
            exhausted = True
            break
        if ent.held_by is not None and ent.held_by != a:
            why.append(f"{a}: {ent.name} is held by the other arm")
            continue
        if ent.held_by == a:
            grasps = [GraspCandidate({"pose": H.twin.tcp(a, c.q), "pre": H.twin.tcp(a, c.q), "width": c.gap[a],
                                      "kind": "held", "score": 0.0, "approach": [0, 0, 0], "offset_from_centroid": 0.0}, a)]
        else:
            if grasp_candidates is None:
                grasps = geo.grasps(ent, arm=a, n=max_grasps, kinds=kinds or None,
                                     at=None if np.allclose(at, np.eye(4)) else at)
            else:
                grasps = [g for g in grasp_candidates if g.arm == a][:max_grasps]
            if not grasps:
                sh = H.twin.shoulder(a, c.q)
                dist = float(np.linalg.norm((at[:3, :3] @ ent.center + at[:3, 3]) - sh))
                why.append(f"{a}: no usable grasp on {ent.name} there ({dist:.2f} m from the {a} shoulder). "
                           + (getattr(geo, "grasp_note", "") or "The arm cannot reach it without hitting the table, the other arm or itself."))
                continue
        n_final = n_pre = n_clear = n_obj = n_limit = 0
        # exact alignment first; if that is out of reach and a tolerance was given, let the object arrive
        # tilted (its approach direction stays fixed), smallest tilt first
        e1 = G.unit(np.cross(da, [1.0, 0, 0]) if abs(da[0]) < 0.9 else np.cross(da, [0, 1.0, 0]))
        tilts = [(0.0, da)]
        for tdeg in (15, 30, 45, 60):
            if np.radians(tdeg) <= axis_tol + 1e-6:
                for az in range(6):
                    ax_t = G.rot(da, 2 * np.pi * az / 6) @ e1
                    tilts.append((np.radians(tdeg), G.rot(ax_t, np.radians(tdeg)) @ da))
        n_easy = 0
        ai = H.twin.arm_idx[a]
        hand_links = [nm for nm in H.twin.arm_link_names[a] if nm in H.twin.link_pts
                      and not any(nm.endswith(x) for x in ("base_link", "link1", "link2"))]

        def combos(level):
            for tilt, dav in (tilts[:1] if level == 0 else tilts[1:]):
                if through is not None:
                    radius, aperture = through
                    if aperture * abs(float(dav @ travel)) < radius + .002:
                        continue
                ns = n_spin if tilt == 0 else max(4, n_spin // 3)
                # Build the allowed object transforms once. Interleave grips for each
                # transform so a short budget cannot all go to the first pinch.
                groups = [grasps] if constrained else ([g] for g in grasps)
                for group in groups:
                    for sign in ((1, -1) if both_directions else (1,)):
                        if along is None:
                            spins = (2 * np.pi * k / ns for k in range(ns))
                        else:
                            R = geo.align(np.eye(4), sp, sign * sa, dp, dav)[:3, :3]
                            a = R @ u
                            a = a - dav * (a @ dav)
                            b = v - dav * (v @ dav)
                            if np.linalg.norm(b) < 1e-6:
                                continue
                            spins = [np.arctan2(dav @ np.cross(a, b), a @ b)]
                        for spin in spins:
                            delta = geo.align(np.eye(4), sp, sign * sa, dp, dav, spin=spin)
                            if vertical is not None and delta[2, :3] @ vertical < .005:
                                continue
                            for g in group:
                                yield tilt, g, sign, spin, delta @ g.pose

        def evaluate(tilt, g, sign, spin, Tf, qf, qpre):
            nonlocal n_pre, n_clear, n_obj, n_easy
            Tp = G.shift(Tf, *pre_offset)
            turn = G.rot_angle(g.pose[:3, :3], Tf[:3, :3])
            refold = float(np.abs(qpre[ai] - c.q[ai]).max())    # how far the arm must re-fold to get there
            n_pre += 1
            fk = H.twin.fk_all(qf)
            gp = np.concatenate([G.transform(fk[nm], H.twin.link_pts[nm]) for nm in hand_links])
            hand_bounds = box_distances(gp)
            clear = np.inf if scene else 1.0
            for index in np.argsort(hand_bounds):
                if hand_bounds[index] >= clear:
                    break
                clear = min(clear, float(scene[index][1].query(gp, k=1)[0].min()))
            if clear < 0.005:
                return
            # the object itself: free at the approach pose; at the target, touching only at the feature
            Mv = Tf @ G.inv(g.pose)
            obj_f = G.transform(Mv, obj_now)
            obj_p = obj_f + pre_offset
            if side_cavity:
                relative = obj_f - mouth
                if (np.abs(relative @ width_axis).max() > side_cavity["width"] / 2 - .004 or
                        relative[:, 2].min() < .005 or relative[:, 2].max() > side_cavity["height"] - .005):
                    n_obj += 1
                    return
            swept = (np.concatenate([obj_f + entry_offset - f * back * travel for f in (.25, .5, .75)])
                     if approach_axis is not None else None)
            envelope = np.concatenate([obj_p, obj_f, swept] if swept is not None else [obj_p, obj_f])
            expected = near_feature | (np.abs((obj_f - dp) @ da) < .008) if flat_target else near_feature
            for index in np.flatnonzero(box_distances(envelope) < .008):
                nm, t = scene[index]
                approach_points = obj_p
                if approach_axis is not None and (nm != onto or side_cavity or through is not None):
                    approach_points = np.concatenate([obj_p, swept])
                if float(t.query(approach_points, k=1)[0].min()) < .008:
                    n_obj += 1
                    return
                df = t.query(obj_f, k=1)[0]
                exempt = nm == onto and not side_cavity and through is None
                body = df[~expected] if exempt else df
                if len(body) and float(body.min()) < (0.006 if exempt else 0.008):
                    n_obj += 1
                    return
            n_clear += 1
            drop = float(dp[2] - obj_f[:, 2].mean())
            lever = max(swing_lever(g.pose, obj_now.mean(0)), swing_lever(Tf, obj_f.mean(0)))
            sols.append(PlaceSolution(a, g, Tf, Tp, spin, sign, clear, drop, lever))
            if constrained:
                sols[-1].rise = float(Mv[2, :3] @ vertical) if vertical is not None else None
                sols[-1].retreat = -.065 * Tf[:3, 0]
            sols[-1].tilt = tilt
            sols[-1].refold = refold
            sols[-1].transport_turn = turn
            sols[-1].blocked_side_cost = blocked_side_cost(g.pose, Tf)
            sols[-1].entry = G.shift(Tf, *entry_offset) if entry_rise else None
            n_easy += refold < 1.3 and (g.kind != "held" or turn < 0.8)

        for level in ((0, 1) if len(tilts) > 1 else (0,)):
            if level == 1 and (len(sols) >= 12 if constrained else n_easy >= 3):
                break
            candidates = list(combos(level))
            if constrained:
                # Small changes of wrist attitude reduce the load on a weak pinch.
                candidates.sort(key=lambda row: G.rot_angle(row[1].pose[:3, :3], row[4][:3, :3])
                                + row[0] - (5 * float((row[4] @ G.inv(row[1].pose))[2, :3] @ vertical)
                                            if vertical is not None else 0.))
            elif wrist_axis is not None:
                candidates.sort(key=lambda row: -float(row[4][:3, 0] @ wrist_axis)
                                + .15 * G.rot_angle(row[1].pose[:3, :3], row[4][:3, :3])
                                + 8. * blocked_side_cost(row[1].pose, row[4]))
            elif ent.held_by == a:
                candidates.sort(key=lambda row: G.rot_angle(row[1].pose[:3, :3], row[4][:3, :3]))
            n0 = len(sols)
            for start in range(0, len(candidates), 24):
                if expired():
                    exhausted = True
                    break
                batch = candidates[start:start + 24]
                goals = [row[4] for row in batch]
                pairs = H.twin.ik_pairs(a, goals, [G.shift(T, *pre_offset) for T in goals], c.q)
                for row, (qf, qpre) in zip(batch, pairs):
                    if expired():
                        exhausted = True
                        break
                    if qf is None:
                        continue
                    if H.twin.limit_margin(a, qf) < 0.02:
                        n_limit += 1
                        continue
                    n_final += 1
                    if qpre is not None and H.twin.limit_margin(a, qpre) >= 0.02:
                        evaluate(*row, qf, qpre)
                if exhausted:
                    break
                if constrained and len({s.grasp for s in sols[n0:]}) >= min(6, len(grasps)) and len(sols)-n0 >= 12:
                    break
                if not constrained and len(sols) - n0 >= 12 and n_easy >= 4:
                    break
            if exhausted:
                break
        if exhausted:
            break
        if not n_final:
            sh = H.twin.shoulder(a, c.q)
            why.append(f"{a}: {len(grasps)} grasp(s) tried, none lets the arm reach the target pose "
                       f"(target is {float(np.linalg.norm(dp - sh)):.2f} m from the {a} shoulder)")
        elif not n_pre:
            why.append(f"{a}: target reachable but not the approach from {back * 100:.0f} cm back"
                       + ("" if axis_tol > 0 else " (if the object need not arrive exactly aligned, e.g. when it is dropped "
                          "into a container, allow a tilt with axis_tol=0.8)"))
        elif not n_clear:
            why.append(f"{a}: reachable, but the hand ({n_pre - n_obj} poses) or the body of {ent.name} ({n_obj} poses) "
                       f"would collide with the surroundings")
    if exhausted:
        why.append("placement search budget reached; try a different observed site or a narrower search")
    # prefer poses where the object ends up below its support point (it will hang or rest stably)
    # first: holds that gravity will not swing; then object below its support point; then hand clearance
    def rank(r):
        turn_cost = 0.10 * r.transport_turn if r.grasp.kind == "held" else 0.025 * r.transport_turn
        wrist_preference = .025 * float(r.final[:3, 0] @ wrist_axis) if wrist_axis is not None else 0.
        if constrained:
            turn_cost = .045 * r.transport_turn + .8 * max(0., .025 - r.grasp.depth)
        return -(min(r.clearance, 0.03) + 0.5 * np.clip(r.drop, -0.05, 0.05) - 1.2 * min(r.lever, 0.06)
                 - turn_cost - 0.02 * getattr(r, "tilt", 0.0) - 0.3 * max(0.0, getattr(r, "refold", 0.0) - 0.8)
                 + wrist_preference - .6 * r.blocked_side_cost)
    sols.sort(key=rank)
    geo.why = why
    if len(cache) > 20:
        cache.clear()
    if not constrained and not exhausted and grasp_candidates is None:
        cache[ck] = (sols, why)
    return Found(sols[:n], f"placement of {ent.name}", why)


def _turn(c, k, deadline, arm, n_axes, steps, angle, T0, c0, dst):
    th = 2 * np.pi * k / n_axes
    u = np.array([np.cos(th), np.sin(th), 0.0])
    q, poses, reached, why = c.q.copy(), [], 0.0, None
    for i in range(1, steps + 1):
        f = i / steps
        R = G.rot(u, angle * f)
        T = np.eye(4)
        T[:3, :3] = R @ T0[:3, :3]
        T[:3, 3] = c0 + (dst - c0) * f + R @ (T0[:3, 3] - c0)
        res = c.H.twin.plan(arm, T, q, linear=False, check_env=True, steady=False)
        if not res.get("ok"):
            why = res.get("reason")
            break
        q = res["qpos_end"]
        poses.append(T)
        reached = angle * f
    return u, poses, reached, why


@timed
def solve_tilt(geo, arm, angle, at=None, n_axes=12, steps=5):
    """Turn what the arm holds by `angle` (rad) about a horizontal axis through its centre while bringing the centre
    to `at` (x, y, z; default: where it is now): pouring, emptying, turning something over. The move and the turn
    are spread over `steps` poses from where the hand is now (a thing can be raised and tipped together where it
    could not be held upright up there). Tries tilt axes all round, plans the steps from the arm's current state,
    and returns the turns the arm can carry out, the furthest first (an arm can usually tip a thing much further in
    some directions than in others before it folds into itself). Each solution has .axis (world), .angle (reached)
    and .poses: for T in s.poses: arm.move(T)."""
    c, H = geo.ctx, geo.ctx.H
    arm = arm if isinstance(arm, str) else arm.name
    held = H.twin.held(arm)
    if held is None:
        raise Stop(f"solve_tilt: the {arm} hand holds nothing")
    ent = H.model.get(held["name"])
    T0 = H.twin.tcp(arm, c.q)
    c0 = np.asarray(ent.center, dtype=float)
    dst = c0 if at is None else np.asarray(at, dtype=float)
    sols = []

    turns = c.search(range(n_axes), _turn, arm, n_axes, steps, angle, T0, c0, dst, first=False)
    for _, (u, poses, reached, why) in turns:
        if poses:
            sols.append(type("Tilt", (), {"axis": np.round(u, 3).tolist(), "angle": round(float(reached), 3),
                                          "poses": poses, "stopped": why,
                                          "__repr__": lambda s: f"Tilt(axis={s.axis}, angle={s.angle}, steps={len(s.poses)})"})())
    sols.sort(key=lambda s: -s.angle)
    geo.why = [f"axis {s.axis}: {s.angle:.2f} rad" + (f" (then: {s.stopped})" if s.stopped else "") for s in sols[:6]]
    return Found(sols, f"tilt of {ent.name} by {angle:.2f} rad", geo.why or ["no axis can even start the turn from here"])


def put_down_pose(geo, arm, xy, yaw=0.0):
    """TCP pose that sets the held entity back down upright on the table with its centre at xy,
    turned by yaw (rad) about the vertical relative to how it stood when first seen."""
    H, c = geo.ctx.H, geo.ctx
    name = arm if isinstance(arm, str) else arm.name
    att = H.twin.held(name)
    if att is None:
        raise ValueError(f"{name} arm holds nothing")
    ent = H.model.get(att["name"])
    c_fit = G.transform(G.inv(ent.T), ent.pts).mean(0)
    P = np.eye(4)
    P[:3, :3] = G.rot([0, 0, 1], yaw)
    P[:3, 3] = np.array([xy[0], xy[1], c_fit[2]]) - P[:3, :3] @ c_fit
    return P @ G.inv(att["T_tcp_obj"])


@timed
def solve_handover(geo, entity, giver, taker, src_point, src_axis, dst_point, dst_axis, back=0.06,
                   xs=(0.0, -0.08, 0.08, 0.16, -0.16), ys=(-0.12, -0.04, -0.2, 0.04), n_yaw=8):
    """When no single arm can do it: find where the giver (holding the entity) should set it down
    on the table so that the taker can grasp it there and then bring src onto dst (see solve_place).
    Returns dict(put_down=TCP pose for the giver, xy, yaw, taker=[solutions]) or None; geo.why says why."""
    H, c = geo.ctx.H, geo.ctx
    ent = H.model.get(entity)
    g = giver if isinstance(giver, str) else giver.name
    t = taker if isinstance(taker, str) else taker.name
    att = H.twin.held(g)
    if att is None or att["name"] != ent.name:
        raise ValueError(f"{g} arm must be holding {ent.name}")
    ck = ("handover", ent.id, H.model.version, g, t, back,
          tuple(np.round(np.r_[np.ravel(src_point), np.ravel(src_axis), np.ravel(dst_point), np.ravel(dst_axis), c.q[:40]], 3)))
    cache = _memory.of(H).setdefault("_solve_cache", {})
    if ck in cache:
        geo.why = cache[ck][1]
        return cache[ck][0]
    others = H.model.static_points(exclude=[ent])
    c_fit = G.transform(G.inv(ent.T), ent.pts).mean(0)
    radius = float(np.linalg.norm(G.transform(G.inv(ent.T), ent.pts)[:, :2] - c_fit[:2], axis=1).max())
    tried = reach_g = 0
    t_start = time.time()
    spots = []
    for x in xs:
        for y in ys:
            if len(others) and np.linalg.norm(others[:, :2] - np.array([x, y]), axis=1).min() < radius + 0.05:
                continue
            for k in range(n_yaw):
                yaw = 2 * np.pi * k / n_yaw
                spots.append((x, y, yaw, geo.put_down_pose(g, (x, y), yaw)))
    tried = len(spots)
    goals = [spot[3] for spot in spots]
    pairs = H.twin.ik_pairs(g, goals, [G.shift(T, dz=0.08) for T in goals], c.q)
    for (x, y, yaw, Tg), (qd, qu) in zip(spots, pairs):
        if qd is None or qu is None:
            continue
        reach_g += 1
        if time.time() - t_start > 12.0:
            break
        P = Tg @ att["T_tcp_obj"]          # where the object would stand (world from fitted frame)
        at = P @ G.inv(ent.T)              # motion from where it is now to there
        was = ent.held_by
        ent.held_by = None                 # evaluate it as a free object standing on the table
        try:
            sols = geo.solve_place(ent, src_point, src_axis, dst_point, dst_axis, arms=[t], back=back, at=at)
        finally:
            ent.held_by = was
        if sols:
            geo.why = []
            cache[ck] = ({"put_down": Tg, "xy": (x, y), "yaw": yaw, "taker": sols}, [])
            return cache[ck][0]
    geo.why = [f"tried {tried} placements; the {g} arm can reach {reach_g} of them; "
                f"the {t} arm found no grasp-and-place from any"] + list(getattr(geo, "why", []))
    return None
