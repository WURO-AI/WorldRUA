"""Rank pickups by the next operation. Forecasts are local to this program and never command an arm."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from ...base import geom as G
from ...base.clock import PlanningClock
from ...base.errors import Found, Stop
from ...primitives import grasps as raw
from ...primitives.grasp import candidates
from .. import container, side_opening
from . import backward, geometry, spec

clock = PlanningClock()


def bind(ctx, entity, target):
    """Bind only a named payload, in this observation and this program."""
    item = ctx.H.model.get(entity)
    ctx.slots.setdefault("destinations", {})[item.id] = (ctx.H.model.version, target)


def _reserved(feature):
    """A part, a point, or a loop with the approach through its centre kept clear."""
    if isinstance(feature, dict):
        if feature.get("hole_center") is not None:
            axis = G.unit(feature["hole_axis"])
            return np.asarray(feature["hole_center"]) + np.linspace(-.05, .05, 21)[:, None] * axis
        if "p0" in feature and "p1" in feature:
            return np.linspace(feature["p0"], feature["p1"], 17)
        feature = feature.get("center")
    point = np.asarray(feature, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("preserve needs an observed feature or its xyz")
    return point[None]


def _clear(grasp, points, grip):
    # Conservative envelope of the palm and the space swept by the closing pads.
    x, y, z = G.transform(G.inv(grasp.pose), points).T
    tip = grip["tip_x"]
    half = (grasp.open_width or grip["max_gap"]) / 2 + grip["finger_thick"]
    return not np.any((x > tip - grip["finger_len"] - .035) & (x < tip + .006)
                      & (abs(y) < half + .005) & (abs(z) < grip["finger_width"] / 2 + .006))


def _side(ctx, item, grasps, target, entry, deadline):
    tw = ctx.H.twin
    points = item.pts[::max(1, len(item.pts) // 600)]
    for arm in dict.fromkeys(g.arm for g in grasps):
        options = []
        for g in grasps:
            if g.arm != arm or clock.monotonic() >= deadline:
                continue
            local = G.transform(G.inv(g.pose), points)
            routes = side_opening.fitted_routes(target, entry, item, g.pose, local)
            for r in sorted(routes, key=lambda route: route.rank, reverse=True)[:6]:
                landing = replace(target, mouth_staging=r.staged)
                try:
                    geometry.check_pose(landing, G.transform(r.seat, local))
                except geometry.PlacementError:
                    continue
                options.append((g, r, landing))
        if options and clock.monotonic() < deadline:
            poses = [p for _, r, _ in options for p in (r.pre, r.inner, r.seat)]
            qs = tw.ik_batch(arm, poses, ctx.q)
            for i, (g, r, landing) in enumerate(options):
                if all(q is not None for q in qs[i*3:i*3+3]):
                    yield SimpleNamespace(arm=arm, grasp=g, pre=r.pre, entry=r.inner,
                                          final=r.seat), landing, None


def _passes(ctx, item, grasps, receiver, deadline):
    """Project both hands into their shared reach before testing connected paths."""
    tw = ctx.H.twin
    center = item.center
    for arm in dict.fromkeys(g.arm for g in grasps):
        pool = [g for g in grasps if g.arm == arm]
        left, right = (tw.shoulder(a, ctx.q) for a in (arm, receiver))
        mid = (left + right) / 2
        across = G.unit((right - left)[:2])
        forward = (center - mid)[:2]
        forward -= (forward @ across) * across
        for fraction in (.75, .55):
            if clock.monotonic() >= deadline:
                return
            at = np.r_[mid[:2] + fraction * forward, center[2] + .075]
            delta = at - center
            give = [G.shift(g.pose, *delta) for g in pool]
            holds = tw.ik_batch(arm, give, ctx.q)
            if not any(q is not None for q in holds):
                continue
            # Receiver proposals are hypothetical. Refit against the measured hold at transfer time.
            proposed = candidates(item.pts + delta, ctx.H.model.table["z"], ctx.H.gripper)
            take = [raw.GraspCandidate(p, receiver) for p in proposed[:32]]
            pairs = list(tw.ik_pairs(receiver, [h.pose for h in take], [h.pre for h in take], ctx.q))
            viable = [(h, a, b) for h, (a, b) in zip(take, pairs) if a is not None and b is not None]
            idx = tw.arm_idx[receiver]
            for g, pose, q in zip(pool, give, holds):
                if q is None:
                    continue
                choices = sorted(viable, key=lambda x: (
                    min(x[0].width, .05), x[0].depth, np.linalg.norm(x[0].pose[:3, 3] - pose[:3, 3])
                ), reverse=True)
                for h, qh, qp in choices:
                    if np.linalg.norm(h.pose[:3, 3] - pose[:3, 3]) < ctx.H.gripper["finger_width"] * 1.5:
                        continue
                    both = q.copy()
                    for state in (qp, qh):
                        both[idx] = state[idx]
                        if tw.state_collisions(receiver, both, env=False):
                            break
                    else:
                        yield SimpleNamespace(arm=arm, grasp=g, pre=None, final=pose), None, (at, h)
                        break


def _check(ctx, job, deadline, name):
    option, target, receive = job
    item = ctx.H.model.get(name)
    try:
        q = container.preview(ctx, item, option, target, deadline)
    except (geometry.PlacementError, container.RouteBlocked) as exc:
        return None, str(exc)
    if receive is not None:
        at, h = receive
        return _receive(ctx, h, deadline, name, q, item.pts + (at - item.center))
    return True, None


def _receive(ctx, h, deadline, name, q, points):
    """Keep the other hand at its actual or predicted pose during the approach."""
    from scipy.spatial import cKDTree

    tw = ctx.H.twin
    ctx.set_scene([name])
    trees = ctx.scene_trees(exclude=[name])
    with_load = {**trees, name: cKDTree(points)}
    q = tw.with_opening(h.arm, q, h.open_width or ctx.H.gripper["max_gap"])
    for goal, linear, scene in ((h.pre, False, with_load), (h.pose, True, trees)):
        motion = tw.plan(h.arm, goal, q, linear=linear, deadline=deadline)
        if not motion["ok"]:
            return None, motion["reason"]
        verdict = ctx.judge_motion(h.arm, q, motion["position"], scene, ctx.protected_surfaces)
        if verdict[0] != "FEASIBLE":
            return None, verdict[3] or verdict[0]
        q = motion["qpos_end"]
    return True, None


def grasps(geo, entity, args, into, handover_to, preserve, goal, entry, budget_s, regrasp_by=None):
    ctx = geo.ctx
    item = ctx.H.model.get(entity)
    slots = ctx.slots
    if slots.get("sampling") or args["at"] is not None or args["_source"] is not None:
        if any(x is not None for x in (into, handover_to, preserve, goal, entry, regrasp_by)):
            raise ValueError("forecast a grasp on the object as observed, without at or _source")
        return raw.grasps(geo, entity, **args)
    next_arm = getattr(regrasp_by, "name", regrasp_by)
    if next_arm is not None and (args["arm"] is None or goal is None):
        raise ValueError("for a tabletop change of grasp supply arm=giver, goal=match, regrasp_by=taker")
    if goal is not None and (not isinstance(goal, dict) or not all(
            k in goal for k in ("src_point","src_axis","dst_point","dst_axis"))):
        raise ValueError("goal must come from geo.goal or geo.fit")
    receiver = getattr(handover_to, "name", handover_to)
    if into is None and receiver is None and goal is None and item.held_by is None:
        version, bound = slots.get("destinations", {}).get(item.id, (None, None))
        if version == ctx.H.model.version:
            into = bound
    if sum(x is not None for x in (into, receiver, goal)) > 1:
        raise ValueError("choose one next operation: into, handover_to or goal")
    if all(x is None for x in (into, receiver, goal, preserve, entry)):
        return raw.grasps(geo, entity, **args)
    if entry is not None and into is None:
        raise ValueError("entry requires an observed target passed with into")
    if not np.isfinite(budget_s) or budget_s <= 0:
        raise ValueError("budget_s must be finite and positive")
    target = spec.spec_of(ctx, into) if into is not None else None
    if target is not None:
        if target.support == item.name:
            raise ValueError("the payload and support must be distinct")
        try:
            geometry.check_support(target, ctx.H.model)
        except (KeyError, geometry.PlacementError) as exc:
            raise Stop(str(exc)) from exc
        if entry is not None and not (target.mouth or target.withdraw_axis is not None):
            raise ValueError("entry requires a measured side opening or a lateral floor target")
    if receiver is not None:
        if receiver not in ctx.arms or getattr(args["arm"], "name", args["arm"]) == receiver:
            raise ValueError("choose a different receiving arm")
        if ctx.arms[receiver].holding() or receiver in ctx.H.gripping:
            raise Stop("the receiving hand must be free")
    if item.held_by and any(x is not None for x in (into, receiver, goal)):
        raise Stop("already held: observe and solve from the measured grasp")
    n = args["n"]
    slots["sampling"] = True
    try:
        found = raw.grasps(geo, entity, **dict(args, n=max(n, 12)))
    finally:
        slots.pop("sampling", None)
    pool = [g for g in found if g.arm != receiver and not ctx.H.twin.held(g.arm) and g.arm not in ctx.H.gripping]
    terminal = goal is not None and ("through" in goal or "above" in goal)
    # A known through path replaces the directionless line test on that same opening.
    same_hole = (next_arm is None and terminal and "through" in goal and isinstance(preserve, dict)
                 and "hole_center" in preserve and np.allclose(preserve["hole_center"], goal["src_point"]))
    if preserve is not None and not same_hole:
        keep = _reserved(preserve)
        pool = [g for g in pool if _clear(g, keep, ctx.H.gripper)]
    mode = "handover" if receiver else target.mode if target else "fit" if goal else "preserve"
    if next_arm is not None:
        mode = "regrasp"
    elif terminal:
        mode = "goal"
    reason = None
    deadline = clock.monotonic() + budget_s
    if receiver:
        pool.sort(key=lambda g: (g.width < ctx.H.gripper.get("firm_from_m", .025), -g.depth, g.lever))
    for g in pool:
        g.future, g.meeting, g.stage = "unverified", None, None
    if not pool or mode == "preserve":
        jobs = []
        for g in pool:
            g.future = "clear"
    elif next_arm is not None:
        reason = backward.stages(geo, item, pool, next_arm, goal, deadline)
        jobs = []
    elif receiver:
        jobs = list(_passes(ctx, item, pool, receiver, deadline))
    elif target and (target.mode == "side" or entry is not None or target.withdraw_axis is not None):
        jobs = list(_side(ctx, item, pool, target, entry, deadline))
    else:
        if target:
            back = max(.065, (target.rim or target.point[2]) - target.point[2] + .025)
            goal = geo.fit(item.f["obb"]["bottom_center"], [0,0,-1], target.point, [0,0,-1], back=back)
        left = deadline - clock.monotonic()
        sols = geo.solve_place(item, **goal, grasp_candidates=pool, max_grasps=len(pool),
                               arms=list(dict.fromkeys(g.arm for g in pool)), n=len(pool)*3,
                               budget_s=max(.001, left*.55)) if left > 0 else []
        jobs = [(s, target, None) for s in sols]
        if terminal:
            if not jobs:
                reason = " ".join(geo.why) or "no terminal pose meets the requested relations"
            unique = list(dict.fromkeys(s.grasp for s in sols))
            pool.sort(key=lambda g: unique.index(g) if g in unique else len(unique))
    # Spend the small path budget on distinct grasps before alternate spins.
    shortlist = {}
    for job in jobs:
        g = job[0].grasp
        if g not in shortlist:
            shortlist[g] = job
            g.future = "endpoint"
            if job[2] is not None:
                g.meeting = job[2][0].copy()
    for (option, _, _), (ok, why) in ctx.search(list(shortlist.values())[:4], _check, item.name,
                                                deadline=deadline, first=False):
        if ok:
            option.grasp.future = "checked"
        elif not reason:
            reason = why
    status = {"checked":0, "clear":0, "endpoint":1, "unverified":2}
    pool.sort(key=lambda g: status[g.future])
    counts = {k: sum(g.future == k for g in pool) for k in status}
    if terminal or next_arm is not None:
        pool = [g for g in pool if g.future != "unverified"]
    report = dict(entity=item.name, mode=mode, preserve=preserve is not None, sampled=len(found),
                  returned=min(n,len(pool)), budget_reached=clock.monotonic() >= deadline, **counts)
    if pool and mode == "regrasp":
        report.update(stage=backward.evidence(pool[0]))
    if pool and mode == "goal":
        report.update(rise_m=getattr(shortlist[pool[0]][0], "rise", None))
    if terminal and goal.get("above") is not None:
        high, low = goal["above"]
        offset = np.asarray(high) - low
        for g in pool:
            point = g.pose[:3, 3] + g.pose[:3, 0] * (ctx.H.gripper["tip_x"] - g.depth/2)
            v = point - low
            if min(np.linalg.norm(v[:2]), np.linalg.norm(offset[:2])) > .005:
                cosine = G.unit(v[:2]) @ G.unit(offset[:2])
                g.bearing_deg = round(float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))), 1)
    ctx.search_stats.setdefault("lookahead", []).append(report)
    slots.setdefault("future_grasps", {})[item.id] = (item.name, pool[:n], report)
    msg = f"{item.name} before pickup ({mode}): {counts['checked']} route(s) checked, {counts['endpoint']} endpoint only"
    if preserve is not None and not same_hole:
        msg += f", {len(pool)} leave the feature clear"
    if not pool:
        msg += ". No matching grasp. Inspect or change the approach. " + str(reason or getattr(geo, "grasp_note", "") or "")[:200]
    elif not counts["checked"] and mode != "preserve":
        msg += ". No complete forecast. " + str(reason or "Check the grasp or observe the destination again.")[:145]
    if report["budget_reached"]:
        msg += " Search budget reached."
    geo.grasp_note = msg
    geo.why = [] if pool else [msg]
    ctx.prints.append(msg)
    return Found(pool[:n], f"grasp on {item.name}", [msg])


def record_choice(ctx, arm):
    """Attribute a close at a returned pose to the latest matching query, never to the code text."""
    queries = ctx.slots.get("future_grasps", {})
    if not queries:
        return
    pose = arm.pose()
    for name, choices, report in reversed(list(queries.values())):
        if "close_rank" in report:
            continue
        for i, g in enumerate(choices):
            if (g.arm == arm.name and np.linalg.norm(g.pose[:3, 3] - pose[:3, 3]) < .008
                    and g.pose[:3, 0] @ pose[:3, 0] > .98 and abs(g.pose[:3, 1] @ pose[:3, 1]) > .98):
                report.update(close_rank=i + 1, close_forecast=g.future)
                if hasattr(g, "bearing_deg"):
                    report["close_bearing_deg"] = g.bearing_deg
                if getattr(g, "stage", None):
                    report["close_stage"] = backward.evidence(g)
                return


def handover(ctx, name, to, at):
    """Offer a held object and check the receiver from a fresh observation before letting go."""
    name = ctx.H.model.get(name).name
    source = ctx.H.model.get(name).held_by
    to = getattr(to, "name", to)
    if source not in ctx.arms or to not in ctx.arms or to == source:
        raise Stop("a handover needs the arm holding the item and a different receiver")
    giver, taker = ctx.arms[source], ctx.arms[to]
    if taker.holding() or to in ctx.H.gripping or giver.holding() != name:
        raise Stop("check which hand holds the item and free the receiving hand")
    if at is not None:
        goal = G.shift(giver.pose(), *(np.asarray(at, dtype=float) - ctx.H.model.get(name).center))
        move = giver.move(goal, guard=True)
        if move.get("stopped_on_contact") or move.get("partial"):
            raise Stop("offer stopped before the meeting point. Look before continuing")
    ctx.do_look(list(ctx.H.fixed_cams))
    if giver.holding() != name:
        raise Stop("the giver no longer holds the item")
    choices = ctx.geo.grasps(name, arm=to, n=10)
    ordered = sorted(choices, key=lambda h: (h.width < ctx.H.gripper.get("firm_from_m", .025), -h.depth))
    points = ctx.H.twin.held_points(source, ctx.q)
    for h, (ok, _) in ctx.search(ordered, _receive, name, ctx.q, points, deadline=clock.monotonic()+6.):
        if ok:
            break
    else:
        raise Stop("no checked receiving grasp here. Move the offer or expose another face")
    taker.move(h.pre)
    contact = taker.move(h.pose, linear=True, touch=name, guard=True)
    if contact.get("stopped_on_contact") or contact.get("partial"):
        raise Stop("receiver stopped short. Keep the giving hand closed and reobserve")
    taker.close()
    if ctx.H.gripping.get(to) != name:
        raise Stop("the receiver did not secure the intended item. Check both hands")
    if ctx.mode == "real" and taker.gap() < max(ctx.H.gripper.get("weak_below_m", .012), .5*h.width):
        taker.open()
        raise Stop("receiver closed too far. Giver remains closed. Reobserve the grip")
    giver.open()
    if taker.holding() != name:
        raise Stop("transfer uncertain. Observe both hands")
    giver.back_off()
    ctx.do_look(list(ctx.H.fixed_cams))
    if taker.holding() != name:
        raise Stop("object lost after handover")
    return taker
