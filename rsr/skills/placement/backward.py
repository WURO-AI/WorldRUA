"""Use the same terminal feature match before pickup and after a tabletop change of grip."""
from copy import copy
from types import SimpleNamespace

import numpy as np

from ...base import geom as G
from ...base.clock import PlanningClock
from ...base.errors import Stop
from ...primitives.grasp import candidates
from ...primitives.grasps import GraspCandidate
from .. import container
from . import geometry

clock = PlanningClock()


def _vec(x, direction=False):
    p = np.asarray(x, dtype=float)
    if p.shape != (3,) or not np.isfinite(p).all() or (direction and np.linalg.norm(p) < 1e-8):
        raise ValueError("use measured xyz points and nonzero directions")
    return G.unit(p) if direction else p.copy()


def goal(through, above, align, at, along, axis_tol):
    """Translate observed relations into the existing point and axis solver's inputs."""
    args = dict(along=along)
    if above is not None:
        high, low = map(_vec, above)
        if np.linalg.norm(high - low) < .005:
            raise ValueError("above requires distinct object points at least 5 mm apart")
        args["above"] = (high, low)
    if through is not None:
        if at is not None:
            raise ValueError("through defines its own target segment")
        hole, bar = through
        root, tip = _vec(bar["root"]), _vec(bar["tip"])
        travel = _vec(root - tip, True)
        source = _vec(hole["hole_axis"], True)
        aperture = min(hole["hole_clear_axial"], hole["hole_clear_radial"]) / 2
        radius = float(bar["bar_radius"])
        if not np.isfinite([radius, aperture, hole["hole_clear_axial"], hole["hole_clear_radial"]]).all() or not 0 < radius < aperture - .002:
            raise ValueError("the observed bar does not clear the opening with 2 mm to spare")
        if align is not None:
            if axis_tol is None:
                axis_tol = 0.
            a, b = (_vec(d, True) for d in align)
            if abs(a @ source) < .995 or abs(b @ travel) < .995:
                raise ValueError("align must agree with the measured hole and full bar axes")
        # Follow the actual 3-D segment. Start outside its tip, then enter along it.
        depth = np.linalg.norm(root - tip) * .4
        at = (hole["hole_center"], tip + travel * depth)
        align = (source, travel)
        args.update(approach_axis=travel, both_directions=True, through=(radius, aperture),
                    back=depth + max(.025, aperture + .006))
        if axis_tol is None:
            axis_tol = min(.8, float(np.arccos((radius + .002) / aperture)))
    elif at is None or align is None:
        raise ValueError("provide through=(hole,bar) or at=(p,destination) and align=(a,direction)")
    else:
        args["both_directions"] = False
    if axis_tol is not None:
        if not np.isfinite(axis_tol) or not 0 <= axis_tol < np.pi / 2:
            raise ValueError("axis_tol is a nonnegative angle less than pi/2")
        args["axis_tol"] = axis_tol
    p, dst = map(_vec, at)
    a, b = (_vec(d, True) for d in align)
    return dict(args, src_point=p, src_axis=a, dst_point=dst, dst_axis=b)


def _moved(g, delta):
    other = copy(g)
    other.pose, other.pre = delta @ g.pose, delta @ g.pre
    other.approach = (delta[:3, :3] @ g.approach).tolist()
    return other


def _finishes(geo, item, receiver, match, deadline):
    # A future grip is local to the object. No need to reach it at the giver's location.
    ctx = geo.ctx
    free = copy(item)
    free.held_by = None
    fit = G.transform(G.inv(item.T), item.pts)
    proposals = candidates(fit, ctx.H.model.table["z"], ctx.H.gripper)
    grips = []
    for p in proposals[:12]:
        g = _moved(GraspCandidate(p, receiver), item.T)
        flipped = copy(g)
        flip = np.diag([1., -1., -1., 1.])
        flipped.pose, flipped.pre = g.pose @ flip, g.pre @ flip
        grips.extend((g, flipped))
    left = deadline - clock.monotonic()
    if not grips or left <= 0:
        return []
    solutions = geo.solve_place(free, **match, arms=[receiver], grasp_candidates=grips,
                                max_grasps=len(grips), n=80, budget_s=left * .45)
    # Preserve alternatives on different sides, then alternate wrist rolls.
    unique = {}
    for s in solutions:
        unique.setdefault(s.grasp, s)
    return list(unique.values())[:8]


def _stage_options(geo, item, pool, receiver, match, deadline, xs, ys, n_yaw):
    ctx, tw = geo.ctx, geo.ctx.H.twin
    ends = _finishes(geo, item, receiver, match, deadline)
    if not ends:
        return []
    giver = pool[0].arm
    table = ctx.H.model.table
    xmin, xmax, ymin, ymax = table["bounds"]
    inv = G.inv(item.T)
    fit = G.transform(inv, item.pts)
    center = fit.mean(0)
    radius = np.linalg.norm(fit[:, :2] - center[:2], axis=1).max()
    others = ctx.H.model.static_points(exclude=[item])
    # Separate release height from the predicted, settled height of the next grasp.
    bottom = np.quantile(fit[:, 2], .02)
    sites = [(x, y) for x in xs for y in ys
             if xmin+radius < x < xmax-radius and ymin+radius < y < ymax-radius
             and (not len(others) or np.linalg.norm(others[:, :2] - [x, y], axis=1).min() > radius+.015)]
    jobs = []
    for xy in sites:
        if clock.monotonic() >= deadline or len(jobs) >= 240:
            break
        rotations = []
        for k in range(n_yaw):
            yaw = 2*np.pi*k/n_yaw
            R = G.rot([0, 0, 1], yaw)
            delta = G.make_T(np.r_[xy, center[2]+table["z"]-bottom] - R @ center, R) @ inv
            rotations.append((yaw, delta))
        # One batched IK query per arm and site. Join on the same object transform.
        picks = [_moved(end.grasp, D) for _, D in rotations for end in ends]
        pair = tw.ik_pairs(receiver, [g.pose for g in picks], [g.pre for g in picks], ctx.q)
        takes = [[] for _ in rotations]
        for i, (g, (q, pre)) in enumerate(zip(picks, pair)):
            if q is None or pre is None:
                continue
            s = copy(ends[i % len(ends)])
            s.grasp, s.retreat = g, -.065*s.final[:3, 0]
            turn = G.rot_angle(g.pose[:3, :3], s.final[:3, :3])
            takes[i // len(ends)].append((turn + .08 * (i % len(ends)), s))
        offers = [(i, g, G.shift(D @ g.pose, dz=.012)) for i, (_, D) in enumerate(rotations)
                  if takes[i] for g in pool[:10]]
        if not offers or clock.monotonic() >= deadline:
            continue
        poses = [p for _, _, p in offers]
        pres = [G.shift(p, dz=.065) for p in poses]
        for (i, g, pose), pre, (q, up) in zip(offers, pres, tw.ik_pairs(giver, poses, pres, ctx.q)):
            if q is None or up is None:
                continue
            yaw, delta = rotations[i]
            first = SimpleNamespace(grasp=g, arm=giver, pre=pre, final=pose, entry=None,
                                    retreat=-.08*pose[:3, 0])
            floor = geometry.Target("table", "surface", (*xy, table["z"]), (), radius=radius)
            for cost, end in sorted(takes[i], key=lambda x: x[0])[:2]:
                score = cost + .25*G.rot_angle(g.pose[:3, :3], pose[:3, :3]) + 4*g.lever - 5*g.depth
                jobs.append((score, (first, floor, end, delta, xy, yaw)))
    jobs.sort(key=lambda row: row[0])
    firsts = {}
    for _, job in jobs:
        firsts.setdefault(job[0].grasp, job)
    varied = {}
    for _, job in jobs:
        varied.setdefault((job[4], job[5]), job)
    return list(firsts.values()) + [job for job in varied.values() if firsts[job[0].grasp] is not job][:8]


def _chain(ctx, job, deadline, name):
    """Forecast both legs in sequence inside this worker, including the giver's retreat."""
    first, floor, end, delta, _, _ = job
    item, tw = ctx.H.model.get(name), ctx.H.twin
    held = tw.held(first.arm)
    try:
        q = container.preview(ctx, item, first, floor, deadline)
        branch = copy(ctx)
        branch.H = copy(ctx.H)
        branch.H.model = copy(ctx.H.model)
        moved = copy(item)
        moved.set_points(G.transform(delta, item.pts))
        moved.held_by, moved.T = None, delta @ item.T
        branch.H.model.entities = {**ctx.H.model.entities, item.id: moved}
        branch.q, branch.env_key = q, None
        if held is not None:
            tw.detach(first.arm)
        container.preview(branch, moved, end, None, deadline)
        return True, None
    except (geometry.PlacementError, container.RouteBlocked) as exc:
        return None, str(exc)
    finally:
        if held is not None and tw.held(first.arm) is None:
            tw.restore_attachment(first.arm, held, ctx.q)
        ctx.env_key = None


def stages(geo, item, pool, receiver, match, deadline,
           xs=(0., -.08, .08, .16, -.16), ys=(-.12, -.04, -.2, .04), n_yaw=8):
    ctx = geo.ctx
    if not pool or not isinstance(match, dict) or not 1 <= n_yaw <= 64:
        raise ValueError("a tabletop regrasp needs a giver, a goal and 1 to 64 yaws")
    if receiver not in ctx.arms or any(g.arm == receiver for g in pool):
        raise ValueError("choose a separate receiving arm")
    if ctx.H.twin.held(receiver) or receiver in ctx.H.gripping:
        raise Stop("free the receiving hand before planning the change of grip")
    now = clock.monotonic()
    jobs = _stage_options(geo, item, pool, receiver, match, now + .65*(deadline-now), xs, ys, n_yaw)
    why = None
    for first, _, end, delta, xy, yaw in jobs:
        g = first.grasp
        if g.future == "unverified":
            g.future, g.stage = "endpoint", _plan(first, end, xy, yaw, False)
    for job, (ok, reason) in ctx.search(jobs, _chain, item.name, deadline=deadline):
        if ok:
            first, _, end, _, xy, yaw = job
            first.grasp.future, first.grasp.stage = "checked", _plan(first, end, xy, yaw, True)
            break
        why = why or reason
    ordered = list(dict.fromkeys(job[0].grasp for job in jobs))
    pool.sort(key=lambda g: (g.future != "checked", ordered.index(g) if g in ordered else len(ordered)))
    return why or (None if jobs else "no shared set-down and pickup for this terminal pose")


def _plan(first, end, xy, yaw, checked):
    return dict(put_down=first.final, pre=first.pre, retreat=G.shift(first.final, *first.retreat),
                xy=xy, yaw=yaw, taker=[end], checked=checked)


def held(geo, entity, giver, taker, match, xs, ys, n_yaw, budget_s):
    ctx = geo.ctx
    item = ctx.H.model.get(entity)
    arm = getattr(giver, "name", giver)
    if item.held_by != arm or arm not in ctx.arms or ctx.arms[arm].holding() != item.name:
        raise Stop("the giver must already hold the observed object")
    if not np.isfinite(budget_s) or budget_s <= 0:
        raise ValueError("budget_s must be finite and positive")
    g = GraspCandidate(dict(pose=ctx.H.twin.tcp(arm, ctx.q), pre=None,
        width=ctx.gap[arm], kind="held", score=0., approach=[0,0,0], offset_from_centroid=0.), arm)
    g.future, g.stage = "unverified", None
    reason = stages(geo, item, [g], getattr(taker, "name", taker), match, clock.monotonic()+budget_s,
                    xs, ys, n_yaw)
    geo.why = [] if g.future == "checked" else [reason or "no complete route within the search budget"]
    ctx.search_stats.setdefault("regrasp", []).append(evidence(g))
    return g.stage


def evidence(g):
    info = dict(status=g.future)
    if getattr(g, "stage", None):
        s = g.stage["taker"][0]
        info.update(xy=list(g.stage["xy"]), yaw=float(g.stage["yaw"]), next_arm=s.arm,
                    rise_m=getattr(s, "rise", None))
    return info
