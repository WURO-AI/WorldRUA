"""Lookahead for seating a carried object in a top-open cavity."""
from copy import copy
from dataclasses import replace
from types import SimpleNamespace
from ..base.clock import PlanningClock
time = PlanningClock()

import numpy as np

from ..base import geom as G
from .placement import gate, geometry as placement
from ..base.errors import Stop
from ..base.policy import PEN, policy
from rsr.skills.placement import spec as _spec

# time a shallow placement may spend: on planning the release, and on adjusting it from what the wrist camera then
# shows (the values the 16-case LIBERO retests ran with)
SHALLOW_PLANNING_BUDGET_S = 90.0
SHALLOW_FEEDBACK_BUDGET_S = 180.0


def _options(spec, sites=None):
    if spec.mode == "surface":
        floors = sites if sites is not None else [spec.floor]
        # When seating is unreachable, the normal surface release contract
        # also permits a short hover over the checked open patch.
        for height in (.010, .022, .028):
            for floor in floors:
                yield replace(spec, floor=floor, release_z=floor[2] + height), None, 0.
        return
    if spec.mode == "shallow_drop":
        floors = sites or [spec.floor]
        # Interleave physically distinct heights instead of exhausting almost
        # identical low candidates before testing a clear approach from above.
        heights = (.038, .072, .105, .053, .087, .118) if spec.rim is not None else (.038, .072, .053, .087)
        for height in heights:
            for floor in floors:
                yield replace(spec, floor=floor, release_z=floor[2] + height), None, 0.
        return
    origin, u, v, half_u, half_v = spec.bounds
    center = (origin[0], origin[1], spec.floor[2])
    centered = replace(spec, floor=center)
    yield spec, None, 0.
    if np.linalg.norm(np.asarray(center)[:2] - spec.point[:2]) > .012:
        yield centered, None, 0.
    # Approach above the rim from either opening axis, then seat straight down.
    rise = max(.035, spec.rim - spec.floor[2] + .018)
    axes = sorted(((half_u, u), (half_v, v)), key=lambda option: option[0])
    for _, axis in axes:
        direction = G.unit(np.r_[axis[:2], 0.])
        for sign in (1, -1):
            yield spec, direction * sign, rise


def _grasp_frame(entity):
    base = entity.f.get("base")
    if base is not None:
        up = G.unit(base["normal"])
        if up[2] < 0:
            up = -up
        bottom = np.asarray(base["center"])
    else:
        up = np.array([0., 0., 1.])
        bottom = np.asarray(entity.f["obb"]["bottom_center"])
    inverse = G.inv(entity.T)
    return G.transform(inverse, bottom[None, :])[0], inverse[:3, :3] @ up


def _release_up_limit(points, up):
    lateral = G.unit(np.cross(up, [1., 0., 0.] if abs(up[0]) < .8 else [0., 1., 0.]))
    transverse = np.cross(up, lateral)
    extent = np.ptp(np.quantile(points @ np.stack([lateral, transverse, up], axis=1), [.03, .97], axis=0), axis=0)
    width = float(min(extent[:2]))
    # A broad low payload has more stable settling poses than a tall object.
    # Its actual footprint and the full drop column still have to fit.
    return .61 if width >= .055 and extent[2] <= .63 * width else .68


def _release_rotations(wrist, up, inward, min_up=.68):
    """Sample wrist orientations that keep the object upright over the opening."""
    local_up = wrist[:3, :3].T @ up
    across = np.array([-inward[1], inward[0], 0.])
    vertical = np.array([0., 0., 1.])
    rotations = [wrist[:3, :3]] if up[2] >= .91 else []
    payload_roll = np.arctan2(local_up[2], local_up[1])
    roll_families = []
    # Try substantially different approaches early. A low overhang can rule
    # out a downward approach while leaving room for a more horizontal wrist.
    for lean, lateral in ((.43, 0.), (.86, 0.), (.52, -.51), (.52, .51),
                          (.18, 0.), (.35, -.24), (.35, .24), (.67, 0.),
                          (.83, -.30), (.83, .30), (-.32, 0.), (1.14, 0.)):
        axis = G.unit(lean * inward + lateral * across - .90 * vertical)
        # Project gravity onto the plane normal to the approach axis. Rolling
        # the gripper here levels the observed payload while preserving the grasp.
        level = G.rot(axis, -payload_roll) @ (vertical - (vertical @ axis) * axis)
        roll_families.append([(axis, roll) for roll in (level, across, -across,
                                                       G.rot(axis, .40) @ level, G.rot(axis, -.40) @ level)])
    for family in zip(*roll_families):
        for axis, roll in family:
            rotation = G.frame([0., 0., 0.], axis, y_hint=roll)[:3, :3]
            if (rotation @ local_up)[2] >= min_up and not any(
                np.allclose(rotation, old, atol=.02) for old in rotations
            ):
                rotations.append(rotation)
    return rotations


def _held_release_candidates(ctx, arm, points, bottom, up, target, sites, inward):
    """Sample wrist orientations in the observed opening frame while keeping the real grasp fixed."""
    current = ctx.arms[arm].pose()
    relative = G.transform(G.inv(current), points)
    rotations = _release_rotations(current, up, inward, _release_up_limit(points, up))
    normal = placement.leveling_axis(target, points)
    if normal is not None:
        vertical = np.array([0., 0., 1.])
        hinge = np.cross(normal, vertical)
        if np.linalg.norm(hinge) > .01:
            level = G.rot(G.unit(hinge), np.arccos(np.clip(normal[2], -1., 1.))) @ current[:3, :3]
            rotations = [G.rot(vertical, yaw) @ level for yaw in (0., .4, -.4, .8, -.8)] + rotations
    if target.mode == "surface" and not any(np.array_equal(r, current[:3, :3]) for r in rotations):
        rotations.insert(0, current[:3, :3])
    choices = list(_options(target, sites))
    # Reuse the payload projection for all landing sites with the same wrist.
    projections = []
    for rotation in rotations:
        oriented = relative @ rotation.T
        anchor = np.r_[np.median(oriented[:, :2], axis=0), np.quantile(oriented[:, 2], .02)]
        if target.mode != "surface" and np.array_equal(rotation, current[:3, :3]):
            anchor = bottom - current[:3, 3]
        projections.append((rotation, oriented, anchor))
    if target.closing_ceiling_z is not None:
        max_height = target.closing_ceiling_z - target.floor[2] - .003
        projections.sort(key=lambda row: max(0., np.ptp(np.quantile(row[1][:, 2], [.02, .98])) - max_height))
    for rotation, oriented, anchor in projections:
        for spec, _, _ in choices:
            final = np.eye(4)
            final[:3, :3] = rotation
            final[:3, 3] = spec.point - anchor
            placed = oriented + final[:3, 3]
            yield spec, placed, final


def _adjust_release_positions(ctx, entity, arm, blocked, clearance, obstacles, columns, deadline):
    """Propose nearby release positions away from the limiting wrist surface."""
    tw = ctx.H.twin
    current_inverse = G.inv(ctx.arms[arm].pose())
    adjusted = []
    for _, spec, pose, q in sorted(blocked, key=lambda row: row[0], reverse=True)[:3]:
        if deadline is not None and time.monotonic() >= deadline:
            break
        hand_points, _ = tw.moving_parts(arm, q)
        distances, nearest = clearance.query(hand_points)
        limiting = int(distances.argmin())
        away = hand_points[limiting] - clearance.data[nearest[limiting]]
        horizontal = G.unit(np.r_[away[:2], 0.])
        across = np.r_[np.asarray(spec.bounds[2])[:2], 0.]
        for delta in (.012 * horizontal, .022 * horizontal, .014 * across, -.014 * across,
                      np.array([0., 0., .012])):
            if np.linalg.norm(delta) < .004:
                continue
            floor = (*tuple(np.asarray(spec.floor)[:2] + delta[:2]), spec.floor[2])
            destination = replace(spec, floor=floor, release_z=spec.point[2] + delta[2])
            corrected = G.shift(pose, *delta)
            placed = G.transform(corrected @ current_inverse, entity.pts)
            try:
                placement.check_pose(destination, placed)
                placement.check_shallow_column(destination, placed, obstacles, trees=columns)
            except placement.PlacementError:
                continue
            adjusted.append((destination, corrected, placement.landing_margin(destination, placed)))
    return adjusted


def _screen_held_routes(ctx, entity, arm, bottom, up, target, sites, inward, obstacles, *,
                        deadline=None, correction_until=None, diagnostics=None, max_goals=56, screen_staged=True):
    """Use batched endpoint IK and tool clearance to order the expensive path checks."""
    groups = {}
    columns = {}
    footprint_blocked, column_blocked, geometry_count = 0, 0, 0
    for spec, placed, final in _held_release_candidates(ctx, arm, entity.pts, bottom, up, target, sites, inward):
        if deadline is not None and time.monotonic() >= deadline:
            break
        key = (spec.floor, spec.release_z)
        group = groups.setdefault(key, [])
        if len(group) >= 5:
            continue
        try:
            placement.check_pose(spec, placed)
        except placement.PlacementError:
            footprint_blocked += 1
            continue
        try:
            placement.check_shallow_column(spec, placed, obstacles, trees=columns)
        except placement.PlacementError:
            column_blocked += 1
            continue
        group.append((spec, final, placement.landing_margin(spec, placed)))
        geometry_count += 1
        if geometry_count >= max_goals:
            break
    choices = [group[rank] for rank in range(5) for group in groups.values() if rank < len(group)]
    if diagnostics is not None:
        diagnostics.update(geometry_goals=len(choices), shape_blocked=footprint_blocked,
                           column_blocked=column_blocked, clearance_goals=0, ik_goals=0,
                           adjustment_proposals=0, adjusted_goals=0, adjustment_timed_out=False)
    if not choices:
        return []
    tw = ctx.H.twin
    from scipy.spatial import cKDTree

    clearance = cKDTree(obstacles) if len(obstacles) else None

    def space_at(q):
        if clearance is None:
            return .05
        at_pose, _ = tw.moving_parts(arm, q)
        return float(clearance.query(at_pose)[0].min())

    approaches = (
        np.array([0., 0., .058]),
        -.070 * inward + [0., 0., .016],
        -.052 * inward + [0., 0., .041],
    )
    # Different elbow configurations can reach the same wrist pose. Keep
    # several configurations so a single collision-prone IK seed does not
    # discard an otherwise valid release.
    repeats = 3
    final_joints = tw.ik_batch(arm, [final for _, final, _ in choices for _ in range(repeats)], ctx.q)
    endpoint_branches = []
    blocked = []
    ik_goals = 0
    for k, (spec, final, landing_margin) in enumerate(choices):
        branches = []
        usable = [q for q in final_joints[k * repeats:(k + 1) * repeats]
                  if q is not None and tw.limit_margin(arm, q) >= .025]
        ik_goals += bool(usable)
        for q in usable:
            if any(np.max(np.abs(q - candidate[3])) < .08 for candidate in branches):
                continue
            space = space_at(q)
            if space >= PEN:
                proximity = float(np.linalg.norm(q - ctx.q))
                branches.append((min(space, landing_margin, .05) - .003 * proximity, spec, final, q))
            else:
                blocked.append((space, spec, final, q))
        if branches:
            branches.sort(key=lambda sample: sample[0], reverse=True)
            endpoint_branches.append(branches)
    adjusted_goals = 0
    adjustment_proposals = 0
    adjustment_timed_out = False
    if target.mode == "shallow_drop" and clearance is not None and len(endpoint_branches) < 2 and blocked:
        repair_limit = deadline if correction_until is None else correction_until
        adjusted = _adjust_release_positions(ctx, entity, arm, blocked, clearance, obstacles, columns, repair_limit)
        adjustment_proposals = len(adjusted)
        adjustment_timed_out = repair_limit is not None and time.monotonic() >= repair_limit
        if adjusted and not adjustment_timed_out:
            adjusted_goals = len(adjusted)
            for (spec, final, margin), q in zip(adjusted, tw.ik_batch(arm, [p for _, p, _ in adjusted], ctx.q)):
                if q is None or tw.limit_margin(arm, q) < .025:
                    continue
                ik_goals += 1
                space = space_at(q)
                if space >= PEN:
                    proximity = float(np.linalg.norm(q - ctx.q))
                    endpoint_branches.append([(min(space, margin, .05) - .003 * proximity, spec, final, q)])
    if diagnostics is not None:
        diagnostics.update(geometry_goals=len(choices) + adjusted_goals, clearance_goals=len(endpoint_branches),
                           ik_goals=ik_goals, adjusted_goals=adjusted_goals,
                           adjustment_proposals=adjustment_proposals, adjustment_timed_out=adjustment_timed_out)
        if not endpoint_branches and blocked and clearance is not None:
            _, _, _, closest_q = max(blocked, key=lambda sample: sample[0])
            hand_points, _ = tw.moving_parts(arm, closest_q)
            distances, nearest = clearance.query(hand_points)
            diagnostics["endpoint_blocker"] = clearance.data[nearest[distances.argmin()]].copy()
    endpoint_rank = sorted((branches[0] for branches in endpoint_branches),
                           key=lambda sample: sample[0], reverse=True)
    shortlist = [
        (score, spec, SimpleNamespace(arm=arm, pre=G.shift(final, *offset), entry=None, final=final))
        for score, spec, final, _ in endpoint_rank[:16] for offset in approaches
    ]
    ranking = []
    if not shortlist:
        return ranking
    if screen_staged:
        approach = tw.ik_batch(arm, [solution.pre for _, _, solution in shortlist], ctx.q)
        for (score, spec, solution), entry in zip(shortlist, approach):
            if entry is None or tw.limit_margin(arm, entry) < .025:
                continue
            space = space_at(entry)
            if space >= PEN:
                proximity = float(np.linalg.norm(entry - ctx.q))
                ranking.append((min(score, min(space, .05) - .003 * proximity), spec, solution))
    else:
        ranking = shortlist  # every actual staged route still receives full IK and collision checks
    ranking.sort(key=lambda row: row[0], reverse=True)
    routes = [(spec, solution) for _, spec, solution in ranking]
    # A shallow gravity release can approach its hover along a joint-space path.
    # Keep testing staged entries as well, including when the best hover has no
    # straight continuation from any of its Cartesian pre-entry poses.
    ranked_branches = sorted(
        ((score - .004 * branch, spec, pose, q)
         for variants in endpoint_branches for branch, (score, spec, pose, q) in enumerate(variants)),
        key=lambda sample: sample[0], reverse=True,
    )
    direct = [(spec, SimpleNamespace(arm=arm, pre=None, entry=None, final=pose, goal_q=q))
              for _, spec, pose, q in ranked_branches[:20]]
    for index, route in enumerate(direct):
        routes.insert(min(len(routes), index * 3), route)
    return routes


def _rank_pickups_by_release(ctx, entity, arm, up, target, sites, inward, obstacles, candidates):
    """Prefer pickups with screened release endpoints before committing to a grasp."""
    from scipy.spatial import cKDTree

    tw = ctx.H.twin
    # Use the same observations and release rules as the held planner. This is
    # a ranking because the actual grasp transform is measured after lifting.
    sites_and_heights = [replace(target, floor=site, release_z=site[2] + height)
                         for site in sites[:2] for height in (.048, .079)]
    options = []
    columns = {}
    min_up = _release_up_limit(entity.pts, up)
    for index, grasp in enumerate(candidates):
        local = G.transform(G.inv(grasp.pose), entity.pts)
        for rotation in _release_rotations(grasp.pose, up, inward, min_up)[:4]:
            oriented = local @ rotation.T
            anchor = np.r_[np.median(oriented[:, :2], axis=0), np.quantile(oriented[:, 2], .02)]
            for spec in sites_and_heights:
                position = spec.point - anchor
                placed = oriented + position
                try:
                    placement.check_pose(spec, placed)
                    placement.check_shallow_column(spec, placed, obstacles, trees=columns)
                except placement.PlacementError:
                    continue
                options.append((index, G.make_T(position, rotation)))
    if not options:
        return candidates
    environment = cKDTree(obstacles) if len(obstacles) else None
    q_goals = tw.ik_batch(arm, [pose for _, pose in options], ctx.q)
    best_clearance = {}
    for (index, _), q in zip(options, q_goals):
        if q is None or tw.limit_margin(arm, q) < .025:
            continue
        q = tw.with_opening(arm, q, candidates[index].width)
        clearance = .05
        if environment is not None:
            points, _ = tw.moving_parts(arm, q)
            clearance = min(clearance, float(environment.query(points)[0].min()))
        if clearance >= PEN:
            best_clearance[index] = max(clearance, best_clearance.get(index, 0.))
    ranking = sorted(range(len(candidates)), key=lambda index: (
        index in best_clearance,
        # Relative ordering of good clearance is useful, and near-ties keep
        # the original grasp ranking rather than amplifying depth noise.
        round(best_clearance.get(index, 0.) / .004),
    ), reverse=True)
    return [candidates[index] for index in ranking]


class RouteBlocked(Exception):
    def __init__(self, reason, query=None, motion=None):
        super().__init__(reason)
        self.query = query
        self.motion = motion


class AccessLimited(Exception):
    """A named sliding destination can be made more accessible before picking."""

    def __init__(self, reason, target=None):
        super().__init__(reason)
        self.target = target


class PlacementNeedsView(Exception):
    def __init__(self, reason, target, witness=None):
        super().__init__(reason)
        self.target = target
        self.witness = witness


class PlacementNeedsRegrasp(Exception):
    def __init__(self, reason, arm):
        super().__init__(reason)
        self.arm = arm


class PickupNeedsView(Exception):
    """The staged object needs an observation before regrasping."""


def _motion_score(ctx, arm, q, path, trees):
    review = ctx.judge_motion(arm, q, path, trees, ctx.protected_surfaces)
    return {"FEASIBLE": 2, "UNDECIDED": 1, "INFEASIBLE": 0}[review[0]], review


def _clearance_biased_search(ctx, arm, goals, blocker, deadline):
    """Use a temporary buffer around a measured clearance bottleneck for planning."""
    twin = ctx.H.twin
    if blocker is None:
        return twin.checked_joint_goal_search(arm, ctx.q, goals, deadline=deadline, steady=True)
    coarse, detail = ctx.env_clouds
    point = np.asarray(blocker["surface_point"])
    clouds = (coarse,) if detail is None else (coarse, detail)
    nearby = [cloud[np.linalg.norm(cloud - point, axis=1) <= .050] for cloud in clouds]
    patch = np.concatenate(nearby)
    if not len(patch):
        return twin.checked_joint_goal_search(arm, ctx.q, goals, deadline=deadline, steady=True)
    deficit = (blocker["margin_mm"] - blocker["clearance_mm"]) / 1000.
    radius = float(np.clip(deficit + .002, .004, .011))
    offsets = radius * np.concatenate((np.eye(3), -np.eye(3)))
    halo = (patch[:, None, :] + offsets[None, :, :]).reshape(-1, 3)
    guarded_detail = halo if detail is None else np.concatenate((detail, halo))
    now = time.monotonic()
    guarded_until = now + .45 * (deadline - now)
    try:
        twin.set_env(coarse, detail=guarded_detail)
        result = twin.checked_joint_goal_search(arm, ctx.q, goals, deadline=guarded_until, steady=True)
    finally:
        twin.set_env(coarse, detail=detail)
    if result["ok"]:
        return result
    return twin.checked_joint_goal_search(arm, ctx.q, goals, deadline=deadline, steady=True)


def _held_transit_prefixes(ctx, entity, arm, spec, inward, goals, deadline):
    """Reuse checked clearance waypoints across the nearby release goals."""
    tw = ctx.H.twin
    wrist = tw.tcp(arm, ctx.q)
    center = np.asarray(spec.bounds[0])
    across = np.array([-inward[1], inward[0], 0.])
    height = max(wrist[2, 3] + .08, spec.floor[2] + .19)
    positions = [wrist[:3, 3] + [0., 0., .065], wrist[:3, 3] + [0., 0., .115]]
    exterior = center - min(.15, .055 + min(spec.bounds[3:])) * inward
    exterior[2] = height
    for offset in (0., .09, -.09):
        positions.append(exterior + offset * across)
    poses = [G.shift(wrist, *(point - wrist[:3, 3])) for point in positions]
    angles = []
    for _, goal in goals:
        rotation = goal.final[:3, :3]
        if any(G.rot_angle(rotation, old) < .20 for old in angles):
            continue
        angles.append(rotation)
        # Turning before the aperture can leave more room for the wrists and
        # fingers than turning next to the enclosure.
        for point in (positions[0], exterior):
            ready = G.shift(wrist, *(point - wrist[:3, 3]))
            ready[:3, :3] = rotation
            poses.append(ready)
        if len(angles) >= 2:
            break
    if time.monotonic() >= deadline:
        return
    trees = ctx.scene_trees(exclude=[entity.name])
    for pose, q in zip(poses, tw.ik_batch(arm, poses, ctx.q)):
        if time.monotonic() >= deadline:
            break
        if q is None or tw.limit_margin(arm, q) < .03:
            continue
        ctx.set_scene([entity.name])
        path = tw.checked_joint_connection(arm, ctx.q, q, steady=True)
        if path["ok"] and _motion_score(ctx, arm, ctx.q, path["position"], trees)[0] == 2:
            yield pose, path


def _checked_pickup(ctx, entity, candidates, budget=7.):
    """Select a reachable pickup even when the destination route needs a held-pose observation."""
    deadline = time.monotonic() + budget
    for _, (picked, _) in ctx.search(candidates, _pickup, entity.name, deadline=deadline):
        if picked is not None:
            return picked
    return None


def _pickup(ctx, g, deadline, entity_name):
    H, tw = ctx.H, ctx.H.twin
    entity = H.model.get(entity_name)
    scene = ctx.scene_trees()
    contact_scene = ctx.scene_trees(exclude=[entity.name])

    def pickup_segment(arm, target, initial, trees, *, linear=False, steady=False):
        def score(path):
            return _motion_score(ctx, arm, initial, path, trees)

        result = tw.plan(arm, target, initial, linear=linear, steady=steady, score=score, deadline=deadline)
        if result["ok"] and score(result["position"])[0] == 2:
            return result
        return None

    arm = g.arm
    q = tw.with_opening(arm, ctx.q, H.gripper["max_gap"] if g.open_width is None else g.open_width)
    ctx.set_scene([])
    before = pickup_segment(arm, g.pre, q, scene)
    if before is None:
        return None, None
    ctx.set_scene([entity.name])
    reached = pickup_segment(arm, g.pose, before["qpos_end"], contact_scene, linear=True)
    if reached is None:
        return None, None
    grasp = tw.with_opening(arm, reached["qpos_end"], g.width)
    tw.attach(arm, entity.name, entity.pts, grasp, T_obj=entity.T)
    try:
        origin = tw.tcp(arm, grasp)
        for dz in (.09, .065):
            lift = G.shift(origin, dz=dz)
            predicted = pickup_segment(arm, lift, grasp, contact_scene, linear=True, steady=True)
            if predicted is not None:
                motions = [(arm, g.pre, q, False, None, before),
                           (arm, g.pose, before["qpos_end"], True, None, reached),
                           (arm, lift, grasp, True, entity.name, predicted)]
                return (g, lift, motions), None
    finally:
        tw.detach(arm)
        ctx.env_key = None
    return None, None


def _blocked_transits(ctx, entity, arm, failed, deadline):
    """Use the blocking surface to propose detours for a checked release goal."""
    if not failed:
        return
    tw = ctx.H.twin
    trees = ctx.scene_trees(exclude=[entity.name])
    visited = []
    for spec, goal, motion in failed:
        if time.monotonic() >= deadline:
            break
        ctx.set_scene([entity.name])
        pair = ctx.collision_surface_pair(motion)
        if pair is None:
            continue
        link, obstacle = pair
        if any(np.linalg.norm(obstacle - earlier) < .035 for earlier in visited):
            continue
        visited.append(obstacle)
        near = motion["collision_q"]
        wrist = tw.tcp(arm, near)
        away = G.unit(link - obstacle)
        lateral = G.unit(np.cross([0., 0., 1.], away))
        offsets = (.045 * away + [0., 0., .025], .080 * away + [0., 0., .045],
                   .055 * away + .045 * lateral + [0., 0., .03],
                   .055 * away - .045 * lateral + [0., 0., .03])
        probes = [G.shift(wrist, *delta) for delta in offsets]
        for pose, q in zip(probes, tw.ik_batch(arm, probes, near)):
            if time.monotonic() >= deadline:
                break
            if q is None or tw.limit_margin(arm, q) < .03:
                continue
            ctx.set_scene([entity.name])
            prefix = tw.checked_joint_connection(arm, ctx.q, q, steady=True)
            if prefix["ok"] and _motion_score(ctx, arm, ctx.q, prefix["position"], trees)[0] == 2:
                yield spec, goal, (pose, prefix)


def _release_approaches(ctx, arm, direct, inward, deadline):
    """Trace the final move outward from a screened release joint state."""
    offsets = (-.068 * inward + [0., 0., .020], np.array([0., 0., .060]))
    options = [(spec, sol, offset) for offset in offsets for spec, sol in direct[:8]]
    results = []
    for _, (approach, _) in ctx.search(options, _reverse_approach, arm, deadline=deadline, first=False):
        if approach is not None:
            results.append(approach)
            if len(results) == 8:
                break
    return results


def _reverse_approach(ctx, option, deadline, arm):
    spec, solution, offset = option
    twin = ctx.H.twin
    goal = solution.goal_q
    before_release = G.shift(solution.final, *offset)
    back = twin.plan(arm, before_release, goal, linear=True, steady=True, deadline=deadline)
    if not back["ok"] or twin.limit_margin(arm, back["qpos_end"]) < .025:
        return None, None
    entry = back["qpos_end"]
    forward = back["position"][::-1].copy()
    collision, _ = twin.check_path(arm, entry, forward, env=True)
    if collision:
        return None, None
    seat = dict(back, position=forward, velocity=-back["velocity"][::-1].copy(),
                qpos_end=goal.copy(), kind="checked-reversed-release-approach")
    option = SimpleNamespace(arm=arm, pre=before_release, entry=None, final=solution.final)
    return (spec, option, entry, seat), None


def _check_route(ctx, entity, solution, spec, deadline, *, direct_only=False, transit=None, transfer=None, seat=None):
    """Preflight the same TCP waypoints with an attached payload. Never command the robot."""
    h, tw, arm = ctx.H, ctx.H.twin, solution.arm
    q = ctx.q.copy()
    initial_hold = tw.held(arm)
    added_hold = removed_hold = False
    trees = ctx.scene_trees(exclude=[entity.name])
    ctx.set_scene([entity.name] if initial_hold else [])
    lift = None
    routes = []

    def segment(label, pose, *, linear=False, carrying=False, following=None, goal_q=None, prepared=None):
        nonlocal q
        if time.monotonic() >= deadline:
            raise RouteBlocked("route time budget reached")
        measured_hold = initial_hold is not None and carrying

        segment_trees = ctx.scene_trees() if label == "grasp approach" else trees

        def score(path):
            return _motion_score(ctx, arm, q, path, segment_trees)

        def can_continue(arrival):
            if time.monotonic() >= deadline:
                return False
            onward = tw.plan(arm, following, arrival, linear=True, steady=True, deadline=deadline)
            if (not onward["ok"] and spec is not None and spec.mode == "shallow_drop"
                    and "scene_pcd_detail" in str(onward.get("reason"))):
                corroborated = ctx.try_observed_line(
                    arm, following, arrival, 1.,
                    lambda path: ctx.judge_motion(arm, arrival, path, trees, ctx.protected_surfaces),
                    deadline=deadline,
                )
                if corroborated is not None:
                    onward = corroborated
            if not onward["ok"]:
                return False
            return ctx.judge_motion(arm, arrival, onward["position"],
                                     trees, ctx.protected_surfaces)[0] == "FEASIBLE"

        if prepared is not None:
            if np.max(np.abs(q[tw.arm_idx[arm]] - prepared["position"][0])) > .006:
                raise RouteBlocked(f"{label}: prepared path starts from a different joint state")
            result = prepared
        elif goal_q is not None:
            result = tw.checked_joint_connection(arm, q, goal_q, steady=carrying)
        else:
            result = tw.plan(arm, pose, q, linear=linear, steady=carrying, score=score,
                             goal_check=can_continue if following is not None and measured_hold and not linear else None,
                             deadline=deadline)
        if (not result["ok"] and measured_hold and spec is not None and spec.mode == "shallow_drop" and
                label == "seat the payload" and "scene_pcd_detail" in str(result.get("reason"))):
            verified = ctx.try_observed_line(arm, pose, q, 1., lambda path: score(path)[1], deadline=deadline)
            if verified is not None:
                result = verified
        if not result["ok"]:
            motion = result if label == "move to checked release hover" and direct_only and transit is None else None
            raise RouteBlocked(f"{label}: {result['reason']}", motion=motion)
        verdict, queries, _, reason = score(result["position"])[1]
        if verdict != "FEASIBLE":
            tight = None
            if not reason and queries:
                tight = min(queries, key=lambda entry: entry["clearance_mm"] - entry["margin_mm"])
                reason = (f"{tight['entity']} clearance {tight['clearance_mm']} mm is below "
                          f"the {tight['margin_mm']} mm observed-state margin")
            raise RouteBlocked(f"{label}: {reason or verdict.lower()}", query=tight)
        if tw.limit_margin(arm, result["qpos_end"]) < .02:
            raise RouteBlocked(f"{label}: arm ends too close to a joint limit")
        if carrying or label in ("grasp approach", "grasp"):
            payload = entity.name if carrying else None
            routes.append((arm, pose.copy(), q.copy(), linear, payload, result))
        q = result["qpos_end"]

    try:
        if initial_hold is None:
            g = solution.grasp
            q = tw.with_opening(arm, q, h.gripper["max_gap"] if g.open_width is None else g.open_width)
            segment("grasp approach", g.pre)
            ctx.set_scene([entity.name])
            segment("grasp", g.pose, linear=True)
            q = tw.with_opening(arm, q, g.width)
            tw.attach(arm, entity.name, entity.pts, q, T_obj=entity.T)
            added_hold = True
            lift = G.shift(tw.tcp(arm, q), dz=.075)
            segment("lift", lift, linear=True, carrying=True)

        if solution.pre is None:
            solution.transport = ()
            if transit is not None:
                waypoint, prefix = transit
                label = "clear the enclosure before placement"
                segment(label, waypoint, carrying=True, prepared=prefix)
                solution.transport = ((waypoint, False, label),)
            segment("move to checked release hover", solution.final, carrying=True,
                    goal_q=solution.goal_q if direct_only else None, prepared=transfer)
        else:
            transport = ((solution.pre, False, "placement pre-entry"),)
            try:
                following = solution.final if solution.entry is None else solution.entry
                segment("transport to entry", solution.pre, carrying=True, following=following, prepared=transfer)
            except RouteBlocked as direct:
                if transfer is not None or spec is None or spec.mode != "shallow_drop" or deadline - time.monotonic() < 2.:
                    raise
                # Leave the grasp area before rotating and crossing near the opening.
                current = tw.tcp(arm, q)
                raised = G.shift(current, dz=.055)
                above = G.shift(solution.pre, dz=.055)
                transport = ((raised, True, "clear the pickup area"),
                             (above, False, "cross above the opening"),
                             (solution.pre, True, "placement pre-entry"))
                try:
                    for waypoint, line, label in transport:
                        segment(label, waypoint, linear=line, carrying=True)
                except RouteBlocked as staged:
                    raise RouteBlocked(f"{direct}; via clearance waypoint: {staged}") from staged
            solution.transport = transport
            if solution.entry is not None:
                segment("advance above the opening", solution.entry, linear=True, carrying=True)
            segment("seat the payload", solution.final, linear=True, carrying=True, prepared=seat)
        retreat_delta = getattr(solution, "retreat", None)
        if spec is None and retreat_delta is None:
            # A requested pose or a handoff ends while the object is still held.
            return lift, routes
        released_points = tw.held_points(arm, q)
        if spec is not None:
            placement.check_pose(spec, released_points)

        tw.detach(arm)
        removed_hold = True
        if spec is not None and spec.mode == "shallow_drop":
            gate.plan_shallow_retreat(ctx, arm, q, spec, released_points, trees, deadline)
        else:
            opened = tw.with_opening(arm, q, h.gripper["max_gap"])
            for state in np.linspace(q, opened, 5)[1:] if retreat_delta is not None else [opened]:
                if tw.state_collisions(arm, state, env=True):
                    raise RouteBlocked("opening the fingers at the seated pose would collide")
            q = opened
            retreat = G.shift(tw.tcp(arm, q), *(spec.retreat if retreat_delta is None else retreat_delta))
            segment("retreat after release", retreat, linear=True)
            if retreat_delta is not None:
                solution.exit_q = q.copy()
        return lift, routes
    finally:
        if added_hold and not removed_hold:
            tw.detach(arm)
        if initial_hold is not None and removed_hold:
            tw.restore_attachment(arm, initial_hold, ctx.q)
        ctx.env_key = None


def preview(ctx, entity, option, target, deadline):
    """Check a hypothetical pickup and continuation. Return only the predicted arrival state."""
    _, routes = _check_route(ctx, entity, option, target, deadline)
    return getattr(option, "exit_q", routes[-1][-1]["qpos_end"])


def _route(ctx, candidate, deadline, entity_name, direct_only, screen=False, obstacles=None):
    spec, solution, prefix = candidate
    entity = ctx.H.model.get(entity_name)
    option = copy(solution)  # each alternative writes its own transport waypoints
    try:
        if screen:
            placed = G.transform(option.final @ G.inv(option.grasp.pose), entity.pts)
            placement.check_pose(spec, placed)
            if obstacles is not None:
                placement.check_shallow_column(spec, placed, obstacles)
        lift, routes = _check_route(ctx, entity, option, spec, deadline, direct_only=direct_only, transit=prefix)
        return (option, lift, routes), None
    except (placement.PlacementError, RouteBlocked) as exc:
        return None, exc


def _plan(ctx, entity, support, cavity, arm, frame, budget, stage, *, mode="contained", xy=None,
          allow_pick_observation=False, allow_access_change=False, allow_held_observation=False,
          allow_staging=False, refresh_pick_view=False, allow_local_feedback=False):
    try:
        token = ctx.geo.placement_target(support, mode, cavity=cavity, xy=xy)
    except Stop as error:
        if allow_access_change and ctx.mode == "real" and arm in getattr(ctx.H, "wrist_cam", {}):
            raise AccessLimited(str(error)) from error
        raise
    target = _spec.spec_of(ctx, token)
    if mode == "shallow_drop":
        ctx.use_detailed_opening(target)
    bottom = G.transform(entity.T, frame[0][None, :])[0]
    up = entity.T[:3, :3] @ frame[1]
    deadline = time.monotonic() + budget
    held = entity.held_by is not None
    candidates = None
    if not held:
        # Observe explicitly before invoking lookahead. Grasp queries here only propose poses.
        already_inspected = entity.name in ctx.inspected
        ctx.inspected.add(entity.name)
        try:
            candidates = ctx.geo.grasps(entity.name, arm=arm, n=14, kinds=("side", "tilt", "top"))
        finally:
            if not already_inspected:
                ctx.inspected.discard(entity.name)
        if not candidates and refresh_pick_view:
            raise PickupNeedsView()
    checks = []
    unresolved_views = []
    transfer_blocker = None
    tried = 0
    shallow = mode == "shallow_drop"
    obstacles = placement.shallow_obstacles(ctx.H, entity.name, fresh=ctx.mode == "real") if shallow else None
    sites = None
    wrist = None
    if shallow:
        center = np.asarray(target.bounds[0])[:2]
        delta = center - np.asarray(getattr(ctx.H.model, "robot_xy", np.zeros(2)))
        axes = [G.unit(np.r_[np.asarray(a)[:2], 0.]) for a in target.bounds[1:3]]
        inward = max(axes, key=lambda a: abs(a[:2] @ delta))
        inward = inward if inward[:2] @ delta >= 0 else -inward
        wrist = G.unit(.43 * inward + [0., 0., -.90])
        # Favor the exposed half of the observed floor while keeping the
        # entire payload footprint inside its fitted bounds.
        preferred = center - min(.022, .22 * min(target.bounds[3:])) * inward[:2]
        sites = placement.shallow_sites(target, entity.pts, obstacles, n=3, preferred_xy=preferred)
        if candidates:
            # A comfortable wrist pose on the exposed side leaves less
            # reorientation to do with the payload near the cabinet.
            center = entity.center
            candidates = sorted(candidates, key=lambda g: (
                g.score + .75 * float(g.pose[:3, 0] @ wrist)
                - 6. * max(0., float((g.pose[:3, 3] - center) @ inward))
            ), reverse=True)
    if shallow and held:
        available = max(0., deadline - time.monotonic())
        scale = max(1., budget / 38.)
        screen_until = min(deadline, time.monotonic() + min(5. * scale, .22 * available))
        screening = {}
        short_list = _screen_held_routes(ctx, entity, arm, bottom, up, target, sites, inward, obstacles,
                                         deadline=screen_until,
                                         correction_until=deadline, diagnostics=screening,
                                         max_goals=max(8, min(56, int(36 * scale), int(1.25 * available))),
                                         screen_staged=False)
        quick_deadline = min(deadline, time.monotonic() + min(20. * scale, budget * .58))
        direct = [(spec, option) for spec, option in short_list if option.pre is None]
        held_checked = 0
        transit_count = 0
        blocked_transits = []
        for name, limit in (("direct", 4.), ("waypoint", 5.), ("multi-goal", 6.), ("reverse approach", 6.), ("full", 20.)):
            finish = min(quick_deadline, time.monotonic() + limit * scale)
            if name in ("multi-goal", "reverse approach"):
                if not direct or time.monotonic() >= finish:
                    continue
                ctx.set_scene([entity.name])
                if name == "multi-goal":
                    goals = [(spec, option, option.goal_q, None) for spec, option in direct[:12]]
                else:
                    screen_until = min(finish, time.monotonic() + 2.5 * scale)
                    goals = _release_approaches(ctx, arm, direct, inward, screen_until)
                    checks.append(f"reverse approach: {len(goals)} checked final moves from the outside")
                while goals and time.monotonic() < finish:
                    blocker = min(unresolved_views, key=lambda v: v["margin_mm"] - v["clearance_mm"], default=None)
                    search_until = min(finish, time.monotonic() + 3. * scale)
                    transfer = _clearance_biased_search(
                        ctx, arm, [entry for _, _, entry, _ in goals], blocker, search_until)
                    if not transfer["ok"]:
                        checks.append(f"held {name} search: {transfer['reason']}")
                        if transfer_blocker is None and "collision_q" in transfer:
                            pair = ctx.collision_surface_pair(transfer)
                            if pair is not None:
                                transfer_blocker = pair[1]
                        break
                    selected = transfer["goal_index"]
                    spec, option, _, seat = goals.pop(selected)
                    held_checked += 1
                    try:
                        _, routes = _check_route(ctx, entity, option, spec, finish, transfer=transfer, seat=seat)
                    except (placement.PlacementError, RouteBlocked) as exc:
                        checks.append(f"held {name} search: {exc}")
                        query = getattr(exc, "query", None)
                        if query and "surface_point" in query:
                            unresolved_views.append(query)
                        continue
                    ctx.record_step({"op": "contained_plan", "label": stage, "arm": arm, "verdict": "FEASIBLE",
                                 "note": f"shallow {name} path certified after {held_checked} held route checks"})
                    ctx.save_certificates(routes)
                    return _spec.issue_target(ctx, spec), option, None
                continue
            if name == "waypoint":
                from itertools import chain

                transits = _held_transit_prefixes(ctx, entity, arm, target, inward, direct, finish) if direct else ()
                detours = _blocked_transits(ctx, entity, arm, blocked_transits, finish)
                ranked = chain(detours, ((spec, solution, prefix) for prefix in transits for spec, solution in direct[:6]))
            else:
                ranked = [(spec, solution, None) for spec, solution in (direct if name == "direct" else short_list)]

            for (spec, solution, prefix), (picked, exc) in ctx.search(
                    ranked, _route, entity.name, name != "full", deadline=finish):
                if prefix is not None:
                    transit_count += 1
                held_checked += 1
                approach = "clearance waypoint" if prefix is not None else (
                    "direct joint connection" if name == "direct" else
                    "joint-space hover" if solution.pre is None else "staged entry")
                if picked is None:
                    checks.append(f"held {approach}: {exc}")
                    query = getattr(exc, "query", None)
                    if query and "surface_point" in query:
                        unresolved_views.append(query)
                    motion = getattr(exc, "motion", None)
                    if motion and motion.get("collision_q") is not None:
                        blocked_transits.append((spec, solution, motion))
                    continue
                ctx.record_step({"op": "contained_plan", "label": stage, "arm": arm, "verdict": "FEASIBLE",
                             "note": f"shallow {approach} certified after checking {held_checked} held route(s)"})
                option, _, routes = picked
                ctx.save_certificates(routes)
                return _spec.issue_target(ctx, spec), option, None
        checks.append(f"screened {len(short_list)} options and checked {held_checked} held routes, "
                      f"{transit_count} via verified approach waypoints")
        checks.append(f"release goals: {screening['geometry_goals']} geometrical, {screening['ik_goals']} reachable, "
                      f"{screening['clearance_goals']} with clearance; "
                      f"{screening['shape_blocked']} rejected on release shape and "
                      f"{screening['column_blocked']} on obstructed landing; "
                      f"{screening['adjusted_goals']}/{screening['adjustment_proposals']} nearby positions screened"
                      + (" before the adjustment deadline" if screening["adjustment_timed_out"] else ""))
    for spec, direction, rise in _options(target, sites):
        left = deadline - time.monotonic()
        if left <= 0:
            break
        point = spec.point if shallow else spec.point - [0., 0., .003]
        if direction is not None:
            back = .085
        elif spec.rim is None:
            back = .065
        else:
            back = max(.065, spec.rim - point[2] + .025)
        choices = ctx.geo.solve_place(
            entity.name, bottom, up, point, [0., 0., 1.], arms=[arm], back=back, n_spin=12,
            both_directions=False, max_grasps=14, n=6,
            budget_s=min(left, max(5., budget / (5 if shallow else 4))),
            approach_axis=[0., 0., -1.] if direction is None else direction,
            entry_rise=rise, grasp_candidates=candidates,
            axis_tol=(.8 if held else .42) if shallow else 0., preferred_wrist_axis=wrist,
        )
        approach = "overhead" if direction is None else "lateral"
        if not choices:
            checks.append(f"{approach}: {'; '.join(ctx.geo.why)}")

        ranked = [(spec, solution, None) for solution in choices]
        for _, (picked, error) in ctx.search(ranked, _route, entity.name, False, True, obstacles, deadline=deadline):
            tried += 1
            if picked is None:
                checks.append(f"{approach}: {error}")
                continue
            solution, lift, routes = picked
            ctx.record_step({"op": "contained_plan", "label": stage, "arm": arm, "verdict": "FEASIBLE",
                         "note": f"{mode} {approach} route certified after checking {tried} candidate(s)"})
            ctx.save_certificates(routes)
            return _spec.issue_target(ctx, spec), solution, lift
    reason = "; ".join(dict.fromkeys(checks))[-1000:] or "no route in the search budget"
    if allow_held_observation and shallow and held:
        center = np.asarray(target.bounds[0])
        endpoint_blocker = screening.get("endpoint_blocker")
        if endpoint_blocker is not None and np.linalg.norm(endpoint_blocker - center) >= .19:
            endpoint_blocker = None
        if transfer_blocker is not None and np.linalg.norm(transfer_blocker - center) < .19:
            endpoint_blocker = transfer_blocker
        local = [entry for entry in unresolved_views
                 if np.linalg.norm(np.asarray(entry["surface_point"]) - center) < .19]
        best = min(local, key=lambda entry: entry["margin_mm"] - entry["clearance_mm"], default=None)
        if short_list or endpoint_blocker is not None or (allow_local_feedback and screening["geometry_goals"]):
            raise PlacementNeedsView(reason, target, witness=best["surface_point"] if best else endpoint_blocker)
    if allow_staging and shallow and held:
        raise PlacementNeedsRegrasp(reason, arm)
    if allow_access_change and candidates:
        raise AccessLimited(reason, target=target)
    if allow_pick_observation and candidates:
        if shallow and len(candidates) > 1:
            candidates = _rank_pickups_by_release(ctx, entity, arm, up, target, sites, inward, obstacles, candidates)
        pickup = _checked_pickup(ctx, entity, candidates)
        if pickup is not None:
            grasp, lift, routes = pickup
            ctx.save_certificates(routes)
            ctx.record_step({"op": "placement_lookahead", "label": stage, "arm": arm, "verdict": "FEASIBLE",
                         "note": "no certified complete route; pickup and lift checked, then observe the actual held pose"})
            return None, grasp, lift
    ctx.record_step({"op": "contained_plan", "label": stage, "arm": arm, "verdict": "INFEASIBLE",
                 "reason": f"no checked route to {target.support}: {reason}"})


def _move(arm, pose, *, linear, label, touch=None, guard=False):
    rec = arm.move(pose, linear=linear, guard=linear or guard, touch=touch, label=label)
    if rec.get("stopped_on_contact") or rec.get("partial"):
        raise Stop(f"{label} stopped short; observe before continuing")


def _staging_patches(ctx, entity, arm):
    from scipy.spatial import cKDTree

    model = ctx.H.model
    if not model.table:
        raise Stop("observe a table before trying a staged regrasp")
    x0, x1, y0, y1 = model.table["bounds"]
    table_z = model.table["z"]
    center = np.median(entity.pts[:, :2], axis=0)
    radius = float(np.quantile(np.linalg.norm(entity.pts[:, :2] - center, axis=1), .99)) + .018
    if x1 - x0 <= 2 * radius or y1 - y0 <= 2 * radius:
        raise Stop("the held footprint does not fit an observed staging patch")
    x, y = np.meshgrid(np.linspace(x0 + radius, x1 - radius, 13),
                       np.linspace(y0 + radius, y1 - radius, 13))
    samples = np.c_[x.ravel(), y.ravel()]
    points = model.static_points(exclude=[entity.name])
    clutter = points[(points[:, 2] > table_z + .005) & (points[:, 2] < table_z + .23)]
    clearance = cKDTree(clutter[:, :2]).query(samples)[0] if len(clutter) else np.full(len(samples), .30)
    shoulder = ctx.H.twin.shoulder(arm, ctx.q)[:2]
    reach = np.linalg.norm(samples - shoulder, axis=1)
    displacement = np.linalg.norm(samples - center, axis=1)
    candidates = (clearance >= radius) & (reach < .53) & (displacement > max(.08, radius))
    if not candidates.any():
        raise Stop("no clear, reachable staging patch was observed on the table")
    rank = np.minimum(clearance, .17) - .32 * reach - .18 * np.abs(displacement - .18)
    patches = []
    z = model.table["z"]
    for index in np.argsort(-rank):
        if not candidates[index]:
            continue
        xy = samples[index]
        if any(np.linalg.norm(xy - np.asarray(site)[:2]) < .075 for site in patches):
            continue
        patches.append((float(xy[0]), float(xy[1]), float(z)))
        if len(patches) == 5:
            break
    return patches


def _stage_held_payload(ctx, entity, arm, budget):
    ctx.ensure_planning_look()
    patches = _staging_patches(ctx, entity, arm)
    target = _spec.spec_of(ctx, ctx.geo.placement_target("table", "surface", xy=patches[0][:2]))
    bottom, up = _grasp_frame(entity)
    bottom = G.transform(entity.T, bottom[None, :])[0]
    up = entity.T[:3, :3] @ up
    source = ctx.H.twin.shoulder(arm, ctx.q)[:2]
    inward = G.unit(np.r_[np.asarray(patches[0][:2]) - source, 0.])
    obstacles = ctx.H.model.static_points(exclude=[entity.name])
    started = time.monotonic()
    finish = started + budget
    routes = _screen_held_routes(ctx, entity, arm, bottom, up, target, patches, inward, obstacles,
                                deadline=started + min(4., .21 * budget), max_goals=24, screen_staged=False)
    direct = [(spec, option, None) for spec, option in routes if option.pre is None]
    for (spec, _, _), (picked, _) in ctx.search(direct, _route, entity.name, True, deadline=finish):
        if picked is None:
            continue
        option, _, path = picked
        ctx.save_certificates(path)
        hand = ctx.arms[arm]
        _move(hand, option.final, linear=False, guard=True, label="checked table staging hover")
        return hand.release_at(entity.name, _spec.issue_target(ctx, spec))
    left = finish - time.monotonic()
    if left <= 0.:
        raise Stop("no checked table staging path within the planning budget")
    return _place(ctx, entity.name, "table", 0, arm, left, mode="surface", xy=patches[0][:2])


def place(ctx, entity, support, cavity, arm, budget, *, mode="contained", xy=None, enclosure=None, short_steps=False,
          entry_first=False):
    stage_if_needed = (mode == "shallow_drop" and enclosure is not None
                       and getattr(ctx, "mode", None) == "real" and bool(getattr(ctx.H.model, "table", None)))
    try:
        return _place(ctx, entity, support, cavity, arm, budget, mode=mode, xy=xy, enclosure=enclosure,
                      allow_staging=stage_if_needed, short_steps=short_steps, entry_first=entry_first)
    except PlacementNeedsRegrasp as blocked:
        item = ctx.H.model.get(entity)
        ctx.prints.append("The first grasp has no checked transfer. Stage on the observed table and plan a new grasp.")
        _stage_held_payload(ctx, item, blocked.arm, min(budget, 28.))
        try:
            return _place(ctx, item.name, support, cavity, blocked.arm, budget, mode=mode, xy=xy,
                          enclosure=enclosure, refresh_pick_view=blocked.arm in getattr(ctx.H, "wrist_cam", {}),
                          short_steps=short_steps, entry_first=entry_first)
        except PickupNeedsView:
            ctx.do_inspect(item.name, arm=blocked.arm, dist=.23, favor_new_view=True)
            return _place(ctx, item.name, support, cavity, blocked.arm, budget, mode=mode, xy=xy, enclosure=enclosure,
                          short_steps=short_steps, entry_first=entry_first)


def _inspect_access_before_pick(ctx, target, support, arm):
    focus = support if target is None else np.asarray(target.bounds[0]) + [0., 0., .035]
    before = len(ctx.trace)
    try:
        ctx.do_inspect(focus, arm=arm, dist=.25, favor_new_view=True)
    except Stop as error:
        if any(step.get("executed") for step in ctx.trace[before:]):
            raise
        ctx.prints.append(f"Could not obtain a new view of the destination: {error}")
        return False
    return True


def _extend_access_before_pick(ctx, support, enclosure, cavity, arm, xy):
    before = len(ctx.trace)
    try:
        observed = ctx.skills.extend_drawer(support, enclosure, xy=xy, arm=arm, observe_for_replan=True)
    except (Stop, KeyError, placement.PlacementError) as error:
        if any(step.get("executed") for step in ctx.trace[before:]):
            raise
        ctx.prints.append(f"Drawer access could not be improved before grasping: {error}")
        return xy
    advance = observed.get("rail_advance_m")
    if advance is not None:
        return None if xy is None else np.asarray(xy, dtype=float) + advance * np.asarray(observed["rail_outward"])[:2]
    if not observed.get("drawer_observed_after_motion"):
        raise Stop("forecast ends after the pull because the new landing area needs an observation")
    if xy is not None:
        try:
            ctx.geo.placement_target(support, "shallow_drop", xy=xy, cavity=cavity)
        except (KeyError, Stop, placement.PlacementError):
            xy = None
    ctx.prints.append("Drawer travel was unverified. The landing position will use the freshly observed floor.")
    return xy


def _place(ctx, entity, support, cavity, arm, budget, *, mode, xy, enclosure=None, allow_staging=False,
           refresh_pick_view=False, short_steps=False, entry_first=False):
    if not np.isfinite(budget) or budget <= 0:
        raise ValueError("budget_s must be finite and positive")
    ctx.ensure_planning_look()
    item = ctx.H.model.get(entity)
    name = item.name
    arm_name = arm if isinstance(arm, str) else getattr(arm, "name", None)
    if arm_name is None:
        arm_name = item.held_by or next((a for a, h in ctx.arms.items() if h.holding() is None), None)
    if arm_name not in ctx.arms:
        raise Stop("select an arm that can pick or is holding the payload")
    hand = ctx.arms[arm_name]
    if (item.held_by is not None and item.held_by != arm_name) or hand.holding() not in (None, name):
        raise Stop("the selected arm must be free or holding this payload")

    frame = _grasp_frame(item)
    shallow = mode == "shallow_drop"
    pickup_budget = min(budget, .5 * max(38., budget)) if shallow else budget
    if hand.holding() is None:
        try:
            target, choice, lift = _plan(ctx, item, support, cavity, arm_name, frame,
                                         pickup_budget, "before grasp",
                                         mode=mode, xy=xy, allow_pick_observation=shallow,
                                         allow_access_change=shallow and enclosure is not None,
                                         refresh_pick_view=refresh_pick_view)
        except AccessLimited as blocked:
            checked = None
            view_budget = min(12., .3 * pickup_budget)
            can_inspect = getattr(ctx, "mode", None) == "real" and arm_name in getattr(ctx.H, "wrist_cam", {})
            if can_inspect and _inspect_access_before_pick(ctx, blocked.target, support, arm_name):
                item = ctx.H.model.get(name)
                frame = _grasp_frame(item)
                try:
                    checked = _plan(ctx, item, support, cavity, arm_name, frame, view_budget,
                                    "before grasp after wrist observation", mode=mode, xy=xy,
                                    allow_access_change=True, refresh_pick_view=refresh_pick_view)
                except AccessLimited:
                    pickup_budget -= view_budget
            if checked is None:
                xy = _extend_access_before_pick(ctx, support, enclosure, cavity, arm_name, xy)
                item = ctx.H.model.get(name)
                frame = _grasp_frame(item)
                checked = _plan(ctx, item, support, cavity, arm_name, frame,
                                pickup_budget, "before grasp after checking access",
                                mode=mode, xy=xy, allow_pick_observation=True, refresh_pick_view=refresh_pick_view)
            target, choice, lift = checked
        if target is None:
            g = choice
        else:
            g = choice.grasp
        _move(hand, g.pre, linear=False, label="placement grasp approach")
        _move(hand, g.pose, linear=True, label="placement grasp", touch=name)
        hand.close()
        if hand.holding() != name:
            raise Stop("placement grasp did not hold the named payload")
        _move(hand, lift, linear=True, label="placement lift")
        ctx.do_look(list(ctx.H.fixed_cams))
        item = ctx.H.model.get(name)

    if shallow:
        ctx.defer_motion_forecast()
    if entry_first and shallow and ctx.mode == "real" and budget >= 24.:
        from .stepwise import checked_entry

        before_entry = time.monotonic()
        receipt = checked_entry(ctx, name, support, cavity, xy, arm_name,
                                before_entry + min(40., .45 * budget))
        if receipt is not None:
            return receipt
        budget -= time.monotonic() - before_entry
        if budget <= 0.:
            raise Stop("placement time expired while checking the entry")
        item = ctx.H.model.get(name)
        frame = _grasp_frame(item)
    can_look = (shallow and getattr(ctx, "mode", None) == "real" and budget >= 24.
                and arm_name in getattr(ctx.H, "wrist_cam", {}))
    started = time.monotonic()
    feedback_budget = SHALLOW_FEEDBACK_BUDGET_S if short_steps else None
    try:
        target, choice, _ = _plan(ctx, item, support, cavity, arm_name, frame,
                                  .55 * budget if can_look else budget,
                                  "with refreshed hold", mode=mode, xy=xy, allow_held_observation=can_look,
                                  allow_staging=allow_staging, allow_local_feedback=short_steps)
    except PlacementNeedsView as unresolved:
        deadline = started + budget
        if feedback_budget is None and time.monotonic() >= deadline:
            ctx.record_step({"op": "contained_plan", "label": "with refreshed hold", "verdict": "INFEASIBLE",
                         "reason": str(unresolved)})
        focus = (np.asarray(unresolved.target.bounds[0]) + [0., 0., .045]
                 if unresolved.witness is None else unresolved.witness)
        before_observation = len(ctx.trace)
        try:
            if policy(ctx.H, "active_views"):
                ctx.do_inspect(focus, arm=arm_name, dist=.25, allow_holding=True, favor_new_view=True)
        except Stop as observation:
            if any(step.get("executed") for step in ctx.trace[before_observation:]):
                raise
            ctx.prints.append(f"Could not get a new held wrist view. Continue from the current observation: {observation}")
        if feedback_budget is not None:
            task_time_left = ctx.H.time_limit - (ctx.H.clock() or 0.)
            deadline = time.monotonic() + min(feedback_budget, task_time_left)
        remaining = deadline - time.monotonic()
        if remaining <= 0.:
            ctx.record_step({"op": "contained_plan", "label": "after held wrist observation",
                         "verdict": "INFEASIBLE", "reason": f"planning budget expired after observation | {unresolved}"})
        item = ctx.H.model.get(name)
        if short_steps:
            from .stepwise import approach

            return approach(ctx, item.name, support, cavity, xy, arm_name, deadline)
        target, choice, _ = _plan(ctx, item, support, cavity, arm_name, frame, remaining,
                                  "after held wrist observation", mode=mode, xy=xy, allow_staging=allow_staging)
    return _execute_placement(ctx, hand, name, target, choice, mode)


def _execute_placement(ctx, hand, name, target, choice, mode):
    shallow = mode == "shallow_drop"
    transport = getattr(choice, "transport", ((choice.pre, False, "placement pre-entry"),))
    for waypoint, line, label in transport:
        _move(hand, waypoint, linear=line, label=label, guard=shallow)
    if choice.entry is not None:
        _move(hand, choice.entry, linear=True, label="placement advance")
    try:
        if choice.pre is None:
            _move(hand, choice.final, linear=False, guard=True, label="shallow release hover")
        else:
            if mode == "shallow_drop":      # this move may fall back to a line through seen free space
                ctx.observed_line_labels.add("shallow release approach")
            _move(hand, choice.final, linear=True,
                  label="shallow release approach" if mode == "shallow_drop" else "placement seat")
    except Stop:
        if (mode != "shallow_drop" or not ctx.trace or ctx.trace[-1].get("executed") or
                ctx.trace[-1].get("op") != "move"):
            raise
        # The hand remains at the checked hover. A blocked, unexecuted descent
        # need not discard it if the actual pose meets the release contract.
        ctx.record_step({"op": "release_hover", "arm": hand.name, "verdict": "FEASIBLE",
                     "note": "descent was not executed; verify the present hover before any release"})
    return hand.release_at(name, target)
