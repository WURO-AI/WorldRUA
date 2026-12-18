"""Checked short motions with a new depth observation between motions."""

from ..base.clock import PlanningClock
time = PlanningClock()
from collections import Counter

import numpy as np
from scipy.spatial.transform import Rotation

from ..base import geom as G
from .placement import geometry as placement, observation as placement_observation
from .container import _grasp_frame, _held_release_candidates, _move
from ..base.errors import Stop
from rsr.skills.placement import spec as _spec


def _entry_candidates(ctx, entity, arm, spec, deadline):
    """Use the current grasp and an observed landing area to propose a pre-entry pose."""
    down = np.array([0., 0., -1.])
    bottom = entity.f["obb"]["bottom_center"]
    normal = placement.leveling_axis(spec, entity.pts)
    for extra_height in (0., .025):
        left = deadline - time.monotonic()
        if left <= 0.:
            return
        yield from ctx.geo.solve_place(
            entity.name, bottom, down if normal is None else -normal, spec.point + [0., 0., extra_height],
            down, arms=[arm], back=.05, axis_tol=.8 if normal is None else .25, budget_s=min(left, 10.),
        )


def checked_entry(ctx, name, support, cavity, xy, arm, deadline):
    """Commit the checked transport, then observe and solve the final descent from its endpoint."""
    hand, twin = ctx.arms[arm], ctx.H.twin
    for linear, label in ((False, "approach observed opening"), (True, "descend after entry observation")):
        if linear:
            twin.held(arm)["pose_observed"] = False
            ctx.do_look(list(ctx.H.fixed_cams))
            attachment = twin.held(arm)
            if attachment is None or not attachment.get("pose_observed"):
                return None
        if hand.holding() != name or time.monotonic() >= deadline:
            return None
        target = ctx.geo.placement_target(support, "shallow_drop", cavity=cavity, xy=xy)
        spec = _spec.spec_of(ctx, target)
        ctx.use_detailed_opening(spec)
        entity = ctx.H.model.get(name)
        ctx.set_scene([])
        trees = ctx.scene_trees()
        for choice in _entry_candidates(ctx, entity, arm, spec, deadline):
            if time.monotonic() >= deadline:
                break
            if spec.closing_ceiling_z is not None:
                projected = G.transform(choice.final @ G.inv(hand.pose()), entity.pts)
                height = np.ptp(np.quantile(projected[:, 2], [.02, .98]))
                if spec.floor[2] + height > spec.closing_ceiling_z - .003:
                    continue
            goal = choice.final if linear else choice.pre
            def score(path):
                result = ctx.judge_motion(arm, ctx.q, path, trees, ctx.protected_surfaces)
                return {"FEASIBLE": 2, "UNDECIDED": 1, "INFEASIBLE": 0}[result[0]], result
            motion = twin.plan(arm, goal, ctx.q, linear=linear, steady=True, score=score, deadline=deadline)
            if (not motion["ok"] or twin.limit_margin(arm, motion["qpos_end"]) < .02
                    or score(motion["position"])[0] != 2):
                continue
            ctx.save_certificates([(arm, goal, ctx.q.copy(), linear, name, motion)])
            _move(hand, goal, linear=linear, guard=True, label=label)
            break
        else:
            return None
        if time.monotonic() >= deadline:
            return None
    return hand.release_at(name, target)


def _prefix(start, goal, distance):
    delta = goal[:3, 3] - start[:3, 3]
    rotation = Rotation.from_matrix(goal[:3, :3] @ start[:3, :3].T).as_rotvec()
    fraction = min(1., distance / max(np.linalg.norm(delta), 1e-9),
                   np.radians(10.) / max(np.linalg.norm(rotation), 1e-9))
    pose = G.shift(start, *(fraction * delta))
    pose[:3, :3] = Rotation.from_rotvec(fraction * rotation).as_matrix() @ start[:3, :3]
    return pose


def _choices(ctx, entity, arm, spec, obstacles, deadline):
    origin, u, v, *_ = spec.bounds
    delta = np.asarray(origin)[:2] - np.asarray(ctx.H.model.robot_xy)[:2]
    inward = max((np.asarray(u), np.asarray(v)), key=lambda a: abs(a[:2] @ delta))
    if inward[:2] @ delta < 0.:
        inward = -inward
    sites = placement.shallow_sites(spec, entity.pts, obstacles, n=3)
    bottom, up = _grasp_frame(entity)
    bottom = G.transform(entity.T, bottom[None, :])[0]
    up = entity.T[:3, :3] @ up
    pose = ctx.arms[arm].pose()
    choices, columns = [], {}
    rejected = Counter()
    for target, projected, final in _held_release_candidates(ctx, arm, entity.pts, bottom, up, spec, sites, inward):
        if time.monotonic() >= deadline:
            break
        try:
            placement.check_pose(target, projected)
            placement.check_shallow_column(target, projected, obstacles, trees=columns)
        except placement.PlacementError as error:
            rejected[str(error)] += 1
            continue
        cost = np.linalg.norm(final[:3, 3] - pose[:3, 3]) + .07 * G.rot_angle(final[:3, :3], pose[:3, :3])
        cost -= min(.04, placement.landing_margin(target, projected))
        choices.append((cost, final))
        if len(choices) >= 48:
            break
    if not choices:
        ctx.prints.append(f"Short-step release poses: {dict(rejected)}; "
                          f"screening deadline reached={time.monotonic() >= deadline}")
    return sorted(choices, key=lambda option: option[0])


class LocalPathBlocked(Stop):
    def __init__(self, moves):
        super().__init__("short placement found no checked progress from the current observation")
        self.moves = moves


def approach(ctx, name, support, cavity, xy, arm, deadline):
    from .container import _execute_placement, _plan

    try:
        return _advance(ctx, name, support, cavity, xy, arm, deadline)
    except LocalPathBlocked as blocked:
        remaining = deadline - time.monotonic()
        if blocked.moves == 0 or remaining < 4. or ctx.arms[arm].holding() != name:
            raise
        item = ctx.H.model.get(name)
        ctx.prints.append(f"After {blocked.moves} checked moves, search a whole route from the observed frontier.")
        target, choice, _ = _plan(ctx, item, support, cavity, arm, _grasp_frame(item), remaining,
                                  "from the observed short-step endpoint", mode="shallow_drop", xy=xy)
        return _execute_placement(ctx, ctx.arms[arm], name, target, choice, "shallow_drop")


def _advance(ctx, name, support, cavity, xy, arm, deadline):
    hand, twin = ctx.arms[arm], ctx.H.twin
    cams = list(dict.fromkeys([*ctx.H.fixed_cams, ctx.H.wrist_cam[arm]]))
    previous_poses = []
    blocked_openings = []
    desired_object_pose = None
    reference = None
    for step in range(20):
        if time.monotonic() >= deadline:
            raise Stop("short placement reached the planning deadline")
        held = twin.held(arm)
        if held is None or held["name"] != name:
            raise Stop("short placement lost the measured grasp")
        held["pose_observed"] = False
        ctx.do_look(cams)
        held = twin.held(arm)
        if held is None or not held.get("pose_observed"):
            raise Stop("short placement could not verify the held pose")
        entity = ctx.H.model.get(name)
        try:
            token = ctx.geo.placement_target(support, "shallow_drop", cavity=cavity, xy=xy)
            spec = _spec.spec_of(ctx, token)
        except Stop:
            if reference is None or not placement_observation.corroborated_rim(ctx.H, *reference, cams):
                raise
            spec, anchors = reference
            token = _spec.issue_target(ctx, spec)
            _spec.corroborated(ctx)[id(token)] = anchors
            ctx.prints.append("The earlier opening is registered to two edges in the current depth views.")
        else:
            anchors = placement_observation.support_anchors(ctx.H.model, spec)
            if anchors is not None and len(anchors) >= 35:
                reference = spec, anchors
        ctx.use_detailed_opening(spec)
        obstacles = placement.shallow_obstacles(ctx.H, name, fresh=True)
        bottom_z = float(np.quantile(entity.pts[:, 2], .02))
        pose = hand.pose()
        def opening_blocked(candidate):
            return any(np.linalg.norm(candidate[:3, 3] - other[:3, 3]) < .008 and
                       G.rot_angle(candidate[:3, :3], other[:3, :3]) < .12 for other in blocked_openings)

        try:
            placement.check_pose(spec, entity.pts)
            placement.check_shallow_column(spec, entity.pts, obstacles)
        except placement.PlacementError as error:
            ctx.prints.append(f"Short-step observation {step}: {error}; "
                              f"measured payload bottom {1000 * (bottom_z - spec.floor[2]):.1f} mm above the floor")
        else:
            if not opening_blocked(pose):
                before = len(ctx.trace)
                try:
                    return hand.release_at(name, token)
                except Stop:
                    recent = ctx.trace[before:]
                    if (not recent or hand.holding() != name or any(s["op"] == "open" for s in recent)
                            or recent[-1]["op"] != "release_check"
                            or recent[-1].get("release_blocker") != "retreat"):
                        raise
                    blocked_openings.append(hand.pose().copy())
                    desired_object_pose = None
                    ctx.prints.append("Release kept the payload in hand. Try a different checked hover for withdrawal.")
                    continue
        def options():
            # Reproject the last accepted destination through the *measured*
            # current grasp. Only retain it if the new depth still supports it.
            if desired_object_pose is not None:
                shift = desired_object_pose @ G.inv(entity.T)
                projected = G.transform(shift, entity.pts)
                try:
                    placement.check_pose(spec, projected)
                    placement.check_shallow_column(spec, projected, obstacles)
                except placement.PlacementError:
                    pass
                else:
                    yield 0., shift @ pose
            if abs(bottom_z - spec.point[2]) < .055:
                for shift in placement.shallow_corrections(spec, entity.pts, obstacles):
                    if np.linalg.norm(shift) <= .045:
                        yield 0., G.shift(pose, *shift)
            yield from _choices(ctx, entity, arm, spec, obstacles, min(deadline, time.monotonic() + 3.5))

        trees = ctx.scene_trees()
        ctx.set_scene([])
        attempted = []
        executed = False
        goals_seen = 0
        for _, goal in options():
            goals_seen += 1
            if opening_blocked(goal):
                continue
            # Taper the entry height continuously as lateral alignment improves.
            aim = goal.copy()
            lateral = np.linalg.norm(goal[:2, 3] - pose[:2, 3])
            aim[2, 3] += np.clip(lateral - .015, 0., .075)
            for length in (.030, .015):
                if time.monotonic() >= deadline:
                    break
                end = _prefix(pose, aim, length)
                if any(np.linalg.norm(end[:3, 3] - p[:3, 3]) < .006 and
                       G.rot_angle(end[:3, :3], p[:3, :3]) < .06 for p in [pose, *previous_poses, *attempted]):
                    continue
                attempted.append(end)
                motion = twin.plan(arm, end, ctx.q, linear=True, steady=True, deadline=deadline)
                if not motion["ok"] or twin.limit_margin(arm, motion["qpos_end"]) < .025:
                    continue
                if ctx.judge_motion(arm, ctx.q, motion["position"], trees, ctx.protected_surfaces)[0] != "FEASIBLE":
                    continue
                ctx.save_certificates([(arm, end, ctx.q.copy(), True, name, motion)])
                destination = goal @ G.inv(pose) @ entity.T
                _move(hand, end, linear=True, label="short placement approach", guard=True)
                desired_object_pose = destination
                previous_poses.append(pose.copy())
                executed = True
                break
            if executed or time.monotonic() >= deadline:
                break
        if not executed:
            ctx.prints.append(f"Short placement stopped after {step} moves: {goals_seen} goal poses, "
                              f"{len(attempted)} distinct short paths tested.")
            raise LocalPathBlocked(len(previous_poses))
    raise Stop("short placement reached its observation limit")
