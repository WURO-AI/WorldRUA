"""Guarded motion of an observed sliding drawer."""

from dataclasses import dataclass, replace
from ..base.clock import PlanningClock
time = PlanningClock()

import numpy as np

from ..base import geom as G
from .placement import gate, geometry as placement, observation as placement_observation
from ..base.errors import Stop
from rsr.state import memory as _memory
from rsr.skills.placement import spec as _spec


class DrawerApproachBlocked(Stop):
    def __init__(self, reason, front, inward, arm, witness=None):
        super().__init__(reason)
        self.front, self.inward, self.arm = front, inward, arm
        self.witness = witness


@dataclass
class DrawerPushRoute:
    entry: np.ndarray
    approach: tuple
    goal: np.ndarray
    close_early: bool
    checked: tuple


def _blocking_surface(ctx, rejected):
    """Locate a depth point corresponding to the planner's collision witness."""
    if "collision_q" not in rejected:
        return None
    pair = ctx.collision_surface_pair(rejected)
    return None if pair is None else pair[1]


def moving_drawer_points(points, spec):
    origin, u, v, hu, hv = spec.bounds
    relative = points - np.asarray(origin)
    inside = (np.abs(relative[:, :2] @ np.asarray(u)[:2]) <= hu + .035)
    inside &= (np.abs(relative[:, :2] @ np.asarray(v)[:2]) <= hv + .035)
    roof = spec.floor[2] + .061 if spec.rim is None else spec.rim + .012
    return inside & (points[:, 2] >= spec.floor[2] - .030) & (points[:, 2] <= roof)


def _explain_push_collision(ctx, hand, start_q, goal, touching):
    from scipy.spatial import cKDTree

    H = ctx.H
    tw = H.twin
    joint_path = tw.plan(hand.name, goal, start_q, linear=True, check_env=False)
    if not joint_path["ok"]:
        return
    collision, frac = tw.check_path(hand.name, start_q, joint_path["position"])
    if not collision or collision[1] not in tw.link_pts:
        return
    short = joint_path["position"]
    q = start_q.copy()
    q[tw.arm_idx[hand.name]] = short[round(frac * (len(short)-1))]
    link = collision[1]
    surface = G.transform(tw.fk_all(q)[link], tw.link_pts[link])
    nearby = {}
    retained = ctx.contact_collision_points(touching)
    for e in H.model.entities.values():
        if e.missing or e.held_by is not None:
            continue
        pts = retained.get(e.name) if e.name in touching else ctx.opening_geometry(e.pts)
        if pts is None or not len(pts):
            continue
        d, ix = cKDTree(pts).query(surface)
        k = int(d.argmin())
        nearby[e.name] = {"distance_mm": round(1000 * float(d[k]), 2),
                          "scene_point": np.round(pts[ix[k]], 3).tolist()}
    nearest = sorted(nearby, key=lambda name: nearby[name]["distance_mm"])[:5]
    print("[drawer clearance]", link, round(frac, 2),
          {name: nearby[name] for name in nearest},
          "finger_low_z", round(float(surface[:, 2].min()), 3), "table_z", H.model.table["z"], flush=True)


def _moving_payload_check(ctx, hand, front, inward, settled):
    if settled is None:
        return lambda q, path: True
    from scipy.spatial import cKDTree

    H = ctx.H
    tw = H.twin
    payload = cKDTree(settled)
    tip_x = H.gripper["tip_x"]

    def clear(q0, path):
        q = q0.copy()
        for k in np.unique(np.linspace(0, len(path) - 1, min(30, len(path))).astype(int)):
            q[tw.arm_idx[hand.name]] = path[k]
            tcp = tw.tcp(hand.name, q)
            finger = tcp[:3, 3] + tip_x * tcp[:3, 0]
            # The open drawer and its contents advance only after contact.
            advance = max(0., float((finger - front) @ inward) - .018)
            link_points = tw.moving_points(hand.name, q)
            d, _ = payload.query(link_points - advance * inward)
            if float(d.min()) < .0035:
                return False
        return True

    return clear


def _front_contact(lower_face, outward, across, floor, spec, hint):
    edge = np.quantile(lower_face @ outward, .92)
    band = lower_face[(lower_face @ outward) >= edge - .015]
    lateral = float(np.asarray(spec.bounds[0]) @ across) if spec is not None else np.median(band @ across)
    height = .012 if spec is None or spec.rim is None else np.clip(
        .20 * (spec.rim - floor), .010, .018
    )
    measured = outward * edge + across * lateral + [0., 0., floor + height]
    if hint is None:
        return measured
    proposal = np.asarray(hint, dtype=float)
    if proposal.shape != (3,) or not np.isfinite(proposal).all():
        raise ValueError("contact must be a finite point on the lower drawer face")
    # A corner or side rail may appear as the front in one image. Only use
    # the hint when it is near the observed front and away from both corners.
    width = float(np.ptp(lower_face @ across))
    centered = abs(float(proposal @ across) - lateral) <= .23 * width
    near_front = abs(float(proposal @ outward) - edge) <= .022
    low = floor - .012 <= proposal[2] <= floor + .027
    return proposal if centered and near_front and low else measured


def _observed_push_face(points, spec, outward, across):
    """Find a wide lower front and a connected protrusion on its exposed side."""
    from scipy.ndimage import label

    origin, u, v, hu, hv = spec.bounds
    half_depth = abs(np.dot(u, outward)) * hu + abs(np.dot(v, outward)) * hv
    half_width = abs(np.dot(u, across)) * hu + abs(np.dot(v, across)) * hv
    depth = (points - origin) @ outward - half_depth
    side = (points - origin) @ across
    height = points[:, 2] - spec.floor[2]
    inside = ((depth > -.038) & (depth < .080) & (np.abs(side) < half_width + .025)
              & (height > -.014) & (height < .061))
    p, d, y, z = points[inside], depth[inside], side[inside], height[inside]
    board = None
    for center in np.arange(.050, -.039, -.004):
        strip = (np.abs(d - center) < .004) & (z < .040)
        if strip.sum() < 45:
            continue
        columns = np.histogram(y[strip], bins=6, range=(-half_width, half_width))[0]
        if ((columns >= 4).sum() >= 5 and np.ptp(np.quantile(z[strip], [.1, .9])) >= .016):
            board = float(np.median(d[strip]))
            break
    if board is None:
        return None
    local = (d >= board - .005) & (d <= board + .050)
    p, d, y, z = p[local], d[local], y[local], z[local]
    on_board = np.abs(d - board) < .005
    front = (np.asarray(origin) + (half_depth + board) * outward).copy()
    front[2] = spec.floor[2] + .012
    patch = p[on_board]
    # Only allow contact with protrusions that physically join this measured
    # surface. An isolated object in front of the drawer remains an obstacle.
    if len(patch) == 0:
        return None
    voxels = np.floor((p - p.min(0)) / .006).astype(int)
    grid = np.zeros(voxels.max(0) + 1, dtype=bool)
    grid[tuple(voxels.T)] = True
    components, _ = label(grid, structure=np.ones((3, 3, 3)))
    ids = components[tuple(voxels.T)]
    dominant = np.bincount(ids[on_board]).argmax()
    connected = ids == dominant
    on_board &= connected
    if np.ptp(y[on_board]) < 1.25 * half_width:
        return None
    patch = p[on_board]
    bump = connected & (d > board + .008) & (np.abs(y) <= .72 * half_width) & (z > .008) & (z < .050)
    if bump.sum() >= 22:
        edge = np.quantile(d[bump], .90)
        tip = bump & (d >= edge - .006)
        if tip.sum() >= 8 and np.ptp(y[bump]) < 1.48 * half_width:
            front = np.median(p[tip], axis=0)
            patch = p[on_board | bump]
    return front, patch, float(np.median(p[on_board] @ outward))


def _moving_contact_parts(ctx, spec, primary, observed_front=None):
    from scipy.spatial import cKDTree

    front_tree = cKDTree(observed_front) if observed_front is not None else None
    touched = [primary]
    remainders = {}
    for segment in ctx.H.model.entities.values():
        if segment.missing or segment.held_by is not None:
            continue
        moving = moving_drawer_points(segment.pts, spec)
        if front_tree is not None and segment.name == primary:
            moving |= front_tree.query(segment.pts, distance_upper_bound=.007)[0] < .007
        if moving.sum() >= 12 or segment.name == primary:
            remainders[segment.name] = segment.pts[~moving]
            if segment.name not in touched:
                touched.append(segment.name)
    return touched, remainders


def _recover_sliding_front(harness, spec, outward):
    """Associate a unique observed handle and its upper cabinet with current scene entities."""
    views = [harness.last_caps[c] for c in harness.fixed_cams if c in harness.last_caps]
    clouds = [v["xyz"][v["valid"]] for v in views if "xyz" in v]
    if not clouds:
        return None
    raw = np.concatenate(clouds)
    axes = [G.unit(np.r_[np.asarray(v)[:2], 0.]) for v in spec.bounds[1:3]]
    if outward is None:
        directions = [sign * axis for axis in axes for sign in (1., -1.)]
    else:
        direction = np.asarray(outward, dtype=float)
        if direction.shape != (3,) or not np.isfinite(direction).all() or np.linalg.norm(direction[:2]) < .01:
            return None
        directions = [G.unit(np.r_[direction[:2], 0.])]
    matches = []
    for direction in directions:
        across = np.cross([0., 0., 1.], direction)
        face = _observed_push_face(raw, spec, direction, across)
        if face is None:
            continue
        front, patch, board_projection = face
        if float(front @ direction - board_projection) < .009:
            continue
        relative = raw - front
        hw = sum(half * abs(axis @ across) for axis, half in zip(axes, spec.bounds[3:]))
        behind = relative @ direction
        upper = raw[(np.abs(relative @ across) < hw + .025) & (behind < -.015) & (behind > -.26)
                    & (raw[:, 2] > spec.floor[2] + .080) & (raw[:, 2] < spec.floor[2] + .16)]
        if len(upper) < 60 or np.ptp(upper @ across) < 1.25 * hw:
            continue
        projection = (upper - front) @ direction
        plane = None
        for depth in np.arange(-.015, -.26, -.005):
            slab = upper[np.abs(projection - depth) < .004]
            if len(slab) >= 50 and np.ptp(slab @ across) >= 1.25 * hw and np.ptp(slab[:, 2]) >= .02:
                plane = slab[::max(1, len(slab) // 300)]
                break
        if plane is None or sum(placement.depth_hits(harness, plane, (c,)) for c in harness.fixed_cams) < 2:
            continue
        visible = patch[::max(1, len(patch) // 240)]
        owners = []
        for entity in harness.model.entities.values():
            if entity.missing or entity.held_by is not None or len(entity.pts) < 30:
                continue
            distances = entity.tree.query(visible, distance_upper_bound=.009)[0]
            owners.append((float(np.mean(distances < .009)), entity))
        owners.sort(key=lambda x: x[0], reverse=True)
        if owners and owners[0][0] >= .55 and (len(owners) == 1 or owners[0][0] - owners[1][0] >= .15):
            matches.append((owners[0][1], patch, plane, direction))
    return matches[0] if len(matches) == 1 else None


def _observed_enclosure(harness, entity, spec):
    """Recover a fixed rail reference if segmentation merged the cabinet."""
    if entity is None:
        return None
    if not entity.missing:
        return entity.pts
    if spec is None:
        return None
    points = entity.pts
    local = (np.linalg.norm(points[:, :2] - np.asarray(spec.bounds[0])[:2], axis=1) < .20
             ) & (points[:, 2] > spec.floor[2] + .072)
    fixed = points[local]
    if len(fixed) < 70 or sum(placement.depth_hits(harness, fixed, (cam,))
                             for cam in harness.fixed_cams) < 2:
        return None
    return fixed


def _drawer_grasp_points(tray, spec, outward):
    local = tray.pts[moving_drawer_points(tray.pts, spec)]
    if len(local) < 40:
        return None, []
    floor = spec.floor[2]
    lip = local[local[:, 2] > floor + .018]
    if len(lip) < 25:
        return None, []
    projection = lip @ outward
    edge = float(np.quantile(projection, .90))
    face = lip[projection >= edge - .023]
    if len(face) < 25:
        return None, []
    across = np.cross([0., 0., 1.], outward)
    proposed = []
    for plane in tray.f.get("planes", []):
        if abs(float(np.asarray(plane["normal"]) @ outward)) < .70:
            continue
        for part in plane.get("bumps", []):
            point = np.asarray(part["center"])
            if abs(point @ outward - edge) <= .024 and floor + .018 < point[2] <= floor + .075:
                proposed.append(point)
    level = float(np.quantile(face[:, 2], .73))
    for fraction in (.5, .24, .76):
        track = float(np.quantile(face @ across, fraction))
        sample = face[(np.abs(face @ across - track) < .025) & (face[:, 2] >= level - .012)]
        if len(sample) >= 8:
            proposed.append(np.median(sample, axis=0))
    return face, proposed


def _drawer_extension_geometry(ctx, tray, cabinet, xy):
    if cabinet is tray or cabinet.missing or tray.missing:
        raise Stop("observe the separate sliding drawer and stationary enclosure")
    spec = _spec.spec_of(ctx, ctx.geo.placement_target(tray.name, "shallow_drop", xy=xy))
    delta = np.asarray(spec.bounds[0]) - cabinet.center
    axes = [G.unit(np.r_[np.asarray(a)[:2], 0.]) for a in spec.bounds[1:3]]
    axis = max(axes, key=lambda a: abs(a @ delta))
    if abs(axis @ delta) < .025:
        raise Stop("observe the displacement between the drawer and its stationary enclosure")
    outward = axis * np.sign(axis @ delta)
    anchors, points = _drawer_grasp_points(tray, spec, outward)
    if not points:
        raise Stop("observe the exposed drawer lip or handle before pulling")
    return spec, outward, anchors, points


def extend_drawer(ctx, drawer, enclosure, *, xy=None, stroke=.055, arm=None, observe_for_replan=False):
    """Grasp the visible lip and reveal more of a shallow drawer along its observed rail."""
    if not np.isfinite(stroke) or not .025 <= stroke <= .09:
        raise ValueError("drawer extension stroke must be between 0.025 and 0.09 metres")
    H = ctx.H
    tray, cabinet = H.model.get(drawer), H.model.get(enclosure)
    arm_name = arm if isinstance(arm, str) else getattr(arm, "name", None)
    if arm_name is None:
        arm_name = next((name for name, hand in ctx.arms.items() if hand.holding() is None
                         and name not in H.gripping), None)
    if arm_name not in ctx.arms or ctx.arms[arm_name].holding() is not None or arm_name in H.gripping:
        raise Stop("a free arm is needed to reveal more of the drawer")
    hand = ctx.arms[arm_name]
    spec, outward, anchors, points = _drawer_extension_geometry(ctx, tray, cabinet, xy)
    if ctx.mode == "real":
        # The observed lip and separate enclosure establish an articulated
        # part. Keep its identity when both surfaces share an image mask.
        tray.handled = cabinet.handled = True
    ctx.ensure_planning_look()
    ctx.defer_motion_forecast()
    if ctx.mode == "real":
        tray, cabinet = H.model.get(drawer), H.model.get(enclosure)
        spec, outward, anchors, points = _drawer_extension_geometry(ctx, tray, cabinet, xy)
    ctx.use_detailed_opening(spec)
    touching, remainders = _moving_contact_parts(ctx, spec, tray.name)
    was_protected = ctx.protected_surfaces.intersection(touching)
    ctx.protected_surfaces.difference_update(touching)
    ctx.contact_remainders.update(remainders)
    ctx.env_key = None
    try:
        twin = H.twin
        selected = None
        best_stroke = 0.
        rejected = []
        deadline = time.monotonic() + 16.
        distances = tuple(dict.fromkeys((stroke, max(.025, .72 * stroke), .025)))

        def checked_move(pose, initial, linear, contact):
            exclusions = touching if contact else []
            ctx.set_scene(exclusions)
            trees = ctx.scene_trees(exclude=exclusions)
            result = twin.plan(arm_name, pose, initial, linear=linear, deadline=deadline)
            if not result["ok"]:
                rejected.append(result["reason"])
                return None
            verdict, queries, _, reason = ctx.judge_motion(
                arm_name, initial, result["position"], trees, ctx.protected_surfaces
            )
            if verdict == "FEASIBLE":
                return arm_name, pose, initial, linear, None, result
            if not reason and queries:
                entry = min(queries, key=lambda q: q["clearance_mm"] - q["margin_mm"])
                reason = (f"{entry['entity']} clearance {entry['clearance_mm']} mm "
                          f"below {entry['margin_mm']} mm margin")
            rejected.append(reason or verdict)
            return None

        inspected = tray.name in ctx.inspected
        ctx.inspected.add(tray.name)
        try:
            for point in points:
                for grasp in ctx.geo.grasps(tray.name, arm=arm_name, near=point, radius=.045, n=4):
                    if time.monotonic() >= deadline:
                        break
                    opened = H.gripper["max_gap"] if grasp.open_width is None else grasp.open_width
                    start = twin.with_opening(arm_name, ctx.q, opened)
                    approach = checked_move(grasp.pre, start, False, False)
                    if approach is None:
                        continue
                    pinch = checked_move(grasp.pose, approach[-1]["qpos_end"], True, True)
                    if pinch is None:
                        continue
                    closed = twin.with_opening(arm_name, pinch[-1]["qpos_end"], grasp.width)
                    for distance in distances:
                        if distance <= best_stroke or time.monotonic() >= deadline:
                            break
                        goal = G.shift(grasp.pose, *(distance * outward))
                        pull_path = checked_move(goal, closed, True, True)
                        if pull_path is not None:
                            selected = grasp, goal, (approach, pinch, pull_path)
                            best_stroke = distance
                            break
                    if best_stroke >= stroke:
                        break
                if best_stroke >= stroke or time.monotonic() >= deadline:
                    break
        finally:
            if not inspected:
                ctx.inspected.discard(tray.name)
        if selected is None:
            reasons = "; ".join(dict.fromkeys(rejected))[:430]
            raise Stop(f"no checked pinch and straight pull at the observed drawer lip: {reasons or 'no reachable grasp'}")
        grasp, goal, checked = selected
        ctx.save_certificates(checked)
        hand.move(grasp.pre, label="approach drawer lip")
        hand.move(grasp.pose, linear=True, touch=touching, guard=True, label="pinch drawer lip")
        hand.close(attach=False)
        if H.gripping.get(arm_name) != tray.name:
            hand.open()
            raise Stop("the gripper did not catch the observed drawer lip")
        pull_label = "extend drawer along its rail"
        before_pull = len(ctx.trace)
        try:
            pull = hand.move(goal, linear=True, touch=touching, guard=True, speed=.42, label=pull_label)
        except Stop:
            if len(ctx.trace) <= before_pull or not ctx.trace[-1].get("executed"):
                raise
            pull = ctx.trace[-1]
            # A guarded stop or an undershoot may still have moved the rail.
            # Clean up the grasp and measure the actual displacement.
            H.touched(hand.pose()[:3, 3])
        hand.open()
        hand.back_off(touch=touching, guard=True)
    finally:
        for name in touching:
            ctx.contact_remainders.pop(name, None)
        ctx.protected_surfaces.update(was_protected)
        ctx.env_key = None
    looked = ctx.do_look(list(H.fixed_cams))
    if ctx.mode == "real":
        recent = placement_observation.ReleaseObservation(tray.name, np.empty((0, 3)), np.empty((0, 3)), anchors)
        advance = placement_observation.measure_slide(H, recent, outward, limit=best_stroke + .016, outward_axis=outward)
        if advance is None:
            short = pull.get("reached_err_mm")
            if observe_for_replan and hand.holding() is None and arm_name not in H.gripping:
                looked["drawer_observed_after_motion"] = True
                looked.setdefault("notes", []).append("drawer travel unverified; select a floor patch from the fresh view")
                return looked
            if pull.get("stopped_on_contact") and short is not None:
                raise Stop(f"the guarded wrist stopped {short:.0f} mm short and fresh depth did not verify drawer travel")
            raise Stop("the latest depth views did not verify drawer extension")
        looked.setdefault("notes", []).append(f"observed outward rail travel {advance * 1000:.0f} mm")
        looked["rail_advance_m"] = advance
        looked["rail_outward"] = outward.tolist()
    return looked


def _adjacent_contact_sites(face, center, inward, across):
    """Find supported press points on either side of the drawer face center."""
    across_values = face @ across
    width = float(np.ptp(across_values))
    if width < .06:
        return []
    sites = []
    for fraction in (-.21, .21):
        point = center + fraction * width * across
        relative = face - point
        confirmed = ((np.abs(relative @ across) < .018)
                     & (np.abs(relative @ inward) < .014) & (np.abs(relative[:, 2]) < .023))
        if confirmed.sum() >= 12:
            sites.append(point)
    return sites


def _push_candidates(front, alternate_contacts, previous_entry=None):
    """Give the centered approach its own budget before exploring other paths."""
    if previous_entry is not None:
        yield front, "resume", True, None, time.monotonic() + 4.
    deadline = time.monotonic() + 17.
    for method, close_early in (("above", False), ("above", True), ("outside_above", True)):
        for height, tilt in ((0., .48), (.006, .68), (0., .82), (.016, .68), (-.005, .74)):
            if time.monotonic() >= deadline:
                break
            yield front, method, close_early, (height, tilt, 0.), deadline

    modes = [(front, "outside", True), (front, "joint", True)]
    modes.extend((point, method, True) for point in alternate_contacts
                 for method in ("outside", "joint", "above", "outside_above"))
    modes.extend(((front, "above", True), (front, "outside_above", True)))
    inclinations = ((0., .48, 0.), (-.008, .88, 0.), (.004, .69, .48),
                    (-.012, .94, -.42), (.007, .70, 0.), (0., .82, -.52),
                    (.014, .63, 0.), (-.004, .82, .52))
    order = sorted((i + j, j, i) for i in range(len(inclinations)) for j in range(len(modes)))
    deadline = time.monotonic() + 12.
    for _, mode_id, angle_id in order:
        if time.monotonic() >= deadline:
            return
        yield *modes[mode_id], inclinations[angle_id], deadline


def _push_poses(ctx, hand, front, inward, across, stroke, touching, payload_clear, *, alternate_contacts=(),
                assess_push=None, previous_entry=None):
    """Choose a low approach and a continuous push with the fingers closed."""
    tw = ctx.H.twin
    reasons = []
    best = None
    best_distance = .0
    witness = None
    approach_witness = None
    for contact, entry_method, close_early, angles, deadline in _push_candidates(front, alternate_contacts, previous_entry):
        if entry_method == "resume":
            start = previous_entry
        else:
            dz, tilt, roll = angles
            axis = G.unit(tilt * inward + [0., 0., -np.sqrt(1 - tilt**2)])
            tip = ctx.H.gripper["tip_x"] * axis
            fingers = G.rot(axis, roll) @ across
            start = ctx.geo.frame(contact + [0., 0., dz] - .055 * inward - tip, axis, y_hint=fingers)
        side = np.sign(float((contact - front) @ across))
        outside = G.shift(start, *(-.058 * inward + .035 * side * across))
        if entry_method == "resume":
            entry, approach = hand.pose(), (start,)
        elif entry_method == "outside":
            # Plan to a low pose beyond the lip without requiring a vertical
            # descent near the enclosure. Only the final approach is Cartesian.
            entry, approach = outside, (start,)
        elif entry_method == "outside_above":
            outside = G.shift(start, *(-.048 * inward + .037 * side * across))
            entry, approach = G.shift(outside, dz=.11), (outside, start)
        elif entry_method == "joint":
            entry, approach = start, ()
        else:
            entry, approach = G.shift(start, dz=.11), (start,)
        ctx.set_scene([])
        first = tw.plan(hand.name, entry, ctx.q, deadline=deadline)
        if not first["ok"]:
            reasons.append(f"{entry_method.replace('_', ' ')} staging pose: {first['reason']}")
            continue
        checked = [(hand.name, entry, ctx.q.copy(), False, None, first)]
        q = first["qpos_end"]
        if close_early:
            q = tw.with_opening(hand.name, q, .0)
            if tw.state_collisions(hand.name, q, env=True):
                continue
        for pose in approach:
            descend = tw.plan(hand.name, pose, q, linear=True, deadline=deadline)
            if not descend["ok"]:
                reasons.append(f"lower approach: {descend['reason']}")
                if approach_witness is None:
                    approach_witness = _blocking_surface(ctx, descend)
                    if approach_witness is not None and getattr(ctx.H, "trace_push_boundaries", False):
                        print("[drawer approach clearance]", descend.get("collision"),
                              np.round(approach_witness, 3).tolist(), flush=True)
                break
            checked.append((hand.name, pose, q.copy(), True, None, descend))
            q = descend["qpos_end"]
        else:
            ctx.set_scene(touching)
            q = tw.with_opening(hand.name, q, .0)
            reachable_stroke = stroke
            previous_distance = np.inf
            for proposed in (stroke, stroke * .87, stroke * .74, stroke * .61, stroke * .48, .030, .018):
                distance = min(proposed, reachable_stroke)
                if distance < .014 or distance <= best_distance:
                    break
                if distance >= previous_distance - .001:
                    continue
                previous_distance = distance
                goal = G.shift(start, *((distance + .055) * inward))
                push = tw.plan(hand.name, goal, q, linear=True, deadline=deadline)
                if push["ok"] and payload_clear(q, push["position"]):
                    if assess_push is not None:
                        verdict, queries, _, reason = assess_push(q, push["position"])
                        if verdict != "FEASIBLE":
                            reasons.append(reason or "push lacks measured clearance on the stationary enclosure")
                            if queries:
                                tight = min(queries, key=lambda v: v["clearance_mm"] - v["margin_mm"])
                                if "surface_point" in tight:
                                    witness = np.array(tight["surface_point"])
                                if "path_fraction" in tight:
                                    reachable_stroke = min(reachable_stroke,
                                                           (distance + .055) * tight["path_fraction"] - .061)
                            continue
                    path = (*checked, (hand.name, goal, q.copy(), True, None, push))
                    route = DrawerPushRoute(entry, approach, goal, close_early, path)
                    if distance == stroke:
                        return route
                    best, best_distance = route, distance
                    break
                if not push["ok"] and getattr(ctx.H, "trace_push_boundaries", False):
                    _explain_push_collision(ctx, hand, q, goal, touching)
                if witness is None:
                    witness = _blocking_surface(ctx, push)
                reasons.append(push.get("reason") or "moving payload has insufficient clearance")
                fraction = push.get("collision_fraction")
                if fraction is not None:
                    # The shorter straight pushes share this blocked prefix.
                    # Reserve search time for a different approach or wrist angle.
                    reachable_stroke = min(reachable_stroke, (distance + .055) * fraction - .061)
    if best is not None:
        return best
    reason = "no checked low drawer push: " + "; ".join(dict.fromkeys(reasons))[:550]
    if witness is None:
        witness = approach_witness
    raise DrawerApproachBlocked(reason, front, inward, hand.name, witness=witness)


def close_drawer(ctx, drawer, payload, outward, contact, stroke, arm, enclosure=None):
    """Close a confirmed drawer, reconsidering an obstructed approach from distinct views."""
    result = _close_drawer_with_views(ctx, drawer, payload, outward, contact, stroke, arm, enclosure)
    remaining = result.get("observed_gap_after_push_m")
    for _ in range(5):
        if ctx.mode != "real" or remaining is None or remaining <= .014:
            break
        outward = result.get("rail_outward", outward)
        try:
            result = _close_drawer_once(ctx, drawer, payload, outward, None,
                                        float(np.clip(remaining + .015, .03, .11)), arm, enclosure)
        except DrawerApproachBlocked as blocked:
            result.setdefault("notes", []).append(f"observed gap remains; no checked follow-up push: {blocked}")
            break
        new_gap = result.get("observed_gap_after_push_m")
        if new_gap is None or remaining - new_gap < .010:
            break
        remaining = new_gap
    return result


def _close_drawer_with_views(ctx, drawer, payload, outward, contact, stroke, arm, enclosure):
    try:
        return _close_drawer_once(ctx, drawer, payload, outward, contact, stroke, arm, enclosure)
    except DrawerApproachBlocked as blocked:
        if ctx.mode != "real":
            raise
        failure = blocked
    across = np.cross([0., 0., 1.], failure.inward)
    observed = failure.front + [0., 0., .042] if failure.witness is None else failure.witness
    views = 0
    for side in (.42, -.48):
        direction = G.unit(failure.inward + side * across - [0., 0., .42])
        before_view = len(ctx.trace)
        try:
            ctx.do_inspect(observed, arm=failure.arm, dist=.24, direction=direction, favor_new_view=True)
        except Stop:
            if any(step.get("executed") for step in ctx.trace[before_view:]):
                raise
        else:
            views += 1
    # Capture both directions before planning again so the first depth view
    # can still corroborate the second when obsolete points are checked.
    if views < 2:
        before_view = len(ctx.trace)
        try:
            ctx.do_inspect(observed, arm=failure.arm, dist=.24, favor_new_view=True)
        except Stop as inspection:
            if views == 0 or any(step.get("executed") for step in ctx.trace[before_view:]):
                raise Stop(f"{failure} | lower-front observation: {inspection}") from inspection
    if failure.witness is not None and getattr(ctx.H, "trace_push_boundaries", False):
        free = ctx.H.seen_free(np.asarray([observed]), margin=.008, min_views=2, neighborhood=True)
        print("[drawer inspection]", np.round(observed, 3).tolist(), "confirmed free", bool(free[0]), flush=True)
    return _close_drawer_once(ctx, drawer, payload, outward, contact, stroke, arm, enclosure)


def _close_drawer_once(ctx, drawer, payload, outward, contact, stroke, arm, enclosure):
    if not np.isfinite(stroke) or not .03 <= stroke <= .28:
        raise ValueError("stroke must be between 0.03 and 0.28 metres")
    H = ctx.H
    previous_cabinet = H.model.get(enclosure, None) if enclosure is not None else None
    previous_fixed = None if previous_cabinet is None else previous_cabinet.pts.copy()
    ctx.do_look(list(H.fixed_cams))
    ctx.defer_motion_forecast()
    tray = None
    try:
        tray = H.model.get(drawer)
    except KeyError:
        pass
    verified = _memory.of(H).get("_verified_tray_placements", {}).get(payload)
    if ctx.mode == "real" and verified is None:
        raise Stop("verify the settled shallow placement before closing")
    recent = _memory.of(H).get("_release_observations", {}).get(payload)
    if verified is not None and ctx.mode == "real":
        try:
            placement_observation.confirm_support(H, verified, recent, ())
            settled, _ = gate.placement_points(ctx, payload, verified, ())
        except (KeyError, placement.PlacementError) as exc:
            progress = _memory.of(H).get("_closing_payload", {}).get(payload)
            if progress is not None and progress[0] is verified:
                try:
                    placement_observation.confirm_support(H, verified, recent, ())
                except placement.PlacementError as support_error:
                    raise Stop(str(support_error)) from support_error
                settled = progress[1]
            else:
                # An enclosing wall can occlude the fixed cameras while the wrist sees the load.
                evidence=_memory.of(H).get("_settled_view_evidence",{}).get(payload)
                chosen=arm if isinstance(arm,str) else getattr(arm,"name",None)
                wrist=getattr(H,"wrist_cam",{}).get(chosen or next(iter(getattr(ctx,"arms",{})),None))
                if wrist is None or evidence is None or evidence[0] is not verified:
                    raise Stop(f"cannot confirm the settled payload before closure: {exc}") from exc
                ctx.do_look([wrist])
                try:
                    placement_observation.confirm_support(H,verified,recent,(wrist,))
                    try:
                        settled,_=gate.placement_points(ctx,payload,verified,(wrist,))
                    except placement.PlacementError:
                        if (evidence[1] != H.tick or not placement.depth_hits(H,evidence[2],(wrist,))):
                            raise
                        placement.check_pose(verified,evidence[2],after_release=True)
                        settled=evidence[2]
                    ctx.prints.append("Wrist depth confirms the settled load before fixture motion.")
                except (KeyError,placement.PlacementError) as wrist_error:
                    raise Stop(f"cannot confirm the settled payload before closure: {wrist_error}") from wrist_error
    else:
        settled = None
    cabinet = H.model.get(enclosure, None) if enclosure is not None else None
    reference_cabinet = cabinet
    if previous_cabinet is not None and (cabinet is None or cabinet.missing):
        from types import SimpleNamespace

        reference_cabinet = SimpleNamespace(pts=previous_fixed, missing=True)
    cabinet_points = _observed_enclosure(H, reference_cabinet, verified)
    prior = _memory.of(H).get("_drawer_withdrawals", {}).get(payload)
    if outward is None and prior is not None and prior[0] is verified:
        outward = -prior[2]
    if tray is None or tray.missing:
        if verified is None or recent is None:
            raise Stop("observe the drawer front before closing")
        if cabinet is not None and not cabinet.missing and recent.anchors is not None:
            contact_entity, reference = cabinet, recent.anchors
        else:
            recovered = _recover_sliding_front(H, verified, outward)
            if recovered is None:
                raise Stop("fresh depth cannot associate a unique lower front, protruding handle and upper enclosure")
            contact_entity, reference, cabinet_points, outward = recovered
        center = np.asarray(verified.bounds[0])
    else:
        contact_entity = tray
        reference = tray.pts
        center = tray.center
    if outward is None:
        if enclosure is None:
            raise Stop("specify the observed rail direction or its stationary enclosure")
        if cabinet_points is None or enclosure == drawer or cabinet is not None and cabinet is tray:
            raise Stop("observe the stationary enclosure next to the drawer")
        fixed_center = ((cabinet_points.min(0) + cabinet_points.max(0)) / 2
                        if cabinet is None or cabinet.missing else cabinet.center)
        vector = center - fixed_center
        if verified is not None:
            axes = [G.unit(np.r_[np.asarray(a)[:2], 0.]) for a in verified.bounds[1:3]]
            axis = max(axes, key=lambda a: abs(a @ vector))
            vector = axis * (axis @ vector)
    else:
        vector = np.asarray(outward, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all() or np.linalg.norm(vector[:2]) < .01:
        raise ValueError("outward must point along the observed drawer rail")
    outward = G.unit(np.r_[vector[:2], 0.])
    inward = -outward
    across = np.array([-inward[1], inward[0], 0.])
    floor = verified.floor[2] if verified is not None else np.quantile(reference[:, 2], .15)
    if verified is not None:
        ctx.use_detailed_opening(verified)
    lower_face = reference[(reference[:, 2] >= floor - .025) & (reference[:, 2] <= floor + .035)]
    if len(lower_face) < 20:
        raise Stop("observe the lower drawer face before choosing the push point")
    front = _front_contact(lower_face, outward, across, floor, verified, contact)
    board_projection = float(np.quantile(lower_face @ outward, .92))
    alternate_contacts = _adjacent_contact_sites(lower_face, front, inward, across)
    observed_front = None
    if verified is not None:
        views = [H.last_caps[cam] for cam in H.fixed_cams if cam in H.last_caps]
        raw = [cap["xyz"][cap["valid"]] for cap in views if "xyz" in cap]
        if raw:
            observed = _observed_push_face(np.concatenate(raw), verified, outward, across)
            if observed is not None:
                measured, observed_front, board_projection = observed
                if contact is None:
                    alternate_contacts = [front, *alternate_contacts]
                    front = measured
                else:
                    alternate_contacts = [measured, *alternate_contacts]
    arm_name = arm if isinstance(arm, str) else getattr(arm, "name", None)
    if arm_name is None:
        arm_name = next((name for name, hand in ctx.arms.items() if hand.holding() is None), None)
    if arm_name not in ctx.arms or ctx.arms[arm_name].holding() is not None:
        raise Stop("a free arm is needed to close the drawer")
    hand = ctx.arms[arm_name]
    previous_entry = None
    if prior is not None and prior[0] is verified and inward @ prior[2] > .98:
        original, proposed = prior[1], prior[3]
        wrist = hand.pose()
        face = observed_front if observed_front is not None else lower_face
        predicted = proposed[:3, 3] + H.gripper["tip_x"] * proposed[:3, 0] + .055 * inward
        if (np.linalg.norm(wrist[:3, 3] - original[:3, 3]) < .015
                and G.rot_angle(wrist[:3, :3], original[:3, :3]) < .12
                and len(face) and np.min(np.linalg.norm(face - predicted, axis=1)) < .019):
            previous_entry = proposed
    observed_gap = None
    if cabinet_points is not None:
        # Use the stationary cabinet face to stop near the closed plane. The
        # slide and the visible front set the stroke, not a world coordinate.
        body = cabinet_points
        high_face = body[(body[:, 2] > floor + .075) & (body[:, 2] < floor + .155)]
        if len(high_face) >= 40:
            fixed_front = float(np.quantile(high_face @ outward, .91))
            gap = board_projection - fixed_front
            if .025 <= gap <= .26:
                observed_gap = gap
                stroke = min(stroke, observed_gap + .023)
    # A drawer can cover several clusters or share one with the stationary cabinet.
    # Select contact by the verified moving volume, not by the current cluster IDs.
    touching = [contact_entity.name]
    if verified is not None:
        touching, remainders = _moving_contact_parts(ctx, verified, contact_entity.name, observed_front)
        ctx.contact_remainders.update(remainders)
    was_protected = ctx.protected_surfaces.intersection(touching)
    ctx.protected_surfaces.difference_update(touching)
    ctx.env_key = None
    push_label = "inclined drawer push"
    payload_clear = _moving_payload_check(ctx, hand, front, inward, settled)
    push_executed = False
    push_error = None
    withdrew = False
    try:
        push_trees = ctx.scene_trees(exclude=touching)

        def assess_push(q, positions):
            return ctx.judge_motion(arm_name, q, positions, push_trees, ctx.protected_surfaces)

        route = _push_poses(
            ctx, hand, front, inward, across, stroke, touching, payload_clear, alternate_contacts=alternate_contacts,
            assess_push=assess_push, previous_entry=previous_entry,
        )
        start = route.approach[-1] if route.approach else route.entry
        ctx.save_certificates(route.checked)
        hand.move(route.entry, label="drawer approach staging")
        if route.close_early:
            hand.close()
            if hand.holding() is not None or arm_name in H.gripping:
                raise Stop("fingers should be empty before approaching the drawer front")
        for pose in route.approach:
            low = hand.move(pose, linear=True, guard=True, label="drawer low approach")
            if low.get("stopped_on_contact") or low.get("partial"):
                raise Stop("drawer approach stopped before the checked push")
        if not route.close_early:
            hand.close()
            if hand.holding() is not None or arm_name in H.gripping:
                raise Stop("fingers should be empty before pushing the drawer")
        ctx.movement_checks[push_label] = payload_clear
        try:
            result = hand.move(route.goal, linear=True, touch=touching, guard=True, speed=.45, label=push_label)
            push_executed = bool(result.get("executed")) if ctx.mode == "real" else False
            if (push_executed and not result.get("stopped_on_contact")
                    and not result.get("partial") and result.get("reached_err_mm", np.inf) <= 6.):
                # Keep the already checked final pose briefly before
                # withdrawing the pusher, so the rail can settle under load.
                H.real.settle(75)
        except Stop as exc:
            push_executed = ctx.mode == "real" and bool(ctx.trace[-1].get("executed"))
            if not push_executed:
                raise
            push_error = exc
        try:
            withdrawal = hand.move(start, linear=True, touch=touching, guard=True, label="drawer withdraw")
            withdrew = not (withdrawal.get("stopped_on_contact") or withdrawal.get("partial"))
        except Stop as exc:
            if not push_executed:
                raise
            push_error = push_error or exc
    finally:
        ctx.movement_checks.pop(push_label, None)
        for name in touching:
            ctx.contact_remainders.pop(name, None)
        ctx.env_key = None
        ctx.protected_surfaces.update(was_protected)
    looked = ctx.do_look(list(H.fixed_cams))
    if push_executed and verified is not None and settled is not None and recent is not None:
        commanded_travel = max(0., float((route.goal[:3, 3] - start[:3, 3]) @ inward) - .055)
        limit = min(.27, commanded_travel + .021)
        slide = placement_observation.measure_slide(H, recent, inward, limit=limit)
        if observed_front is not None and len(observed_front) >= 35:
            face_sample = observed_front[::max(1, len(observed_front) // 600)]
            front_slide = placement_observation.measure_slide(H, replace(recent, anchors=face_sample), inward,
                                                             limit=limit)
            if slide is None:
                slide = front_slide
            elif front_slide is not None and abs(slide - front_slide) > .016:
                looked.setdefault("notes", []).append("fresh front and support measurements disagree on rail travel")
                slide = None
        if slide is not None:
            delta = slide * inward
            origin, *shape = verified.bounds
            shifted = replace(verified, floor=tuple(np.asarray(verified.floor) + delta),
                              bounds=(tuple(np.asarray(origin) + delta), *shape),
                              support_center=tuple(np.asarray(verified.support_center) + delta))
            _memory.of(H)["_verified_tray_placements"][payload] = shifted
            _memory.of(H)["_release_observations"][payload] = replace(recent, points=recent.points + delta,
                                                        anchors=recent.anchors + delta)
            _memory.of(H).setdefault("_closing_payload", {})[payload] = (shifted, settled + delta)
            looked.setdefault("notes", []).append(f"observed rail advance {slide*1000:.0f} mm")
            looked["rail_advance_m"] = slide
            looked["rail_outward"] = outward.tolist()
            if observed_gap is not None and withdrew:
                looked["observed_gap_after_push_m"] = max(0., observed_gap - slide)
                _memory.of(H).setdefault("_drawer_withdrawals", {})[payload] = (
                    shifted, start.copy(), inward.copy(), G.shift(start, *delta))
            if push_error is not None and withdrew:
                looked.setdefault("notes", []).append(f"the push stopped early; fresh depth verified progress: {push_error}")
                push_error = None
    if push_error is not None:
        raise push_error
    return looked
