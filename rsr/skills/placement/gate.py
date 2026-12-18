"""The release protocol. A held payload is let go only at a target issued in this program, after a fresh check of
its pose there, with a checked finger opening and withdrawal; the placement is then verified from fresh depth.
Functions take the program context (rsr.sdk.Ctx); programs reach them as arm.release_at and arm.verify_place."""
from dataclasses import replace

import numpy as np

from ...base import geom as G
from ...motion.judge import plan_route
from ...execution.contact import clear_proximal, compliant_path, local_contact
from ...base.errors import Stop
from ...base.policy import policy
from ...base.clock import PlanningClock
from . import geometry as placement, observation as placement_observation
from .observation import retained_hold, supported_hypothesis
from rsr.state import memory as _memory
from rsr.skills.placement import spec as _spec

time = PlanningClock()


def placement_points(ctx, entity, spec, cams):
    item = None
    try:
        item = ctx.H.model.get(entity)
    except KeyError:
        pass
    if item is not None and item.held_by is not None:
        raise placement.PlacementError("payload is still held")
    if item is not None and not item.missing and placement.depth_hits(ctx.H, item.pts, cams):
        if spec.closing_ceiling_z is not None:
            high = item.pts[item.pts[:, 2] > spec.closing_ceiling_z + .002]
            if len(high) >= max(20, .02 * len(item.pts)) and placement.depth_hits(ctx.H, high, cams):
                raise placement.PlacementError("fresh depth shows the payload above the enclosure opening; "
                                               "regrasp and level it before closing")
        try:
            placement.check_pose(spec, item.pts, after_release=True)
            return item.pts, False
        except placement.PlacementError as exc:
            detail = str(exc)
    else:
        detail = "payload not separately visible at placement; look from another view"
    recent = _memory.of(ctx.H).get("_release_observations", {}).get(entity)
    if recent is None or recent.support != spec.support or spec.mode not in ("contained", "shallow_drop", "surface", "side"):
        raise placement.PlacementError(detail)
    return placement_observation.recover(ctx.H, spec, recent, cams), True


def verify_place(ctx, entity, target=None, cams=()):
    ctx.gate_step()
    receipts = _memory.of(ctx.H).get("_placement_receipts", {})
    if target is None:
        spec = receipts.get(entity)
        if spec is None:
            raise Stop(f"no checked release to verify for {entity!r}")
    else:
        spec = _spec.spec_of(ctx, target)
    ctx.do_look(list(cams) or list(ctx.H.fixed_cams))
    rec = {"op": "placement_check", "label": f"{spec.mode} on {spec.support}", "verdict": "FEASIBLE"}
    if ctx.mode != "real":
        rec["note"] = "forecast only: requires observation after release and retreat"
        return ctx.record_step(rec)
    try:
        recent = _memory.of(ctx.H).get("_release_observations", {}).get(entity)
        placement_observation.confirm_support(ctx.H, spec, recent, cams)
        first, recovered_first = placement_points(ctx, entity, spec, cams)
        lo, hi = np.quantile(first, [.02, .98], axis=0)
        ctx.H.real.settle(60)
        ctx.do_look(list(cams) or list(ctx.H.fixed_cams))
        placement_observation.confirm_support(ctx.H, spec, recent, cams)
        second, recovered_second = placement_points(ctx, entity, spec, cams)
        tolerance = .016 if recovered_first or recovered_second else .012
        if np.max(np.abs(np.quantile(second, [.02, .98], axis=0) - np.array([lo, hi]))) > tolerance:
            raise placement.PlacementError("payload changed pose after release")
    except (KeyError, placement.PlacementError) as exc:
        rec.update(verdict="UNDECIDED", reason=str(exc),
                   note="release already executed; observe or recover, do not repeat the release")
        return ctx.record_step(rec)
    rec["note"] = ("placed: recovered the settled payload from fresh depth in the landing area"
                   if recovered_first or recovered_second else
                   "placed: payload observed at destination after release and retreat")
    if spec.mode in ("contained", "shallow_drop"):
        _memory.of(ctx.H).setdefault("_verified_tray_placements", {})[entity] = spec
        _memory.of(ctx.H).setdefault("_settled_view_evidence", {})[entity] = (
            spec, getattr(ctx.H,"tick",None), np.array(second,copy=True), tuple(cams) or tuple(ctx.H.fixed_cams))

    if receipts.get(entity) is spec:
        del receipts[entity]
    return ctx.record_step(rec)


def plan_shallow_retreat(ctx, arm, current, spec, points, trees, deadline):
    """Check the open gripper and a withdrawal before releasing into a confined opening."""
    twin = ctx.H.twin
    grip = ctx.H.gripper
    pose = twin.tcp(arm, current)
    back = -pose[:3, 0]
    alternatives = [spec.retreat]
    if back[2] > .20:
        alternatives.append(.055 * back)
    horizontal = np.r_[back[:2], 0.]
    if np.linalg.norm(horizontal) > .15:
        alternatives.append(.038 * G.unit(horizontal) + [0., 0., .038])
    widths = [None]
    fingers = twin.finger_idx.get(arm)
    if fingers and points is not None:
        gap = float(np.abs(current[fingers]).sum())
        limited = placement.shallow_opening_width(points, pose, spec.floor[2], grip, gap)
        if limited is not None:
            widths.append(limited)
    for width in widths:
        opened = twin.with_opening(arm, current, grip["max_gap"] if width is None else width)
        if any(twin.state_collisions(arm, current + f * (opened - current), env=True) for f in (.3, .65, 1.)):
            continue
        for offset in alternatives:
            if time.monotonic() >= deadline:
                break
            retreat = G.shift(pose, *offset)
            motion = twin.plan(arm, retreat, opened, linear=True, deadline=deadline)
            if (motion["ok"] and
                    ctx.judge_motion(arm, opened, motion["position"], trees, ctx.protected_surfaces)[0]
                    == "FEASIBLE"):
                return width, retreat, opened, motion
    raise placement.RetreatBlocked("no checked open-gripper retreat from this shallow release pose")


def release_at(ctx, arm, entity, target, cams=()):
    ctx.gate_step()
    H = ctx.H
    spec = _spec.spec_of(ctx, target)
    if spec.mode in ("contained","side","shallow_drop") and not spec.guided and policy(H, "guided_release"):
        # the target is issued again as a guided one: what was corroborated about it (the rim anchors, kept by the
        # target's identity) goes with it, or the fresh two-edge check of the opening below would be skipped
        known_anchors=_spec.corroborated(ctx).get(id(target))
        spec=replace(spec,guided=True)
        target=_spec.issue_target(ctx, spec)
        if known_anchors is not None:
            _spec.corroborated(ctx)[id(target)]=known_anchors
    if spec.mode != "surface":
        ctx.protected_surfaces.add(spec.support)
    if arm.holding() != entity:
        raise Stop(f"holding {arm.holding()!r}, expected {entity!r}")
    cameras = list(cams) or list(H.fixed_cams)

    def observe_hold():
        if ctx.mode == "real":
            held = H.twin.held(arm.name)
            if held is None or held["name"] != entity:
                raise placement.PlacementError("expected payload is no longer held")
            held["pose_observed"] = False
        ctx.do_look(cameras)
        held = H.twin.held(arm.name)
        wrist = getattr(H, "wrist_cam", {}).get(arm.name)
        if (ctx.mode == "real" and (spec.mode == "shallow_drop" or spec.guided) and wrist and wrist not in cameras
                and policy(H, "active_views") and held is not None and not held.get("pose_observed")):
            ctx.do_look([wrist])
            held = H.twin.held(arm.name)
        if ctx.mode == "real" and (held is None or not held.get("pose_observed")):
            modeled = H.twin.held_points(arm.name,ctx.q)
            views = list(dict.fromkeys(cameras + ([wrist] if wrist else [])))
            low_surface = (policy(H, "guided_surface_release") and spec.mode=="surface"
                           and modeled is not None and len(modeled)>20
                           and abs(np.quantile(modeled[:,2],.02)-spec.floor[2])<.028)
            if not (spec.guided or low_surface):
                raise placement.PlacementError("no reliable fresh observation of the held pose")
            if not retained_hold(ctx,arm,modeled,views):
                localized=supported_hypothesis(ctx,arm,spec,views)
                if localized is None:
                    raise placement.PlacementError("no reliable fresh observation of the held pose")
                return localized
        return H.twin.held_points(arm.name, ctx.q)

    rec = {"op": "release_check", "arm": arm.name,
           "label": f"{spec.mode} on {spec.support}", "verdict": "FEASIBLE"}
    retreat_route = None
    release_width = None
    cached_anchors = _spec.corroborated(ctx).get(id(target))
    try:
        previous_observer=_memory.of(H).get("held_fit_observer")
        previous_fits=_memory.of(H).get("held_fits")
        previous_isolate=_memory.of(H).get("held_fit_isolate")
        try:
            if spec.guided or (spec.mode=="surface" and policy(H, "guided_surface_release")):
                _memory.of(H)["held_fit_observer"]=arm.name
                _memory.of(H)["held_fits"]=[]
                _memory.of(H)["held_fit_isolate"]=placement_observation.isolated_load_observation
            points=observe_hold()
        finally:
            _memory.of(H)["held_fit_observer"]=previous_observer
            _memory.of(H)["held_fits"]=previous_fits
            _memory.of(H)["held_fit_isolate"]=previous_isolate
        if spec.mode == "shallow_drop":
            if cached_anchors is not None and not placement_observation.corroborated_rim(H, spec, cached_anchors, cameras):
                raise placement.PlacementError("fresh views no longer confirm the recovered opening")
            anchors = cached_anchors if cached_anchors is not None else placement_observation.support_anchors(H.model, spec)
            support = placement_observation.ReleaseObservation(spec.support, np.empty((0, 3)),
                                                               np.empty((0, 3)), anchors)
            placement_observation.confirm_support(H, spec, support, cams)
            obstacles = placement.shallow_obstacles(H, entity, fresh=ctx.mode == "real")
            try:
                placement.check_pose(spec, points)
                placement.check_shallow_column(spec, points, obstacles)
            except placement.PlacementError:
                corrected, attempted, rejected = recenter_shallow_release(ctx, arm, spec, points, obstacles)
                rec["hover_corrections_checked"] = attempted
                if rejected:
                    rec["hover_corrections_rejected"] = rejected
                if not corrected:
                    raise
                points = observe_hold()
                placement_observation.confirm_support(H, spec, support, cams)
                placement.check_pose(spec, points)
                placement.check_shallow_column(spec, points, placement.shallow_obstacles(
                    H, entity, fresh=ctx.mode == "real"))
        else:
            placement.check_support(spec, H.model)
            placement.check_pose(spec, points)
        if spec.guided:
            release_width, retreat = opening_and_exit(ctx,arm,spec,points)
        elif spec.mode == "shallow_drop":
            attached = dict(H.twin.held(arm.name))
            ctx.use_detailed_opening(spec)
            ctx.set_scene([entity])
            trees = ctx.scene_trees(exclude=[entity])
            H.twin.detach(arm.name)
            try:
                release_width, retreat, opened, motion = plan_shallow_retreat(
                    ctx, arm.name, ctx.q, spec, points, trees, time.monotonic() + 6.,
                )
                retreat_route = (arm.name, retreat, opened, True, None, motion)
            finally:
                H.twin.restore_attachment(arm.name, attached, ctx.q)
                ctx.env_key = None
        else:
            retreat = G.shift(arm.pose(), *spec.retreat)
            if not H.twin.plan(arm.name, retreat, ctx.q, linear=True, check_env=False)["ok"]:
                raise placement.PlacementError("no reachable short retreat from this pose")
    except (KeyError, placement.PlacementError) as exc:
        rec.update(verdict="INFEASIBLE", reason=str(exc), note="release refused; payload remains held")
        if isinstance(exc, placement.RetreatBlocked):
            rec["release_blocker"] = "retreat"
    ctx.record_step(rec)
    if ctx.mode == "real":
        _memory.of(H).setdefault("_verified_tray_placements", {}).pop(entity, None)
        _memory.of(H).setdefault("_release_observations", {})[entity] = placement_observation.witness(
            H.model, entity, spec, points, anchors=cached_anchors
        )
    opening = ctx.do_grip(arm, 1.0, "checked release", width=release_width, checked_release=True)
    if ctx.mode == "real":
        _memory.of(H).setdefault("_placement_receipts", {})[entity] = spec
        if release_width is not None and opening.get("measured_gap_mm", 0.) < release_width * 1000 - 3.:
            ctx.do_look(cameras)
            raise Stop("the gripper did not reach its checked release opening; observe before withdrawing")
    if retreat_route is not None:
        ctx.save_certificates([retreat_route])
    if spec.guided:
        released=H.model.get(entity,None)
        contacts=[spec.support]
        if released is not None and not released.missing and released.held_by is None:
            contacts.append(released.name)
        retreat_result = arm.guide(retreat,contacts,label="withdraw after seated release")
    else:
        retreat_result = arm.move(retreat, linear=True, guard=True, label="placement retreat")
    if retreat_result.get("stopped_on_contact"):
        raise Stop("release already executed; retreat stopped on contact, reobserve before continuing")
    return verify_place(ctx, entity, target)


def recenter_shallow_release(ctx, arm, spec, points, obstacles):
    label = "realign above observed shallow opening"
    ctx.use_detailed_opening(spec)
    ctx.set_scene([])
    deadline = time.monotonic() + 11.
    candidates = placement.shallow_correction_routes(spec, points, obstacles, arm.pose())
    paths = ([(pose, True) for pose in poses] for poses in candidates)
    attempts = 0
    rejected = []
    for path, (checked, reason) in ctx.search(paths, plan_route, arm.name, deadline=deadline):
        attempts += 1
        if not checked:
            rejected.append(reason)
            continue
        ctx.save_certificates(checked)
        for pose, _ in path:
            move = arm.move(pose, linear=True, guard=True, speed=.42, label=label)
            if move.get("stopped_on_contact") or move.get("partial"):
                raise Stop("hover correction stopped; payload remains held")
        return True, attempts, list(dict.fromkeys(rejected))[-4:]
    return False, attempts, list(dict.fromkeys(rejected))[-4:]


def opening_and_exit(ctx, hand, spec, points):
    """Check an open-finger configuration and an initial exit before committing the release.

    Limit (known issue, see docs/GUIDE.md, Known issues): the check runs inside local_contact, which takes the receiving fixture's
    surface within 27 mm of the hand out of the collision scene (meeting it there is what a guided placement is).
    The fingers travel less than that when they open, so a wall right beside a finger cannot refuse an opening
    here; other entities and the rest of the fixture can. What the fingers really reached is measured when they
    open: a checked partial width that is not reached stops the release sequence (release_at), and a full opening
    that stops short is reported in the step (execution/grip.py)."""
    twin = ctx.H.twin
    current = ctx.q.copy()
    grip = ctx.H.gripper
    limited = placement.shallow_opening_width(points, hand.pose(), spec.floor[2], grip, hand.gap())
    gap = hand.gap()
    support_gap = np.quantile(points[:,2],.02)-spec.floor[2]
    widths = []
    if -.015 <= support_gap <= .036:
        # A seated object needs to unload the pads, not pass entirely between them.
        widths.extend(w for w in (gap+.008,gap+.014,gap+.022) if w < grip["max_gap"]-.002)
    if limited is not None:
        widths.append(limited)
    # Prefer enough clearance to disengage hooks/rims. Use a partial opening only where the wider exit is blocked.
    widths=[None]+sorted(set(widths),reverse=True)
    back = -.045 * hand.pose()[:3, 0]
    offsets = [spec.retreat, back] if spec.mouth or back[2] >= -.005 else [spec.retreat]
    offsets += [offset*.5 for offset in offsets]
    for offset in offsets:
        retreat = G.shift(hand.pose(), *offset)
        with local_contact(ctx, hand, spec.support, retreat) as names:
            held = dict(twin.held(hand.name))
            ctx.set_scene([*names,held["name"]])
            trees = ctx.scene_trees(exclude=[*names,held["name"]])
            twin.detach(hand.name)
            try:
                for width in widths:
                    opened=twin.with_opening(hand.name,current,grip["max_gap"] if width is None else width)
                    if any(twin.state_collisions(hand.name,current+f*(opened-current),env=True)
                           for f in (.35,.7,1.)):
                        continue
                    path=twin.plan(hand.name,retreat,opened,linear=True,speed=.32)
                    if not path["ok"]:
                        fallback=compliant_path(twin,hand.name,opened,retreat,.32)
                        if fallback is not None:
                            path=fallback
                    if not path["ok"] or not clear_proximal(ctx,hand.name,opened,path["position"],ctx.guided_contact[1]):
                        continue
                    verdict,*_=ctx.judge_motion(hand.name,opened,path["position"],trees,ctx.protected_surfaces)
                    if verdict=="FEASIBLE":
                        return width,retreat
            finally:
                twin.restore_attachment(hand.name,held,ctx.q)
    raise placement.RetreatBlocked("no measured finger opening and short withdrawal at the current contact pose")
