"""Judging a motion against the scene with the uncertainty of what it passes, and the certificates of
motions already judged. The functions take the program context."""
from __future__ import annotations

from rsr.base.policy import K_CONF
from rsr.base.policy import PEN
from rsr.base.policy import QUERY_SIGMA
from rsr.base.policy import SIGMA_ROBOT
from rsr.base.policy import is_fixture_surface
import numpy as np
from rsr.base.policy import fixture_rules
from rsr.base.policy import policy


def plan_route(ctx, waypoints, deadline, arm, exclude=(), speed=1., segment_s=None):
    """Plan a sequence of (pose, linear) pairs in one fixed scene. Never execute."""
    from rsr.base.clock import PlanningClock
    clock = PlanningClock()
    ctx.set_scene(exclude)
    trees = ctx.scene_trees(exclude=exclude)
    twin = ctx.H.twin
    held = twin.held(arm)
    payload = held["name"] if held is not None else None
    q, checked = ctx.q.copy(), []
    for pose, linear in waypoints:
        until = deadline if segment_s is None else min(deadline, clock.monotonic() + segment_s)
        motion = twin.plan(arm, pose, q, linear=linear, speed=speed, steady=held is not None,
                           deadline=until)
        if not motion["ok"]:
            return None, motion["reason"]
        verdict, queries, _, reason = ctx.judge_motion(arm, q, motion["position"], trees, ctx.protected_surfaces)
        if verdict != "FEASIBLE":
            if not reason and queries:
                gap = min(queries, key=lambda entry: entry["clearance_mm"] - entry["margin_mm"])
                reason = (f"{gap['entity']} has {gap['clearance_mm']} mm clearance "
                          f"with {gap['margin_mm']} mm required")
            return None, reason or verdict
        checked.append((arm, pose, q, linear, payload, motion))
        q = motion["qpos_end"]
    return checked, None


def save_certificates(ctx, routes):
    ctx.movement_certificates = tuple(routes)
    ctx.certificate_model_version = ctx.H.model.version


def try_observed_line(ctx, arm, T, q, speed, judge, *, deadline=None):
    """Cross-check a fine-region voxel rejection against measured surfaces and outer collisions."""
    from scipy.spatial import cKDTree

    if ctx.mode != "real" or ctx.env_clouds is None or ctx.fine_region is None:
        return None
    H = ctx.H
    coarse, detail = ctx.env_clouds
    if detail is None or len(detail) < 70:
        return None
    tw = H.twin
    proposal = tw.plan(arm, T, q, linear=True, check_env=False, speed=speed, deadline=deadline)
    if not proposal["ok"] or judge(proposal["position"])[0] != "FEASIBLE":
        return None
    path = proposal["position"]
    try:
        tw.set_env(coarse)
        outer_hit, _ = tw.check_path(arm, q, path, env=True)
    finally:
        tw.set_env(coarse, detail=detail)
    if outer_hit:
        return None
    center = np.asarray(ctx.fine_region)
    measured = [detail]
    current_payload = tw.held_points(arm, ctx.q)
    payload_tree = cKDTree(current_payload) if current_payload is not None else None
    for name in H.fixed_cams:
        cap = H.last_caps.get(name)
        if cap is None or "xyz" not in cap:
            continue
        raw = cap["xyz"][cap["valid"]]
        local = (np.linalg.norm(raw[:, :2] - center[:2], axis=1) < .155) & (
            (raw[:, 2] > center[2] - .008) & (raw[:, 2] < center[2] + .19))
        raw = raw[local]
        if payload_tree is not None and len(raw):
            raw = raw[payload_tree.query(raw)[0] > .008]
        measured.append(raw[::max(1, len(raw) // 1800)])
    cloud = cKDTree(np.concatenate(measured))
    actual = q.copy()
    for k in np.unique(np.linspace(0, len(path) - 1, min(40, len(path))).astype(int)):
        actual[tw.arm_idx[arm]] = path[k]
        robot, payload = tw.moving_parts(arm, actual)
        if float(cloud.query(robot)[0].min()) < .0035:
            return None
        if payload is not None and float(cloud.query(payload)[0].min()) < .0045:
            return None
    return dict(proposal, kind="observed-clearance-checked")


def reuse_movement(ctx, arm, target, linear, speed, judge):
    if ctx.certificate_model_version != ctx.H.model.version:
        return None
    tw = ctx.H.twin
    held = tw.held(arm)
    held_entity = None if held is None else held["name"]
    for candidate_arm, pose, q0, line, entity, result in ctx.movement_certificates:
        if (candidate_arm != arm or line != linear or held_entity != entity or
                not np.allclose(pose, target, atol=.001) or np.max(np.abs(q0 - ctx.q)) > .025):
            continue
        positions = result["position"]
        contact, _ = tw.check_path(arm, ctx.q, positions, env=True)
        if contact or judge(positions)[0] != "FEASIBLE":
            return None
        replay = dict(result, kind="certified-" + result.get("kind", "route"))
        if speed < 1. and len(positions) > 2:
            from rsr.motion.twin import SIM_DT

            ticks = np.arange(len(positions))
            expanded = np.linspace(0, ticks[-1], int(np.ceil(ticks[-1] / speed)) + 1)
            replay["position"] = np.column_stack([np.interp(expanded, ticks, x) for x in positions.T])
            replay["velocity"] = np.gradient(replay["position"], SIM_DT, axis=0)
            replay["duration"] = len(expanded) * SIM_DT
        return replay
    return None


def judge_motion(ctx, arm, q, path_pos, trees, protected):
    """Check arm and payload clearance with their own uncertainty margins."""
    H = ctx.H
    rules = fixture_rules(H)
    held_sigma = 0.0
    held = H.twin.held(arm)
    if held is not None:
        try:
            held_sigma = H.model.get(held["name"]).sigma
        except KeyError:
            held_sigma = 0.004
    witnesses = {}
    links, payload = H.twin.clearances(arm, q, path_pos, trees, separate_payload=True, witnesses=witnesses)
    verdict, queries, detail, reason = "FEASIBLE", [], {}, None
    minima = [(name, value, "arm", 0.) for name, value in links.items()]
    minima.extend((name, value, "payload", held_sigma) for name, value in payload.items())
    for name, (h, frac), component, added_sigma in minima:
        sig = 0.001 if name == "table" else H.model.get(name).sigma
        if ctx.fine_model_version == H.model.version:
            sig = min(sig, ctx.observed_sigmas.get(name, sig))
        rho = K_CONF * (sig + SIGMA_ROBOT + added_sigma)
        # a held object starts resting on its support: skip the contact it began with
        if component == "payload" and frac < 0.15 and h < rho and name not in protected \
                and not (rules.get("strict_fixture_contact") and is_fixture_surface(name, rules)):
            continue
        if (ctx.mode == "real" and name != "table" and ctx.fine_region is not None
                and ctx.fine_model_version == H.model.version and PEN <= h < rho
                and rho - h <= .005):
            nearby = H.twin.nearby_surface_points(arm, q, path_pos, trees[name], rho, component)
            if nearby is not None and len(nearby):
                center = np.asarray(ctx.fine_region)
                local = np.linalg.norm(nearby[:, :2] - center[:2], axis=1) < .155
                if local.all():
                    bound = H.observed_surface_bound(nearby)
                    if bound is not None:
                        sig = min(sig, bound)
                        rho = K_CONF * (sig + SIGMA_ROBOT + added_sigma)
        old = detail.get(name)
        if old is None or (h - rho) * 1000 < old["clearance_mm"] - old["margin_mm"]:
            detail[name] = {"clearance_mm": round(h * 1000, 1), "margin_mm": round(rho * 1000, 1),
                            "component": component}
        if h < PEN:
            verdict = "INFEASIBLE"
            reason = f"collides with {name} (clearance {h * 1000:.1f} mm at {frac:.0%} of the path)"
            break
        if h < rho:
            verdict = "UNDECIDED"
            hint = ("observe this protected surface from another view or leave more clearance"
                    if name in protected else
                    "look closer at it, or pass touch=[name] if contact is intended, or leave more room")
            # Eq. (3) asks for the entity's own precision. The default reports the
            # joint budget for entity and payload. Neither option changes the verdict.
            target = h / K_CONF - SIGMA_ROBOT
            current = sig + added_sigma
            if QUERY_SIGMA == "entity":
                current = sig
                target -= added_sigma
                if target <= 0:
                    hint = "an observation of this entity alone cannot resolve the clearance; leave more room"
            query = {"entity": name, "component": component,
                     "path_fraction": round(float(frac), 4),
                     "clearance_mm": round(h * 1000, 1), "margin_mm": round(rho * 1000, 1),
                     "needed_sigma_mm": round(max(0.0, target) * 1000, 2),
                     "now_sigma_mm": round(current * 1000, 2), "hint": hint}
            point = witnesses.get((name, component))
            if point is not None:
                query["surface_point"] = np.round(point, 4).tolist()
            queries.append(query)
    # A guided contact declares which parts of the fixture the hand is meant to meet: an undecided clearance to
    # those is what the motion is for. Anything else near the path is judged by its uncertainty like in any move.
    if (verdict == "UNDECIDED" and getattr(ctx,"guided_contact",None) is not None
            and all(query["entity"] in ctx.guided_contact[0] for query in queries)):
        return "FEASIBLE", queries, detail, None
    if verdict == "UNDECIDED" and policy(H, "execute_undecided"):
        return "FEASIBLE", queries, detail, None
    return verdict, queries, detail, reason
