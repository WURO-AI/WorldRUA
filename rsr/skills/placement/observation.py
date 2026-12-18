"""Recover a released payload from fresh RGB-D when scene fusion joins it to its support, and judge the
held pose observed just before a release."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from ...base import geom as G
from . import geometry as placement
from rsr.state import memory as _memory


@dataclass
class ReleaseObservation:
    support: str
    points: np.ndarray
    background: np.ndarray
    anchors: np.ndarray | None = None


def support_anchors(model, spec):
    if not spec.bounds or spec.support == "table":
        return None
    support = model.get(spec.support)
    origin, u, v, hu, hv = spec.bounds
    xy = support.pts[:, :2] - np.asarray(origin)[:2]
    du, dv = np.abs(xy @ np.asarray(u)[:2]), np.abs(xy @ np.asarray(v)[:2])
    walls = (du <= hu + .022) & (dv <= hv + .022) & ((du >= hu - .024) | (dv >= hv - .024))
    z = support.pts[:, 2] - spec.floor[2]
    clear = np.linalg.norm(support.pts[:, :2] - spec.point[:2], axis=1) >= .045
    collected = support.pts[walls & clear & (z >= .007) & (z <= .093)]
    return collected[::max(1, len(collected) // 420)].copy()


def corroborated_rim(harness, spec, anchors, cams):
    """Verify two different edges of a previously observed opening using current depth."""
    if anchors is None or len(anchors) < 35:
        return False
    visible = np.zeros(len(anchors), dtype=bool)
    origins = []
    for cam in cams:
        cap = harness.last_caps.get(cam)
        if cap is None or cap.get("observed_tick") != harness.tick:
            continue
        origin = cap["cam2world"][:3, 3]
        if any(np.linalg.norm(origin - other) < .045 for other in origins):
            continue
        u, v, z = harness.project(cap, anchors)
        u, v = np.rint(u).astype(int), np.rint(v).astype(int)
        height, width = cap["depth"].shape
        indices = np.flatnonzero((z > .03) & (u >= 0) & (v >= 0) & (u < width) & (v < height))
        hits = indices[np.abs(cap["depth"][v[indices], u[indices]] - z[indices]) < .007]
        if len(hits) >= 16:
            origins.append(origin.copy())
            visible[hits] = True
    if len(origins) < 2 or visible.mean() < .35:
        return False
    origin, u, v, hu, hv = spec.bounds
    xy = (anchors[visible] - origin)[:, :2] @ np.stack((u[:2], v[:2]), axis=1)
    for axis, half in enumerate((hu, hv)):
        edge = np.abs(np.abs(xy[:, axis]) - half) <= .018
        if edge.sum() < 10 or np.ptp(xy[edge, 1-axis]) < .040:
            return False
    return True


def witness(model, entity, spec, points, anchors=None):
    background = model.static_points(exclude=[entity])
    local = np.linalg.norm(background[:, :2] - spec.point[:2], axis=1) < .18
    return ReleaseObservation(spec.support, points[::max(1, len(points) // 700)].copy(),
                              background[local].copy(), support_anchors(model, spec) if anchors is None else anchors)


def confirm_support(harness, spec, recent, cams):
    try:
        placement.check_support(spec, harness.model)
        return
    except (KeyError, placement.PlacementError) as original:
        # Fusion can change the centroid of a named tray without the tray moving.
        # Check its original local rim/wall geometry against newly measured depth.
        anchors = recent.anchors if recent is not None and recent.support == spec.support else None
        if anchors is None or len(anchors) < 35:
            raise placement.PlacementError(str(original)) from original
        measured = []
        lo, hi = anchors.min(0) - .014, anchors.max(0) + .014
        for cam in cams or harness.fixed_cams:
            cap = harness.last_caps.get(cam)
            if cap is None or "xyz" not in cap:
                continue
            xyz = cap["xyz"][cap["valid"]]
            measured.append(xyz[np.all((xyz >= lo) & (xyz <= hi), axis=1)])
        if measured and any(len(x) for x in measured):
            distance, _ = cKDTree(np.concatenate(measured)).query(anchors)
            matched = distance <= .008
            if matched.sum() >= 30 and matched.mean() >= .38:
                span = np.ptp(anchors[matched, :2], axis=0)
                if min(span) >= .04:
                    return
        raise placement.PlacementError("fresh depth cannot confirm the original landing surface") from original


def measure_slide(harness, recent, motion, limit=.23, *, outward_axis=None):
    """Register the same exposed lip for either direction of rail motion."""
    if recent is None or recent.anchors is None or len(recent.anchors) < 35:
        return None
    prior = recent.anchors
    outward = -motion if outward_axis is None else outward_axis
    rail = prior @ outward
    front = prior[np.argsort(-rail, kind="stable")[:max(25, len(prior) // 2)]]
    moved = prior + limit * motion
    lo, hi = np.minimum(prior.min(0), moved.min(0)) - .011, np.maximum(prior.max(0), moved.max(0)) + .011
    evidence = []
    for name in harness.fixed_cams:
        cap = harness.last_caps.get(name)
        if cap is not None and "xyz" in cap:
            xyz = cap["xyz"][cap["valid"]]
            evidence.append(xyz[np.all((xyz >= lo) & (xyz <= hi), axis=1)])
    if not evidence or not any(len(e) for e in evidence):
        return None
    tree = cKDTree(np.concatenate(evidence))
    distances = np.arange(0., limit + .001, .004)
    offsets = distances[:, None, None] * motion[None, None, :]
    front_match = (tree.query(front[None, :, :] + offsets)[0] <= .007).mean(axis=1)
    reference_match = (tree.query(prior[None, :, :] + offsets)[0] <= .007).mean(axis=1)
    # A translated rear edge can look like the exposed lip on its own. Use
    # the rest of the moving surface to resolve those competing offsets.
    fits = .78 * front_match + .22 * reference_match
    best = np.argmax(fits)
    travel = float(distances[best])
    if travel < .012 or front_match[best] < .46 or fits[best] < fits[0] + .11:
        return None
    outside = np.abs(distances - travel) >= .020
    if outside.any() and fits[best] < fits[outside].max() + .035:
        return None
    return travel


def settled_shapes(points, floor):
    """The payload may settle onto its base even if it was tilted when released."""
    center = points.mean(0)
    local = points - center
    lift = [local]
    eigenvalues, axes = np.linalg.eigh(local.T @ local)
    if eigenvalues[0] < .7 * eigenvalues[1]:
        normal = axes[:, 0]
        normal = normal if normal[2] >= 0 else -normal
        hinge = np.cross(normal, [0., 0., 1.])
        if np.linalg.norm(hinge) > .08:
            angle = np.arccos(np.clip(normal[2], -1., 1.))
            aligned = local @ G.rot(G.unit(hinge), angle).T
            lift.append(aligned)
    for shape in lift:
        for yaw in (0., -.40, .40):
            spun = shape @ G.rot([0., 0., 1.], yaw).T
            yield spun + [center[0], center[1], floor + .004 - np.quantile(spun[:, 2], .02)]


def recover(harness, spec, observed, cams):
    """Require a new measured object surface at a predicted landing pose in a fresh view."""
    starting = observed.points
    low, high = np.quantile(starting, [.02, .98], axis=0)
    if high[2] - low[2] < .012:
        raise placement.PlacementError("release observation has too little height for matching")
    center = .5 * (low[:2] + high[:2])
    extent = .5 * (high[:2] - low[:2]) + .044
    visible_top = spec.floor[2] + high[2] - low[2] + .027
    if spec.closing_ceiling_z is not None:
        visible_top = max(visible_top, spec.closing_ceiling_z + .045)
    samples = []
    for cam in cams or harness.fixed_cams:
        cap = harness.last_caps.get(cam)
        if cap is None or "xyz" not in cap:
            continue
        valid = cap["valid"] & (cap["xyz"][..., 2] > spec.floor[2] + .010)
        xyz = cap["xyz"][valid]
        area = np.all(np.abs(xyz[:, :2] - center) <= extent, axis=1)
        area &= xyz[:, 2] <= visible_top
        samples.append(xyz[area])
    if not samples:
        raise placement.PlacementError("no fresh depth of the landing area")
    fresh = np.concatenate(samples)
    if len(observed.background) and len(fresh):
        distance, _ = cKDTree(observed.background).query(fresh)
        fresh = fresh[distance > .0065]
    if len(fresh) < 35:
        raise placement.PlacementError("too little changed depth in the landing area")

    # The hand was stationary when opened. Search modest horizontal drift and bottom height,
    # then require substantial measured support on the upper surface rather than the old floor.
    tree = cKDTree(fresh)
    best = None
    for settled in settled_shapes(starting, spec.floor[2]):
        upper = settled[:, 2] >= np.quantile(settled[:, 2], .40)
        for dx in (0., -.012, .012, -.026, .026, -.038, .038):
            for dy in (0., -.012, .012, -.026, .026, -.038, .038):
                for dz in (0., .007, -.006):
                    candidate = settled + [dx, dy, dz]
                    distance, index = tree.query(candidate[upper])
                    matched = distance < .010
                    fraction = float(matched.mean())
                    count = len(np.unique(index[matched]))
                    if fraction < .38 or count < 27:
                        continue
                    quality = fraction - 3. * float(np.median(distance[matched]))
                    if best is not None and quality <= best[0]:
                        continue
                    if not placement.depth_hits(harness, candidate, cams):
                        continue
                    best = quality, candidate
    if best is None:
        raise placement.PlacementError("fresh changed depth does not confirm the settled payload")
    # Choose the pose that matches the data first, then judge it. A weaker fit that happens to pass must not
    # hide a better one that fails (a payload that landed outside the target, or leans into the closing path).
    candidate = best[1]
    placement.check_pose(spec, candidate, after_release=True)
    if spec.closing_ceiling_z is not None:
        bounds = np.quantile(candidate[:, :2], [.02, .98], axis=0)
        inside = np.all((fresh[:, :2] > bounds[0] - .005) & (fresh[:, :2] < bounds[1] + .005), axis=1)
        raised = fresh[inside & (fresh[:, 2] > spec.closing_ceiling_z + .004)]
        if len(raised) >= 35 and np.max(np.ptp(raised[:, :2], axis=0)) >= .020:
            origins = []
            for cam in dict.fromkeys(cams or harness.fixed_cams):
                cap = harness.last_caps.get(cam)
                if cap is None or "cam2world" not in cap or not placement.depth_hits(harness, raised, (cam,)):
                    continue
                origin = cap["cam2world"][:3, 3]
                if any(np.linalg.norm(origin - p) >= .045 for p in origins):
                    raise placement.PlacementError("changed depth above the settled payload obstructs the closing path; "
                                                   "observe the upper surface before pushing")
                origins.append(origin)
    return best[1]


def retained_hold(ctx,hand,points,cameras):
    """Allow partial views when a registered grasp remains consistent with depth and proprioception."""
    h=ctx.H
    att=h.twin.held(hand.name)
    if att is None or points is None or hand.gap()<.0025:
        return False
    if not att.get("pose_uncertain") and placement.depth_hits(h,points,cameras):
        return True
    anchor=att.get("last_fit_tcp")
    if anchor is None or abs(hand.gap()-att["last_fit_gap"])>.0045:
        return False
    pose=hand.pose()
    if np.linalg.norm(pose[:3,3]-anchor[:3,3])>.16 or G.rot_angle(pose[:3,:3],anchor[:3,:3])>.48:
        return False
    probe=points[::max(1,len(points)//500)]
    match=np.zeros(len(probe),bool);free=np.zeros(len(probe),bool)
    for cam in cameras:
        cap=h.last_caps.get(cam)
        if cap is None or cap.get("observed_tick")!=h.tick:
            continue
        u,v,z=h.project(cap,probe); u,v=np.rint(u).astype(int),np.rint(v).astype(int)
        hh,ww=cap["depth"].shape
        i=np.flatnonzero((z>.03)&(u>=0)&(u<ww)&(v>=0)&(v<hh))
        depths=cap["depth"][v[i],u[i]]
        match[i]|=(depths>0)&(np.abs(depths-z[i])<.012)
        free[i]|=(depths>z[i]+.025)
    return match.sum()>=max(12,.10*len(probe)) and (free&~match).mean()<.22


def isolated_load_observation(model, entity, predicted, measured, colors):
    """Discard measured wall points near a pinched load before estimating its seated pose."""
    if len(measured)<45 or len(colors)!=len(measured) or len(entity.cols)<16:
        return measured,False
    bg=model.static_points(exclude=[entity.name])
    if not len(bg):
        return measured,False
    lo,hi=np.min(measured,axis=0)-.012,np.max(measured,axis=0)+.012
    bg=bg[np.all((bg>=lo)&(bg<=hi),axis=1)]
    if len(bg)<15:return measured,False
    wall=cKDTree(bg).query(measured,distance_upper_bound=.005)[0]<.005
    if wall.sum()<10:return measured,False
    reference=np.asarray(entity.cols[::max(1,len(entity.cols)//650)],float)
    appearance=cKDTree(reference).query(colors,distance_upper_bound=52.)[0]<52.
    clean=measured[appearance & ~wall]
    if len(clean)<max(35,int(.16*len(measured))):
        return measured,False
    size=np.sort(np.ptp(np.quantile(predicted,[.04,.96],axis=0),axis=0))
    visible=np.sort(np.ptp(np.quantile(clean,[.04,.96],axis=0),axis=0))
    substantial=visible[-1]>=max(.018,.36*size[-1]) and visible[-2]>=max(.009,.24*size[-2])
    return (clean,True) if substantial else (measured,False)


def supported_hypothesis(ctx,hand,spec,cameras):
    """Allow ambiguous in-hand rotation only when the fresh fits agree on the supported footprint."""
    if hand.gap()<.0025:
        return None
    hypotheses=_memory.of(ctx.H).get("held_fits",[])
    if not hypotheses:
        return None
    anchors=[]
    for points in hypotheses:
        try:
            placement.check_pose(spec,points)
        except placement.PlacementError:
            return None
        lo,hi=np.quantile(points,[.02,.98],axis=0)
        anchors.append(np.r_[.5*(lo[:2]+hi[:2]),lo[2]])
    if np.max(np.ptp(np.asarray(anchors),axis=0))>.016:
        return None
    points=hypotheses[-1]
    if not placement.depth_hits(ctx.H,points,cameras):
        return None
    ctx.prints.append("Fresh partial registration locates the load within the measured release region.")
    return points
