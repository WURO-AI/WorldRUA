"""Geometry and acceptance checks for deliberate releases. Distances are metres."""

from dataclasses import dataclass, replace
from itertools import zip_longest

import numpy as np

from ...base import geom as G

class PlacementError(ValueError):
    pass


class RetreatBlocked(PlacementError):
    """The current release lacks a checked withdrawal."""


def shallow_opening_width(points, pose, floor_z, grip, current_gap):
    """Return an opening that clears the observed payload as it drops past the fingers."""
    local = G.transform(G.inv(pose), points)
    fall = max(0., float(np.quantile(points[:, 2], .02)) - floor_z) + .006
    travel = np.linspace(0., fall, int(np.ceil(fall / .005)) + 1)
    down = pose[:3, :3].T @ np.array([0., 0., -1.])
    swept = local[None, :, :] + travel[:, None, None] * down
    front = grip["tip_x"]
    finger_band = ((swept[:, :, 0] >= front - grip["finger_len"] - .004)
                   & (swept[:, :, 0] <= front + .004)
                   & (np.abs(swept[:, :, 2]) <= grip["finger_width"] / 2 + .005))
    # A sparse observation near the pinch does not establish the clearance
    # needed for a smaller opening.
    if finger_band[0].sum() < 8:
        return None
    width = max(2 * float(np.abs(swept[:, :, 1][finger_band]).max()) + .008, current_gap + .014)
    return width if width <= grip["max_gap"] - .006 else None


@dataclass(frozen=True)
class Target:
    support: str
    mode: str
    floor: tuple
    bounds: tuple
    rim: float | None = None
    mouth: tuple | None = None
    radius: float | None = None
    drop_radius: float | None = None
    support_center: tuple | None = None
    release_z: float | None = None
    closing_ceiling_z: float | None = None
    guided: bool = False
    floor_polygon: tuple = ()
    withdraw_axis: tuple | None = None
    mouth_staging: bool = False

    @property
    def point(self):
        p = np.array(self.floor)
        if self.release_z is not None:
            p[2] = self.release_z
        elif self.mode == "drop":
            p[2] = self.rim + .015
        else:
            p[2] += .010
        return p

    @property
    def retreat(self):
        if self.withdraw_axis is not None:
            return np.asarray(self.withdraw_axis)*.045
        return np.array(self.mouth[1]) * .07 if self.mouth else np.array([0., 0., .045])


def target(model, side_cavity, support, mode, xy=None, cavity=0, spot=0):
    if mode not in ("surface", "contained", "shallow_drop", "drop", "side"):
        raise PlacementError("mode must be surface, contained, shallow_drop, drop, or side")
    ent = None if support == "table" else model.get(support)
    if ent is not None and (ent.missing or ent.held_by is not None):
        raise PlacementError("observe the stationary destination again")
    name = ent.name if ent is not None else "table"
    if mode != "surface" and (ent is None or xy is not None and mode != "shallow_drop"):
        raise PlacementError("choose a modeled destination and an observed landing area")
    if mode == "shallow_drop":
        try:
            patch = shallow_target(ent, xy, cavity)
        except PlacementError:
            if xy is not None:
                associated = _associated_shallow_floor(model, ent, xy)
                if associated is not None:
                    return associated
            raise
        if patch.rim is None:
            patch = _associate_shallow_rim(model, ent, patch)
        return patch
    if mode == "side":
        fit = side_cavity(ent)
        if fit["status"] != "confirmed":
            raise PlacementError(f"side opening not confirmed: {fit['status']}")
        mouth = (tuple(fit["mouth_bottom"]), tuple(fit["outward"]), tuple(fit["width_axis"]),
                 fit["width"], fit["height"], fit["observed_floor_depth"])
        return Target(name, mode, tuple(fit["floor_target"]), (), mouth=mouth,
                      support_center=tuple(ent.center))
    if mode != "surface":
        fits = ent.f.get("cavities") or []
        if not 0 <= cavity < len(fits):
            raise PlacementError("observe the bottom and walls and select an observed cavity")
        fit = fits[cavity]
        spots = fit.get("drop_spots") or []
        if mode == "drop" and not 0 <= spot < len(spots):
            raise PlacementError("a drop requires an observed clear landing spot")
        selected = spots[spot] if 0 <= spot < len(spots) else None
        floor = selected["center"] if selected is not None else fit["floor_center"]
        bounds = (tuple(fit["floor_center"]), tuple(fit["u_dir"]), tuple(fit["v_dir"]),
                  fit["inner_u"] / 2, fit["inner_v"] / 2)
        return Target(name, mode, tuple(floor), bounds, fit["rim_z"],
                      drop_radius=selected["clear_radius"] if mode == "drop" else None,
                      support_center=tuple(ent.center))
    if ent is None:
        if xy is None or not model.table:
            raise PlacementError("table placement requires an observed table and an xy")
        xy = np.asarray(xy, dtype=float)
        z = model.table["z"]
        x0, x1, y0, y1 = model.table["bounds"]
        bounds = (((x0 + x1) / 2, (y0 + y1) / 2, z), (1., 0., 0.), (0., 1., 0.),
                  (x1 - x0) / 2, (y1 - y0) / 2)
        radius = .04
    else:
        xy = np.asarray(ent.center[:2] if xy is None else xy, dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise PlacementError("invalid surface xy")
        p = ent.pts[np.linalg.norm(ent.pts[:, :2] - xy, axis=1) < .035]
        if len(p) < 10:
            raise PlacementError("no observed support near that xy")
        z = float(np.quantile(p[:, 2], .75))
        bounds = ()
        radius = max(.025, min(.055, float(min(ent.size[:2])) * .33))
    if xy.shape != (2,) or not np.isfinite(xy).all():
        raise PlacementError("invalid surface xy")
    if bounds and any(abs(xy[i] - bounds[0][i]) > bounds[3 + i] - .008 for i in range(2)):
        raise PlacementError("table placement lies outside the observed support")
    return Target(name, mode, (float(xy[0]), float(xy[1]), z), bounds, radius=radius,
                  support_center=tuple(ent.center) if ent is not None else None)


def _measured_shallow_rim(points, bounds):
    """Estimate rim height from two extended walls joined to the observed floor."""
    origin, u, v, hu, hv = bounds
    local = points - origin
    z = local[:, 2]
    coords = local[:, :2] @ np.stack((u[:2], v[:2]), axis=1)
    heights = []
    for axis, half, other_half in ((0, hu, hv), (1, hv, hu)):
        along = coords[:, 1 - axis]
        for sign in (-1, 1):
            edge = (np.abs(coords[:, axis] - sign * half) <= .012) & (z > .002) & (z < .12)
            tops = []
            for center in np.linspace(-.65, .65, 5) * other_half:
                strip = edge & (np.abs(along - center) < .14 * other_half)
                samples = z[strip]
                if len(samples) < 16:
                    continue
                bins = np.histogram(samples, bins=np.arange(0., .121, .008))[0] >= 2
                end = next((n for n in range(1, len(bins)) if not bins[n]), len(bins))
                if bins[0] and 3 <= end <= 11:
                    top = float(np.quantile(samples[samples <= end * .008], .95))
                    cap = coords[strip & (np.abs(z - top) <= .004), axis]
                    if len(cap) >= 6 and np.ptp(np.quantile(cap, [.1, .9])) >= .003:
                        tops.append(top)
            if len(tops) >= 3 and np.ptp(tops) < .011:
                heights.append(float(np.median(tops)))
    for a in sorted(heights):
        matches = [h for h in heights if abs(a - h) <= .009]
        if len(matches) >= 2:
            return float(origin[2] + min(matches))
    return None


def with_closure_headroom(spec, enclosure_points):
    """Bound usable headroom by the lowest broad fixed panel visible along the rail."""
    origin, u, v, hu, hv = spec.bounds
    local = np.asarray(enclosure_points) - origin
    z = local[:, 2]
    upper = (z > .080) & (z < .155) & (np.linalg.norm(local[:, :2], axis=1) < .30)
    if upper.sum() < 70:
        return spec
    axes = np.array([u[:2], v[:2]])
    center = np.median(local[upper, :2], axis=0)
    offsets = axes @ center
    bounds = []
    for which in np.flatnonzero(np.abs(offsets) >= .025):
        depth = local[:, :2] @ (-np.sign(offsets[which]) * axes[which])
        side = local[:, :2] @ axes[1 - which]
        half_depth, half_width = (hu, hv) if which == 0 else (hv, hu)
        height = _overhead_panel_height(depth, side, z, upper, half_depth, half_width)
        if height is not None:
            bounds.append(height)
    # An ambiguous axis supplies only the less restrictive measured bound.
    return replace(spec, closing_ceiling_z=float(origin[2] + max(bounds))) if bounds else spec


def _overhead_panel_height(depth, side, z, upper, half_depth, half_width):
    corridor = np.abs(side) < .85 * half_width
    for front in np.arange(half_depth - .020, -.22, -.005):
        on_face = corridor & (np.abs(depth - front) < .0045)
        high = upper & on_face
        if high.sum() < 45 or np.ptp(side[high]) < 1.2 * half_width or np.ptp(z[high]) < .024:
            continue
        bottoms = []
        for y in np.linspace(-.62, .62, 5) * half_width:
            strip = on_face & (np.abs(side - y) < .16 * half_width)
            samples = z[strip & (z >= .016) & (z <= .144)]
            if len(samples) < 20:
                continue
            edges = np.arange(.016, .145, .008)
            occupied = np.histogram(samples, edges)[0] >= 2
            i = np.searchsorted(edges, .092) - 1
            if not occupied[i]:
                continue
            while i > 0 and occupied[i - 1]:
                i -= 1
            if i < 1:
                continue
            bottom = float(np.quantile(samples[(samples >= edges[i]) & (samples <= edges[i + 1])], .15))
            ledge = (corridor & (np.abs(side - y) < .16 * half_width) & (np.abs(z - bottom) <= .004)
                     & (depth >= front - .026) & (depth <= front + .004))
            has_ledge = ledge.sum() >= 7 and np.ptp(np.quantile(depth[ledge], [.1, .9])) >= .005
            # A broad vertical surface is already an observed obstruction.
            # Where the underside is occluded, use the higher edge of the bin
            # as an upper bound; this does not certify free space below it.
            bottoms.append(bottom if has_ledge else float(edges[i + 1]))
        if len(bottoms) >= 3 and np.ptp(bottoms) <= .010:
            return float(max(bottoms))
    return None


def shallow_target(ent, xy, cavity):
    cached = getattr(ent, "features", None)
    # An explicit floor patch can be validated directly even when this look
    # has not fitted a full descriptor of the surrounding cabinet.
    use_fitted = xy is None or cached is None or "cavities" in cached
    fits = (ent.f.get("cavities") or []) if use_fitted else []
    if 0 <= cavity < len(fits):
        fit = fits[cavity]
        origin = np.asarray(fit["floor_center"])
        u, v = tuple(fit["u_dir"]), tuple(fit["v_dir"])
        bounds = (tuple(origin), u, v, fit["inner_u"] / 2, fit["inner_v"] / 2)
        rim = fit["rim_z"]
        aim = origin[:2] if xy is None else np.asarray(xy, dtype=float)
    else:
        if xy is None:
            xy = infer_shallow_floor(ent.pts)
        aim = np.asarray(xy, dtype=float)
        if aim.shape != (2,) or not np.isfinite(aim).all():
            raise PlacementError("invalid floor xy")
        cloud = ent.pts[np.linalg.norm(ent.pts[:, :2] - aim, axis=1) <= .105]
        if len(cloud) < 40:
            raise PlacementError("observe a wider patch of the shallow floor")
        # A floor patch has persistent points at one elevation across both horizontal axes.
        elevations = np.round(cloud[:, 2] / .005).astype(int)
        counts = sorted(np.unique(elevations), key=lambda z: (-(abs(elevations - z) <= 1).sum(), z))
        bounds = None
        for z in counts[:8]:
            plane = cloud[abs(cloud[:, 2] - z * .005) <= .005]
            lo, hi = np.quantile(plane[:, :2], [.02, .98], axis=0)
            if (hi - lo).min() < .065 or np.any(aim < lo) or np.any(aim > hi):
                continue
            origin = np.r_[(lo + hi) / 2, np.median(plane[:, 2])]
            bounds = (tuple(origin), (1., 0., 0.), (0., 1., 0.), *((hi - lo) / 2))
            break
        if bounds is None:
            raise PlacementError("no broad observed horizontal floor patch at that xy")
        rim = _measured_shallow_rim(ent.pts, bounds)
    if aim.shape != (2,) or not np.isfinite(aim).all():
        raise PlacementError("invalid floor xy")
    floor = (float(aim[0]), float(aim[1]), float(origin[2]))
    height = .050 if rim is None else np.clip(rim - floor[2] + .010, .035, .078)
    return Target(ent.name, "shallow_drop", floor, bounds, rim=rim,
                  support_center=tuple(ent.center), release_z=float(floor[2] + height))


def _associated_shallow_floor(model, support, xy):
    """Find a floor supported by the named rim when the cameras split them."""
    from dataclasses import replace
    from scipy.spatial import cKDTree

    aim = np.asarray(xy, dtype=float)
    if aim.shape != (2,) or not np.isfinite(aim).all():
        return None
    rim = support.pts[np.linalg.norm(support.pts[:, :2] - aim, axis=1) < .13]
    if len(rim) < 25:
        return None
    low, high = np.quantile(rim[:, 2], [.02, .98])
    matches = []
    for entity in model.entities.values():
        if entity is support or entity.missing or entity.held_by is not None or len(entity.pts) < 40:
            continue
        if np.any(aim < entity.pts[:, :2].min(0)) or np.any(aim > entity.pts[:, :2].max(0)):
            continue
        try:
            patch = shallow_target(entity, aim, 0)
        except PlacementError:
            continue
        z = patch.floor[2]
        if not low - .025 <= z <= high - .012:
            continue
        origin, u, v, hu, hv = patch.bounds
        local = rim - np.asarray(origin)
        du, dv = np.abs(local[:, :2] @ np.asarray(u)[:2]), np.abs(local[:, :2] @ np.asarray(v)[:2])
        edge = ((du <= hu + .025) & (dv <= hv + .025)
                & ((np.abs(du - hu) <= .025) | (np.abs(dv - hv) <= .025))
                & (local[:, 2] >= -.006) & (local[:, 2] <= .035))
        if edge.sum() < 18:
            continue
        floor = entity.pts[abs(entity.pts[:, 2] - z) <= .007]
        if len(floor) < 40:
            continue
        distance = cKDTree(floor[:, :2]).query(rim[edge, :2])[0]
        connected = rim[edge][distance <= .017]
        if len(connected) < 18 or np.ptp(connected[:, :2], axis=0).max() < .040:
            continue
        matches.append((patch, len(connected)))
    if not matches:
        return None
    patch, _ = max(matches, key=lambda match: match[1])
    measured_rim = patch.rim if patch.rim is not None else _measured_shallow_rim(rim, patch.bounds)
    return replace(_with_measured_rim(patch, measured_rim), support=support.name, support_center=tuple(support.center))


def _with_measured_rim(patch, rim):
    if rim is None:
        return patch
    height = np.clip(rim - patch.floor[2] + .010, .035, .078)
    return replace(patch, rim=rim, release_z=float(patch.floor[2] + height))


def _associate_shallow_rim(model, floor_entity, patch):
    """Recover a separately segmented rim only where its base meets the measured floor."""
    from scipy.spatial import cKDTree

    floor_z = patch.floor[2]
    origin, u, v, hu, hv = patch.bounds
    floor = floor_entity.pts[np.abs(floor_entity.pts[:, 2] - floor_z) <= .006]
    if len(floor) < 40:
        return patch
    tree = cKDTree(floor[:, :2])
    components = [floor_entity.pts]
    for entity in getattr(model, "entities", {}).values():
        if entity is floor_entity or entity.missing or entity.held_by is not None:
            continue
        relative = entity.pts - origin
        inside = ((np.abs(relative @ u) <= hu + .016) & (np.abs(relative @ v) <= hv + .016)
                  & (relative[:, 2] >= -.005) & (relative[:, 2] <= .12))
        component = entity.pts[inside]
        base = component[np.abs(component[:, 2] - floor_z) <= .012]
        if len(base) < 18:
            continue
        adjacent = base[tree.query(base[:, :2], distance_upper_bound=.012)[0] < .012]
        if len(adjacent) >= 18 and np.max(np.ptp(adjacent[:, :2], axis=0)) >= .045:
            components.append(component)
    if len(components) > 1:
        rim = _measured_shallow_rim(np.concatenate(components), patch.bounds)
        if rim is not None:
            return _with_measured_rim(patch, rim)
    return patch


def infer_shallow_floor(points):
    """Find an exposed lower horizontal patch with observed raised boundaries."""
    elevations = np.round(points[:, 2] / .005).astype(int)
    for slab in np.unique(elevations):
        plane = points[abs(elevations - slab) <= 1]
        if len(plane) < 60:
            continue
        lo, hi = np.quantile(plane[:, :2], [.03, .97], axis=0)
        spans = hi - lo
        if spans.min() < .080:
            continue
        # Test a central patch instead of treating separated sparsely visible
        # surfaces with a big bounding box as one usable floor.
        mid = .5 * (lo + hi)
        seen = plane[np.all(np.abs(plane[:, :2] - mid) < np.minimum(.5 * spans, .062), axis=1)]
        if len(seen) < 30 or np.ptp(seen[:, :2], axis=0).min() < .055:
            continue
        wall = points[(points[:, 2] >= slab * .005 + .014) & (points[:, 2] <= slab * .005 + .083)]
        wall = wall[np.all((wall[:, :2] >= lo - .020) & (wall[:, :2] <= hi + .020), axis=1)]
        if len(wall) < 24:
            continue
        edges = [np.count_nonzero(np.abs(wall[:, a] - border) < .020) for a in (0,1)
                 for border in (lo[a], hi[a])]
        if sum(n >= 10 for n in edges) >= 2:
            return mid
    raise PlacementError("observe the cavity or specify xy on its visible floor")


def check_support(spec, model):
    if spec.support_center is None:
        if not model.table or abs(model.table["z"] - spec.floor[2]) > .015:
            raise PlacementError("table support estimate changed; select the landing area again")
        return
    ent = model.get(spec.support)
    if ent.missing or ent.held_by is not None or np.linalg.norm(ent.center - spec.support_center) > .030:
        raise PlacementError("destination moved or is no longer modeled; select the landing area again")


def _shallow_release_ceiling(spec, margins, width, height):
    maximum = .090 if spec.rim is None else min(.090, spec.rim - spec.floor[2] + .028)
    # A wide and low payload may clear the fingers higher above a generous
    # opening. The falling path is always checked separately.
    if spec.rim is not None and min(margins) >= .012 and width >= .065 and height <= .70 * width:
        maximum = max(maximum, min(.125, .045 + .67 * width))
    return maximum


def landing_margin(spec, points):
    """Smallest horizontal distance from the projected payload to an opening edge."""
    if spec.mode != "shallow_drop":
        return np.inf
    center, u, v, hu, hv = spec.bounds
    local = (points[:, :2] - np.asarray(center)[:2]) @ np.stack((u[:2], v[:2]), axis=1)
    return float(np.min(np.array([hu, hv]) - np.quantile(np.abs(local), .98, axis=0)))


def leveling_axis(spec, points):
    """Return the broad face normal when a low enclosure calls for a flatter payload."""
    if spec.closing_ceiling_z is None or len(points) < 40:
        return None
    lo, hi = np.quantile(points, [.02, .98], axis=0)
    if hi[2] - lo[2] <= spec.closing_ceiling_z - spec.floor[2] - .006:
        return None
    core = points[np.all((points >= lo) & (points <= hi), axis=1)]
    if len(core) < 30:
        return None
    values, axes = np.linalg.eigh(np.cov(core.T))
    if values[1] <= 0. or values[0] >= .55 * values[1]:
        return None
    normal = axes[:, 0]
    return normal if normal[2] >= 0. else -normal


def _settling_sweep(spec, points):
    """Predict leveling about the observed low edge of a broad object after contact with the floor."""
    normal = leveling_axis(spec, points)
    if normal is None:
        return ()
    vertical = np.array([0., 0., 1.])
    hinge = np.cross(normal, vertical)
    if np.linalg.norm(hinge) < .08:
        return ()
    cloud = points[::max(1, len(points) // 320)]
    pivot = np.median(cloud[cloud[:, 2] <= np.quantile(cloud[:, 2], .06)], axis=0)
    origin, u, v, hu, hv = spec.bounds
    horizontal = np.stack((u[:2], v[:2]), axis=1)
    angle = np.arccos(np.clip(normal[2], -1., 1.))
    hinge = G.unit(hinge)
    pieces = []
    previous_height = np.inf
    for fraction in np.linspace(0., 1., 6):
        shape = (cloud - pivot) @ G.rot(hinge, fraction * angle).T + pivot
        shape[:, 2] += spec.floor[2] - np.quantile(shape[:, 2], .02)
        footprint = np.abs((shape[:, :2] - np.asarray(origin)[:2]) @ horizontal)
        if np.any(np.quantile(footprint, .98, axis=0) + .007 > [hu, hv]):
            return ()
        height = float(shape[:, 2].mean())
        if height > previous_height + .002:
            return ()
        previous_height = height
        pieces.append(shape)
    if np.quantile(pieces[-1][:, 2], .98) > spec.closing_ceiling_z - .004:
        return ()
    return pieces


def check_pose(spec, points, *, after_release=False):
    p = np.asarray(points, dtype=float)
    if len(p) < 20 or not np.isfinite(p).all():
        raise PlacementError("not enough observed points for the payload")
    lo, hi = np.quantile(p, [.02, .98], axis=0)
    center = (lo + hi) / 2
    if spec.mode == "drop" and not after_release:
        if spec.rim - spec.floor[2] < max(.08, hi[2] - lo[2] + .030):
            raise PlacementError("the cavity is too shallow for a drop; use a seated release")
        if not -.004 <= lo[2] - spec.rim <= .025:
            raise PlacementError("drop height must be just above the observed rim")
        if np.quantile(np.linalg.norm(p[:, :2] - spec.point[:2], axis=1), .98) + .006 > spec.drop_radius:
            raise PlacementError("payload footprint exceeds the observed clear drop column")
        return
    if spec.mode == "shallow_drop" and not after_release:
        origin, u, v, hu, hv = spec.bounds
        spans, margins = [], []
        profile = p
        if spec.guided:
            # Only material below the lip enters the slot. A protruding upper edge need not fit its projection.
            height = max(.018, spec.rim-spec.floor[2]+.004) if spec.rim is not None else max(.020,.3*(hi[2]-lo[2]))
            section = p[p[:,2] <= lo[2]+height]
            if len(section)>=12:
                profile = section
            if spec.floor_polygon:
                from scipy.spatial import ConvexHull
                planes=ConvexHull(np.asarray(spec.floor_polygon)).equations
                mass=np.median(p[:,:2],axis=0)
                if np.max(planes[:,:2]@mass+planes[:,2])>.004:
                    raise PlacementError("payload centre is outside the observed floor polygon")
        for axis, half in ((u, hu), (v, hv)):
            delta = (profile[:, :2] - np.asarray(origin)[:2]) @ np.asarray(axis)[:2]
            margins.append(half - np.quantile(np.abs(delta), .98))
            spans.append(float(np.ptp(np.quantile(delta, [.02, .98]))))
            if margins[-1] < (-.003 if spec.guided else .002):
                raise PlacementError("payload footprint does not fit the observed shallow opening")
        width = min(spans)
        if (spec.closing_ceiling_z is not None and spec.floor[2] + (hi[2] - lo[2]) > spec.closing_ceiling_z - .003
                and not _settling_sweep(spec, p)):
            raise PlacementError("level the held payload to fit beneath the observed enclosure when the support closes")
        maximum = _shallow_release_ceiling(spec, margins, width, hi[2] - lo[2])
        lower = -.015 if spec.guided else .022
        if spec.guided and spec.rim is not None and min(margins) >= 0.:
            # Once the lower edge has entered the opening the walls guide settling.
            maximum = max(maximum, min(.145, spec.rim - spec.floor[2] - .006))
        if not lower <= lo[2] - spec.floor[2] <= maximum:
            raise PlacementError("release height exceeds the band allowed by the observed footprint and support")
        return
    if not -.025 <= lo[2] - spec.floor[2] <= (.028 if not after_release else .021):
        raise PlacementError("payload is not near the selected floor/support")
    if spec.bounds:
        origin, u, v, hu, hv = spec.bounds
        resting=p
        if spec.guided and spec.mode in ("contained","shallow_drop"):
            cut=spec.rim+.004 if spec.rim is not None else lo[2]+max(.020,.3*(hi[2]-lo[2]))
            inside=p[p[:,2]<=cut]
            if len(inside)>=12:
                resting=inside
        for axis, half in ((u, hu), (v, hv)):
            if np.quantile(np.abs((resting - origin) @ axis), .98) > half + .004:
                raise PlacementError("payload lies outside the selected support opening")
    if spec.mode == "surface" and np.linalg.norm(center[:2] - spec.point[:2]) > spec.radius:
        raise PlacementError("payload is not over the selected landing area")
    if spec.closing_ceiling_z is not None and hi[2] > spec.closing_ceiling_z - .002:
        raise PlacementError("the settled payload extends into the observed enclosure's closing path")
    if not spec.guided and spec.closing_ceiling_z is None and spec.rim is not None and hi[2] > spec.rim + .004:
        raise PlacementError("payload must sit below the observed rim")
    if spec.mouth:
        origin, outward, width_axis, width, height, depth = spec.mouth
        d = p - origin
        inward = -d @ outward
        a, b = np.quantile(inward, [.02, .98])
        if spec.mouth_staging:
            base = p[p[:,2]<=lo[2]+max(.014,.22*(hi[2]-lo[2]))]
            supported=(len(base)>=8 and np.mean(-((base-origin)@outward)>=.001)>=.60
                       and np.median(inward)>=.010)
            if not supported:
                raise PlacementError("the load lacks enough measured floor support at the entrance")
        elif a<.003:
            raise PlacementError("payload is not fully inside the observed side opening")
        if b > depth + .006 or np.quantile(np.abs(d @ width_axis), .98) > width / 2:
            raise PlacementError("payload is not fully inside the observed side opening: exceeds its side or back wall")
        if hi[2] > spec.floor[2] + height:
            raise PlacementError("payload exceeds the observed opening height")


def check_shallow_column(spec, points, obstacles, *, trees=None):
    from scipy.spatial import cKDTree

    key = tuple(spec.floor)
    if trees is not None and key in trees:
        tree = trees[key]
    else:
        near = obstacles[np.linalg.norm(obstacles[:, :2] - spec.point[:2], axis=1) < .14]
        near = near[near[:, 2] >= spec.floor[2] + .008]
        if spec.guided and spec.bounds and len(near):
            origin,u,v,hu,hv=spec.bounds
            xy=near[:,:2]-np.asarray(origin)[:2]
            inner=(np.abs(xy@np.asarray(u)[:2]) < hu-.006)&(np.abs(xy@np.asarray(v)[:2]) < hv-.006)
            # The guide handles peripheral wall contact. Keep obstructions inside the landing area.
            near=near[inner]
        tree = cKDTree(near) if len(near) else None
        if trees is not None:
            trees[key] = tree
    if tree is None:
        return
    if spec.closing_ceiling_z is not None:
        height = np.ptp(np.quantile(points[:, 2], [.02, .98]))
        if spec.floor[2] + height > spec.closing_ceiling_z - .003:
            settling = _settling_sweep(spec, points)
            if not settling:
                raise PlacementError("no supported leveling path beneath the observed enclosure")
            for shape in settling:
                distances = tree.query(shape, distance_upper_bound=.004)[0]
                if np.count_nonzero(distances < .004) >= max(2, int(np.ceil(.02 * len(shape)))):
                    raise PlacementError("observed obstruction while the payload settles level")
    probe = points[::max(1, len(points) // 350)]
    fall = float(np.quantile(points[:, 2], .02) - spec.floor[2] - .008)
    offsets = np.arange(0., max(0., fall), .007)
    if not len(offsets):
        return
    swept = probe[None, :, :] - offsets[:, None, None] * np.array([0., 0., 1.])
    threshold = .004
    clearance, _ = tree.query(swept, distance_upper_bound=threshold)
    below = (clearance < threshold).sum(axis=1)
    rank = .025 * (len(probe) - 1)
    upper_rank = int(np.ceil(rank))
    blocked = (below > upper_rank).any()
    # Only a percentile interpolated across the cutoff needs the actual
    # distance of a neighbor farther than the cutoff.
    if not blocked and rank != upper_rank:
        borderline = below == upper_rank
        if borderline.any():
            exact, _ = tree.query(swept[borderline])
            blocked = np.any(np.quantile(exact, .025, axis=1) < threshold)
    if blocked:
        raise PlacementError("observed obstruction in the shallow landing column")


def shallow_corrections(spec, points, obstacles, *, trees=None):
    """Find short shifts to a legal hover while preserving the current grasp."""
    if points is None or len(points) < 20 or not np.isfinite(points).all():
        return
    origin, u, v, hu, hv = spec.bounds
    center = np.asarray(origin)[:2]
    axes = np.asarray([u, v])[:, :2]
    coordinates = (points[:, :2] - center) @ axes.T
    low, high = np.quantile(coordinates, [.02, .98], axis=0)
    width = float((high - low).min())
    bottom, top = np.quantile(points[:, 2], [.02, .98])
    half = np.asarray([hu, hv])
    low, high = -half - low + .006, half - high - .006
    if np.any(low > high):
        return
    nearest = np.clip(np.zeros(2), low, high)
    middle = (low + high) / 2
    center_of_payload = np.median(points[:, :2], axis=0)
    candidates = [nearest @ axes, ((nearest + middle) / 2) @ axes, middle @ axes]
    for site in shallow_sites(spec, points, obstacles, n=3, preferred_xy=center_of_payload):
        candidates.append(np.asarray(site)[:2] - center_of_payload)
    tried = []
    if trees is None:
        trees = {}
    for offset in candidates:
        distance = np.linalg.norm(offset)
        if distance > min(.085, 1.15 * min(hu, hv)):
            continue
        if any(np.linalg.norm(offset - old) < .004 for old in tried):
            continue
        tried.append(offset)
        local = coordinates + offset @ axes.T
        margins = half - np.quantile(np.abs(local), .98, axis=0)
        ceiling = _shallow_release_ceiling(spec, margins, width, top - bottom)
        height = bottom - spec.floor[2]
        vertical = 0. if .022 <= height <= ceiling else np.clip(height, .026, ceiling - .005) - height
        shift = np.r_[offset, vertical]
        if abs(vertical) > .055 or np.linalg.norm(shift) < .003:
            continue
        moved = points + shift
        try:
            check_pose(spec, moved)
            check_shallow_column(spec, moved, obstacles, trees=trees)
        except PlacementError:
            continue
        yield shift


def shallow_correction_routes(spec, points, obstacles, wrist):
    """Try reaching a nearby legal release pose from several approach directions."""
    if points is None or len(points) < 20 or not np.isfinite(points).all():
        return
    center = np.median(points, axis=0)
    inverse = G.inv(wrist)
    families = []
    trees = {}
    for yaw in (0., .32, -.32, .57, -.57):
        rotated_wrist = G.rotate_about(wrist, center, [0., 0., 1.], yaw)
        rotated = G.transform(rotated_wrist @ inverse, points)
        routes = []
        for shift in shallow_corrections(spec, rotated, obstacles, trees=trees):
            target = G.shift(rotated_wrist, *shift)
            routes.append((target,))
            lateral = G.shift(rotated_wrist, *np.r_[shift[:2], 0.])
            if abs(shift[2]) > .006:
                routes.append((lateral, target))
            if abs(shift[2]) > .006 and np.linalg.norm(shift[:2]) > .006:
                routes.append((G.shift(wrist, dz=shift[2]), target))
        families.append(routes)
    for rank in zip_longest(*families):
        yield from (route for route in rank if route is not None)


def shallow_obstacles(harness, entity, *, fresh=False):
    points = harness.model.static_points(exclude=[entity])
    if fresh and len(points):
        # Require independent depth evidence to clear a stale surface.
        points = points[~harness.seen_free(points, margin=.012, min_views=2)]
    return points


def shallow_sites(spec, points, obstacles, n=4, preferred_xy=None):
    """Rank exposed landing sites by clearance to observed obstacles and tray edges."""
    from scipy.spatial import cKDTree

    origin, u, v, hu, hv = spec.bounds
    center = np.asarray(origin)[:2]
    axes = np.asarray([u, v])[:, :2]
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    payload = (points[:, :2] - np.median(points[:, :2], axis=0)) @ axes.T
    lo, hi = np.quantile(payload, [.03, .97], axis=0)
    half = np.asarray([hu, hv])
    inner_low, inner_high = -half - lo + .004, half - hi - .004
    if np.any(inner_low > inner_high):
        return [spec.floor]
    lattice = np.meshgrid(*(np.linspace(a, b, min(11, max(2, int((b - a) / .009) + 1)))
                            for a, b in zip(inner_low, inner_high)))
    sites = np.column_stack([a.ravel() for a in lattice])
    requested = (spec.point[:2] - center) @ axes.T
    preferred = requested if preferred_xy is None else (np.asarray(preferred_xy) - center) @ axes.T
    sites = np.concatenate([sites, requested[None, :], preferred[None, :]], axis=0)
    wall_clear = np.min(np.minimum(sites - inner_low, inner_high - sites), axis=1)
    height = np.quantile(points[:, 2], [.02, .98])
    near = obstacles[(obstacles[:, 2] > spec.floor[2] + .011)
                     & (obstacles[:, 2] < spec.floor[2] + height[1] - height[0] + .092)]
    obstacle_clear = np.full(len(sites), .1)
    if len(near):
        tree = cKDTree((near[:, :2] - center) @ axes.T)
        outline = payload[::max(1, len(payload) // 80)]
        for i, site in enumerate(sites):
            d, _ = tree.query(outline + site)
            obstacle_clear[i] = np.quantile(d, .07)
    score = np.minimum(obstacle_clear, .055) + .35 * wall_clear
    score -= .085 * (obstacle_clear < .009)
    score -= .16 * np.linalg.norm(sites - preferred, axis=1)
    chosen = []
    for i in np.argsort(-score):
        location = center + sites[i] @ axes
        if not any(np.linalg.norm(location - np.asarray(old)[:2]) < .018 for old in chosen):
            chosen.append((float(location[0]), float(location[1]), spec.floor[2]))
        if len(chosen) >= n:
            break
    return chosen


def depth_hits(harness, points, cams=()):
    """Require actual depth on the predicted surface; model fusion alone can preserve a ghost."""
    p = np.asarray(points)[::max(1, len(points) // 600)]
    seen = np.zeros(len(p), bool)
    for cam in (cams or harness.fixed_cams):
        cap = harness.last_caps.get(cam)
        if cap is None:
            continue
        u, v, z = harness.project(cap, p)
        u, v = np.rint(u).astype(int), np.rint(v).astype(int)
        h, w = cap["depth"].shape
        inside = np.flatnonzero((z > .03) & (u >= 0) & (u < w) & (v >= 0) & (v < h))
        measured = cap["depth"][v[inside], u[inside]]
        seen[inside] |= (measured > 0) & (np.abs(measured - z[inside]) <= .010)
    return int(seen.sum()) >= max(18, int(.22 * len(p)))
