"""The collision scene of a program: what the arm must keep clear of, at which detail, and which
contacts a motion is allowed. The functions take the program context."""
from __future__ import annotations

from rsr.base import geom as G
import numpy as np


def entity_names(ctx, x):
    if x is None:
        return []
    if isinstance(x, (str, int)) or hasattr(x, "pts"):
        x = [x]
    return ["table" if v == "table" else ctx.H.model.get(v).name for v in x]


def opening_geometry(ctx, points):
    if ctx.fine_region is None or ctx.fine_model_version != ctx.H.model.version:
        return points
    center = np.asarray(ctx.fine_region)
    local = np.flatnonzero((np.linalg.norm(points[:, :2] - center[:2], axis=1) < .155)
                           & (points[:, 2] > center[2] - .008) & (points[:, 2] < center[2] + .19))
    if not len(local):
        return points
    free = ctx.H.seen_free(points[local], margin=.008, min_views=2, neighborhood=True)
    if not free.any():
        return points
    keep = np.ones(len(points), dtype=bool)
    keep[local[free]] = False
    return points[keep]


def contact_collision_points(ctx, exclude):
    result = {}
    for name, points in ctx.contact_remainders.items():
        if name in exclude and len(points):
            retained = ctx.opening_geometry(points)
            if len(retained):
                result[name] = retained
    return result


def collision_surface_pair(ctx, failure):
    """Find the measured surface near a rejected link configuration."""
    collision = failure.get("collision")
    if (collision is None or collision[0] != "env" or ctx.env_clouds is None
            or collision[2] not in ("scene_pcd", "scene_pcd_detail")):
        return None
    twin = ctx.H.twin
    link = collision[1]
    if link not in twin.link_pts:
        return None
    coarse, detail = ctx.env_clouds
    cloud = detail if collision[2] == "scene_pcd_detail" else coarse
    if cloud is None or not len(cloud):
        return None
    from scipy.spatial import cKDTree

    geometry = G.transform(twin.fk_all(failure["collision_q"])[link], twin.link_pts[link])
    distance, nearest = cKDTree(cloud).query(geometry)
    index = int(distance.argmin())
    if distance[index] > .013:
        return None
    return geometry[index].copy(), cloud[nearest[index]].copy()


def scene_trees(ctx, exclude=()):
    trees = ctx.H.model.trees(exclude=exclude)
    retained = ctx.contact_collision_points(exclude)
    if not retained and (ctx.fine_region is None or ctx.fine_model_version != ctx.H.model.version):
        return trees
    from scipy.spatial import cKDTree

    result = {}
    for name, tree in trees.items():
        raw = tree.data
        points = raw if name == "table" else ctx.opening_geometry(raw)
        if len(points):
            result[name] = tree if points is raw else cKDTree(points)
    result.update({name: cKDTree(points) for name, points in retained.items()})
    return result


def set_scene(ctx, exclude):
    m = ctx.H.model
    fine_region = ctx.fine_region if ctx.fine_model_version == m.version else None
    key = (m.version, tuple(sorted(exclude)), ctx.mode, fine_region)
    if key == ctx.env_key:
        return
    pts = ctx.opening_geometry(m.static_points(exclude=exclude))
    retained = ctx.contact_collision_points(exclude)
    if retained:
        pts = np.concatenate([pts, *retained.values()])
    tb = m.table_points(0.02)
    tb[:, 2] -= 0.012
    allp = np.concatenate([pts, tb]) if len(pts) else tb
    if len(allp) > 15000:
        allp = allp[:: len(allp) // 15000 + 1]
    detail = None
    if fine_region is not None:
        center = np.asarray(fine_region)
        region = (
            (np.linalg.norm(allp[:, :2] - center[:2], axis=1) < .155)
            & (allp[:, 2] > center[2] - .008)
            & (allp[:, 2] < center[2] + .19)
        )
        detail, allp = allp[region], allp[~region]
    ctx.H.twin.set_env(allp.astype(np.float64), detail=detail)
    ctx.env_clouds = (allp, detail)
    ctx.env_key = key


def use_detailed_opening(ctx, target):
    # Keep the usual conservative grid outside the observed aperture.
    views = []
    for cap in ctx.H.last_caps.values():
        if "xyz" not in cap:
            continue
        p = cap["xyz"][cap["valid"]]
        patch = (
            (np.linalg.norm(p[:, :2] - target.point[:2], axis=1) < .14)
            & (p[:, 2] > target.floor[2] - .008)
            & (p[:, 2] < target.floor[2] + .14)
        )
        if patch.sum() >= 70:
            views.append(cap)
    ctx.fine_model_version = ctx.H.model.version
    ctx.fine_region = target.floor if len(views) >= 2 else None
    ctx.observed_sigmas = {}
    if ctx.fine_region is None:
        return
    for entity in getattr(ctx.H.model, "entities", {}).values():
        if entity.missing or entity.held_by is not None:
            continue
        local = entity.pts[np.linalg.norm(entity.pts[:, :2] - target.point[:2], axis=1) < .14]
        if len(local) < 50:
            continue
        local = local[::max(1, len(local) // 500)]
        agreement = []
        for cap in views:
            u, v, z = ctx.H.project(cap, local)
            u, v = np.rint(u).astype(int), np.rint(v).astype(int)
            h, w = cap["depth"].shape
            inside = (z > .03) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            depths = cap["depth"][v[inside],u[inside]]
            residual = np.abs(depths - z[inside])
            inliers = residual[(depths > 0) & (residual <= .010)]
            if len(inliers) >= max(28, int(.25 * len(local))):
                agreement.append(float(np.quantile(inliers, .75)))
        if len(agreement) >= 2:
            ctx.observed_sigmas[entity.name] = .0013 + max(agreement)
