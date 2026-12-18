"""What the frames already taken show: where space has been seen empty, how far a surface reaches,
where world points fall in a frame. The functions take the harness that holds the frames."""
from __future__ import annotations

import numpy as np
from rsr.state.world import sensor_bias
import time
from rsr.base.errors import Stop


def _independent_depth_views(harness):
    now = time.monotonic()
    recent = [cap for cap in reversed(getattr(harness, "wrist_free_views", []))
              if now - cap["captured_at"] <= 30.]
    independent, origins = [], []
    for cap in [*harness.last_caps.values(), *recent]:
        if "cam2world" in cap:
            origin = cap["cam2world"][:3, 3]
            if any(np.linalg.norm(origin - p) < .045 for p in origins):
                continue
            origins.append(origin)
        independent.append(cap)
    return independent


def observed_surface_bound(harness, points):
    """Verify a surface location in two distinct views of the same scene."""
    best = np.full(len(points), np.inf)
    second = best.copy()
    offsets = np.arange(-1, 2)
    for cap in _independent_depth_views(harness):
        u, v, z = harness.project(cap, points)
        row, col = np.rint(v).astype(int), np.rint(u).astype(int)
        depth = cap["depth"]
        height, width = depth.shape
        valid = (z > .03) & (row >= 1) & (row < height - 1) & (col >= 1) & (col < width - 1)
        for tick, location in harness.touch_events:
            if tick > cap.get("observed_tick", 0):
                valid &= np.linalg.norm(points - location, axis=1) > .25
        rows = row[valid, None, None] + offsets[None, :, None]
        cols = col[valid, None, None] + offsets[None, None, :]
        measured = depth[rows, cols]
        low, high = measured.min(axis=(1, 2)), measured.max(axis=(1, 2))
        residual = np.maximum(np.abs(low - z[valid]), np.abs(high - z[valid]))
        bound = residual + np.maximum(.0013, sensor_bias(z[valid]))
        valid_patch = (low > 0.) & (high - low <= .007) & (residual <= .005)
        by_view = np.full(len(points), np.inf)
        by_view[valid] = np.where(valid_patch, bound, np.inf)
        second = np.minimum(second, np.maximum(best, by_view))
        best = np.minimum(best, by_view)
    if not np.isfinite(second).all() or not len(second):
        return None
    return float(second.max())


def seen_free(harness, pts, margin=0.006, behind=0.0, min_views=1, *, neighborhood=False):
    """True when enough camera views put a point in measured free space.
    Points behind every surface seen so far are unknown, and unknown counts as occupied."""
    pts = np.asarray(pts, dtype=float)
    votes = np.zeros(len(pts), dtype=np.int16)
    views = harness.last_caps.values() if min_views == 1 else _independent_depth_views(harness)
    for cap in views:
        u, v, z = harness.project(cap, pts)
        Hh, Ww = cap["depth"].shape
        ui, vi = np.round(u).astype(int), np.round(v).astype(int)
        pad = int(neighborhood)
        ok = (z > 0.03) & (ui >= pad) & (ui < Ww - pad) & (vi >= pad) & (vi < Hh - pad)
        observed_tick = cap.get("observed_tick", 0) if min_views > 1 else cap.get("tick", 0)
        for t, p in harness.touch_events:          # a frame older than a touch says nothing about the space around it
            if t > observed_tick:
                ok &= np.linalg.norm(pts - p, axis=1) > 0.25
        d = np.zeros(len(pts))
        if neighborhood:
            pixel_u, pixel_v = ui[ok], vi[ok]
            # Near a depth boundary, one pixel can miss an obstacle.
            # Use the closest measurement in the entire projected patch.
            depth = cap["depth"]
            offsets = np.arange(-1, 2)
            rows = pixel_v[:, None, None] + offsets[None, :, None]
            columns = pixel_u[:, None, None] + offsets[None, None, :]
            d[ok] = depth[rows, columns].min(axis=(1, 2))
        else:
            d[ok] = cap["depth"][vi[ok], ui[ok]]
        free = ok & (d > 0) & (z < d - margin)
        if behind > 0:
            # just behind a seen surface (within `behind` metres along the line of sight): the thin shadow of a
            # small object lying or standing there, not the inside of something
            free |= ok & (d > 0) & (z >= d - margin) & (z < d + behind)
        votes += free
    return votes >= min_views


def _cavity_depth(harness, pts, outward=None, plane_point=None, *, latest=False):
    free = np.zeros(len(pts), dtype=bool)
    surface = free.copy()
    caps=list(harness.cavity_wrist_caps)
    if latest:
        caps.extend(cap for cap in harness.last_caps.values() if cap.get("observed_tick")==harness.tick)
    for cap in caps:
        if outward is not None and (cap["cam2world"][:3, 3] - plane_point) @ outward < .035:
            continue
        u, v, z = harness.project(cap, pts)
        ui, vi = np.round(u).astype(int), np.round(v).astype(int)
        h, w = cap["depth"].shape
        ok = (z > .03) & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
        i = np.flatnonzero(ok)
        i = i[cap["valid"][vi[i], ui[i]]]
        depth = cap["depth"][vi[i], ui[i]]
        free[i] |= depth > z[i] + .006
        surface[i] |= abs(depth - z[i]) < .008
    return free, surface


def _observed_held_extent(harness, points, cams):
    """Carve a held-model point only when two current RGB-D rays see past it."""
    free = np.zeros(len(points), dtype=np.int16)
    for name in cams:
        cap = harness.last_caps.get(name)
        if cap is None or cap.get("tick") != harness.tick:
            continue
        u, v, z = harness.project(cap, points)
        u, v = np.rint(u).astype(int), np.rint(v).astype(int)
        h, w = cap["depth"].shape
        inside = np.flatnonzero((z > .03) & (u > 0) & (u < w-1) & (v > 0) & (v < h-1))
        measured = cap["depth"][v[inside],u[inside]]
        free[inside] += (measured > z[inside] + .012)
    dropped = free >= 2
    count = int(dropped.sum())
    return ~dropped if 10 <= count <= .35 * len(points) else np.ones(len(points), dtype=bool)


def project(harness, cap, pts):
    W2C = np.linalg.inv(cap["cam2world"])
    pc = np.asarray(pts) @ W2C[:3, :3].T + W2C[:3, 3]
    z = -pc[:, 2]
    K = cap["K"]
    u = K[0, 0] * pc[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
    v = K[1, 1] * (-pc[:, 1]) / np.maximum(z, 1e-6) + K[1, 2]
    return u, v, z


def observed_point(harness, camera, u, v):
    cap = harness.last_caps.get(camera)
    if cap is None or "xyz" not in cap:
        raise Stop("look with that camera before selecting a pixel")
    u, v = int(u), int(v)
    h, w = cap["valid"].shape
    if not (0 <= u < w and 0 <= v < h and cap["valid"][v, u]):
        raise Stop("select a visible non-robot depth pixel")
    return np.asarray(cap["xyz"][v, u]).copy()
