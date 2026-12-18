"""Parametric features fitted to an entity's points.

Constraints in manipulation are between features (two walls of a slot, the hole of a
handle and a peg), so we fit features, not whole objects. Every fit reports its RMS
residual so that the model can carry an honest uncertainty.
"""
from __future__ import annotations

import numpy as np

from ..base import geom as G


def _r(v, n=4):
    return [round(float(x), n) for x in np.asarray(v).ravel()]


def obb(pts):
    """Upright bounding box: z is up, yaw from the minimum-area rectangle of the footprint."""
    import cv2
    xy = pts[:, :2].astype(np.float32)
    (cx, cy), (w, h), ang = cv2.minAreaRect(xy)
    yaw = np.radians(ang)
    if w < h:
        w, h = h, w
        yaw += np.pi / 2
    zmin, zmax = float(pts[:, 2].min()), float(pts[:, 2].max())
    return {"center": _r([cx, cy, (zmin + zmax) / 2]), "long_axis": _r([np.cos(yaw), np.sin(yaw), 0]),
            "size": _r([w, h, zmax - zmin]), "yaw_deg": round(float(np.degrees(yaw)), 1),
            "z_range": _r([zmin, zmax]), "top_center": _r([cx, cy, zmax]), "bottom_center": _r([cx, cy, zmin])}


def box_fit(pts, ob, thr=0.004):
    """How much of the point set lies on the faces of its upright bounding box (a box-like thing: ~1)."""
    c, la = np.array(ob["center"]), np.array(ob["long_axis"])
    sa = np.cross([0, 0, 1.0], la)
    L, S, Hh = ob["size"]
    d = pts - c
    a, b, z = np.abs(d @ la), np.abs(d @ sa), d[:, 2]
    on = (np.abs(a - L / 2) < thr) | (np.abs(b - S / 2) < thr) | (np.abs(z - Hh / 2) < thr)
    return float(on.mean())


def cavity(pts, floor, min_depth=0.025):
    """An open container seen from above: a floor with walls standing around it. Returns the floor, the
    clear opening and the rim height, or None."""
    c = np.array(floor["center"])
    e1, e2 = np.array(floor["u_dir"]), np.array(floor["v_dir"])
    hu, hv = floor["extent_u"] / 2, floor["extent_v"] / 2
    if min(hu, hv) < 0.02:
        return None
    d = pts - c
    a, b, z = d @ e1, d @ e2, d[:, 2]
    up = z > 0.012
    ring = up & (np.abs(a) < hu + 0.04) & (np.abs(b) < hv + 0.04) & ((np.abs(a) > hu - 0.015) | (np.abs(b) > hv - 0.015))
    if ring.sum() < 40:
        return None
    ang = np.arctan2(b[ring] / max(hv, 1e-6), a[ring] / max(hu, 1e-6))
    cover = len(np.unique(np.floor(ang / (np.pi / 8)))) / 16
    sides = [(a[ring] > hu - 0.015), (a[ring] < -hu + 0.015), (b[ring] > hv - 0.015), (b[ring] < -hv + 0.015)]
    tops = [float(np.percentile(z[ring][m], 90)) for m in sides if m.sum() >= 8]
    if cover < 0.5 or len(tops) < 3:
        return None
    rim = float(min(tops))       # the mouth is as low as its lowest wall (a drawer under a cabinet body, a tray)
    if rim < min_depth:
        return None
    # things lying inside (above the floor, away from the walls)
    inside = up & (np.abs(a) < hu - 0.02) & (np.abs(b) < hv - 0.02) & (z < rim)
    # where something can be lowered in from above: spots on the floor with nothing over them (a handle
    # across the opening, things already inside and the walls all block), widest first
    from scipy import ndimage
    cell = 0.006
    na, nb = max(2, int(2 * hu / cell)), max(2, int(2 * hv / cell))
    occ = np.zeros((na, nb), bool)
    blk = up & (np.abs(a) < hu + 0.01) & (np.abs(b) < hv + 0.01)
    ia = np.clip(((a[blk] + hu) / cell).astype(int), 0, na - 1)
    ib = np.clip(((b[blk] + hv) / cell).astype(int), 0, nb - 1)
    occ[ia, ib] = True
    occ[0, :] = occ[-1, :] = occ[:, 0] = occ[:, -1] = True
    dist = ndimage.distance_transform_edt(~occ) * cell
    spots = []
    for _ in range(3):
        k = np.unravel_index(int(np.argmax(dist)), dist.shape)
        rad = float(dist[k])
        if rad < 0.015:
            break
        ctr = c + e1 * ((k[0] + 0.5) * cell - hu) + e2 * ((k[1] + 0.5) * cell - hv)
        spots.append({"center": _r(ctr), "clear_radius": round(rad, 4)})
        aa, bb = np.ogrid[:na, :nb]
        dist[(aa - k[0]) ** 2 + (bb - k[1]) ** 2 < (1.6 * rad / cell) ** 2] = 0
    return {"floor_center": _r(c), "up": [0.0, 0.0, 1.0], "u_dir": _r(e1), "v_dir": _r(e2),
            "inner_u": round(float(2 * hu), 4), "inner_v": round(float(2 * hv), 4), "depth": round(rim, 4),
            "rim_z": round(float(c[2] + rim), 4), "walls_seen": f"{len(tops)}/4",
            "open_top_center": _r(c + np.array([0, 0, rim])), "content_points": int(inside.sum()),
            "drop_spots": spots}


def color_names(cols):
    """A colour word for every point (vectorised version of the entity's dominant-colour rule)."""
    c = np.asarray(cols, dtype=float) / 255.0
    mx, mn = c.max(1), c.min(1)
    v, d = mx, mx - mn
    sat = np.where(mx > 1e-6, d / np.maximum(mx, 1e-6), 0)
    h = np.zeros(len(c))
    m = d > 1e-6
    r, g, b = c[:, 0], c[:, 1], c[:, 2]
    i = m & (mx == r); h[i] = ((g - b)[i] / d[i]) % 6
    i = m & (mx == g) & (mx != r); h[i] = (b - r)[i] / d[i] + 2
    i = m & (mx == b) & (mx != r) & (mx != g); h[i] = (r - g)[i] / d[i] + 4
    h *= 60
    out = np.full(len(c), "grey", dtype=object)
    out[(sat < 0.18) & (v < 0.25)] = "black"
    out[(sat < 0.18) & (v > 0.8)] = "white"
    col = sat >= 0.18
    out[col & (v < 0.2)] = "black"
    ok = col & (v >= 0.2)
    for lo, hi, nm in ((0, 15, "red"), (15, 40, "orange"), (40, 70, "yellow"), (70, 165, "green"), (165, 200, "cyan"),
                       (200, 260, "blue"), (260, 300, "purple"), (300, 340, "pink"), (340, 361, "red")):
        out[ok & (h >= lo) & (h < hi)] = nm
    out[ok & (h >= 15) & (h < 40) & (v <= 0.55)] = "brown"
    return out


def color_parts(pts, cols, min_points=60):
    """Parts of an object that differ in colour from its bulk (a handle, a lid, a knob, a label)."""
    import open3d as o3d
    names = color_names(cols)
    uniq, cnt = np.unique(names, return_counts=True)
    main = uniq[np.argmax(cnt)]
    out = []
    for nm, n in zip(uniq, cnt):
        if nm == main or n < min_points or n < 0.02 * len(pts):
            continue
        Q0 = pts[names == nm]
        lab = np.array(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Q0.astype(np.float64))).cluster_dbscan(eps=0.015, min_points=8))
        for k in range(lab.max() + 1):
            Q = Q0[lab == k]
            if len(Q) < min_points:
                continue
            q0 = Q.mean(0)
            _, sv, vt = np.linalg.svd(Q - q0, full_matrices=False)
            t = (Q - q0) @ vt[0]
            top = Q[Q[:, 2] > Q[:, 2].max() - 0.008]
            out.append({"color": nm, "center": _r(q0), "size_xyz": _r(Q.max(0) - Q.min(0)), "long_dir": _r(vt[0]),
                        "length": round(float(np.ptp(t)), 4), "top_center": _r(top.mean(0)),
                        "p0": _r(q0 + vt[0] * t.min()), "p1": _r(q0 + vt[0] * t.max()), "points": int(len(Q))})
    out.sort(key=lambda d: -d["points"])
    return out[:4]


def _circle_3pt(p):
    (x1, y1), (x2, y2), (x3, y3) = p
    a = np.array([[x2 - x1, y2 - y1], [x3 - x1, y3 - y1]]) * 2
    b = np.array([x2 ** 2 - x1 ** 2 + y2 ** 2 - y1 ** 2, x3 ** 2 - x1 ** 2 + y3 ** 2 - y1 ** 2])
    if abs(np.linalg.det(a)) < 1e-10:
        return None
    c = np.linalg.solve(a, b)
    return c, float(np.hypot(*(c - np.array([x1, y1]))))


def _circle_lsq(xy):
    A = np.c_[2 * xy, np.ones(len(xy))]
    b = (xy ** 2).sum(1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = sol[:2]
    return c, float(np.sqrt(max(sol[2] + c @ c, 1e-12)))


def cylinder(pts, axis=None, r_range=(0.004, 0.15), thr=0.003, iters=300, seed=0):
    """Fit a cylinder whose axis direction is given (default: world z). Returns None if poor."""
    rng = np.random.default_rng(seed)
    a = np.array([0, 0, 1.0]) if axis is None else G.unit(axis)
    ref = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
    u = G.unit(np.cross(a, ref))
    v = np.cross(a, u)
    xy = np.c_[pts @ u, pts @ v]
    h = pts @ a
    if len(xy) < 30:
        return None
    best = None
    for _ in range(iters):
        s = xy[rng.choice(len(xy), 3, replace=False)]
        res = _circle_3pt(s)
        if res is None:
            continue
        c, r = res
        if not (r_range[0] <= r <= r_range[1]):
            continue
        inl = np.abs(np.hypot(*(xy - c).T) - r) < thr
        if best is None or inl.sum() > best[0]:
            best = (int(inl.sum()), inl)
    if best is None or best[0] < 25:
        return None
    inl = best[1]
    c, r = _circle_lsq(xy[inl])
    d = np.hypot(*(xy - c).T)
    inl = np.abs(d - r) < thr
    if inl.sum() < 25:
        return None
    rmse = float(np.sqrt(np.mean((d[inl] - r) ** 2)))
    h0, h1 = float(np.percentile(h[inl], 1)), float(np.percentile(h[inl], 99))
    ang = np.arctan2(*(xy[inl] - c).T[::-1])
    cover = float(len(np.unique(np.floor(ang / (np.pi / 12)))) / 24)
    base = c[0] * u + c[1] * v
    return {"axis_dir": _r(a), "p0": _r(base + a * h0), "p1": _r(base + a * h1), "radius": round(r, 4),
            "length": round(h1 - h0, 4), "inlier_ratio": round(float(inl.mean()), 3),
            "angular_coverage": round(cover, 2), "rmse": round(rmse, 5), "_inl": inl, "_center2d": c,
            "_uv": (u, v)}


def planes(pts, max_planes=4, thr=0.003, min_ratio=0.08):
    import open3d as o3d
    out = []
    rest = np.asarray(pts, dtype=np.float64)
    ids = np.arange(len(rest))
    n0 = len(rest)
    for _ in range(max_planes):
        if len(rest) < max(60, min_ratio * n0):
            break
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(rest))
        model, inl = pcd.segment_plane(distance_threshold=thr, ransac_n=3, num_iterations=400)
        if len(inl) < max(60, min_ratio * n0):
            break
        P = rest[inl]
        n = G.unit(model[:3])
        c = P.mean(0)
        # in-plane extents
        ref = np.array([0, 0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0, 0])
        e1 = G.unit(np.cross(n, ref))
        e2 = np.cross(n, e1)
        a, b = (P - c) @ e1, (P - c) @ e2
        rmse = float(np.sqrt(np.mean(((P - c) @ n) ** 2)))
        out.append({"normal": _r(n), "center": _r(c + e1 * (a.min() + a.max()) / 2 + e2 * (b.min() + b.max()) / 2),
                    "u_dir": _r(e1), "v_dir": _r(e2), "extent_u": round(float(a.max() - a.min()), 4),
                    "extent_v": round(float(b.max() - b.min()), 4), "points": int(len(inl)),
                    "ratio": round(len(inl) / n0, 3), "rmse": round(rmse, 5), "_idx": ids[inl]})
        mask = np.ones(len(rest), bool)
        mask[inl] = False
        rest, ids = rest[mask], ids[mask]
    return out


def rods(pts, max_rods=4, radii=(0.009, 0.018), min_len=0.03, iters=300, seed=0):
    """Thin straight parts (pegs, posts, bars): lines whose points fill a narrow tube and have
    little else around them. `tip` is the free end when one end is attached to the rest."""
    rng = np.random.default_rng(seed)
    allp = np.asarray(pts, dtype=float)
    ids = np.arange(len(allp))
    rest = allp.copy()
    out = []
    for _ in range(max_rods):
        if len(rest) < 30:
            break
        best = None
        for radius in radii:
            for _ in range(iters):
                i, j = rng.choice(len(rest), 2, replace=False)
                d = rest[j] - rest[i]
                L = np.linalg.norm(d)
                if L < min_len:
                    continue
                d /= L
                w = rest - rest[i]
                t = w @ d
                perp = np.linalg.norm(w - np.outer(t, d), axis=1)
                inl = perp < radius
                if inl.sum() < 25:
                    continue
                ts = np.sort(t[inl])
                gaps = np.where(np.diff(ts) > 0.012)[0]
                starts, ends = np.r_[0, gaps + 1], np.r_[gaps, len(ts) - 1]
                k = int(np.argmax(ts[ends] - ts[starts]))
                t0, t1 = ts[starts[k]], ts[ends[k]]
                length = t1 - t0
                if length < min_len:
                    continue
                run = inl & (t >= t0) & (t <= t1)
                # isolation: a rod has few neighbours just outside its tube
                ring = (perp >= radius) & (perp < radius + 0.02) & (t >= t0) & (t <= t1)
                iso = 1.0 - min(1.0, ring.sum() / max(1, run.sum()))
                if iso < 0.55:
                    continue
                score = run.sum() * iso * min(1.0, length / 0.06)
                if best is None or score > best[0]:
                    best = (score, run)
        if best is None:
            break
        run = best[1]
        P = rest[run]
        c = P.mean(0)
        _, sv, vt = np.linalg.svd(P - c, full_matrices=False)
        d = vt[0]
        t = (P - c) @ d
        perp = np.linalg.norm((P - c) - np.outer(t, d), axis=1)
        linearity = float(1 - sv[1] / max(sv[0], 1e-9))
        p0, p1 = c + d * t.min(), c + d * t.max()
        others = rest[~run]
        tip = None
        if len(others):
            n0 = int((np.linalg.norm(others - p0, axis=1) < 0.03).sum())
            n1 = int((np.linalg.norm(others - p1, axis=1) < 0.03).sum())
            if n0 > 5 * max(1, n1):
                tip = p1
            elif n1 > 5 * max(1, n0):
                tip, p0, p1, d = p0, p1, p0, -d
        if linearity > 0.8:
            out.append({"p0": _r(p0), "p1": _r(p1), "dir": _r(d), "length": round(float(np.ptp(t)), 4),
                        "radius": round(float(np.percentile(perp, 85)), 4), "points": int(run.sum()),
                        "tilt_from_vertical_deg": round(float(np.degrees(np.arccos(abs(d[2])))), 1),
                        "tip": None if tip is None else _r(tip), "rmse": round(float(np.sqrt(np.mean(perp ** 2))), 5),
                        "_idx": ids[run]})
        rest, ids = rest[~run], ids[~run]
    return out


def protrusions(pts, cyl, margin=0.006):
    """Parts sticking out of a fitted cylinder (handles, spouts). For a loop handle, `hole_center`
    and `hole_axis` describe the opening a peg can pass through."""
    import open3d as o3d
    a = np.array(cyl["axis_dir"])
    p0, p1 = np.array(cyl["p0"]), np.array(cyl["p1"])
    w = pts - p0
    t = w @ a
    radial = w - np.outer(t, a)
    d = np.linalg.norm(radial, axis=1)
    out_mask = (d > cyl["radius"] + margin) & (t > -0.01) & (t < cyl["length"] + 0.01)
    P = pts[out_mask]
    if len(P) < 15:
        return []
    labels = np.array(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P.astype(np.float64))).cluster_dbscan(eps=0.012, min_points=6))
    res = []
    for lab in range(labels.max() + 1):
        Q = P[labels == lab]
        if len(Q) < 15:
            continue
        wq = Q - p0
        tq = wq @ a
        rq = wq - np.outer(tq, a)
        dq = np.linalg.norm(rq, axis=1)
        direction = G.unit(rq.mean(0))
        d_max = float(np.percentile(rq @ direction, 97))
        t_mid = float((np.percentile(tq, 3) + np.percentile(tq, 97)) / 2)
        span = float(np.percentile(tq, 97) - np.percentile(tq, 3))
        hole_c = p0 + a * t_mid + direction * (cyl["radius"] + d_max) / 2
        cq = Q.mean(0)
        _, sv, vt = np.linalg.svd(Q - cq, full_matrices=False)
        pd = vt[0]
        tq2 = (Q - cq) @ pd
        e0, e1 = cq + pd * np.percentile(tq2, 1), cq + pd * np.percentile(tq2, 99)
        dist0 = np.linalg.norm(np.cross(e0 - p0, a))
        dist1 = np.linalg.norm(np.cross(e1 - p0, a))
        root, tip = (e0, e1) if dist0 < dist1 else (e1, e0)
        linearity = float(1 - sv[1] / max(sv[0], 1e-9))
        res.append({"points": int(len(Q)), "direction": _r(direction), "reach": round(d_max - cyl["radius"], 4),
                    "linearity": round(linearity, 2), "root": _r(root), "tip": _r(tip), "bar_dir": _r(G.unit(tip - root)),
                    "bar_length": round(float(np.linalg.norm(tip - root)), 4),
                    "bar_radius": round(float(np.percentile(np.linalg.norm((Q - cq) - np.outer(tq2, pd), axis=1), 85)), 4),
                    "height_span": round(span, 4), "center": _r(Q.mean(0)), "hole_center": _r(hole_c),
                    "hole_axis": _r(G.unit(np.cross(a, direction))),
                    "hole_clear_radial": round(max(0.0, (d_max - cyl["radius"]) - 0.008), 4),
                    "hole_clear_axial": round(max(0.0, span - 0.012), 4)})
    res.sort(key=lambda r: -r["points"])
    return res


def _public(d):
    return {k: v for k, v in d.items() if not k.startswith("_")}


def bumps(pts, plane, lo=0.006, hi=0.09):
    """Things standing off a face (handles, knobs, buttons): clusters of points in front of a plane."""
    import open3d as o3d
    n, c = np.array(plane["normal"]), np.array(plane["center"])
    d = (pts - c) @ n
    m = (d > lo) & (d < hi)
    P = pts[m]
    if len(P) < 12:
        return []
    labels = np.array(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P.astype(np.float64))).cluster_dbscan(eps=0.012, min_points=6))
    e1, e2 = np.array(plane["u_dir"]), np.array(plane["v_dir"])
    out = []
    for lab in range(labels.max() + 1):
        Q = P[labels == lab]
        if len(Q) < 12:
            continue
        q0 = Q.mean(0)
        _, sv, vt = np.linalg.svd(Q - q0, full_matrices=False)
        long_dir = vt[0]
        t = (Q - q0) @ long_dir
        w = (Q - q0) - np.outer(t, long_dir)
        in_plane_w = w - np.outer(w @ n, n)
        out.append({"center": _r(q0), "standoff": round(float(np.median((Q - c) @ n)), 4),
                    "max_standoff": round(float(np.percentile((Q - c) @ n, 97)), 4),
                    "long_dir": _r(long_dir), "length": round(float(np.ptp(t)), 4),
                    "width": round(float(2 * np.percentile(np.linalg.norm(in_plane_w, axis=1), 90)), 4),
                    "p0": _r(q0 + long_dir * t.min()), "p1": _r(q0 + long_dir * t.max()),
                    "elongated": bool(sv[0] > 2.5 * max(sv[1], 1e-9)), "points": int(len(Q))})
    out.sort(key=lambda b: -b["points"])
    return out


def describe(pts, viewer=None, cols=None):
    """Features that explain this point set, fitted in order: base plate, cylinder (+ what sticks
    out of it), large faces (+ what stands off them), rods, remaining planes. Each part of the object
    is explained once. Plane normals point toward `viewer` (the side the robot sees)."""
    pts = np.asarray(pts, dtype=float)
    viewer = np.array([0.0, -0.45, 1.35]) if viewer is None else np.asarray(viewer, dtype=float)

    def face(pl):
        pl = dict(pl)
        nrm, c = np.array(pl["normal"]), np.array(pl["center"])
        if nrm @ (viewer - c) < 0:
            pl["normal"] = _r(-nrm)
            pl["u_dir"] = _r(-np.array(pl["u_dir"]))
        return pl

    out = {"obb": obb(pts)}
    keep = np.ones(len(pts), bool)
    zmin = pts[:, 2].min()
    # 1. a flat base resting on the support
    for pl in planes(pts, max_planes=2, min_ratio=0.2):
        if abs(pl["normal"][2]) > 0.95 and pl["center"][2] < zmin + 0.02:
            out["base"] = _public(pl)
            keep[pl["_idx"]] = False
            break
    rest_ids = np.where(keep)[0]
    rest = pts[rest_ids]
    # 2. a round body
    cands = []
    if len(rest) > 60:
        la = np.array(out["obb"]["long_axis"])
        _, _, vt = np.linalg.svd(rest - rest.mean(0), full_matrices=False)
        axes = [np.array([0, 0, 1.0]), la, np.cross([0, 0, 1.0], la)] + [v for v in vt]   # upright, lying, or tilted
        for ax in axes:
            c = cylinder(rest, ax, r_range=(0.012, 0.15), iters=200)
            if c is not None:
                cands.append(c)
    if cands:
        best = max(cands, key=lambda c: c["inlier_ratio"] * (0.5 + 0.5 * c["angular_coverage"]))
        bf = box_fit(rest, out["obb"])
        out["obb"]["box_fit"] = round(bf, 2)
        if best["inlier_ratio"] > 0.5 and best["angular_coverage"] >= 0.4 and best["inlier_ratio"] > bf:
            out["cylinder"] = _public(best)
            pr = protrusions(rest, best)
            if pr:
                out["protrusions"] = pr
            a, p0 = np.array(best["axis_dir"]), np.array(best["p0"])
            w = rest - p0
            d = np.linalg.norm(w - np.outer(w @ a, a), axis=1)
            keep[rest_ids[d < best["radius"] + 0.08]] = False
    rest_ids = np.where(keep)[0]
    rest = pts[rest_ids]
    # 3. large faces, and what stands off them
    faces = []
    if len(rest) > 150:
        for pl in planes(rest, max_planes=3, min_ratio=0.3):
            f = face(pl)
            fp = _public(f)
            bs = [b for b in bumps(rest, f)   # thin across (a bar handle may be long); bigger things are parts, not bumps
                  if min(b["length"], b["width"]) < 0.07 and max(b["length"], b["width"]) < 0.45]
            if bs:
                fp["bumps"] = bs
            faces.append(fp)
            keep[rest_ids[pl["_idx"]]] = False
            for b in bs:   # points of the small things standing on this face are explained
                keep[rest_ids[np.linalg.norm(rest - np.array(b["center"]), axis=1) < max(b["length"], b["width"]) / 2 + 0.01]] = False
    rest_ids = np.where(keep)[0]
    rest = pts[rest_ids]
    # 4. thin straight parts
    if len(rest) > 40:
        rd = rods(rest)
        if rd:
            out["rods"] = [_public(r) for r in rd]
            for r in rd:
                keep[rest_ids[r["_idx"]]] = False
    rest = pts[keep]
    # 5. what is left: smaller flat faces
    if len(rest) > max(80, 0.15 * len(pts)):
        faces += [_public(face(p)) for p in planes(rest, max_planes=3, min_ratio=0.2)]
    if faces:
        out["planes"] = faces
    # 6. an open container: a floor (the base, or a horizontal face) with walls around it
    floors = ([out["base"]] if "base" in out else []) + [f for f in faces if abs(f["normal"][2]) > 0.95]
    cavs = []
    for fl in floors:
        if fl["center"][2] < pts[:, 2].max() - 0.025:
            cv_ = cavity(pts, fl)
            if cv_:
                cavs.append(cv_)
    if cavs:
        out["cavities"] = cavs
    # 7. parts that stand out by colour
    if cols is not None and len(cols) == len(pts):
        try:
            cp = color_parts(pts, cols)
            if cp:
                out["parts"] = cp
        except Exception:
            pass
    return out
