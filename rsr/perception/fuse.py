"""Frames into the world model: fusing a capture into the cloud, segmenting the cloud into entities,
keeping their names. The functions take the world model (rsr.state.world.WorldModel)."""
from __future__ import annotations

from rsr.state.world import BESIDE
from rsr.state.world import Entity
from rsr.state.world import VOXEL
from scipy.spatial import cKDTree
import numpy as np
from rsr.state.world import sensor_bias


def fit_table(model, pts):
    import open3d as o3d
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts[::3].astype(np.float64)))
    best = None
    rest = pcd
    for _ in range(3):
        if len(rest.points) < 500:
            break
        plane, inl = rest.segment_plane(distance_threshold=0.005, ransac_n=3, num_iterations=300)
        n = np.array(plane[:3])
        if abs(n[2]) > 0.97:
            P = np.asarray(rest.points)[inl]
            cand = {"z": float(np.median(P[:, 2])), "n": len(inl),
                    "bounds": [float(P[:, 0].min()), float(P[:, 0].max()), float(P[:, 1].min()), float(P[:, 1].max())]}
            if 0.3 < cand["z"] < 1.2 and (best is None or cand["n"] > best["n"]):
                best = cand
        rest = rest.select_by_index(inl, invert=True)
    return best


def integrate(model, cap: dict, robot_pts: np.ndarray, held: dict | None = None):
    """Fuse one capture. Carves points the camera now sees through, adds what it sees,
    then re-segments. `held` maps entity name -> current world points of a held entity."""
    xyz = cap["xyz"].reshape(-1, 3)
    valid = cap["valid"].reshape(-1)
    rgb = cap["rgb"].reshape(-1, 3)
    depth = cap["depth"].reshape(-1)
    if model.table is None:
        t = fit_table(model, xyz[valid])
        if t is None:
            raise RuntimeError("could not find the table plane in this view; look with the head camera first")
        model.table = t
    tz, b = model.table["z"], model.table["bounds"]
    on_table = (xyz[:, 2] > tz + 0.008) & (xyz[:, 2] < tz + 0.75) & \
        (xyz[:, 0] > b[0] + 0.015) & (xyz[:, 0] < b[1] - 0.015) & (xyz[:, 1] > b[2] + 0.015) & (xyz[:, 1] < b[3] - 0.015)
    # Things beside the table (a bin standing next to it, a shelf) are part of the scene too: within reach of its
    # edge and above the floor, but not on the robot's own side (its body and stand are there)
    out_x = np.maximum(b[0] - xyz[:, 0], xyz[:, 0] - b[1])
    out_y = np.maximum(b[2] - xyz[:, 1], xyz[:, 1] - b[3])
    out = np.maximum(out_x, out_y)
    beside = (out > 0.03) & (out_x < BESIDE) & (out_y < BESIDE) & (xyz[:, 2] > max(0.08, tz - 0.65)) & (xyz[:, 2] < tz + 0.75)
    rxy = getattr(model, "robot_xy", None)
    if rxy is not None:
        c = np.array([(b[0] + b[1]) / 2, (b[2] + b[3]) / 2])
        u = np.asarray(rxy, dtype=float) - c
        u /= max(1e-6, float(np.linalg.norm(u)))
        reach = 0.5 * float(abs(u[0]) * (b[1] - b[0]) + abs(u[1]) * (b[3] - b[2]))     # half the table along u
        beside &= ((xyz[:, :2] - c) @ u) < reach - 0.05
    m = valid & (on_table | beside)
    pts, cols, rngs = xyz[m], rgb[m], depth[m]
    model.robot_tree = cKDTree(robot_pts) if len(robot_pts) else None
    if len(robot_pts) and len(pts):
        d, _ = model.robot_tree.query(pts, k=1, distance_upper_bound=0.03)
        keep = d > 0.022
        pts, cols, rngs = pts[keep], cols[keep], rngs[keep]
    # points of held entities are tracked by the gripper, not by the static cloud
    held_pts = None
    if held:
        held_all = np.concatenate(list(held.values()), axis=0)
        if len(pts) and len(held_all):
            d, _ = cKDTree(held_all).query(pts, k=1, distance_upper_bound=0.03)
            near = d < 0.02
            held_pts = (pts[near], cols[near], rngs[near])
            pts, cols, rngs = pts[~near], cols[~near], rngs[~near]
    # carve old points the camera now sees through
    if len(model.cloud):
        W2C = np.linalg.inv(cap["cam2world"])
        pc = model.cloud @ W2C[:3, :3].T + W2C[:3, 3]
        z = -pc[:, 2]
        K = cap["K"]
        H, Wd = cap["depth"].shape
        u = np.round(K[0, 0] * pc[:, 0] / np.maximum(z, 1e-6) + K[0, 2]).astype(int)
        v = np.round(K[1, 1] * (-pc[:, 1]) / np.maximum(z, 1e-6) + K[1, 2]).astype(int)
        inside = (z > 0.03) & (u >= 1) & (u < Wd - 1) & (v >= 1) & (v < H - 1)
        dm = np.zeros(len(z), np.float32)
        dm[inside] = cap["depth"][v[inside], u[inside]]
        tol = 0.012 + 2 * sensor_bias(np.maximum(z, 0.05))
        seen_through = inside & (dm > 0) & (z < dm - tol)
        model.cloud, model.cols, model.rng = model.cloud[~seen_through], model.cols[~seen_through], model.rng[~seen_through]
    # add and voxel-merge, keeping the closest viewing range per voxel
    allp = np.concatenate([model.cloud, pts.astype(np.float32)])
    allc = np.concatenate([model.cols, cols.astype(np.uint8)])
    allr = np.concatenate([model.rng, rngs.astype(np.float32)])
    if len(allp):
        key = np.floor(allp / VOXEL).astype(np.int64)
        order = np.lexsort((allr, key[:, 2], key[:, 1], key[:, 0]))
        key, allp, allc, allr = key[order], allp[order], allc[order], allr[order]
        first = np.ones(len(key), bool)
        first[1:] = np.any(key[1:] != key[:-1], axis=1)
        model.cloud, model.cols, model.rng = allp[first], allc[first], allr[first]
    _segment(model)
    model.version += 1
    return held_pts


def _segment(model):
    import open3d as o3d
    old = {e.id: e for e in model.entities.values() if e.held_by is None}
    held = {e.id: e for e in model.entities.values() if e.held_by is not None}
    new_entities: dict[int, Entity] = dict(held)
    if len(model.cloud) >= 20:
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(model.cloud.astype(np.float64)))
        labels = np.array(pcd.cluster_dbscan(eps=0.012, min_points=12))
        used = set()
        drop_mask = np.zeros(len(model.cloud), bool)
        for lab in range(labels.max() + 1):
            idx = np.where(labels == lab)[0]
            if len(idx) < 40:
                continue
            P = model.cloud[idx]
            if (P.max(0) - P.min(0)).max() < 0.012:
                continue
            c = (P.min(0) + P.max(0)) / 2
            # small blobs hugging the robot are parts of it that its collision model lacks
            if model.robot_tree is not None and (P.max(0) - P.min(0)).max() < 0.06:
                dmin, _ = model.robot_tree.query(P[:: max(1, len(P) // 50)], k=1)
                if dmin.min() < 0.05:
                    model.cloud_drop = getattr(model, "cloud_drop", 0) + len(idx)
                    drop_mask[idx] = True
                    continue
            # things that were separate and now touch (stacked, put inside one another) stay separate:
            # if this blob covers two or more previous entities, give each its own share of the points
            inside_prev = []
            ctree = None
            for e in old.values():
                if e.id in used or len(e.pts) < 20:
                    continue
                if np.any(e.pts.min(0) > P.max(0) + 0.02) or np.any(e.pts.max(0) < P.min(0) - 0.02):
                    continue
                if ctree is None:
                    ctree = cKDTree(P)
                d, _ = ctree.query(e.pts[:: max(1, len(e.pts) // 300)], k=1, distance_upper_bound=0.02)
                if float(np.mean(d < 0.012)) > 0.45:
                    inside_prev.append(e)
            # ... but only things the robot itself has handled are known to be separate objects; parts of
            # one object that an earlier, poorer view had split are simply rejoined
            handled = [e for e in inside_prev if getattr(e, "handled", False)]
            if handled and len(inside_prev) >= 2:
                rest_prev = [e for e in inside_prev if not getattr(e, "handled", False)]
                if rest_prev:
                    keep_e = max(rest_prev, key=lambda e: len(e.pts))
                    for e in rest_prev:
                        if e is not keep_e:
                            used.add(e.id)          # absorbed into keep_e
                    inside_prev = handled + [keep_e]
                    merged_tree = cKDTree(np.concatenate([e.pts for e in rest_prev]))
                dist = np.stack([(merged_tree if (rest_prev and e is inside_prev[-1]) else e.tree).query(P, k=1)[0]
                                 for e in inside_prev], axis=1)
                own = dist.argmin(1)
                for k, e in enumerate(inside_prev):
                    sel = own == k
                    if sel.sum() < 20:
                        continue
                    e.update_observation(P[sel], model.cols[idx][sel], model.rng[idx][sel])
                    e.touching = [x.name for x in inside_prev if x is not e]
                    used.add(e.id)
                    new_entities[e.id] = e
                continue
            # keep identity: the previous entity with the most overlap
            best, best_ov = None, 0.0
            for e in old.values():
                if e.id in used or len(e.pts) == 0:
                    continue
                if np.linalg.norm(e.center - c) > max(0.08, float(np.linalg.norm(e.size)) * 0.6):
                    continue
                d, _ = e.tree.query(P[:: max(1, len(P) // 300)], k=1, distance_upper_bound=0.02)
                ov = float(np.mean(d < 0.015))
                if ov > best_ov:
                    best, best_ov = e, ov
            if best is not None and best_ov > 0.2:
                best.update_observation(P, model.cols[idx], model.rng[idx], point_tree=ctree)
                best.touching = []
                used.add(best.id)
                new_entities[best.id] = best
            else:
                # nothing new appears out of thin air right at the robot: a blob that was not there before
                # and lies along the arm is a part of the arm its collision model lacks (a casing, a cable)
                if model.robot_tree is not None:
                    dmin, _ = model.robot_tree.query(P[:: max(1, len(P) // 80)], k=1)
                    if float(np.mean(dmin < 0.06)) > 0.5:
                        drop_mask[idx] = True
                        continue
                e = Entity(model.next_id, P, model.cols[idx], model.rng[idx])
                model.next_id += 1
                new_entities[e.id] = e
        if drop_mask.any():
            model.cloud, model.cols, model.rng = model.cloud[~drop_mask], model.cols[~drop_mask], model.rng[~drop_mask]
        for e in old.values():
            if e.id not in used:
                e.missing = True
                if e.name != f"e{e.id}":  # keep named entities so the agent learns they vanished
                    new_entities[e.id] = e
    _recover_names(new_entities)
    model.entities = dict(sorted(new_entities.items()))
    _rejoin(model)


def _recover_names(entities):
    """Transfer a name only when a newly seen cluster is a distinct match in both directions."""
    missing = [e for e in entities.values() if e.missing and e.name != f"e{e.id}"]
    unnamed = [e for e in entities.values()
               if not e.missing and e.name == f"e{e.id}" and e.held_by is None]
    if not missing or not unnamed:
        return
    candidates = {e.id: [] for e in missing}
    competitors = {e.id: [] for e in unnamed}
    colors = {e.id: e.color for e in missing + unnamed}
    for lost in missing:
        dims = np.maximum(np.sort(lost.size), 0.02)
        prior_color = colors[lost.id]
        for new in unnamed:
            delta = float(np.linalg.norm(new.center - lost.center))
            if delta > 0.45:
                continue
            new_dims = np.maximum(np.sort(new.size), 0.02)
            shape = np.abs(np.log(new_dims / dims))
            if shape.max() > 0.36 or abs(float(np.log(new_dims / dims).sum())) > 0.48:
                continue
            new_color = colors[new.id]
            if prior_color and new_color and prior_color != new_color:
                continue
            score = float(shape.mean()) + 0.7 * delta + (0.08 if not (prior_color and new_color) else 0.)
            candidates[lost.id].append((score, new.id))
            competitors[new.id].append((score, lost.id))

    def unique_match(rows):
        if not rows:
            return None
        rows.sort()
        if len(rows) > 1 and rows[1][0] - rows[0][0] < 0.10:
            return None
        return rows[0][1]

    for lost in missing:
        match = unique_match(candidates[lost.id])
        if match is None or unique_match(competitors[match]) != lost.id:
            continue
        new = entities[match]
        new.name = lost.name
        new.moved_from = [round(float(v), 3) for v in lost.center]
        for flag in ("handled", "described", "joined"):
            if getattr(lost, flag, False):
                setattr(new, flag, True)
        del entities[lost.id]


def _rejoin(model):
    """Parts of an object that was joined before, split off again by this look's clustering, go back to it."""
    joined = [e for e in model.entities.values() if getattr(e, "joined", False)
              and not e.missing and e.held_by is None]
    for entity in joined:
        if entity.id not in model.entities:
            continue
        ref = getattr(entity, "_joined_ref", None)
        if ref is not None:
            for part in list(model.entities.values()):
                if (part is entity or part.id not in model.entities or part.missing or part.held_by is not None
                        or getattr(part, "handled", False) or part.name != f"e{part.id}"):
                    continue
                d, _ = ref.query(part.pts[:: max(1, len(part.pts) // 200)], k=1, distance_upper_bound=0.03)
                if float(np.mean(d < 0.02)) > 0.6:
                    entity = model.merge(entity, part)
        entity._joined_ref = cKDTree(entity.pts[:: max(1, len(entity.pts) // 3000)])
