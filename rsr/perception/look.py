"""A look: capture, fuse into the world model, segment, re-register what the hands hold.
The functions take the harness that holds the platform, the model and the frames."""
from __future__ import annotations

from rsr.base import geom as G
from rsr.base.media import jpeg
from rsr.perception.side_cavity import fit_side_cavity
from rsr.base.policy import is_enclosed_fixture
import numpy as np
from rsr.base.policy import fixture_rules
from rsr.perception.side_cavity import shell_witness
from rsr.perception.side_cavity import still_open
import time
from rsr.perception import fuse
from rsr.state import memory as _memory
import functools
from rsr.perception import evidence as _evidence, held as _held


def side_cavity(harness, entity, *, retain=True):
    ent = harness.model.get(entity)
    if ent.missing or ent.held_by is not None:
        return {"status": "appliance is not visible in the static model", "views": []}
    key = harness.model.version, ent.id, len(harness.cavity_wrist_caps)
    if key not in harness.cavity_cache:
        def measured_access(points, **kw):
            return _evidence._cavity_depth(harness, points, latest=True, **kw)
        harness.cavity_cache = {key: fit_side_cavity(ent.pts,functools.partial(_evidence._cavity_depth, harness),observe_access=measured_access)}
    fresh=harness.cavity_cache[key]
    remembered=_memory.of(harness).setdefault("_witnessed_passages",{})
    if fresh["status"]=="confirmed":
        if retain:
            anchors=shell_witness(ent.pts,fresh)
            if len(anchors)>=35:
                remembered[ent.name]=(fresh.copy(),anchors)
        return fresh
    prior=remembered.get(ent.name)
    if prior is not None and still_open(harness,*prior):
        return dict(prior[0],evidence="registered opening and fresh depth through the mouth")
    return fresh


def sync_held(harness, q=None):
    """Held entities move with the hand: keep their points and pose current."""
    q = harness.real.qpos() if q is None else q
    for a in harness.twin.ARMS:
        att = harness.twin.held(a)
        if att is None:
            continue
        try:
            ent = harness.model.get(att["name"])
        except KeyError:
            continue
        T_tcp = harness.twin.tcp(a, q)
        ent.T = T_tcp @ att["T_tcp_obj"]
        ent.set_points(G.transform(T_tcp, att["points_tcp"]))


def look(harness, cams, annotate=True):
    files = {}
    notes = []
    clipped = {}
    tm = {}
    held_obs, held_cols, held_caps = [], [], []
    scene_memory = getattr(harness, "scene_memory", None)     # rsr/scene_memory, only with --scene
    recalled = []       # what this look makes of the entities remembered from earlier tasks in this scene
    for cam in cams:
        if cam not in harness.cams:
            raise ValueError(f"unknown camera {cam!r}; choose from {harness.cams}")
        _t = time.time()
        cap = harness.real.capture(cam)
        cap["captured_at"] = time.monotonic()
        tm[f"{cam}.capture"] = round(time.time() - _t, 2); _t = time.time()
        robot_pts = harness.twin.robot_points(cap["qpos"])
        held = {}
        for a in harness.twin.ARMS:
            hp = harness.twin.held_points(a, cap["qpos"])
            if hp is not None:
                held[harness.twin.held(a)["name"]] = hp
        prepared = scene_memory.check(cap, cam in harness.fixed_cams, cam) if scene_memory else None
        try:
            seen_held = fuse.integrate(harness.model, cap, robot_pts, held or None)
        except RuntimeError as e:
            notes.append(f"{cam}: {e}")
            continue
        if scene_memory:
            recalled.extend(scene_memory.settle(prepared))
        tm[f"{cam}.integrate"] = round(time.time() - _t, 2); _t = time.time()
        if held and seen_held is not None and len(seen_held[0]):
            held_obs.append(seen_held[0])
            held_cols.append(seen_held[1])
            held_caps.append(cap)
        tm[f"{cam}.held"] = round(time.time() - _t, 2)
        cap["tick"] = harness.tick
        cap["observed_tick"] = harness.tick
        previous = harness.last_caps.get(cam)
        if cam in harness.wrist_cam.values() and previous is not None:
            old_origin = previous["cam2world"][:3, 3]
            if np.linalg.norm(old_origin - cap["cam2world"][:3, 3]) >= .045:
                useful = ("depth", "cam2world", "K", "observed_tick", "captured_at")
                view = {key: previous[key] for key in useful}
                harness.wrist_free_views = (harness.wrist_free_views + [view])[-4:]
        harness.last_caps[cam] = cap
        if fixture_rules(harness).get("appliance_keywords") and cam in harness.wrist_cam.values():
            harness.cavity_wrist_caps = harness.cavity_wrist_caps[-7:] + [
                {k: cap[k] for k in ("cam2world", "K", "depth", "valid")}]

        Hh, Ww = cap["rgb"].shape[:2]
        for e in harness.model.entities.values():
            if e.missing or e.held_by is not None or len(e.pts) < 20:
                continue
            u, v, z = harness.project(cap, e.pts)
            edge = (u < 4) | (u > Ww - 5) | (v < 4) | (v > Hh - 5)
            if edge.mean() <= 0.01 and (z > 0.03).all():
                e.seen_whole = True
            elif not getattr(e, "seen_whole", False):
                clipped[e.name] = cam
        if annotate:
            files[f"{cam}.jpg"] = jpeg(_annotate(harness, cap))
    memory_note = scene_memory.report(recalled) if scene_memory else None
    if memory_note:
        notes.insert(0, memory_note)
    if held_caps:
        cap = held_caps[-1]
        notes.extend(_held._refresh_held(harness, cap,(np.concatenate(held_obs),np.concatenate(held_cols)),cams))
        hp = [harness.twin.held_points(a, cap["qpos"]) for a in harness.twin.ARMS if harness.twin.held(a)]
        if hp and len(harness.model.cloud):
            from scipy.spatial import cKDTree
            d, _ = cKDTree(np.concatenate(hp)).query(harness.model.cloud, k=1, distance_upper_bound=0.04)
            keep = d > 0.03
            if not keep.all():
                harness.model.cloud, harness.model.cols, harness.model.rng = harness.model.cloud[keep], harness.model.cols[keep], harness.model.rng[keep]
                fuse._segment(harness.model)
    elif any(harness.twin.held(a) for a in harness.twin.ARMS) and harness.last_caps:
        for a in harness.twin.ARMS:
            if harness.twin.held(a):
                notes.append(f"held {harness.twin.held(a)['name']}: not seen near the {a} gripper in these views "
                             f"(occluded, out of view, or no longer in the hand)")
    for e in harness.model.entities.values():
        if e.name in clipped and not getattr(e, "seen_whole", False):
            notes.append(f"{e.name} is cut off by the edge of the {clipped[e.name]} view and no camera has seen all of it yet. "
                         f"Another camera (front, or a wrist camera aimed at it) will show the rest.")
    # the image's opinion on what the clustering has split: neighbouring pieces that one SAM2 mask covers are joined
    if harness.seg_refine:
        try:
            from rsr.perception import segrefine
            for cam in [c for c in cams if c in harness.fixed_cams and c in harness.last_caps]:
                ents = [(e.name, e.pts, not getattr(e, "handled", False)) for e in harness.model.entities.values()
                        if not e.missing and e.held_by is None and len(e.pts) >= 40]
                for a, b, *_ in segrefine.same_object_pairs(harness.last_caps[cam], ents):
                    try:
                        k = harness.model.merge(a, b)
                        notes.append(f"{a} and {b} are one object in the {cam} image: joined as {k.name}")
                    except KeyError:
                        pass       # already joined through another pair
            fuse._rejoin(harness.model)
        except Exception as ex:
            if not getattr(harness, "seg_warned", False):
                print(f"[rsrd] segmentation refinement unavailable: {ex!r}", flush=True)
                harness.seg_warned = True
    harness.sync_held()
    if hasattr(harness, "images"):      # research images (rsr/images.py): the views this look fused, the model after it
        caps = {c: harness.last_caps[c] for c in cams if c in harness.last_caps and harness.last_caps[c].get("observed_tick") == harness.tick}
        harness.images.raw("observation", caps)
        harness.images.model("model", harness.real.qpos())
    if harness.rec is not None:
        harness.rec.look({c: harness.last_caps[c] for c in cams if c in harness.last_caps})
        for nt in notes:
            harness.rec.event("look: " + nt)
    out = harness.model.summary()
    out["notes"] = notes
    out["_files"] = files
    out["timing"] = tm
    # entities the agent has described before get their features refitted and reported with every look
    feats = {}
    for e in harness.model.entities.values():
        if getattr(e, "described", False) and not e.missing and len(e.pts) > 40:
            try:
                f = dict(e.f)
                if is_enclosed_fixture(e.name, fixture_rules(harness)):
                    f["side_cavity"] = harness.side_cavity(e)
                feats[e.name] = {"entity": e.summary(), "features": f}
            except Exception as ex:
                notes.append(f"{e.name}: features could not be refitted ({ex})")
    out["features"] = feats
    return out


def _annotate(harness, cap):
    import cv2
    img = cap["rgb"].copy()
    H, W = img.shape[:2]
    palette = [(255, 80, 80), (80, 200, 80), (80, 140, 255), (240, 200, 60), (220, 100, 240), (80, 220, 220)]
    for k, e in enumerate(harness.model.entities.values()):
        if e.missing or len(e.pts) == 0 or e.held_by is not None:
            continue
        u, v, z = harness.project(cap, e.pts)
        ok = (z > 0.03) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if ok.sum() < 10:
            continue
        col = palette[k % len(palette)]
        x0, x1, y0, y1 = int(u[ok].min()), int(u[ok].max()), int(v[ok].min()), int(v[ok].max())
        cv2.rectangle(img, (x0, y0), (x1, y1), col, 1)
        label = e.name if e.name != f"e{e.id}" else f"e{e.id}"
        cv2.putText(img, label, (x0, max(10, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    return img
