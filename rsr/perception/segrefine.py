"""Second opinion on the geometric segmentation from SAM2 (a promptable image segmenter), served by
services/sam2/server.py.

Clustering points by distance splits one object into several when a view shows its parts apart (the front wall
and the floor of a basket). The image often says plainly that they are one thing. For every pair of neighbouring
entities, SAM2 is prompted with the box around both; if the mask it returns covers both, they are one object.
Things the robot has handled are never merged: it knows those are separate.
"""
from __future__ import annotations

import sys

import numpy as np

from ..base import config

PORT = config.SAM2_PORT
_RPC = None


def _rpc():
    global _RPC
    if _RPC is None:
        sys.path.insert(0, config.SAM2_RPC_DIR)
        import rpc
        _RPC = rpc
    return _RPC


def _pixels(cap, pts):
    """Image pixels (u, v) of world points that this camera sees (not hidden behind something nearer)."""
    W2C = np.linalg.inv(cap["cam2world"])
    pc = np.asarray(pts) @ W2C[:3, :3].T + W2C[:3, 3]
    z = -pc[:, 2]
    K = cap["K"]
    u = K[0, 0] * pc[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
    v = K[1, 1] * (-pc[:, 1]) / np.maximum(z, 1e-6) + K[1, 2]
    H, W = cap["depth"].shape
    ui, vi = np.round(u).astype(int), np.round(v).astype(int)
    ok = (z > 0.03) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    d = np.zeros(len(z))
    d[ok] = cap["depth"][vi[ok], ui[ok]]
    ok &= (d > 0) & (np.abs(z - d) < 0.02)
    return ui[ok], vi[ok]


def same_object_pairs(cap, entities, port=PORT, gap_px=12, cover=0.8):
    """entities: list of (name, points (N,3), may_merge bool). Returns [(name_a, name_b), ...] that one mask covers."""
    rpc = _rpc()
    px = {}
    for name, pts, _ in entities:
        u, v = _pixels(cap, pts[:: max(1, len(pts) // 1500)])
        if len(u) >= 30:
            px[name] = (u, v, np.array([u.min(), v.min(), u.max(), v.max()], dtype=np.float32))
    ok_merge = {name: m for name, _, m in entities}
    # two things the agent has named are two objects: never join them
    names = [n for n in px if ok_merge[n]]
    named = {n for n in names if not (n.startswith("e") and n[1:].isdigit())}
    candidates, boxes = [], []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if a in named and b in named:
                continue
            ba, bb = px[a][2], px[b][2]
            if ba[0] > bb[2] + gap_px or bb[0] > ba[2] + gap_px or ba[1] > bb[3] + gap_px or bb[1] > ba[3] + gap_px:
                continue                       # not neighbours in the image
            candidates.append((a, b))
            boxes.append([min(ba[0], bb[0]), min(ba[1], bb[1]), max(ba[2], bb[2]), max(ba[3], bb[3])])

    pairs = []
    # The shared service caches its last image. Send the image and all prompts for a chunk
    # together so requests from concurrent episodes cannot use another episode's image.
    for start in range(0, len(boxes), 16):
        stop = start + 16
        arrays = {"rgb": cap["rgb"], "boxes": np.asarray(boxes[start:stop], dtype=np.float32)}
        hdr, out = rpc.call("127.0.0.1", port, {"op": "predict"}, arrays, timeout=60)
        if not hdr.get("ok"):
            raise RuntimeError(f"sam2 server: {hdr.get('error')}")
        masks = out["masks"]
        chunk = candidates[start:stop]
        if len(masks) != len(chunk):
            raise RuntimeError("sam2 server returned the wrong number of masks")
        print(f"[helpers] SAM2 returned {len(masks)} masks", flush=True)
        for (a, b), mask in zip(chunk, masks):
            ca = float(mask[px[a][1], px[a][0]].mean())
            cb = float(mask[px[b][1], px[b][0]].mean())
            if ca > cover and cb > cover:
                pairs.append((a, b, round(ca, 2), round(cb, 2)))
    return pairs
