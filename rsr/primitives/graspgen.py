"""Grasp proposals from GraspGen (a learned 6-DOF grasp generator), served by services/graspgen/server.py.

Used as a proposal source only: every proposal is re-evaluated by the harness's own pinch test (depth, width,
table, unseen space, neighbours) in rsr.grasp.candidates, and by the same reachability and collision filters
as any other candidate. The model is trained for a Franka hand; what is taken from it is where and from which
direction to pinch, not its gripper's dimensions.
"""
from __future__ import annotations

import base64
import json
import socket

import numpy as np

from ..base import config

PORT = config.GRASPGEN_PORT


def propose(points, n=200, port=PORT, gripper="franka_panda", timeout=20.0):
    """points: (N,3) object points. Returns a list of (approach, closing_axis, pad_centre, kind), best first."""
    P = np.asarray(points, dtype=np.float32)
    c = P.mean(0)
    req = {"points_b64": base64.b64encode(np.ascontiguousarray(P - c).tobytes()).decode(), "gripper": gripper, "n": int(n)}
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as s:
        f = s.makefile("rwb")
        f.write((json.dumps(req) + "\n").encode())
        f.flush()
        resp = json.loads(f.readline())
    if not resp.get("ok"):
        raise RuntimeError(f"graspgen server: {resp.get('error')}")
    Gs, sc, depth = np.array(resp["grasps"], dtype=float), np.array(resp["scores"], dtype=float), float(resp.get("depth", 0.105))
    out = []
    for k in np.argsort(-sc):
        a, y = Gs[k, :3, 2], Gs[k, :3, 0]           # GraspGen: +z approach, x closing, origin at the gripper base
        if a[2] > 0.2:
            continue                                 # from below: not for things on a table
        kind = "top" if a[2] < -0.85 else ("side" if abs(a[2]) < 0.3 else "tilt")
        out.append((a, y, Gs[k, :3, 3] + depth * a + c, kind))
    print(f"[helpers] GraspGen returned {len(out)} proposals", flush=True)
    return out
