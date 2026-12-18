#!/usr/bin/env python
"""Tiny GraspGen TCP server (localhost only, JSON lines). Keeps the models loaded.

Start:   GRASPGEN_MODELS=<dir> python services/graspgen/server.py --port 5601 --preload franka_panda   (in the GraspGen env)
Request  (one JSON object per line):
   {"points": [[x,y,z],...] | "points_b64": base64(float32 Nx3 raw bytes), "gripper": "franka_panda", "n": 50,
    "threshold": -1.0 (optional score cut), "num_samples": 200 (optional, diffusion samples per call)}
   {"cmd": "ping"} | {"cmd": "grippers"} | {"cmd": "shutdown"}
Response (one JSON line):
   {"ok": true, "grasps": K x 4 x 4 (world_T_gripperbase in the frame of the input points; +Z approach,
    X closing axis, origin at the gripper base, TCP at z=+depth), "scores": K (sorted, best first),
    "gripper": name, "depth": base->TCP distance in m, "time_s": inference seconds}
"""
import argparse
import base64
import json
import logging
import os
import socketserver
import sys
import threading
import time
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import torch

MODELS = os.environ["GRASPGEN_MODELS"]          # the GraspGenModels checkpoint directory (see INSTALL.md)

from grasp_gen.grasp_server import GraspGenSampler, load_grasp_cfg
from grasp_gen.robot import get_gripper_info

for _n in list(logging.root.manager.loggerDict):
    if _n.startswith("grasp_gen"):
        logging.getLogger(_n).setLevel(logging.WARNING)

GRIPPERS = ("franka_panda", "robotiq_2f_140", "single_suction_cup_30mm")
_samplers, _depth, _lock = {}, {}, threading.Lock()


def get_sampler(name):
    if name not in GRIPPERS:
        raise ValueError("unknown gripper %r; available: %s" % (name, list(GRIPPERS)))
    if name not in _samplers:
        cfg = load_grasp_cfg(os.path.join(MODELS, "checkpoints", "graspgen_%s.yml" % name))
        _samplers[name] = GraspGenSampler(cfg)
        _depth[name] = float(get_gripper_info(name).depth)
    return _samplers[name]


def infer(req):
    if "points_b64" in req:
        pts = np.frombuffer(base64.b64decode(req["points_b64"]), dtype=np.float32).reshape(-1, 3)
    else:
        pts = np.asarray(req["points"], dtype=np.float32).reshape(-1, 3)
    pts = np.array(pts, dtype=np.float32, subok=False)  # must be an exact np.ndarray for run_inference
    if len(pts) < 32:
        raise ValueError("need at least 32 points, got %d" % len(pts))
    name = req.get("gripper", "franka_panda")
    k = int(req.get("n", 50))
    thr = float(req.get("threshold", -1.0))
    nsamp = int(req.get("num_samples", max(200, 2 * k)))
    with _lock:
        sampler = get_sampler(name)
        t0 = time.time()
        grasps, conf = GraspGenSampler.run_inference(
            pts, sampler, grasp_threshold=thr, num_grasps=nsamp, topk_num_grasps=k, min_grasps=min(k, 1), max_tries=3
        )
        torch.cuda.synchronize()
        dt = time.time() - t0
    if len(grasps) == 0:
        return {"ok": True, "grasps": [], "scores": [], "gripper": name, "depth": _depth[name], "time_s": dt}
    order = torch.argsort(conf, descending=True)[:k]
    return {
        "ok": True,
        "grasps": grasps[order].cpu().numpy().astype(np.float64).round(6).tolist(),
        "scores": conf[order].cpu().numpy().astype(np.float64).round(5).tolist(),
        "gripper": name,
        "depth": _depth[name],
        "time_s": dt,
    }


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        for line in self.rfile:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                cmd = req.get("cmd")
                if cmd == "ping":
                    resp = {"ok": True, "loaded": sorted(_samplers)}
                elif cmd == "grippers":
                    resp = {"ok": True, "grippers": list(GRIPPERS)}
                elif cmd == "shutdown":
                    self.wfile.write(b'{"ok": true, "bye": true}\n')
                    self.wfile.flush()
                    threading.Thread(target=self.server.shutdown, daemon=True).start()
                    return
                else:
                    resp = infer(req)
            except Exception as e:  # report the error to the client, keep serving
                resp = {"ok": False, "error": "%s: %s" % (type(e).__name__, e)}
            self.wfile.write((json.dumps(resp) + "\n").encode())
            self.wfile.flush()


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5601)
    ap.add_argument("--preload", nargs="*", default=["franka_panda"])
    a = ap.parse_args()
    for g in a.preload:
        t0 = time.time()
        get_sampler(g)
        print("loaded %s in %.1fs" % (g, time.time() - t0), flush=True)
    srv = Server(("127.0.0.1", a.port), Handler)  # localhost only
    print("graspgen_server listening on 127.0.0.1:%d" % a.port, flush=True)
    srv.serve_forever()
    print("graspgen_server stopped", flush=True)
