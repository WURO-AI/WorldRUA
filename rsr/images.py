"""Research images: what the cameras saw and what the scene model looked like, saved under <run>/images/ for studying
a run afterwards. Nothing here is ever returned to the agent.

One folder per event, named <n>_<kind>, indexed in images/events.jsonl (command number, sim step, task clock, details):
  initial                       the scene before the first command
  observation, model            every look: the views it fused, and renders of the model after it (rsr.daemon)
  rehearsal_end, rehearsal_path the twin at the end of a rehearsal, and keyframes of each rehearsed path (rsr.sdk)
  before_<op>, after_<op>       around every executed move, open and close (rsr.sdk)
  result, done                  the result query and the end of the episode (rsr.daemon)
Raw events keep every camera's RGB, depth (mm, PNG) and calibration; model events render the model's points and the
robot from the same cameras (plus top, front and side overviews after a look).

Time spent saving images is excluded from the planning clocks and the task clock (rsr.base.clock.excluded).
The daemon attaches a recorder by default (attach); RSR_IMAGES=0 runs without one.
"""
import json
import os
from pathlib import Path

import cv2
import numpy as np

from rsr.base.clock import excluded


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    opts = [cv2.IMWRITE_PNG_COMPRESSION, 1] if path.suffix == ".png" else [cv2.IMWRITE_JPEG_QUALITY, 83]
    if not cv2.imwrite(str(path), data, opts):
        raise IOError(str(path))


def attach(h):
    """Give a harness its recorder (h.images) and save the initial state. RSR_IMAGES=0: no recorder."""
    if os.environ.get("RSR_IMAGES", "1") == "0":
        return None
    h.images = Images(h)
    h.images.raw("initial")
    return h.images


class Images:
    def __init__(self, h):
        self.h = h
        self.root = Path(h.run_dir, "images")
        self.root.mkdir()
        self.n = 0
        self.raw_step = None
        self.raw_folder = None
        self.calibration = {}
        self.wrist_offset = {}          # wrist camera -> (arm, camera pose in the arm's TCP frame)

    def event(self, kind, **detail):
        name = f"{self.n:05d}_{kind}"
        self.n += 1
        meta = dict(event=name, command=len(self.h.timeline), sim_step=self.h.real.sim_steps,
                    clock_s=self.h.elapsed(), **detail)
        with (self.root / "events.jsonl").open("a") as f:
            f.write(json.dumps(meta, default=lambda x: np.asarray(x).tolist()) + "\n")
        return name

    def raw(self, kind, caps=None, **detail):
        h = self.h
        with excluded():
            if self.raw_step == h.real.sim_steps and not caps:
                self.event(kind, files=self.raw_folder, **detail)
                return
            folder = self.event(kind, **detail)
            rng = h.real.rng
            # Auxiliary cameras use their own generator; restore the policy stream by identity.
            h.real.rng = np.random.default_rng(h.real.sim_steps)
            try:
                meta = {}
                for cam in h.cams:
                    cap = (caps or {}).get(cam)
                    if cap is None:
                        cap = h.real.capture(cam)
                    k, pose = cap["K"], cap["cam2world"]
                    self.calibration[cam] = (k, pose)
                    meta[cam] = dict(K=k.tolist(), cam2world=pose.tolist())
                    save(self.root/folder/(cam+".jpg"), cap["rgb"][:, :, ::-1])
                    save(self.root/folder/(cam+"_depth_mm.png"), np.rint(cap["depth"]*1000).astype(np.uint16))
                (self.root/folder/"calibration.json").write_text(json.dumps(meta))
                if hasattr(h, "twin"):
                    q = h.real.qpos()
                    for arm, cam in getattr(h, "wrist_cam", {}).items():
                        if cam in self.calibration:
                            self.wrist_offset[cam] = (arm, np.linalg.inv(h.twin.tcp(arm, q)) @ self.calibration[cam][1])
            finally:
                h.real.rng = rng
            self.raw_step, self.raw_folder = h.real.sim_steps, folder

    def model(self, kind, q, **detail):
        h = self.h
        with excluded():
            folder = self.event(kind, **detail)
            points = [h.twin.robot_points(q)[::2]]
            colors = [np.tile([75, 82, 96], (len(points[0]), 1))]
            for e in h.model.entities.values():
                if e.missing or not len(e.pts):
                    continue
                pts = h.twin.held_points(e.held_by, q) if e.held_by else e.pts
                if pts is None:
                    pts = e.pts
                step = max(1, len(pts)//3000)
                points.append(pts[::step])
                colors.append(e.cols[::step] if len(e.cols) == len(pts) else np.tile([140]*3,(len(points[-1]),1)))
            xyz, rgb = np.concatenate(points), np.concatenate(colors).astype(np.uint8)
            for cam, (k, pose) in self.calibration.items():
                if cam in self.wrist_offset:            # a wrist camera moves with its arm: place it at q
                    arm, offset = self.wrist_offset[cam]
                    pose = h.twin.tcp(arm, q) @ offset
                pc = (xyz - pose[:3,3]) @ pose[:3,:3]
                depth = -pc[:,2]
                u = k[0,2] + k[0,0]*pc[:,0]/np.maximum(.01,depth)
                v = k[1,2] - k[1,1]*pc[:,1]/np.maximum(.01,depth)
                self.plot(folder, cam, u, v, depth, rgb, int(2*k[0,2]+1), int(2*k[1,2]+1))
            if kind == "model":
                for cam, a, b, c in (("top",0,1,2),("front_global",0,2,1),("side",1,2,0)):
                    u = (xyz[:,a] - np.median(xyz[:,a]))*440+320
                    v = 240 - (xyz[:,b] - np.median(xyz[:,b]))*440
                    depth = 3-xyz[:,c]
                    self.plot(folder, cam, u, v, depth, rgb, 640,480)

    def plot(self, folder, cam, u, v, depth, rgb, w, h):
        u,v=np.rint(u).astype(int),np.rint(v).astype(int)
        good=np.flatnonzero((u>=1)&(u<w-1)&(v>=1)&(v<h-1)&(depth>.015))
        ids=good[np.argsort(-depth[good])]
        img=np.full((h,w,3),246,np.uint8)
        for du,dv in ((0,0),(0,1),(1,0),(1,1)):
            img[v[ids]+dv,u[ids]+du]=rgb[ids,::-1]
        save(self.root/folder/(cam+".jpg"),img)
