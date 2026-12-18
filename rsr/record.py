"""What an episode leaves behind.

Always (run directory):
  video.mp4      third-person video of the real execution, captioned with the step being executed
  actions.jsonl  the action sequence: every joint trajectory and gripper command sent to the robot, in order
With --debug, for analysis afterwards:
  twin.mp4       the same execution seen in the harness's own model: the robot as its kinematic twin has it, the
                 entities it has reconstructed, what a hand holds; frame for frame with video.mp4
  model/         the reconstructed scene after every look (points, colours, names, features) as npz
  timings.jsonl  per command and per program step: capture, fusion, solvers, planning, motion, rehearsal vs real
  run.rrd        Rerun recording of all of it on one timeline (open with `rerun run.rrd`)
  replies.jsonl, program_NNN.py   every command, the full reply and the programs as sent (written by the daemon)
Recording is best-effort: if a library is missing or a call fails, the episode goes on without it.

Recording is not task time. A robot would not render a third-person video of itself while it moves, so drawing a
frame, logging a look and writing the video run inside rsr.base.clock.excluded(): they count neither on the task
clock nor against a planning budget. `spent` is what they took, reported as recording_overhead_s.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from rsr.base.clock import excluded

SIM_DT = 1.0 / 250.0


class Recorder:
    def __init__(self, H, run_dir, every=50, debug=False):
        self.H, self.dir, self.every, self.debug = H, run_dir, every, debug
        self.jpegs: list = []
        self.twin_jpegs: list = []
        self.caption = ""
        self.spent = 0.0
        self.rr = None
        self._last_event = None
        self.n_actions = self.n_looks = 0
        if not debug:
            return
        os.makedirs(os.path.join(run_dir, "model"), exist_ok=True)
        try:
            import rerun as rr
            rr.init("rsr-harness", spawn=False)
            rr.save(os.path.join(run_dir, "run.rrd"))
            self.rr = rr
        except Exception as e:
            print(f"[record] rerun unavailable: {e!r}", flush=True)

    # ------------------------------------------------------------------ the action sequence (always)
    def action(self, step: dict, path=None):
        """One command sent to the robot. path: the joint trajectory (N, dof) at the control rate; stored at 25 Hz."""
        rec = {"n": self.n_actions, "sim_step": int(self.H.real.sim_steps), "t": self.H.elapsed(), **step}
        if path is not None:
            p = np.asarray(path, dtype=float)
            keep = np.unique(np.r_[np.arange(0, len(p), 10), len(p) - 1])
            rec["dt"] = round(10 * SIM_DT, 4)
            rec["joints"] = np.round(p[keep], 4).tolist()
        self.n_actions += 1
        try:
            with open(os.path.join(self.dir, "actions.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
        except Exception:
            pass

    def timing(self, rec: dict):
        if not self.debug:
            return
        try:
            with open(os.path.join(self.dir, "timings.jsonl"), "a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
        except Exception:
            pass

    def _twin_frame(self, caption_bar):
        """The execution as the harness's own model has it: twin robot, reconstructed entities, held objects,
        drawn from the observer's viewpoint so that it lines up with the real video."""
        import cv2
        H, real = self.H, self.H.real
        cam = real.observer_camera() if hasattr(real, "observer_camera") else None
        if cam is None:
            cap = H.last_caps.get(H.fixed_cams[0])
            if cap is None:
                return
            cam = (cap["K"], cap["cam2world"], cap["rgb"].shape[1], cap["rgb"].shape[0])
        K, c2w, Wd, Hh = cam
        q = real.qpos()
        layers = [(H.twin.robot_points(q), np.array([70, 70, 80]))]
        for e in H.model.entities.values():
            if e.missing or not len(e.pts):
                continue
            col = e.cols if len(e.cols) == len(e.pts) else np.array([150, 150, 150])
            layers.append((e.pts[:: max(1, len(e.pts) // 3000)], col if col.ndim == 1 else col[:: max(1, len(e.pts) // 3000)]))
        if H.model.table is not None:
            b, z = H.model.table["bounds"], H.model.table["z"]
            gx, gy = np.meshgrid(np.arange(b[0], b[1], 0.02), np.arange(b[2], b[3], 0.02))
            layers.append((np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)], 1), np.array([215, 215, 215])))
        img = np.full((Hh, Wd, 3), 245, np.uint8)
        zbuf = np.full((Hh, Wd), np.inf)
        W2C = np.linalg.inv(c2w)
        for pts, col in layers:
            pc = np.asarray(pts) @ W2C[:3, :3].T + W2C[:3, 3]
            z = -pc[:, 2]
            ok = z > 0.05
            u = np.round(K[0, 0] * pc[:, 0] / np.maximum(z, 1e-6) + K[0, 2]).astype(int)
            v = np.round(K[1, 1] * (-pc[:, 1]) / np.maximum(z, 1e-6) + K[1, 2]).astype(int)
            ok &= (u >= 1) & (u < Wd - 1) & (v >= 1) & (v < Hh - 1)
            u, v, z = u[ok], v[ok], z[ok]
            c = np.broadcast_to(col, (len(pts), 3))[ok] if np.ndim(col) == 1 else np.asarray(col)[ok]
            order = np.argsort(-z)                       # far first, near drawn last
            for du in (-1, 0, 1):
                for dv in (-1, 0, 1):
                    uu, vv = u[order] + du, v[order] + dv
                    nearer = z[order] < zbuf[vv, uu]
                    img[vv[nearer], uu[nearer]] = c[order][nearer]
                    zbuf[vv[nearer], uu[nearer]] = z[order][nearer]
        bgr = np.ascontiguousarray(img[..., ::-1])
        cv2.rectangle(bgr, (0, 0), (bgr.shape[1], 22), (255, 255, 255), -1)
        cv2.putText(bgr, (caption_bar + "   [the harness's model]")[:100], (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
        ok_, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok_:
            self.twin_jpegs.append(buf.tobytes())

    # ------------------------------------------------------------------ helpers
    def _off_the_clock(self):
        """The recorder's own work, left out of the task clock. A platform that already reports a capture as
        simulator overhead (sim_overhead_s) is not charged for it twice."""
        return excluded(already=getattr(self.H.real, "sim_overhead_s", None))

    def _time(self):
        t = self.H.real.sim_steps * SIM_DT
        rr = self.rr
        if rr is None:
            return t
        try:
            rr.set_time("sim_time", duration=t)
        except Exception:
            try:
                rr.set_time_seconds("sim_time", t)
            except Exception:
                pass
        return t

    def _log(self, path, obj):
        if self.rr is None:
            return
        try:
            self.rr.log(path, obj)
        except Exception as e:
            if not getattr(self, "_warned", False):
                print(f"[record] rerun log failed: {e!r}", flush=True)
                self._warned = True

    # ------------------------------------------------------------------ hooks
    def frame(self):
        """Called from the simulation loop every `every` steps."""
        t0 = time.time()
        with self._off_the_clock():
            try:
                import cv2
                real = self.H.real
                img = real.observer_frame() if hasattr(real, "observer_frame") else None
                if img is None:      # no third-person view on this platform: the head camera's picture is the record
                    img = real.capture(self.H.fixed_cams[0])["rgb"]
                t = self._time()
                bgr = np.ascontiguousarray(img[..., ::-1])
                cv2.rectangle(bgr, (0, 0), (bgr.shape[1], 22), (255, 255, 255), -1)
                cv2.putText(bgr, f"{t:6.1f}s  {self.caption}"[:90], (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
                ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok:
                    self.jpegs.append(buf.tobytes())
                    if self.debug:
                        self._twin_frame(f"{t:6.1f}s  {self.caption}")
                    if self.rr is not None:
                        self._log("overview", self.rr.EncodedImage(contents=buf.tobytes(), media_type="image/jpeg"))
                if self.rr is not None and len(self.jpegs) % 5 == 0:
                    pts = self.H.twin.robot_points(real.qpos())
                    self._log("world/robot", self.rr.Points3D(pts[:: max(1, len(pts) // 2500)], colors=[90, 90, 100], radii=0.004))
            except Exception as e:
                if not getattr(self, "_warned_f", False):
                    print(f"[record] frame failed: {e!r}", flush=True)
                    self._warned_f = True
        self.spent += time.time() - t0

    def event(self, text, level="INFO"):
        """One line in the log: a program step and its verdict, a note of a look, the judge's answer."""
        if self.rr is None:
            return
        self._time()
        try:
            self._log("log", self.rr.TextLog(text, level=level))
        except Exception:
            pass

    def look(self, caps: dict):
        """After a look: what the cameras saw and what the model now holds."""
        if not self.debug and self.rr is None:
            return
        t0 = time.time()
        with self._off_the_clock():
            self._look(caps)
        self.spent += time.time() - t0

    def _look(self, caps: dict):
        if self.debug:
            try:
                ents = [e for e in self.H.model.entities.values() if not e.missing and len(e.pts)]
                feats = {}
                for e in ents:
                    if any(k != "fit" for k in e.features):
                        feats[e.name] = {k: v for k, v in e.f.items()}
                np.savez_compressed(os.path.join(self.dir, "model", f"look_{self.n_looks:03d}.npz"),
                                    t=self.H.elapsed() or 0.0, sim_step=self.H.real.sim_steps, cams=np.array(list(caps)),
                                    table_z=self.H.model.table["z"] if self.H.model.table else np.nan,
                                    names=np.array([e.name for e in ents]), held_by=np.array([str(e.held_by) for e in ents]),
                                    features=json.dumps(feats, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
                                    **{f"pts_{i}": e.pts for i, e in enumerate(ents)},
                                    **{f"rgb_{i}": e.cols for i, e in enumerate(ents)})
                self.n_looks += 1
            except Exception as ex:
                print(f"[record] model snapshot failed: {ex!r}", flush=True)
        rr = self.rr
        if rr is None:
            return
        self._time()
        try:
            for cam, cap in caps.items():
                self._log(f"cameras/{cam}/rgb", rr.Image(cap["rgb"]))
                self._log(f"cameras/{cam}/depth", rr.DepthImage(cap["depth"], meter=1.0))
            m = self.H.model
            if m.table is not None:
                b, z = m.table["bounds"], m.table["z"]
                self._log("world/table", rr.Boxes3D(centers=[[(b[0] + b[1]) / 2, (b[2] + b[3]) / 2, z - 0.01]],
                                                    half_sizes=[[(b[1] - b[0]) / 2, (b[3] - b[2]) / 2, 0.01]], colors=[200, 200, 200]))
            names = []
            for e in m.entities.values():
                if e.missing or not len(e.pts):
                    continue
                names.append(e.name)
                cols = e.cols if len(e.cols) == len(e.pts) else None
                step = max(1, len(e.pts) // 4000)
                self._log(f"world/model/{e.name}", rr.Points3D(e.pts[::step], colors=None if cols is None else cols[::step], radii=0.002))
                c, s = e.center, e.size
                self._log(f"world/model/{e.name}/box", rr.Boxes3D(centers=[c], half_sizes=[s / 2],
                                                                    labels=[e.name + (f" (held by {e.held_by})" if e.held_by else "")]))
            for old in getattr(self, "_names", []):
                if old not in names:
                    self._log(f"world/model/{old}", rr.Clear(recursive=True))
            self._names = names
        except Exception as e:
            if not getattr(self, "_warned_l", False):
                print(f"[record] look failed: {e!r}", flush=True)
                self._warned_l = True

    def finish(self, success=None):
        """Write the video (called when the judge is asked; may be called again later)."""
        if not self.jpegs:
            return None
        t0 = time.time()
        with self._off_the_clock():
            path = self._write_videos(success)
        self.spent += time.time() - t0
        return path

    def _write_videos(self, success):
        path = os.path.join(self.dir, "video.mp4")
        try:
            import cv2
            import imageio
            fps = round(1.0 / (self.every * SIM_DT))
            w = imageio.get_writer(path, fps=fps, codec="libx264", quality=7, macro_block_size=None)
            for jb in self.jpegs:
                w.append_data(cv2.imdecode(np.frombuffer(jb, np.uint8), cv2.IMREAD_COLOR)[..., ::-1])
            w.close()
            if self.twin_jpegs:
                w = imageio.get_writer(os.path.join(self.dir, "twin.mp4"), fps=fps, codec="libx264", quality=7, macro_block_size=None)
                for jb in self.twin_jpegs:
                    w.append_data(cv2.imdecode(np.frombuffer(jb, np.uint8), cv2.IMREAD_COLOR)[..., ::-1])
                w.close()
            if success is not None:
                self.event(f"judge: success={success}", level="INFO")
            return path
        except Exception as e:
            print(f"[record] video failed: {e!r}", flush=True)
            return None
