"""rsrd: the long-lived process that owns the real world, the twin and the world model.

Start:  python -m rsr.daemon --task hanging_mug --seed 0 --port 5757 --run runs/NAME
Talk:   python -m rsr.cli <command> ...   (one JSON request per connection)
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import socket
import struct
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from rsr.base import access, clock  # noqa: E402
from rsr.perception import features as F  # noqa: E402
from rsr.base import geom as G  # noqa: E402
from rsr.base.media import jpeg as _jpeg, cam_name  # noqa: E402,F401  (ablation imports _jpeg from here)
from rsr.base.policy import is_enclosed_fixture, fixture_rules, uncertainty_settings  # noqa: E402
from rsr.perception.side_cavity import fit_side_cavity, shell_witness, still_open  # noqa: E402
from rsr.state.world import WorldModel, sensor_bias  # noqa: E402
from rsr.sdk import run_program  # noqa: E402
from rsr.perception import evidence as _evidence, held as _held, look as _look  # noqa: E402
from rsr.state import snapshot as _snapshot  # noqa: E402
from rsr.state import memory as _memory  # noqa: E402


def _json_default(o):
    if isinstance(o, np.ndarray):
        return np.round(o, 5).tolist()
    if isinstance(o, (np.floating,)):
        return round(float(o), 5)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return repr(o)


class Harness:
    study = None    # Optional hooks for externally supplied study variants.
    scene_memory = None   # rsr/scene_memory.harness.SceneMemory with --scene (runner), None without

    def __init__(self, task, seed, run_dir, noise=True, record=True, platform="robotwin", debug=False, time_limit=None,
                 scene=None):
        from rsr.platforms import load as load_platform
        from rsr.motion.twin import Twin

        self.task_name, self.seed, self.run_dir = task, seed, run_dir
        os.makedirs(run_dir, exist_ok=True)
        t0 = time.time()
        self.real = load_platform(platform)(task, seed=seed, depth_noise=noise)   # the outside world, behind one interface
        try:          # Capture initial conditions before the robot moves.
            self.criteria = self.real.task_criteria()
        except Exception as e:
            self.criteria = None
            print(f"[rsrd] no task criteria: {e!r}", flush=True)
        sp = self.spec = self.real.spec()        # everything platform-specific comes from here
        arms = sp["arms"]
        # what this robot can really do (measured once by the platform check-up) bounds everything planned for it
        from rsr import checkup
        self.profile = checkup.load(sp["platform"])
        if self.profile is None:
            print(f"[rsrd] no check-up profile for {sp['platform']}: its declared joint limits are taken on trust "
                  f"(run `python -m rsr.cli checkup` once on this platform)", flush=True)
        for line in checkup.apply(sp, self.profile):
            print(f"[rsrd] measured limit {line}", flush=True)
        self.twin = Twin(sp["urdf"], sp["srdf"], sp["joint_names"], sp["link_names"], sp["base_pose7"],
                         {a: v["end_link"] for a, v in arms.items()}, {a: v["joints"] for a, v in arms.items()},
                         self.real.link_meshes(), {a: v["T_link_tcp"] for a, v in arms.items()}, sp["joint_limits"],
                         home_qpos=sp["home_qpos"], arm_spec=arms)
        # cameras: a head camera and one wrist camera per arm always exist; the rest is what this platform adds
        self.wrist_cam = {a: v["wrist_camera"] for a, v in arms.items()}
        self.fixed_cams = [sp["cameras"]["head"]] + list(sp["cameras"].get("extra", []))
        self.cams = self.fixed_cams + list(self.wrist_cam.values())
        self.home_q = self.real.qpos().copy()
        self.seg_refine = True       # used whenever its server answers: SAM2 joins pieces of one object the clustering split
        self.grasp_source = "auto"   # analytic, and GraspGen (when its server answers) only when the sampler is weak
        print("[rsrd] inverse kinematics: cuRobo, batched", flush=True)
        self.model = WorldModel()
        # where the robot stands (horizontally): the model takes in things beside the table, except on the robot's side
        self.model.robot_xy = np.mean([self.twin.shoulder(a, self.home_q)[:2] for a in self.twin.ARMS], axis=0)
        from rsr.state import world as _model_mod
        _model_mod.FREE_FN = lambda pts: self.seen_free(pts, margin=0.006)
        # what the cameras have seen is only as current as the last touch: every touch gets a tick, every frame
        # carries the tick it was taken at, and near a touch only frames taken after it say what is empty there
        self.tick = 0
        self.touch_events = []      # (tick, xyz) of recent touches
        self.gripping = {}     # arm -> entity it holds on to without carrying (a handle, an edge)
        self.gripper = self._measure_gripper()
        self.last_caps: dict = {}
        self.wrist_free_views = []
        self.cavity_wrist_caps = []
        self.cavity_cache = {}
        self.debug = debug
        self.t_start = None
        from rsr.base import config as _config
        # seconds on the task clock: given for this episode, else the platform's limit for this task, else the default
        own = None
        try:
            own = self.real.time_limit_s()
        except Exception as e:
            print(f"[rsrd] platform time limit unavailable: {e!r}", flush=True)
        self.time_limit = float(time_limit) if time_limit else float(own) if own else _config.TIME_LIMIT_S
        self.overhead0 = 0.0        # the platform's overhead (sim_overhead_s) when the clock started
        self.timed_out = False
        self.latched_clock = None   # task clock at which the benchmark's own check first held (it latches, as in its evaluation)
        self.timeline = []
        self.success = None
        self.fixed_cam_poses = {}   # where the fixed cameras stand (scene memory is kept only while they stay there)
        for cam in self.cams:   # first frames compile shaders; do it before the clock starts
            cap = self.real.capture(cam)
            if cam in self.fixed_cams and isinstance(cap, dict) and "cam2world" in cap:
                self.fixed_cam_poses[cam] = np.asarray(cap["cam2world"], dtype=float)
        try:
            _model_mod.VIEWER = np.array(self.real.capture(self.fixed_cams[0])["cam2world"][:3, 3], dtype=float)
        except Exception:
            pass
        if scene:   # scene memory: the model starts from the one the last task in this scene ended with; this task's
            #         looks check it, and the runner has it saved again at the end (scene_save)
            from rsr.scene_memory.harness import SceneMemory
            self.scene_memory = SceneMemory.open(self, scene)
        self.rec = None
        if record:
            try:
                from rsr.record import Recorder
                self.rec = Recorder(self, run_dir, every=self.real.on_step_every, debug=debug)
                self.rec.frame()                       # compiles the observer camera's shaders too
                self.rec.jpegs.clear()
                self.rec.twin_jpegs.clear()
                self.real.on_step = self.rec.frame
            except Exception as e:
                print(f"[rsrd] recording disabled: {e!r}", flush=True)
        self.boot_s = time.time() - t0

    # ------------------------------------------------------------------ robot facts
    def _measure_gripper(self):
        """Finger geometry in the TCP frame, read from the robot's own model at the open state."""
        q = self.real.qpos()
        fk = self.twin.fk_all(q)
        a0 = self.twin.ARMS[0]
        T = self.twin.tcp(a0, q)
        fingers = []
        for n in self.spec["arms"][a0]["finger_links"]:
            if n in self.twin.link_pts:
                fingers.append(G.transform(G.inv(T) @ fk[n], self.twin.link_pts[n]))
        if len(fingers) < 2:
            return {"max_gap": 0.07, "finger_len": 0.05, "finger_thick": 0.01, "finger_width": 0.02, "tip_x": 0.0}
        a, b = fingers
        if a[:, 1].mean() < b[:, 1].mean():
            a, b = b, a
        inner_gap = float(a[:, 1].min() - b[:, 1].max())
        allp = np.concatenate(fingers)
        tip_x = float(allp[:, 0].max())
        # measure the fingers where they actually meet objects: the last 3 cm before the tip
        ta = a[a[:, 0] > tip_x - 0.03]
        tall = allp[allp[:, 0] > tip_x - 0.03]
        inner_gap = float(ta[:, 1].min() - b[b[:, 0] > tip_x - 0.03][:, 1].max())
        # The model's open fingers are where the robot starts; what open() really reaches can be less (measured by the
        # platform check-up). Plans must fit the opening the hand will actually have.
        opened = [g.get("open_gap_m") for g in ((self.profile or {}).get("gripper") or {}).values() if g.get("open_gap_m")]
        if opened:
            inner_gap = min(inner_gap, min(opened))
        # how firmly the closed fingers hold, by how far apart they stopped (a position-controlled gripper squeezes like
        # a spring): platform facts from its profile
        hold = (self.profile or {}).get("hold") or {}
        return {"max_gap": round(max(inner_gap, 0.02), 4),
                "weak_below_m": float(hold.get("weak_below_m", 0.012)), "firm_from_m": float(hold.get("firm_from_m", 0.025)),
                "finger_len": round(float(min(0.07, tip_x - allp[:, 0].min())), 4),
                "finger_thick": round(float(np.ptp(ta[:, 1])), 4),
                "finger_width": round(float(np.ptp(tall[:, 2])), 4),
                "tip_x": round(tip_x, 4),
                "note": "TCP frame: +x approach, +y closing axis. Fingers span x in [tip_x - finger_len, tip_x]."}

    def info(self):
        q = self.real.qpos()
        arms = {}
        for a in self.twin.ARMS:
            T = self.twin.tcp(a, q)
            arms[a] = {"tcp_position": np.round(T[:3, 3], 4), "approach_dir(+x)": np.round(T[:3, 0], 3),
                       "closing_axis(+y)": np.round(T[:3, 1], 3), "finger_gap_m": round(self.real.finger_gap(a), 4),
                       "holding": (self.twin.held(a) or {}).get("name") or
                                  (f"gripping part of {self.gripping[a]}" if a in self.gripping else None)}
        for a in self.twin.ARMS:
            sh = self.twin.shoulder(a, q)
            arms[a]["shoulder"] = np.round(sh, 3)
            arms[a]["reach_m"] = 0.6
        return {"task": self.task_name, "arms": arms, "gripper": self.gripper, "cameras": list(self.cams), "fixed_cameras": list(self.fixed_cams), "platform": self.spec["platform"],
                "model": self.model.summary(), "elapsed_s": self.elapsed(), "time_limit_s": self.time_limit}

    def _overhead(self):
        try:
            return float(self.real.sim_overhead_s()) + clock.excluded_s()
        except Exception:
            return 0.0

    def clock(self):
        """The task clock, unrounded: wall time since the first command, less what the platform reports a real robot
        would not have spent (a slow simulator's stepping and rendering)."""
        if self.t_start is None:
            return None
        return time.time() - self.t_start - max(0.0, self._overhead() - self.overhead0)

    def elapsed(self):
        c = self.clock()
        return None if c is None else round(c, 1)

    def wall(self):
        return None if self.t_start is None else round(time.time() - self.t_start, 1)

    # ------------------------------------------------------------------ snapshot for rehearsal
    def snapshot(self):
        return _snapshot.snapshot(self)

    def restore(self, s):
        return _snapshot.restore(self, s)

    def touched(self, xyz):
        return _snapshot.touched(self, xyz)

    def forecast_look(self, cams):
        return _snapshot.forecast_look(self, cams)

    def observed_surface_bound(self, points):
        return _evidence.observed_surface_bound(self, points)

    def seen_free(self, pts, margin=0.006, behind=0.0, min_views=1, *, neighborhood=False):
        return _evidence.seen_free(self, pts, margin, behind, min_views, neighborhood=neighborhood)

    def side_cavity(self, entity, *, retain=True):
        return _look.side_cavity(self, entity, retain=retain)

    def sync_held(self, q=None):
        return _look.sync_held(self, q)

    # ------------------------------------------------------------------ looking
    def look(self, cams, annotate=True):
        return _look.look(self, cams, annotate)

    def project(self, cap, pts):
        return _evidence.project(self, cap, pts)

    # ------------------------------------------------------------------ describing
    def describe(self, key, rename=None):
        e = self.model.get(key)
        freed = None
        if rename:
            if self.scene_memory:      # a remembered entity not seen yet that holds the name gives it up
                freed = self.scene_memory.free_name(rename, e)
            e.name = rename
        e.features = {}
        e.described = True
        feats = dict(e.f)
        if is_enclosed_fixture(e.name, fixture_rules(self)):
            feats["side_cavity"] = self.side_cavity(e)
        self.model.version += 1
        out = {"entity": e.summary(), "features": feats, "_files": {f"{e.name}.jpg": _jpeg(self._montage(e, feats))}}
        if freed:
            out["note"] = freed
        return out

    def _montage(self, e, feats):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        P = e.pts
        C = (e.cols / 255.0) if len(e.cols) == len(P) else None
        fig, axs = plt.subplots(1, 4, figsize=(13, 3.6), dpi=80)
        views = [("top (x right, y away)", 0, 1), ("front (x right, z up)", 0, 2), ("side (y away, z up)", 1, 2)]
        for ax, (title, i, j) in zip(axs[:3], views):
            ax.scatter(P[:, i], P[:, j], s=1.5, c=C)
            cyl = feats.get("cylinder")
            if cyl:
                p0, p1 = np.array(cyl["p0"]), np.array(cyl["p1"])
                ax.plot([p0[i], p1[i]], [p0[j], p1[j]], "r-", lw=1.5)
            for r in feats.get("rods", []):
                p0, p1 = np.array(r["p0"]), np.array(r["p1"])
                ax.plot([p0[i], p1[i]], [p0[j], p1[j]], "m-", lw=2)
                if r.get("tip") is not None:
                    ax.plot([r["tip"][i]], [r["tip"][j]], "m^", ms=7)
            for k, pr in enumerate(feats.get("protrusions", [])):
                hc = np.array(pr["hole_center"])
                ax.plot([hc[i]], [hc[j]], "gx", ms=8, mew=2)
            for pl in feats.get("planes", [])[:3]:
                c, n = np.array(pl["center"]), np.array(pl["normal"])
                ax.arrow(c[i], c[j], n[i] * 0.03, n[j] * 0.03, color="c", width=0.0008)
            ax.set_title(title, fontsize=9)
            ax.set_aspect("equal")
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.3)
        ax = axs[3]
        ax.axis("off")
        best = None
        for cam, cap in self.last_caps.items():
            u, v, z = self.project(cap, P)
            Hh, Ww = cap["rgb"].shape[:2]
            ok = (z > 0.03) & (u >= 0) & (u < Ww) & (v >= 0) & (v < Hh)
            if ok.sum() > 20:
                area = (u[ok].max() - u[ok].min()) * (v[ok].max() - v[ok].min())
                if best is None or area > best[0]:
                    pad = 12
                    best = (area, cap["rgb"][max(0, int(v[ok].min()) - pad): int(v[ok].max()) + pad,
                                             max(0, int(u[ok].min()) - pad): int(u[ok].max()) + pad], cam)
        if best is not None and best[1].size:
            ax.imshow(best[1])
            ax.set_title(f"{e.name} from {best[2]} camera", fontsize=9)
        fig.suptitle("red: cylinder axis   magenta: rods (triangle = free tip)   green x: hole centre   cyan: plane normals",
                     fontsize=8)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
        import cv2
        arr = cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
        return arr

    def view(self):
        """Top and side views of the model and the robot, for a quick sanity check."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import cv2
        q = self.real.qpos()
        rp = self.twin.robot_points(q, with_base=False)
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), dpi=80)
        for ax, (i, j, title) in zip(axs, [(0, 1, "top (x right, y away)"), (0, 2, "front (x right, z up)")]):
            ax.scatter(rp[:, i], rp[:, j], s=1, c="0.7")
            for e in self.model.entities.values():
                if e.missing or not len(e.pts):
                    continue
                ax.scatter(e.pts[::3, i], e.pts[::3, j], s=1.5)
                c = e.center
                ax.text(c[i], c[j], e.name, fontsize=8)
            for a in self.twin.ARMS:
                T = self.twin.tcp(a, q)
                p = T[:3, 3]
                ax.plot([p[i]], [p[j]], "k+", ms=10)
                ax.arrow(p[i], p[j], T[i, 0] * 0.05, T[j, 0] * 0.05, color="r", width=0.001)
                ax.arrow(p[i], p[j], T[i, 1] * 0.05, T[j, 1] * 0.05, color="g", width=0.001)
                ax.text(p[i], p[j], f" {a} tcp", fontsize=7)
            ax.set_title(title, fontsize=9)
            ax.set_aspect("equal")
            ax.grid(alpha=0.3)
            ax.tick_params(labelsize=7)
        fig.suptitle("grey: robot arms   +: TCP (red = approach +x, green = closing +y)", fontsize=8)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
        arr = cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
        return {"_files": {"view.jpg": _jpeg(arr)}, "model": self.model.summary()}

    # ------------------------------------------------------------------ dispatch
    def handle(self, req):
        cmd = req.get("cmd")
        if self.t_start is None and cmd not in ("ping", "shutdown", "timeline", "criteria", "scene_save"):
            self.t_start = time.time()
            self.overhead0 = self._overhead()
        # a task has a fixed time on the clock; past it the robot takes no more commands and the task has failed
        if self.t_start is not None and not cmd.startswith("_") and cmd not in ("ping", "shutdown", "timeline", "checkup", "reload", "result", "criteria", "scene_save"):
            if self.clock() > self.time_limit and not self.success:
                self.timed_out = True
                if cmd == "done":
                    return {"success": False, "timed_out": True, "stable_after_1s": False, "elapsed_s": self.elapsed(),
                            "message": f"the {self.time_limit:.0f} s time limit has passed: this task counts as failed. Stop here."}
                raise RuntimeError(f"the {self.time_limit:.0f} s time limit has passed (clock {self.elapsed():.0f} s): the robot takes "
                                   f"no more commands and this task counts as failed. Stop here and report.")
        if cmd == "result" and hasattr(self, "images"):
            self.images.raw("result")
        if self.study is not None:
            reply = self.study.command(self, req)
            if reply is not None:
                return reply
        if cmd == "reload":   # Reload helper modules without resetting the episode.
            import importlib
            from rsr import sdk
            from rsr.primitives import grasp
            from rsr.perception import features
            from rsr.base import geom
            for m in (geom, features, grasp, sdk):
                importlib.reload(m)
            global run_program
            run_program = sdk.run_program
            _memory.of(self).pop("_grasp_cache", None)
            return {"ok": True}
        if cmd == "_gt":      # Operator access to simulator state.
            return self.real.debug_truth()
        if cmd == "checkup":  # once per platform: measure what the robot can really do and store it as the platform profile
            from rsr import checkup
            prof = checkup.run(self)
            return {"platform": prof["platform"], "joint_limits": prof["joint_limits"], "notes": prof["notes"],
                    "gripper": prof["gripper"], "took_s": prof["took_s"], "file": checkup.profile_path(prof["platform"]),
                    "unexplained_stops": [r for r in prof["sweeps"] if r["stopped"] and not r.get("explained_by")]}
        if cmd == "scene_save":   # the runner, once the task is over (--scene): the model is kept for the next task here
            if self.scene_memory is None:
                raise ValueError("this harness was started without --scene: there is no scene memory to save")
            return self.scene_memory.save()
        if cmd == "_set":     # Update a runtime setting and invalidate cached grasps.
            setattr(self, req["key"], req["value"])
            _memory.of(self).pop("_grasp_cache", None)
            return {"ok": True, req["key"]: req["value"]}
        if cmd == "_dump":    # Export camera frames and scene geometry for offline analysis.
            d = req.get("dir") or os.path.join(self.run_dir, "dump")
            os.makedirs(d, exist_ok=True)
            tag = f"{self.task_name}_s{self.seed}"
            for cam, cap in self.last_caps.items():
                np.savez_compressed(os.path.join(d, f"{tag}_{cam}.npz"), rgb=cap["rgb"], depth=cap["depth"].astype(np.float32),
                                    valid=cap["valid"], K=cap["K"], cam2world=cap["cam2world"])
            ents = [e for e in self.model.entities.values() if not e.missing and len(e.pts)]
            np.savez_compressed(os.path.join(d, f"{tag}_entities.npz"), table_z=self.model.table["z"],
                                names=np.array([e.name for e in ents]),
                                **{f"pts_{e.name}": e.pts for e in ents}, **{f"rgb_{e.name}": e.cols for e in ents})
            gt = {}
            try:   # ground-truth actor poses, for scoring pose estimators offline
                for k, a in vars(getattr(self.real, "task", None)).items():
                    if hasattr(a, "get_pose") and hasattr(a, "get_functional_point"):
                        gt[k] = np.r_[a.get_pose().p, a.get_pose().q]
            except Exception:
                pass
            np.savez_compressed(os.path.join(d, f"{tag}_gt.npz"), **gt)
            return {"dir": d, "cams": list(self.last_caps), "entities": [e.name for e in ents], "gt": list(gt)}
        if cmd == "ping":
            return {"ok": True, **(self.study.ping() if self.study is not None else {}),
                    "task": self.task_name, "boot_s": round(self.boot_s, 1), "time_limit_s": self.time_limit,
                    "instruction": self.spec.get("instruction"), "elapsed_s": self.elapsed(),
                    # wall seconds since the agent's last command ended (an answered ping: no command is running now)
                    "idle_s": None if getattr(self, "last_cmd_end", None) is None else round(time.time() - self.last_cmd_end, 1),
                    **({"scene": self.scene_memory.start} if self.scene_memory else {})}
        if cmd == "criteria":      # Operator request. Reading the snapshot does not start the clock.
            return {"text": self.criteria}
        if cmd == "info":
            self.sync_held()
            return self.info()
        if cmd == "look":
            return self.look(req.get("cams") or list(self.fixed_cams))
        if cmd == "describe":
            return self.describe(req["entity"], req.get("name"))
        if cmd == "split":     # the agent: this entity is two objects that touch
            a, b = self.model.split(req["entity"], req.get("at"))
            return {"entities": [a.summary(), b.summary()],
                    "note": f"{a.name} was divided into {a.name} and {b.name}; both are kept apart from now on"}
        if cmd == "name":
            e = self.model.get(req["entity"])
            # scene memory: a remembered entity not seen yet that holds the name gives it up
            freed = self.scene_memory.free_name(req["name"], e) if self.scene_memory else None
            e.name = req["name"]
            return {"entity": e.summary(), **({"note": freed} if freed else {})}
        if cmd == "view":
            return self.view()
        if cmd == "run":
            return run_program(self, req["code"], bool(req.get("commit")))
        if cmd == "done":
            j = self.real.judge()
            self.success = j["success"]
            out = {"success": j["success"], "stable_after_1s": j["stable"], "elapsed_s": self.elapsed(),
                   "sim_steps": self.real.sim_steps}
            if self.rec is not None:      # after the clock has been read: writing the video is not task time
                self.rec.caption = f"judge: {'SUCCESS' if j['success'] else 'not yet'}"
                self.real.settle(100)
                self.rec.finish(j["success"])
                out["recording_overhead_s"] = round(self.rec.spent, 1)
            return out
        if cmd == "timeline":
            return {"timeline": self.timeline, "elapsed_s": self.elapsed(), "success": self.success}
        if cmd == "result":   # the episode's outcome, for the runner: never moves the robot, allowed after the time limit
            ok = self.latched_clock is not None and self.latched_clock <= self.time_limit
            if self.rec is not None and self.rec.jpegs and not os.path.exists(os.path.join(self.run_dir, "video.mp4")):
                self.rec.finish(ok)      # the agent never asked the judge: the video is still written
            out = {"success": bool(ok), "success_at_clock_s": self.latched_clock, "elapsed_s": self.elapsed(),
                   "uncertainty": uncertainty_settings(),
                   "wall_s": self.wall(), "sim_overhead_s": round(max(0.0, self._overhead() - self.overhead0), 1),
                   "time_limit_s": self.time_limit, "timed_out": bool(self.timed_out or (self.elapsed() or 0) > self.time_limit),
                   "judge_asked": self.success is not None, "judge_said": self.success, "sim_steps": self.real.sim_steps,
                   "commands": len(self.timeline), "task": self.task_name, "seed": self.seed,
                   "platform": self.spec.get("platform"), "task_config": self.spec.get("task_config")}
            try:      # what else the platform reports about the episode (the benchmark's own score, step budget)
                out.update(self.real.episode_report() or {})
            except Exception:
                pass
            return out
        raise ValueError(f"unknown command {cmd!r}")


def _recv(conn):
    hdr = b""
    while len(hdr) < 4:
        c = conn.recv(4 - len(hdr))
        if not c:
            return None
        hdr += c
    n = struct.unpack("!I", hdr)[0]
    buf = b""
    while len(buf) < n:
        c = conn.recv(min(1 << 20, n - len(buf)))
        if not c:
            return None
        buf += c
    return json.loads(buf.decode())


def _send(conn, obj):
    data = json.dumps(obj, default=_json_default).encode()
    conn.sendall(struct.pack("!I", len(data)) + data)


def main():
    import faulthandler      # a native crash (an assertion in a solver library) still leaves the Python stack in the log
    faulthandler.enable()
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--port", type=int, default=5757)
    ap.add_argument("--run", default=None)
    ap.add_argument("--no-noise", action="store_true")
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--time-limit", type=float, default=None, help="seconds a task may take on the clock before it counts "
                    "as failed (default: RSR_TIME_LIMIT or 900)")
    ap.add_argument("--debug", action="store_true", help="also export the reconstructed scene, detailed timings, the "
                    "twin's view of the execution, a Rerun recording and every command with its full reply")
    ap.add_argument("--platform", default=None, help="backend in rsr.platforms (default: RSR_PLATFORM or robotwin)")
    ap.add_argument("--scene", default=None, help="scene memory: start from the world model kept in this directory by "
                    "the last task in the same scene, and keep this task's there when the runner says so (scene_save)")
    a = ap.parse_args()
    run_dir = a.run or os.path.join(HERE, "runs", f"{a.task}_s{a.seed}_{time.strftime('%m%d_%H%M%S')}")
    from rsr.base import config
    args = (a.task, a.seed, run_dir)
    kwargs = dict(noise=not a.no_noise, record=not a.no_record, platform=a.platform or config.PLATFORM,
                  debug=a.debug or os.environ.get("RSR_DEBUG_EXPORT") == "1", time_limit=a.time_limit)
    if a.scene:
        kwargs["scene"] = os.path.abspath(os.path.expanduser(a.scene))
    variant = os.environ.get("RSR_STUDY_VARIANT") or None
    if variant is None:          # the main system: sdk.DEFAULT_POLICY, auto-inspection on, research images
        from rsr.images import attach
        from rsr.runtime.search import PathPool
        H = Harness(*args, **kwargs)
        t0 = time.monotonic()
        H.path_pool = PathPool(H.twin)
        H.boot_s += time.monotonic() - t0
        attach(H)
    else:  # Load the selected study variant.
        try:
            from ablation.variants import start
        except ModuleNotFoundError as e:
            if e.name != "ablation":
                raise
            raise ModuleNotFoundError("RSR_STUDY_VARIANT is set but the ablation package is not on PYTHONPATH") from e
        H = start(variant, Harness, *args, **kwargs)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", a.port))
    # `run` executes what it is sent, so the port takes requests only with this harness's token (rsr/base/access.py):
    # the operator token gives every command, the agent's token only the commands of its manual
    token = access.new_token(a.port)
    srv.listen(4)
    print(f"[rsrd] ready task={a.task} seed={a.seed} port={a.port} boot={H.boot_s:.1f}s run={run_dir}", flush=True)
    tl_path = os.path.join(run_dir, "timeline.jsonl")
    while True:
        conn, _ = srv.accept()
        try:
            req = _recv(conn)
            if req is None:
                continue
            role = access.role_of(req.pop("token", None), token)
            if role is None:
                print(f"[rsrd] refused {req.get('cmd')!r}: no token of this harness", flush=True)
                _send(conn, {"error": "not authorised: this harness takes commands only from its owner's runner and agent "
                                      "(the request carried no token, or not this harness's token; see docs/GUIDE.md, Security)"})
                continue
            if role == "agent" and req.get("cmd") not in access.AGENT_COMMANDS:
                print(f"[rsrd] refused {req.get('cmd')!r}: not a command of the agent", flush=True)
                _send(conn, {"error": f"unknown command {req.get('cmd')!r}: the robot's commands are "
                                      f"{', '.join(access.AGENT_COMMANDS)}"})
                continue
            t0 = time.time()
            if H.debug and req.get("cmd") == "run":      # kept before it runs: a program that crashes the harness is not lost
                with open(os.path.join(run_dir, f"program_{len(H.timeline):03d}.py"), "w") as f:
                    f.write(req.get("code", ""))
            if req.get("cmd") == "shutdown":
                refused = H.study.shutdown(req, run_dir) if H.study is not None else None
                if refused is not None:
                    _send(conn, refused)
                    continue
                _send(conn, {"ok": True})
                break
            try:
                res = H.handle(req)
                if req.get("cmd") == "done" and hasattr(H, "images"):
                    H.images.raw("done")
                ok = True
            except Exception as e:
                res = {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc(limit=5)}
                ok = False
            dt = round(time.time() - t0, 2)
            if req.get("cmd") not in ("ping", "result", "timeline", "criteria") and not str(req.get("cmd", "")).startswith("_"):
                H.last_cmd_end = time.time()       # the agent's last command (for the runner's watchdog: see ping)
            res["_took_s"] = dt
            if H.latched_clock is None and getattr(H.real, "latched", False) and H.t_start is not None:
                H.latched_clock = H.elapsed()     # first seen at the end of this command
            res["_elapsed_s"] = H.elapsed()
            entry = {"t": round(t0, 2), "cmd": req.get("cmd"), "took_s": dt, "ok": ok, "elapsed_s": H.elapsed(),
                     "args": {k: (v if k != "code" else f"<{len(v)} chars>") for k, v in req.items() if k != "cmd"}}
            if req.get("cmd") == "run":
                rh = res.get("rehearsal") or {}
                ex = res.get("executed") or {}
                entry["verdict"] = rh.get("verdict")
                entry["ran_steps"] = ex.get("ran_steps")
                entry["path_search"] = {phase: part["path_search"] for phase, part in
                                        (("rehearsal", rh), ("executed", ex)) if "path_search" in part}
            if req.get("cmd") != "timeline":
                H.timeline.append(entry)
                with open(tl_path, "a") as f:
                    f.write(json.dumps(entry, default=_json_default) + "\n")
                if H.debug:
                    # full replies (without images), so a run can be studied afterwards
                    with open(os.path.join(run_dir, "replies.jsonl"), "a") as f:
                        f.write(json.dumps({"i": len(H.timeline) - 1, "cmd": req.get("cmd"), "elapsed_s": H.elapsed(),
                                            "reply": {k: v for k, v in res.items() if k != "_files"}},
                                           default=_json_default) + "\n")
                    if H.rec is not None:        # where the time of this command went
                        tm = {"i": len(H.timeline) - 1, "cmd": req.get("cmd"), "took_s": dt, "clock_s": H.elapsed(),
                              "args": entry["args"]}
                        if req.get("cmd") == "run":
                            ex, rh = res.get("executed") or {}, res.get("rehearsal") or {}
                            tm["spent"] = ex.get("spent")
                            tm["rehearsal_steps"] = [{k: st.get(k) for k in ("i", "op", "arm", "label", "verdict", "path", "plan_s", "duration_s")}
                                                     for st in rh.get("steps", [])]
                            tm["real_steps"] = [{k: st.get(k) for k in ("i", "op", "arm", "label", "verdict", "path", "plan_s", "duration_s",
                                                                         "executed", "reached_err_mm")} for st in ex.get("steps", [])]
                        elif isinstance(res.get("timing"), dict):
                            tm["timing"] = res["timing"]
                        H.rec.timing(tm)
            _send(conn, res)
        except Exception:
            traceback.print_exc()
        finally:
            conn.close()
    if variant is None:
        H.path_pool.close()
    srv.close()
    access.drop_token(a.port)
    sys.stdout.flush()
    os._exit(0)          # the simulator and recorder keep threads alive; the episode is over


if __name__ == "__main__":
    main()
