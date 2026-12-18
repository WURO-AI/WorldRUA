"""Platform backend: one RoboTwin 2.0 task running in SAPIEN, with the aloha-agilex dual-arm robot.

Only sensor data (RGB-D, joint encoders) and robot commands cross this
boundary. Ground-truth object state stays inside; the single exception is
`judge()`, which reports task success and nothing else.
"""
from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import os
import sys
import types
from unittest.mock import MagicMock

import numpy as np

from rsr.base import config
from rsr.platforms.base import Platform

ROBOTWIN = os.environ.get("ROBOTWIN_ROOT", os.path.join(config.ROOT, "third_party", "RoboTwin"))


class _GripperPlanner:
    """Stand-in for RoboTwin's planners. We plan motion ourselves, in the twin."""

    def plan_grippers(self, now_val, target_val, num_step=120):
        vals = np.linspace(now_val, target_val, num_step)
        return {"num_step": num_step, "per_step": (target_val - now_val) / num_step, "result": vals}


class _StubModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return MagicMock()


class _CuroboStubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """RoboTwin imports cuRobo at module level. We do not use it (planning happens in the twin,
    on the CPU), so its imports are satisfied with inert stand-ins."""

    def find_spec(self, fullname, path, target=None):
        if fullname == "curobo" or fullname.startswith("curobo."):
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        m = _StubModule(spec.name)
        m.__path__ = []
        return m

    def exec_module(self, module):
        pass


def _set_planner_stub(self, scene=None):
    self.communication_flag = False
    self.left_planner = _GripperPlanner()
    self.right_planner = _GripperPlanner()


def _pose7_to_T(v):
    from rsr.base import geom as G
    return G.pose7_to_T(np.asarray(v, dtype=float))


class RoboTwin(Platform):
    def __init__(self, task_name: str, seed: int = 0, cam_type: str | None = None,
                 depth_noise: bool = True, rng_seed: int = 0):
        self.task_name, self.seed = task_name, seed
        self.depth_noise = depth_noise
        self.rng = np.random.default_rng(rng_seed)
        self.sim_steps = 0
        self.on_step, self.on_step_every = None, 50     # optional observer of the running simulation (recording)
        self.latched, self.latched_at = False, None

        os.chdir(ROBOTWIN)
        if ROBOTWIN not in sys.path:
            sys.path.insert(0, ROBOTWIN)
        import sapien
        import yaml

        # Rasterisation instead of ray tracing: ~50x faster and a fraction of the VRAM.
        _orig_shader = sapien.render.set_camera_shader_dir
        sapien.render.set_camera_shader_dir = lambda d: _orig_shader("default")

        # the simulator's own planner wants cuRobo at import time; where it is not installed, a stub stands in
        # (the harness plans for itself). Where it is installed, leave it alone: the harness uses it too.
        import importlib.util
        if importlib.util.find_spec("curobo") is None and not any(isinstance(f, _CuroboStubFinder) for f in sys.meta_path):
            sys.meta_path.insert(0, _CuroboStubFinder())
        from envs.robot import robot as robot_mod
        robot_mod.Robot.set_planner = _set_planner_stub
        from envs._GLOBAL_CONFIGS import CONFIGS_PATH

        # The benchmark's own task configuration decides the scene: "demo_clean", or "demo_randomized" (cluttered
        # table, random background, light and table height). Seeds are the benchmark's too (see new_run / the
        # episode lists under benches/robotwin_eval). The one setting of ours is the camera resolution: the same
        # D435 the benchmark uses, at 640x480 instead of 320x240 (RSR_ROBOTWIN_CAM=D435 for the benchmark's own).
        task_config = os.environ.get("RSR_ROBOTWIN_CONFIG", "demo_clean")
        cam_type = cam_type or os.environ.get("RSR_ROBOTWIN_CAM", "Large_D435")
        self.task_config = task_config
        with open(os.path.join(CONFIGS_PATH, f"{task_config}.yml"), "r", encoding="utf-8") as f:
            args = yaml.safe_load(f)
        with open(os.path.join(CONFIGS_PATH, "_embodiment_config.yml"), "r", encoding="utf-8") as f:
            emb = yaml.safe_load(f)
        robot_file = os.path.join(ROBOTWIN, emb["aloha-agilex"]["file_path"])
        with open(os.path.join(robot_file, "config.yml"), "r", encoding="utf-8") as f:
            emb_cfg = yaml.safe_load(f)
        for cam in emb_cfg["static_camera_list"]:
            cam["type"] = cam_type
        args.update(
            task_name=task_name, left_robot_file=robot_file, right_robot_file=robot_file,
            dual_arm_embodied=True, left_embodiment_config=emb_cfg, right_embodiment_config=emb_cfg,
            embodiment_name="aloha-agilex", task_config=task_config, eval_mode=True, render_freq=0, save_data=False,
            collect_data=False, eval_video_log=False, save_freq=None, need_plan=True,
        )
        args["camera"]["head_camera_type"] = cam_type
        args["camera"]["wrist_camera_type"] = cam_type
        self.robot_file, self.emb_cfg = robot_file, emb_cfg

        mod = importlib.import_module(f"envs.{task_name}")
        self.task = getattr(mod, task_name)()
        self.task.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args)
        self.robot = self.task.robot
        self.art = self.robot.left_entity
        self.joint_names = [j.get_name() for j in self.art.get_active_joints()]
        self.link_names = [l.get_name() for l in self.art.get_links()]
        self._cams = {
            "left_wrist": self.task.cameras.left_camera,
            "right_wrist": self.task.cameras.right_camera,
        }
        for cam, name in zip(self.task.cameras.static_camera_list, self.task.cameras.static_camera_name):
            self._cams[name.replace("_camera", "")] = cam
        self.settle(60)

    # ------------------------------------------------------------------ what this platform is
    def spec(self) -> dict:
        """The platform description the harness is built from. Every backend (another simulator, a real robot)
        provides the same thing: its arms (joints, links, TCP, fingers, wrist camera), its cameras (a head
        camera and one wrist camera per arm are required; anything else is an extra this platform happens
        to have), and the files that describe the robot."""
        r = self.robot
        arms = {}
        for a, pre in (("left", "fl_"), ("right", "fr_")):
            end = r.left_move_group if a == "left" else r.right_move_group
            T_link_tcp = np.linalg.inv(self.link_pose(end)) @ _pose7_to_T(self.tcp_pose(a))
            arms[a] = {
                "joints": list(r.left_arm_joints_name if a == "left" else r.right_arm_joints_name),
                "end_link": end, "T_link_tcp": T_link_tcp,
                "links": [n for n in self.link_names if n.startswith(pre) or n == f"{a}_camera"],
                "finger_links": [pre + "link7", pre + "link8"],
                "base_link": pre + "base_link", "shoulder_link": pre + "link1",
                "camera_link": f"{a}_camera", "wrist_camera": f"{a}_wrist",
                "curobo_cfg": config.render(os.path.join(config.ROBOTS, "aloha-agilex", f"curobo_{a}.yml"),
                                            f"robots/aloha-agilex/curobo_{a}.yml", ROBOTWIN_ROOT=ROBOTWIN),
            }
        fixed = [n for n in self._cams if not n.endswith("_wrist")]
        limits = self.joint_limits()      # as declared by the robot's files; the platform check-up measures the real ones
        return {
            "platform": "robotwin2/aloha-agilex", "task_config": self.task_config,
            "urdf": os.path.join(os.getcwd(), r.left_urdf_path), "srdf": os.path.join(os.getcwd(), r.left_srdf_path),
            "joint_names": list(self.joint_names), "link_names": list(self.link_names),
            "base_pose7": np.concatenate([r.left_entity_origion_pose.p, r.left_entity_origion_pose.q]),
            "arms": arms,
            "cameras": {"head": "head", "extra": [n for n in fixed if n != "head"]},
            "joint_limits": limits, "home_qpos": self.qpos(),
        }

    def observer_frame(self):
        """A third-person RGB picture of the scene for recordings, or None if this platform has no such view."""
        cam = getattr(self.task.cameras, "world_camera1", None)
        if cam is None:
            return None
        if not getattr(self, "_observer_set", False):
            import sapien
            eye, target = np.array([0.95, 0.55, 1.75]), np.array([0.0, -0.12, 0.82])
            fwd = (target - eye) / np.linalg.norm(target - eye)
            left = np.cross([0, 0, 1.0], fwd)
            left /= np.linalg.norm(left)
            M = np.eye(4)
            M[:3, :3] = np.stack([fwd, left, np.cross(fwd, left)], axis=1)
            M[:3, 3] = eye
            cam.entity.set_pose(sapien.Pose(M))
            self._observer_set = True
        self.task._update_render()
        cam.take_picture()
        rgba = cam.get_picture("Color")
        return (rgba[..., :3] * 255).clip(0, 255).astype(np.uint8)

    def observer_camera(self):
        """(K, cam2world, width, height) of the observer view, so that the harness can draw its own model from it."""
        cam = getattr(self.task.cameras, "world_camera1", None)
        if cam is None or not getattr(self, "_observer_set", False):
            return None
        return (np.array(cam.get_intrinsic_matrix(), dtype=float), np.array(cam.get_model_matrix(), dtype=float),
                int(cam.get_width()), int(cam.get_height()))

    def task_criteria(self) -> str | None:
        """This task's check_success written out for this episode (rsr/platforms/robotwin_criteria.py)."""
        from .robotwin_criteria import describe
        return describe(self.task_name, self.task)

    def debug_truth(self) -> dict:
        """Return simulator state for operator diagnostics."""
        t, out = self.task, {}
        for k, a in list(vars(t).items()):
            if hasattr(a, "get_pose") and hasattr(a, "get_functional_point") and k != "wall":
                try:
                    out[k] = {"p": np.round(a.get_pose().p, 4), "q": np.round(a.get_pose().q, 4)}
                    out[k]["fp0"] = np.round(a.get_functional_point(0), 4)
                except Exception as e:
                    out[k + "_err"] = repr(e)
                try:
                    out[k]["qpos"] = np.round(a.get_qpos(), 4)
                    out[k]["qlimits"] = np.round(a.get_qlimits(), 3)
                except Exception:
                    pass
        out["check_success_now"] = bool(t.check_success())
        out["gripper_val"] = [float(self.gripper_val("left")), float(self.gripper_val("right"))]
        return out

    def link_meshes(self) -> dict:
        return link_meshes_from_sapien(self.art)

    # ------------------------------------------------------------------ sensing
    def qpos(self) -> np.ndarray:
        return np.array(self.art.get_qpos(), dtype=float)

    def joint_limits(self) -> dict:
        out = {}
        for j in self.art.get_active_joints():
            lim = np.asarray(j.get_limits(), dtype=float).reshape(-1, 2)
            if len(lim):
                out[j.get_name()] = (float(lim[0, 0]), float(lim[0, 1]))
        return out

    def gripper_val(self, arm: str) -> float:
        return float(self.robot.get_left_gripper_val() if arm == "left" else self.robot.get_right_gripper_val())

    OPEN_GAP_M = 0.0766      # the fingers' opening at command 1.0 (check-up, platform_memory/robotwin2_aloha-agilex.json)

    def gripper_value(self, arm: str, gap: float) -> float:
        """The command that leaves the fingers gap apart: RoboTwin's gripper command is linear in the finger joints,
        and fully open is 76.6 mm here (not the 88 mm the base class assumes)."""
        return float(np.clip(gap / self.OPEN_GAP_M, 0.0, 1.0))

    def finger_gap(self, arm: str) -> float:
        """Measured opening of the fingers in metres (encoder reading)."""
        joints = self.robot.left_gripper if arm == "left" else self.robot.right_gripper
        names = self.joint_names
        q = self.qpos()
        return float(sum(abs(q[names.index(j[0].get_name())]) for j in joints))

    def tcp_pose(self, arm: str) -> np.ndarray:
        v = self.robot.get_left_tcp_pose() if arm == "left" else self.robot.get_right_tcp_pose()
        return np.array(v, dtype=float)  # x y z qw qx qy qz

    def link_pose(self, name: str) -> np.ndarray:
        link = self.art.find_link_by_name(name)
        return link.get_entity_pose().to_transformation_matrix()

    def capture(self, cam: str) -> dict:
        """One RGB-D frame. Points are returned in the world frame; depth carries sensor noise."""
        c = self._cams[cam]
        self.task._update_render()
        c.take_picture()
        rgba = c.get_picture("Color")
        rgb = (rgba[..., :3] * 255).clip(0, 255).astype(np.uint8)
        pos = c.get_picture("Position")  # camera (OpenGL) frame
        xyz = np.array(pos[..., :3], dtype=np.float64)
        valid = pos[..., 3] < 1
        depth = -xyz[..., 2]
        valid &= (depth > 0.03) & (depth < 3.0)
        if self.depth_noise:
            sigma = 0.0004 + 0.0020 * depth ** 2  # D435-like: 0.5 mm at 0.2 m, 2.4 mm at 1 m
            noisy = depth + self.rng.normal(0.0, 1.0, depth.shape) * sigma
            scale = np.where(valid, noisy / np.maximum(depth, 1e-6), 1.0)
            xyz = xyz * scale[..., None]
            depth = noisy
        model = np.array(c.get_model_matrix(), dtype=np.float64)  # camera(GL) -> world
        world = xyz @ model[:3, :3].T + model[:3, 3]
        return {
            "cam": cam, "rgb": rgb, "depth": np.where(valid, depth, 0.0).astype(np.float32),
            "valid": valid, "xyz": world.astype(np.float32),
            "K": np.array(c.get_intrinsic_matrix(), dtype=np.float64), "cam2world": model,
            "qpos": self.qpos(),
        }

    # ------------------------------------------------------------------ acting
    def _step(self, n: int = 1):
        for _ in range(n):
            self.task.scene.step()
            self.sim_steps += 1
            if self.on_step is not None and self.sim_steps % self.on_step_every == 0:
                self.on_step()
            # RoboTwin's evaluation latches success the first time the task's own check passes
            if not self.latched and self.sim_steps % 10 == 0:
                try:
                    if self.task.check_success():
                        self.latched = True
                        self.latched_at = self.sim_steps
                except Exception:
                    pass

    def settle(self, n: int = 100):
        self.robot._entity_qf(self.art)
        self._step(n)

    def execute(self, paths: dict, guard: dict | None = None) -> dict:
        """Run joint trajectories. paths = {arm: {"position": (N,6), "velocity": (N,6)}}.
        guard = {"arm": .., "err": rad}: stop when that arm's joint tracking error exceeds `err`
        (the arm has met resistance). Returns the final tracking error per arm."""
        n = max(p["position"].shape[0] for p in paths.values())
        stopped_at = None
        for i in range(n):
            for arm, p in paths.items():
                k = min(i, p["position"].shape[0] - 1)
                vel = p["velocity"][k] if i < p["position"].shape[0] else np.zeros(6)
                self.robot.set_arm_joints(p["position"][k], vel, arm)
            self._step(1)
            if guard is not None and i % 5 == 0 and i > 20:
                if self.tracking_error(guard["arm"]) > guard["err"]:
                    stopped_at = i
                    q_now = self.arm_qpos(guard["arm"])
                    self.robot.set_arm_joints(q_now, np.zeros(6), guard["arm"])
                    break
        for arm, p in paths.items():
            if stopped_at is None:
                self.robot.set_arm_joints(p["position"][-1], np.zeros(6), arm)
        self.settle(40)
        return {"steps": n if stopped_at is None else stopped_at, "stopped": stopped_at is not None,
                "tracking_error": {a: self.tracking_error(a) for a in paths}}

    def arm_joint_idx(self, arm: str):
        names = self.robot.left_arm_joints_name if arm == "left" else self.robot.right_arm_joints_name
        return [self.joint_names.index(n) for n in names]

    def arm_qpos(self, arm: str) -> np.ndarray:
        return self.qpos()[self.arm_joint_idx(arm)]

    def tracking_error(self, arm: str) -> float:
        joints = self.robot.left_arm_joints if arm == "left" else self.robot.right_arm_joints
        target = np.array([float(j.get_drive_target()[0]) for j in joints])
        return float(np.abs(target - self.arm_qpos(arm)).max())

    def gripper(self, arm: str, val: float, steps: int = 120) -> dict:
        """val in [0,1]: 1 open, 0 closed. Returns the measured finger gap afterwards."""
        now = self.gripper_val(arm)
        seq = np.linspace(now, val, steps)
        per = (val - now) / steps
        for v in seq:
            self.robot.set_gripper(float(v), arm, per if per != 0 else 0.1)
            self._step(1)
        # The ramp keeps the drive target within one step of the fingers, so once they stop on an object it squeezes
        # with almost no force. Hold it the way the benchmark's own policy interface does (set_gripper with its default
        # lead, every control step in its evaluation loop): the target stays that far ahead of where the fingers are.
        self.robot.set_gripper(float(val), arm)
        self.settle(60)
        return {"gap": self.finger_gap(arm), "val": self.gripper_val(arm)}

    # ------------------------------------------------------------------ judging
    def judge(self, settle_steps: int = 250) -> dict:
        """success: RoboTwin's criterion (its check passed at some point, as in its own evaluation).
        stable: the check still passes one second later, with everything at rest."""
        self.settle(settle_steps)
        stable = bool(self.task.check_success())
        return {"success": bool(self.latched or stable), "stable": stable}


def link_meshes_from_sapien(articulation) -> dict:
    """Collision geometry of every link in the link frame, read from the loaded URDF."""
    out = {}
    for link in articulation.get_links():
        verts_all, tris_all, off = [], [], 0
        for shape in link.get_collision_shapes():
            try:
                v = np.asarray(shape.get_vertices(), dtype=float) * np.asarray(shape.get_scale(), dtype=float)
                t = np.asarray(shape.get_triangles(), dtype=int)
            except Exception:
                try:
                    hs = np.asarray(shape.get_half_size(), dtype=float)
                    v = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * hs
                    t = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
                except Exception:
                    continue
            Tl = shape.get_local_pose().to_transformation_matrix()
            v = v @ Tl[:3, :3].T + Tl[:3, 3]
            verts_all.append(v)
            tris_all.append(t + off)
            off += len(v)
        if verts_all:
            out[link.get_name()] = (np.concatenate(verts_all), np.concatenate(tris_all))
        else:
            out[link.get_name()] = (np.zeros((0, 3)), np.zeros((0, 3), dtype=int))
    return out
