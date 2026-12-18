"""Platform backend: one LIBERO task (robosuite 1.4 / MuJoCo) with its Franka Panda.

Only sensor data (RGB-D, joint encoders) and robot commands cross this boundary. Ground-truth object state stays
inside; the single exception is `judge()`, which reports the task's own success check and nothing else.

    task  "<suite>.<task id>", e.g. "libero_10.0"      seed  the index of the benchmark's init state (0..49)

What this backend does that LIBERO's evaluation does not, and should be stated with results:
  - the robot is driven with joint trajectories (a computed-torque loop writing the arm's torque actuators at the
    physics rate) instead of LIBERO's 20 Hz OSC end-effector controller; the gripper actuators get the same targets
    LIBERO's own gripper action produces (fully open / fully closed);
  - RGB-D at 640x480 from the benchmark's own cameras (agentview = head, robot0_eye_in_hand = wrist);
  - the benchmark's step limit is not used (the harness's task clock is).

World frame. The harness assumes x = the robot's right, y = away from the robot, z = up. LIBERO's robot faces +x,
so every world quantity crossing this boundary is turned by +90 deg about z (LIBERO x -> our y, LIBERO y -> our -x).

The robot model the harness plans with is cuRobo's Franka description, with the finger joints moved to where
robosuite mounts them (measured from the simulation at start) and the wrist camera added as a fixed link.
"""
from __future__ import annotations

import os
import re

import numpy as np

from rsr.base import config
from rsr.platforms.base import Platform

CUROBO_CONTENT = os.environ.get("RSR_CUROBO_CONTENT", "")
W_ROT = np.array([[0.0, -1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])   # LIBERO -> ours
CTRL_DT = 1.0 / 250.0          # the rate the harness samples trajectories at (twin.SIM_DT)
ARM = "panda"
ARM_JOINTS = [f"panda_joint{i}" for i in range(1, 8)]
FINGER_JOINTS = ["panda_finger_joint1", "panda_finger_joint2"]
CAM_W, CAM_H = int(os.environ.get("RSR_LIBERO_CAM_W", "640")), int(os.environ.get("RSR_LIBERO_CAM_H", "480"))
# robosuite body (or the first ancestor that is one of these) -> the link of our robot model it belongs to
BODY_TO_LINK = {**{f"robot0_link{i}": f"panda_link{i}" for i in range(8)}, "robot0_base": "panda_link0",
                "robot0_right_hand": "panda_hand", "gripper0_leftfinger": "panda_leftfinger",
                "gripper0_rightfinger": "panda_rightfinger"}


def curobo_content():
    if CUROBO_CONTENT:
        return CUROBO_CONTENT
    import curobo
    return os.path.join(os.path.dirname(curobo.__file__), "content")


def _T(pos, mat):
    T = np.eye(4)
    T[:3, :3] = np.asarray(mat, dtype=float).reshape(3, 3)
    T[:3, 3] = pos
    return T


def _rpy(R):
    """URDF roll-pitch-yaw (fixed axes x, y, z) of a rotation matrix."""
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_euler("xyz")


class Libero(Platform):
    def __init__(self, task_name: str, seed: int = 0, depth_noise: bool = True, rng_seed: int = 0):
        import mujoco
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        self.mj = mujoco
        self.task_name, self.seed = task_name, seed
        self.depth_noise = depth_noise
        self.rng = np.random.default_rng(rng_seed)
        self.sim_steps = 0
        self.on_step, self.on_step_every = None, 50
        self.latched, self.latched_at = False, None
        self.task_config = "libero_official_init"

        m_ = re.fullmatch(r"(libero_[a-z0-9_]+)\.(\d+)", task_name)
        if not m_:
            raise ValueError(f"task must be '<suite>.<task id>', e.g. 'libero_10.0'; got {task_name!r}")
        suite_name, tid = m_.group(1), int(m_.group(2))
        suite = benchmark.get_benchmark_dict()[suite_name]()
        task = suite.get_task(tid)
        self.instruction = task.language
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        # the evaluation's own set-up: its env, its init state for this episode, ten idle steps to let things settle
        self.env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=128, camera_widths=128)
        self.env.seed(0)
        self.env.reset()
        init_states = suite.get_task_init_states(tid)
        self.env.set_init_state(init_states[seed])
        for _ in range(10):
            self.env.step([0.0] * 6 + [-1.0])
        self.sim = self.env.sim
        self.m, self.d = self.sim.model._model, self.sim.data._data
        m, d = self.m, self.d
        self.phys_dt = float(m.opt.timestep)
        self.substeps = max(1, int(round(CTRL_DT / self.phys_dt)))
        self._jq = [m.joint(f"robot0_joint{i}").qposadr[0] for i in range(1, 8)]
        self._jv = [m.joint(f"robot0_joint{i}").dofadr[0] for i in range(1, 8)]
        self._fq = [m.joint(n).qposadr[0] for n in ("gripper0_finger_joint1", "gripper0_finger_joint2")]
        self._arm_act = [m.actuator(f"robot0_torq_j{i}").id for i in range(1, 8)]
        self._grip_act = [m.actuator(n).id for n in ("gripper0_gripper_finger_joint1", "gripper0_gripper_finger_joint2")]
        self._tau_lim = np.array([m.actuator_ctrlrange[a][1] for a in self._arm_act])
        self._grip_ctrl = np.array([d.ctrl[a] for a in self._grip_act], dtype=float)
        self._q_target = self.arm_qpos(ARM).copy()
        self._v_target = np.zeros(7)
        # rendering: our own renderer at the camera resolution, visual geoms only (robosuite's convention)
        m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), CAM_W)
        m.vis.global_.offheight = max(int(m.vis.global_.offheight), CAM_H)
        self.renderer = mujoco.Renderer(m, height=CAM_H, width=CAM_W)
        self.vopt = mujoco.MjvOption()
        self.vopt.geomgroup[:] = 0
        self.vopt.geomgroup[1] = 1
        self.vopt.geomgroup[2] = 1
        self.vopt.sitegroup[:] = 0
        self._cams = {"head": "agentview", f"{ARM}_wrist": "robot0_eye_in_hand", "front": "frontview"}
        self._observer = "frontview"
        # The rendered silhouette is used only for the known robot and its mount.
        # Keep the occlusion in the depth image; pixels behind this robot remain unknown.
        robot_bodies = np.zeros(m.nbody, dtype=bool)
        for b in range(1, m.nbody):
            name = m.body(b).name
            robot_bodies[b] = name.startswith(("robot0", "gripper0", "mount0")) or robot_bodies[m.body_parentid[b]]
        self._robot_geoms = robot_bodies[m.geom_bodyid]
        self._build_robot_files()
        self.settle(20)

    # ------------------------------------------------------------------ robot description
    def _world_T(self, body):
        b = self.m.body(body).id
        return W_ROT @ _T(self.d.xpos[b], self.d.xmat[b])

    def _build_robot_files(self):
        """URDF + SRDF + cuRobo description of the Panda as mounted in this simulation."""
        content = curobo_content()
        fd = os.path.join(content, "assets", "robot", "franka_description")
        text = open(os.path.join(fd, "franka_panda.urdf")).read()
        cache = os.path.join(config.CACHE, "libero_panda")
        os.makedirs(cache, exist_ok=True)
        # mesh paths relative to the generated URDF's own folder (mplib resolves them from there)
        text = text.replace('filename="meshes/', f'filename="{os.path.relpath(os.path.join(fd, "meshes"), cache)}/')
        T_hand = self._world_T("robot0_right_hand")
        T_lf = self._world_T("gripper0_leftfinger")
        fz = float((np.linalg.inv(T_hand) @ T_lf)[2, 3])          # finger joint origin along the hand's z
        self.finger_z = fz
        text = re.sub(r'(<joint name="panda_finger_joint[12]" type="prismatic">.*?<origin rpy="0 0 0" xyz="0 0 )0\.0584(")',
                      lambda mm: mm.group(1) + f"{fz:.5f}" + mm.group(2), text, flags=re.S)
        # the wrist camera as a fixed link: +x along the optical axis, +y to the image's left, +z up in the image
        cid = self.m.camera("robot0_eye_in_hand").id
        T_cam_gl = W_ROT @ _T(self.d.cam_xpos[cid], self.d.cam_xmat[cid])
        M = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], dtype=float)      # columns: -z_gl, -x_gl, y_gl
        T_cam_link = T_cam_gl.copy()
        T_cam_link[:3, :3] = T_cam_gl[:3, :3] @ M
        T_hc = np.linalg.inv(T_hand) @ T_cam_link
        r, p, y = _rpy(T_hc[:3, :3])
        cam_xml = (f'  <link name="panda_wrist_camera"/>\n  <joint name="panda_wrist_camera_joint" type="fixed">\n'
                   f'    <parent link="panda_hand"/>\n    <child link="panda_wrist_camera"/>\n'
                   f'    <origin rpy="{r:.6f} {p:.6f} {y:.6f}" xyz="{T_hc[0, 3]:.5f} {T_hc[1, 3]:.5f} {T_hc[2, 3]:.5f}"/>\n'
                   f'  </joint>\n')
        text = text.replace("</robot>", cam_xml + "</robot>")
        self.urdf = os.path.join(cache, "panda_libero.urdf")
        open(self.urdf, "w").write(text)
        links = re.findall(r'<link name="([^"]+)"', text)
        pairs = [("panda_link0", "panda_link1"), ("panda_link0", "panda_link2"), ("panda_link1", "panda_link2"),
                 ("panda_link1", "panda_link3"), ("panda_link1", "panda_link4"), ("panda_link2", "panda_link3"),
                 ("panda_link2", "panda_link4"), ("panda_link3", "panda_link4"), ("panda_link3", "panda_link6"),
                 ("panda_link4", "panda_link5"), ("panda_link4", "panda_link6"), ("panda_link4", "panda_link7"),
                 ("panda_link5", "panda_link6"), ("panda_link5", "panda_link7"), ("panda_link5", "panda_hand"),
                 ("panda_link6", "panda_link7"), ("panda_link6", "panda_hand"), ("panda_link7", "panda_hand"),
                 ("panda_link7", "panda_leftfinger"), ("panda_link7", "panda_rightfinger"),
                 ("panda_hand", "panda_leftfinger"), ("panda_hand", "panda_rightfinger"),
                 ("panda_leftfinger", "panda_rightfinger"), ("panda_link6", "panda_leftfinger"),
                 ("panda_link6", "panda_rightfinger")]
        srdf = ['<?xml version="1.0"?>', '<robot name="panda">']
        srdf += [f'  <disable_collisions link1="{a}" link2="{b}" reason="Adjacent"/>' for a, b in pairs
                 if a in links and b in links]
        srdf.append("</robot>")
        self.srdf = os.path.join(cache, "panda_libero.srdf")
        open(self.srdf, "w").write("\n".join(srdf) + "\n")
        self.link_names_ = links
        self.curobo_cfg = config.render(os.path.join(config.ROBOTS, "panda", "curobo.yml"), "robots/panda/curobo.yml",
                                        URDF=self.urdf, ASSET_ROOT=fd,
                                        SPHERES=os.path.join(content, "configs", "robot", "spheres", "franka_mesh.yml"))

    def spec(self) -> dict:
        T_hand = self._world_T("robot0_right_hand")
        # TCP: between the finger pads, +x along the hand's z (approach), +y along the fingers' travel (closing)
        T_link_tcp = np.eye(4)
        T_link_tcp[:3, :3] = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=float).T   # columns: z_h, y_h, -x_h
        T_link_tcp[:3, 3] = [0.0, 0.0, self.finger_z + 0.045]
        base = self._world_T("robot0_link0")
        from rsr.base import geom as G
        arm_links = ["panda_link1", "panda_link2", "panda_link3", "panda_link4", "panda_link5", "panda_link6",
                     "panda_link7", "panda_link8", "panda_hand", "panda_leftfinger", "panda_rightfinger",
                     "panda_wrist_camera", "ee_link", "right_gripper"]
        arms = {ARM: {
            "joints": list(ARM_JOINTS), "end_link": "panda_hand", "T_link_tcp": T_link_tcp,
            "links": [n for n in arm_links if n in self.link_names_],
            "finger_links": ["panda_leftfinger", "panda_rightfinger"],
            "finger_joints": list(FINGER_JOINTS),
            "base_link": "panda_link0", "shoulder_link": "panda_link2",
            "camera_link": "panda_wrist_camera", "wrist_camera": f"{ARM}_wrist", "curobo_cfg": self.curobo_cfg,
        }}
        return {
            "platform": "libero/panda", "task_config": self.task_config, "instruction": self.instruction,
            "urdf": self.urdf, "srdf": self.srdf,
            "joint_names": ARM_JOINTS + FINGER_JOINTS, "link_names": list(self.link_names_),
            "base_pose7": G.T_to_pose7(base),
            "arms": arms,
            "cameras": {"head": "head", "extra": ["front"]},
            "joint_limits": self.joint_limits(), "home_qpos": self.qpos(),
            # LIBERO scenes have side-opening appliances (a microwave) with moving panels (doors)
            "placement": {"strict_fixture_contact": True, "stop_on_short_guarded_carry": True,
                          "appliance_keywords": ("microwave",), "panel_keywords": ("door",)},
        }

    def joint_limits(self) -> dict:
        m = self.m
        out = {f"panda_joint{i}": tuple(float(v) for v in m.jnt_range[m.joint(f"robot0_joint{i}").id]) for i in range(1, 8)}
        out.update({n: (0.0, 0.04) for n in FINGER_JOINTS})
        return out

    def link_meshes(self) -> dict:
        """The simulation's own visual geometry of the robot (and its mount), in the frames of our robot model's
        links: what the cameras see of the robot is what the harness subtracts from them."""
        import trimesh
        m, d = self.m, self.d
        frames = {}
        for body, link in BODY_TO_LINK.items():
            if link not in frames:
                try:
                    frames[link] = self._world_T(body if body != "robot0_base" else "robot0_link0")
                except KeyError:
                    pass
        parts = {}
        for g in range(m.ngeom):
            if int(m.geom_group[g]) != 1 or m.geom_rgba[g][3] < 0.05:
                continue
            b, link = int(m.geom_bodyid[g]), None
            while b > 0:
                nm = m.body(b).name
                if nm in BODY_TO_LINK:
                    link = BODY_TO_LINK[nm]
                    break
                if nm.startswith("mount0"):
                    link = "panda_link0"
                    break
                b = int(m.body_parentid[b])
            if link is None or link not in frames:
                continue
            typ, size = int(m.geom_type[g]), m.geom_size[g]
            G_ = self.mj.mjtGeom
            if typ == G_.mjGEOM_MESH:
                mid = int(m.geom_dataid[g])
                va, vn = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
                fa, fn = int(m.mesh_faceadr[mid]), int(m.mesh_facenum[mid])
                v, f = np.array(m.mesh_vert[va:va + vn], dtype=float), np.array(m.mesh_face[fa:fa + fn], dtype=int)
            elif typ == G_.mjGEOM_BOX:
                tm = trimesh.creation.box(extents=2 * size[:3]); v, f = tm.vertices, tm.faces
            elif typ == G_.mjGEOM_CYLINDER:
                tm = trimesh.creation.cylinder(radius=size[0], height=2 * size[1]); v, f = tm.vertices, tm.faces
            elif typ == G_.mjGEOM_CAPSULE:
                tm = trimesh.creation.capsule(radius=size[0], height=2 * size[1]); v, f = tm.vertices, tm.faces
            elif typ == G_.mjGEOM_SPHERE:
                tm = trimesh.creation.icosphere(radius=size[0], subdivisions=2); v, f = tm.vertices, tm.faces
            else:
                continue
            Tg = W_ROT @ _T(d.geom_xpos[g], d.geom_xmat[g])
            Tl = np.linalg.inv(frames[link]) @ Tg
            vl = v @ Tl[:3, :3].T + Tl[:3, 3]
            vs, fs = parts.setdefault(link, ([], []))
            off = sum(len(x) for x in vs)
            vs.append(vl)
            fs.append(f + off)
        return {k: (np.concatenate(vs), np.concatenate(fs)) for k, (vs, fs) in parts.items()}

    # ------------------------------------------------------------------ sensing
    def qpos(self) -> np.ndarray:
        q = self.d.qpos
        return np.array([q[i] for i in self._jq] + [q[self._fq[0]], -q[self._fq[1]]], dtype=float)

    def arm_qpos(self, arm: str = ARM) -> np.ndarray:
        return np.array([self.d.qpos[i] for i in self._jq], dtype=float)

    def finger_gap(self, arm: str) -> float:
        q = self.d.qpos
        return float(abs(q[self._fq[0]]) + abs(q[self._fq[1]]))

    def capture(self, cam: str) -> dict:
        """One RGB-D frame. Points are returned in the world frame; depth carries sensor noise."""
        mj, r = self.mj, self.renderer
        name = self._cams[cam]
        cid = self.m.camera(name).id
        r.update_scene(self.d, camera=name, scene_option=self.vopt)
        rgb = r.render().copy()
        r.enable_depth_rendering()
        r.update_scene(self.d, camera=name, scene_option=self.vopt)
        depth = r.render().astype(np.float64).copy()
        r.disable_depth_rendering()
        r.enable_segmentation_rendering()
        try:
            r.update_scene(self.d, camera=name, scene_option=self.vopt)
            groups = r.render()
        finally:
            r.disable_segmentation_rendering()
        geom_ids = groups[..., 0]
        is_geom = (groups[..., 1] == int(mj.mjtObj.mjOBJ_GEOM)) & (geom_ids >= 0) & (geom_ids < self.m.ngeom)
        robot_mask = np.zeros(depth.shape, dtype=bool)
        robot_mask[is_geom] = self._robot_geoms[geom_ids[is_geom]]
        valid = (depth > 0.03) & (depth < 2.0) & ~robot_mask
        if self.depth_noise:
            sigma = 0.0004 + 0.0020 * depth ** 2      # D435-like: 0.5 mm at 0.2 m, 2.4 mm at 1 m (as for RoboTwin)
            depth = np.where(valid, depth + self.rng.normal(0.0, 1.0, depth.shape) * sigma, depth)
        f = 0.5 * CAM_H / np.tan(np.radians(float(self.m.cam_fovy[cid])) / 2)
        K = np.array([[f, 0, CAM_W / 2 - 0.5], [0, f, CAM_H / 2 - 0.5], [0, 0, 1.0]])
        u, v = np.meshgrid(np.arange(CAM_W), np.arange(CAM_H))
        x = (u - K[0, 2]) / f * depth
        y = -(v - K[1, 2]) / f * depth
        xyz = np.stack([x, y, -depth], axis=-1)                     # OpenGL camera axes
        c2w = W_ROT @ _T(self.d.cam_xpos[cid], self.d.cam_xmat[cid])
        world = xyz @ c2w[:3, :3].T + c2w[:3, 3]
        return {"cam": cam, "rgb": rgb, "depth": np.where(valid, depth, 0.0).astype(np.float32), "valid": valid,
                "xyz": world.astype(np.float32), "K": K, "cam2world": c2w, "qpos": self.qpos()}

    def observer_frame(self):
        r = self.renderer
        r.update_scene(self.d, camera=self._observer, scene_option=self.vopt)
        return r.render().copy()

    def observer_camera(self):
        cid = self.m.camera(self._observer).id
        f = 0.5 * CAM_H / np.tan(np.radians(float(self.m.cam_fovy[cid])) / 2)
        K = np.array([[f, 0, CAM_W / 2 - 0.5], [0, f, CAM_H / 2 - 0.5], [0, 0, 1.0]])
        return K, W_ROT @ _T(self.d.cam_xpos[cid], self.d.cam_xmat[cid]), CAM_W, CAM_H

    # ------------------------------------------------------------------ acting
    def _physics_step(self):
        """One physics step: the arm follows its joint target (computed torque), the gripper its position target."""
        mj, m, d = self.mj, self.m, self.d
        q = np.array([d.qpos[i] for i in self._jq])
        v = np.array([d.qvel[i] for i in self._jv])
        kp, kd = 900.0, 60.0
        acc = kp * (self._q_target - q) + kd * (self._v_target - v)
        Mfull = np.zeros((m.nv, m.nv))
        mj.mj_fullM(m, Mfull, d.qM)
        Ma = Mfull[np.ix_(self._jv, self._jv)]
        tau = Ma @ acc + np.array([d.qfrc_bias[i] for i in self._jv])
        tau = np.clip(tau, -self._tau_lim, self._tau_lim)
        for a, t in zip(self._arm_act, tau):
            d.ctrl[a] = t
        for a, c in zip(self._grip_act, self._grip_ctrl):
            d.ctrl[a] = c
        mj.mj_step(m, d)

    def _step(self, n: int = 1):
        """n control ticks (CTRL_DT each)."""
        for _ in range(n):
            for _ in range(self.substeps):
                self._physics_step()
            self.sim_steps += 1
            if self.on_step is not None and self.sim_steps % self.on_step_every == 0:
                self.on_step()
            # LIBERO's evaluation counts an episode as solved the first time the task's own check passes
            if not self.latched and self.sim_steps % 5 == 0:
                try:
                    if self.env.check_success():
                        self.latched = True
                        self.latched_at = self.sim_steps
                except Exception:
                    pass

    def settle(self, n: int = 100):
        self._v_target = np.zeros(7)
        self._step(n)

    def tracking_error(self, arm: str = ARM) -> float:
        return float(np.abs(self._q_target - self.arm_qpos()).max())

    def execute(self, paths: dict, guard: dict | None = None) -> dict:
        p = paths[ARM]
        pos, vel = np.asarray(p["position"], dtype=float), np.asarray(p["velocity"], dtype=float)
        stopped_at = None
        for i in range(len(pos)):
            self._q_target, self._v_target = pos[i].copy(), vel[i].copy()
            self._step(1)
            if guard is not None and i % 5 == 0 and i > 20 and self.tracking_error() > guard["err"]:
                stopped_at = i
                self._q_target = self.arm_qpos().copy()
                break
        if stopped_at is None:
            self._q_target = pos[-1].copy()
        self._v_target = np.zeros(7)
        self.settle(40)
        return {"steps": len(pos) if stopped_at is None else stopped_at, "stopped": stopped_at is not None,
                "tracking_error": {ARM: self.tracking_error()}}

    def gripper_value(self, arm: str, gap: float) -> float:
        """Convert a requested opening in metres to the Panda actuator fraction."""
        return float(np.clip(gap / 0.08, 0.0, 1.0))

    def gripper(self, arm: str, val: float, steps: int = 100) -> dict:
        """val in [0,1]: 1 open, 0 closed (LIBERO's own gripper targets: [0.04, -0.04] open, [0, 0] closed)."""
        target = np.array([0.04, -0.04]) * float(np.clip(val, 0.0, 1.0))
        start = self._grip_ctrl.copy()
        for k in range(1, steps + 1):
            self._grip_ctrl = start + (target - start) * k / steps
            self._step(1)
        self.settle(60)
        return {"gap": self.finger_gap(arm), "val": float(val)}

    # ------------------------------------------------------------------ judging
    def judge(self, settle_steps: int = 250) -> dict:
        """success: LIBERO's criterion (its check passed at some point, as in its own evaluation).
        stable: the check still passes one second later, with everything at rest."""
        self.settle(settle_steps)
        stable = bool(self.env.check_success())
        return {"success": bool(self.latched or stable), "stable": stable}

    def debug_truth(self) -> dict:
        return {}
