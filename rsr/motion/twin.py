"""Kinematic twin of the robot: FK, IK, motion planning and clearances.

No dynamics. The twin knows the robot from its URDF and the world only through the
world model (point sets per entity). It never reads the simulator's object state.
"""
from __future__ import annotations

import os
import tempfile
from ..base.clock import PlanningClock
time = PlanningClock()

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from ..base import geom as G

SIM_DT = 1.0 / 250.0


class Twin:
    def __init__(self, urdf: str, srdf: str | None, joint_names, link_names, base_pose7,
                 arm_links: dict, arm_joints: dict, link_meshes: dict, T_link_tcp: dict,
                 joint_limits: dict, home_qpos=None, arm_spec=None, *, worker=None):
        import mplib

        self.ARMS = tuple(arm_links)          # one arm or several, named by the platform
        self.arm_spec = arm_spec

        self.description = urdf, srdf, base_pose7, joint_limits
        self.environment = (np.empty((0, 3)), None)
        self.mplib = mplib
        self.joint_names, self.link_names = list(joint_names), list(link_names)
        self.base_T = G.pose7_to_T(base_pose7)
        self.arm_links, self.arm_joints = arm_links, arm_joints
        self.T_link_tcp = T_link_tcp
        self.arm_idx = {a: [self.joint_names.index(n) for n in arm_joints[a]] for a in self.ARMS}
        # the finger joints of each hand, where the platform names them (an opening is shared equally among them)
        self.finger_idx = {a: [self.joint_names.index(n) for n in ((arm_spec or {}).get(a, {}).get("finger_joints") or [])
                               if n in self.joint_names] for a in self.ARMS}
        self.link_idx = {a: self.link_names.index(arm_links[a]) for a in self.ARMS}
        self.planner = {}
        for a in self.ARMS:
            p = mplib.Planner(urdf=urdf, srdf=srdf, move_group=arm_links[a],
                              user_link_names=self.link_names, user_joint_names=self.joint_names)
            p.set_base_pose(mplib.Pose(base_pose7[:3], G.unit(base_pose7[3:7])))
            self.planner[a] = p
        self.pin = self.planner[self.ARMS[0]].pinocchio_model
        # joint limits of the real robot, in our joint order
        # (other joints keep the kinematic model's own bounds: its continuous joints must stay normalised)
        lim = self.pin.get_joint_limits()
        self.qmin = np.array([l[0][0] if len(l) else -10.0 for l in lim], dtype=float)
        self.qmax = np.array([l[0][1] if len(l) else 10.0 for l in lim], dtype=float)
        self.real_limits = {}
        for a in self.ARMS:
            for n in arm_joints[a]:
                j = self.joint_names.index(n)
                lo, hi = joint_limits.get(n, (-np.inf, np.inf))
                if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
                    self.qmin[j], self.qmax[j] = lo, hi
                    self.real_limits[n] = (round(lo, 3), round(hi, 3))
        # Link pairs that touch in the home pose (unused rear arms, wheels, adjacent links) are
        # artefacts of the collision meshes, not collisions: allow them, as an SRDF would.
        if home_qpos is not None:
            for a in self.ARMS:
                p = self.planner[a]
                acm = p.planning_world.get_allowed_collision_matrix()
                for c in p.check_for_self_collision(np.asarray(home_qpos, dtype=float)):
                    acm.set_entry(c.link_name1, c.link_name2, True)
        # surface samples of every link, in the link frame
        self.link_pts = {}
        rng = np.random.default_rng(0)
        import trimesh
        for name, (verts, tris) in link_meshes.items():
            if len(verts) == 0:
                continue
            m = trimesh.Trimesh(vertices=verts, faces=tris, process=False)
            n = int(np.clip(m.area / (0.012 ** 2), 40, 400))
            pts, _ = trimesh.sample.sample_surface(m, n, seed=int(rng.integers(1 << 30)))
            self.link_pts[name] = np.asarray(pts)
        self.arm_link_names = {a: list(arm_spec[a]["links"]) for a in self.ARMS}
        self.shoulder_link = {a: arm_spec[a]["shoulder_link"] for a in self.ARMS}
        self.camera_link = {a: arm_spec[a]["camera_link"] for a in self.ARMS}
        self.attachments = {}  # arm -> dict(points_tcp, name)
        self.ready_postures = {}     # arm -> neutral joint postures to route awkward moves through
        self._bank = {a: [] for a in self.ARMS}
        self._all_arm_links = set(n for a in self.ARMS for n in self.arm_link_names[a])
        self._home_q = np.asarray(home_qpos, dtype=float).copy()
        self.cuik = None
        self._ik_memo = {}          # (arm, pose key) -> arm joint solution found by a batched query
        if worker is not None:
            gpu, self.link_pts, self._cu_base, self._cu_ee_inv, self.ready_postures = worker
            self.cuik = self.cuplan = gpu
            return
        self._start_ik()
        self._start_plan()
        self._build_ready(self._home_q)

    def worker_config(self):
        """Same CPU robot, samples and calibration, without any CUDA objects."""
        urdf, srdf, base, limits = self.description
        args = (urdf, srdf, self.joint_names, self.link_names, base, self.arm_links, self.arm_joints,
                {}, self.T_link_tcp, limits, self._home_q, self.arm_spec)
        return args, (self.link_pts, self._cu_base, self._cu_ee_inv, self.ready_postures)

    def search_state(self):
        return self.environment, self.attachments, self._bank, self._ik_memo

    def reset_search(self, state, q):
        env, attachments, self._bank, self._ik_memo = state
        for arm in list(self.attachments):
            self.detach(arm)
        self.set_env(*env)
        for arm, held in attachments.items():
            self.restore_attachment(arm, held, q)
            if self.held(arm).get("attach_warning") != held.get("attach_warning"):
                raise RuntimeError("inconsistent held collision mesh")

    def _build_ready(self, q_home):
        """Neutral postures to route awkward moves through: hand 25-30 cm above the table in front of the
        shoulder, pointing forward and down."""
        for a in self.ARMS:
            idx = self.arm_idx[a]
            sh = self.shoulder(a, q_home)
            Ts = []
            for dy, dz, pitch in ((0.30, 0.16, 0.6), (0.25, 0.22, 1.0)):
                x_ax = G.unit([0.0, np.cos(pitch), -np.sin(pitch)])
                Ts.append(G.frame([sh[0] * 0.75, sh[1] + dy, sh[2] + dz], x_ax, z_hint=[0, 0, 1]))
            self.ready_postures[a] = [q[idx].copy() for q in self.ik_batch(a, Ts, q_home) if q is not None]

    # ------------------------------------------------------------------ kinematics
    def fk_all(self, qpos) -> dict:
        self.pin.compute_forward_kinematics(np.asarray(qpos, dtype=float))
        out = {}
        for i, name in enumerate(self.link_names):
            ps = self.pin.get_link_pose(i)
            T = np.eye(4)
            T[:3, :3] = G.quat_to_R(ps.q)
            T[:3, 3] = ps.p
            out[name] = self.base_T @ T
        return out

    def link_T(self, name, qpos):
        self.pin.compute_forward_kinematics(np.asarray(qpos, dtype=float))
        ps = self.pin.get_link_pose(self.link_names.index(name))
        T = np.eye(4)
        T[:3, :3] = G.quat_to_R(ps.q)
        T[:3, 3] = ps.p
        return self.base_T @ T

    def tcp(self, arm: str, qpos) -> np.ndarray:
        return self.link_T(self.arm_links[arm], qpos) @ self.T_link_tcp[arm]

    def shoulder(self, arm, qpos):
        """Where the arm's shoulder is (world): what "how far is that from the arm" is measured from."""
        return self.link_T(self.shoulder_link[arm], qpos)[:3, 3]

    def robot_points(self, qpos, arms=None, with_base=True) -> np.ndarray:
        fk = self.fk_all(qpos)
        names = set()
        for a in (self.ARMS if arms is None else arms):
            names.update(self.arm_link_names[a])
        if with_base:
            names.update(n for n in self.link_names if n not in self._all_arm_links)
        chunks = [G.transform(fk[n], self.link_pts[n]) for n in names if n in self.link_pts]
        return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 3))

    def moving_parts(self, arm, qpos):
        fk = self.fk_all(qpos)
        names = [n for n in self.arm_link_names[arm] if n in self.link_pts]
        distal = [n for n in names if not any(n.endswith(s) for s in ("base_link", "link1", "link2"))]
        chunks = [G.transform(fk[n], self.link_pts[n]) for n in distal]
        att = self.attachments.get(arm)
        payload = (G.transform(fk[self.arm_links[arm]] @ self.T_link_tcp[arm], att["points_tcp"])
                   if att is not None else None)
        return np.concatenate(chunks, axis=0), payload

    def moving_points(self, arm: str, qpos) -> np.ndarray:
        """Surface of the arm's distal links (forearm to fingers) plus whatever it holds."""
        robot, payload = self.moving_parts(arm, qpos)
        return np.concatenate([robot, payload], axis=0) if payload is not None else robot

    # ------------------------------------------------------------------ world for the planner
    def set_env(self, points: np.ndarray, detail=None):
        """Collision cloud used when checking robot states (all entities not being touched)."""
        self.environment = points, detail
        detail = np.zeros((0,3)) if detail is None else detail
        for a in self.ARMS:
            for name, cloud, width in (("scene_pcd", points, .004), ("scene_pcd_detail", detail, .002)):
                if len(cloud):
                    self.planner[a].update_point_cloud(np.asarray(cloud, dtype=np.float64), resolution=width, name=name)
                else:
                    try:
                        self.planner[a].remove_point_cloud(name)
                    except Exception:
                        pass
        self.cuplan.set_world(np.concatenate([points, detail]) if len(detail) else points)

    def attach(self, arm: str, name: str, points_world: np.ndarray, qpos, T_obj=None):
        T_tcp = self.tcp(arm, qpos)
        inverse = G.inv(T_tcp)
        self.restore_attachment(arm, {"name": name, "points_tcp": G.transform(inverse, points_world),
                                      "T_tcp_obj": inverse @ (np.eye(4) if T_obj is None else np.asarray(T_obj))}, qpos)

    def restore_attachment(self, arm, attachment, qpos):
        """Restore the measured grasp, including the evidence about its pose."""
        self.attachments[arm] = dict(attachment)
        self.update_attached_collision(arm, qpos)

    def update_attached_collision(self, arm, qpos):
        """Refresh the planner hull from the same measured attachment used by the world model."""
        points_world = self.held_points(arm, qpos)
        if points_world is None:
            return
        try:
            import trimesh
            T_link = self.link_T(self.arm_links[arm], qpos)
            hull = trimesh.convex.convex_hull(G.transform(G.inv(T_link), points_world))
            c = hull.centroid
            hull.vertices = c + (hull.vertices - c) * 0.8  # shrink: a held object touches the fingers
            path = os.path.join(tempfile.gettempdir(), f"rsr_attached_{arm}_{os.getpid()}.stl")
            hull.export(path)
            p = self.planner[arm]
            p.robot.set_qpos(np.asarray(qpos, dtype=float), True)  # full state, including the fingers
            try:
                p.detach_object("attached_geom", also_remove=True)
            except Exception:
                pass
            p.update_attached_mesh(path, self.mplib.Pose([0, 0, 0], [1, 0, 0, 0]))
            self.attachments[arm].pop("attach_warning", None)
        except Exception as e:  # planning still works without the attached hull
            self.attachments[arm]["attach_warning"] = repr(e)

    def detach(self, arm: str):
        self.attachments.pop(arm, None)
        try:
            self.planner[arm].detach_object("attached_geom", also_remove=True)
        except Exception:
            pass

    def held(self, arm: str):
        return self.attachments.get(arm)

    def held_points(self, arm: str, qpos):
        att = self.attachments.get(arm)
        if att is None:
            return None
        return G.transform(self.tcp(arm, qpos), att["points_tcp"])

    # ------------------------------------------------------------------ collisions of a robot state
    def with_opening(self, arm, q, width):
        """q with that hand's fingers width apart (q itself if width is None or the platform names no finger joints)"""
        idx = self.finger_idx.get(arm) or []
        if width is None or not idx:
            return q
        q = np.array(q, dtype=float)
        q[idx] = float(width) / len(idx)
        return q

    def state_collisions(self, arm: str, q, env=True):
        p = self.planner[arm]
        q = np.asarray(q, dtype=float)
        out = [("self", c.link_name1, c.link_name2) for c in p.check_for_self_collision(q)]
        if env:
            mine = set(self.arm_link_names[arm])
            for c in p.check_for_env_collision(q):
                a_, b_ = c.link_name1 or c.object_name1, c.link_name2 or c.object_name2
                other_arm = [n for n in (a_, b_) if n in self._all_arm_links and n not in mine]
                if other_arm:
                    continue      # the other arm resting against the scene is not this arm's collision
                out.append(("env", a_, b_))
        return out

    # ------------------------------------------------------------------ IK
    @staticmethod
    def valid_pose(T_tcp, what="the pose"):
        """A pose a program gives must be a pose: finite numbers and a rotation. Anything else (a None that became
        NaN, a matrix that is not a rotation) is refused here with a clear message; given to the solvers it would
        crash them, and the robot's harness with them."""
        T = np.asarray(T_tcp, dtype=float)
        if T.shape != (4, 4):
            raise ValueError(f"{what} must be a 4x4 pose matrix, not shape {T.shape}")
        if not np.all(np.isfinite(T)):
            raise ValueError(f"{what} contains NaN or infinite values (a None or a failed computation in the program?): "
                             f"position {np.round(T[:3, 3], 4).tolist()}")
        R = T[:3, :3]
        if np.abs(R @ R.T - np.eye(3)).max() > 0.05 or np.linalg.det(R) < 0.5:     # small numeric drift is repaired below
            raise ValueError(f"{what} is not a pose: its 3x3 part is not a rotation (columns must be unit length, "
                             f"perpendicular and right-handed)")
        U, _, Vt = np.linalg.svd(R)
        T = T.copy()
        T[:3, :3] = U @ Vt                 # exactly orthonormal for the solvers
        return T

    def _link_goal(self, arm: str, T_tcp):
        """Goal of the arm's end link in the robot base frame."""
        T_link = G.inv(self.base_T) @ self.valid_pose(T_tcp) @ G.inv(self.T_link_tcp[arm])
        return self.mplib.Pose(T_link[:3, 3], G.R_to_quat(T_link[:3, :3]))

    def _wrap(self, arm, q):
        """Bring revolute arm joints back inside their limits by multiples of 2 pi."""
        q = q.copy()
        for j in self.arm_idx[arm]:
            v = (q[j] + np.pi) % (2 * np.pi) - np.pi
            for cand in (v, v + 2 * np.pi, v - 2 * np.pi):
                if self.qmin[j] - 1e-6 <= cand <= self.qmax[j] + 1e-6:
                    v = cand
                    break
            else:
                return None
            q[j] = v
        return q

    def ik(self, arm: str, T_tcp, qpos, n_seed=16, check_env=True, seeds=None, *, deadline=None):
        """All distinct collision-free solutions, nearest to qpos first.
        Returns (ok, [full qpos], diagnostic)."""
        q0 = np.asarray(qpos, dtype=float)
        goal = self._link_goal(arm, T_tcp)
        idx = self.arm_idx[arm]
        li = self.link_idx[arm]
        # many independent solutions of this one pose from the batched solver (each batch slot has its own seeds),
        # plus where the arm is now and solutions that worked before
        okc, solc = self.cuik.solve(arm, np.repeat((self._cu_base[arm] @ np.asarray(T_tcp, dtype=float) @ self._cu_ee_inv[arm])[None], 64, axis=0),
                                    q_seed=q0[idx])
        cands = [q0] + [np.asarray(s, dtype=float) for s in (seeds or [])]
        memo = self._ik_memo.get(self._pose_key(arm, T_tcp))
        seen = []
        for qb in ([memo] if memo is not None else []) + [solc[k] for k in np.where(okc)[0]] + list(self._bank[arm][-4:]):
            if any(np.abs(qb - x).max() < 0.05 for x in seen):
                continue
            seen.append(qb)
            qi = q0.copy()
            qi[idx] = qb
            cands.append(qi)
        sols, n_conv, n_lim, n_col = [], 0, 0, 0
        why_col = None
        for qi in cands:
            if deadline is not None and time.monotonic() >= deadline:
                break
            qs, ok, _ = self.pin.compute_IK_CLIK_JL(li, goal, qi, self.qmin, self.qmax, 1e-5, 120, 0.1, 1e-6)
            if not ok:
                continue
            n_conv += 1
            full = q0.copy()
            full[idx] = np.asarray(qs)[idx]
            full = self._wrap(arm, full)
            if full is None:
                n_lim += 1
                continue
            if any(np.abs(full[idx] - s[idx]).max() < 0.05 for s in sols):
                continue
            col = self.state_collisions(arm, full, env=check_env)
            if col:
                n_col += 1
                env_first = [x for x in col if x[0] == "env"]
                if why_col is None or (env_first and why_col[0] != "env"):
                    why_col = (env_first or col)[0]     # a collision with the scene is the more useful thing to report
                continue
            sols.append(full)
        if sols:
            w = np.r_[[3, 3, 2, 1, 1], np.full(max(0, len(idx) - 5), 0.5)][:len(idx)]   # proximal joints count most
            sols.sort(key=lambda s: float(np.abs((s[idx] - q0[idx]) * w).sum()))
            for sol in sols[:3]:
                if not any(np.abs(sol[idx] - b).max() < 0.2 for b in self._bank[arm]):
                    self._bank[arm].append(sol[idx].copy())
            return True, sols, "ok"
        if n_conv == 0:
            d = np.linalg.norm(np.asarray(T_tcp)[:3, 3] - self.shoulder(arm, q0))
            diag = (f"no joint solution reaches this pose (target is {d:.2f} m from the {arm} shoulder; "
                    f"reach is about 0.6 m and near the limit most orientations are unreachable)")
        elif n_col:
            diag = f"every joint solution collides ({why_col[0]}: {why_col[1]} vs {why_col[2]})"
        else:
            diag = "solutions exist only outside the joint limits"
        return False, [], diag

    def ik_fast(self, arm: str, T_tcp, qpos, n_seed=None):
        """Reachability of one pose (self-collision only): a full joint vector or None."""
        return self.ik_batch(arm, [T_tcp], qpos)[0]

    # ------------------------------------------------------------------ batched reachability
    def _start_ik(self):
        """Inverse kinematics is solved by cuRobo, in batches on the GPU. Its answers are polished and checked
        with this model's own kinematics, joint limits and collision test, so "reachable" has one meaning."""
        from .cuik import CuIK
        ik = CuIK({a: self.arm_spec[a]["curobo_cfg"] for a in self.ARMS})
        q = self._home_q
        self._cu_base, self._cu_ee_inv = {}, {}
        for a in self.ARMS:
            self._cu_base[a] = G.inv(self.link_T(ik.base_link[a], q))
            self._cu_ee_inv[a] = G.inv(self.T_link_tcp[a])
            T = self.tcp(a, q)       # agreement check: the home TCP pose must come back as itself
            ok, sol = ik.solve(a, (self._cu_base[a] @ T @ self._cu_ee_inv[a])[None], q_seed=q[self.arm_idx[a]])
            qq = q.copy()
            qq[self.arm_idx[a]] = sol[0]
            err = float(np.linalg.norm(self.tcp(a, qq)[:3, 3] - T[:3, 3]))
            if not ok[0] or err > 0.004:
                raise RuntimeError(f"cuRobo's robot description disagrees with the kinematic model for the {a} arm "
                                   f"(ok={bool(ok[0])}, {err * 1000:.1f} mm at the home pose)")
        self.cuik = ik

    def _start_plan(self):
        """Free-space trajectories come from cuRobo's motion generator (cuplan.py), one per arm, in the same
        frames as the batched IK and inside the joint limits enforced here."""
        from .cuplan import CuPlan
        self.cuplan = CuPlan({a: self.arm_spec[a]["curobo_cfg"] for a in self.ARMS}, self._cu_base, self.T_link_tcp,
                             {a: (self.qmin[self.arm_idx[a]], self.qmax[self.arm_idx[a]]) for a in self.ARMS})

    @staticmethod
    def _pose_key(arm, T):
        return (arm, tuple(np.round(np.asarray(T)[:3, :].ravel(), 4)))

    def ik_pairs(self, arm, goals, approaches, qpos):
        """Both poses are known before either IK solve. Fill one GPU batch with both sets."""
        solved = self.ik_batch(arm, goals + approaches, qpos)
        return zip(solved[:len(goals)], solved[len(goals):])

    def ik_batch(self, arm: str, Ts, qpos):
        """Reachability of many TCP poses at once (self-collision only, like ik_fast).
        Returns a list with a full joint vector per pose, or None where there is none."""
        q0 = np.asarray(qpos, dtype=float)
        Ts = [np.asarray(T, dtype=float) for T in Ts]
        if not Ts:
            return []
        idx, li, p = self.arm_idx[arm], self.link_idx[arm], self.planner[arm]
        goals = np.stack([self._cu_base[arm] @ T @ self._cu_ee_inv[arm] for T in Ts])
        ok, sol = self.cuik.solve(arm, goals, q_seed=q0[idx])
        out = []
        for k, T in enumerate(Ts):
            full = None
            if ok[k]:
                qi = q0.copy()
                qi[idx] = sol[k]
                # polish and check with this model's own kinematics, limits and collision test
                qs, good, _ = self.pin.compute_IK_CLIK_JL(li, self._link_goal(arm, T), qi, self.qmin, self.qmax, 1e-5, 80, 0.1, 1e-6)
                if good:
                    full = q0.copy()
                    full[idx] = np.asarray(qs)[idx]
                    full = self._wrap(arm, full)
                    if full is not None and p.check_for_self_collision(full):
                        full = None
            if full is not None:
                if len(self._ik_memo) > 20000:
                    self._ik_memo.clear()
                self._ik_memo[self._pose_key(arm, T)] = full[idx].copy()
            out.append(full)
        return out

    # ------------------------------------------------------------------ paths
    def toppra(self, arm, path, speed=1.0):
        path = np.asarray(path, dtype=float)
        if len(path) < 2 or np.abs(path[-1] - path[0]).max() < 1e-5:
            return {"position": np.repeat(path[-1:], 2, axis=0), "velocity": np.zeros((2, path.shape[1]))}
        try:
            times, pos, vel, acc, dur = self.planner[arm].TOPP(path, step=SIM_DT)
            pos, vel = np.asarray(pos), np.asarray(vel)
            if (pos.ndim != 2 or pos.shape[1] != path.shape[1] or len(pos) < 2
                    or vel.shape != pos.shape or not np.isfinite(pos).all() or not np.isfinite(vel).all()
                    or not np.allclose(pos[[0, -1]], path[[0, -1]], atol=.002, rtol=0.)):
                raise ValueError("time parametrization did not return a complete finite trajectory")
        except Exception:
            n = max(2, int(np.abs(np.diff(path, axis=0)).sum(0).max() / (0.6 * SIM_DT)))
            idx = np.linspace(0, len(path) - 1, n)
            pos = np.stack([np.interp(idx, np.arange(len(path)), path[:, j]) for j in range(path.shape[1])], axis=1)
            vel = np.gradient(pos, SIM_DT, axis=0)
        if speed != 1.0 and len(pos) > 2:
            n = max(2, int(len(pos) / speed))
            idx = np.linspace(0, len(pos) - 1, n)
            pos = np.stack([np.interp(idx, np.arange(len(pos)), pos[:, j]) for j in range(pos.shape[1])], axis=1)
            vel = np.gradient(pos, SIM_DT, axis=0)
        return {"position": pos, "velocity": vel}

    def _joint_line(self, arm, q_start, q_goal):
        idx = self.arm_idx[arm]
        distance = np.abs(q_goal[idx] - q_start[idx]).max()
        return np.linspace(q_start[idx], q_goal[idx], int(max(2, np.ceil(distance / .03))) + 1)

    def checked_joint_connection(self, arm, q_start, q_goal, *, steady=False):
        """Try one already solved endpoint without searching for another IK branch."""
        path = self._joint_line(arm, q_start, q_goal)
        hit, fraction = self.check_path(arm, q_start, path, env=True)
        if hit:
            collision_q = np.asarray(q_start, dtype=float).copy()
            collision_q[self.arm_idx[arm]] = path[round(fraction * (len(path) - 1))]
            return {"ok": False, "collision": hit, "collision_q": collision_q,
                    "reason": f"joint connection collides at {fraction:.0%}: {hit[1]} vs {hit[2]}"}
        if steady and self._tumble(arm, q_start, path) > .9:
            return {"ok": False, "reason": "joint connection would swing the payload during transport"}
        result = self.toppra(arm, path)
        final = np.asarray(q_start, dtype=float).copy()
        final[self.arm_idx[arm]] = result["position"][-1]
        return dict(result, ok=True, qpos_end=final, kind="checked-joint-interp",
                    duration=len(result["position"]) * SIM_DT)

    def checked_joint_goal_search(self, arm, q_start, goals, *, deadline, steady=False):
        """Search paths to multiple solved endpoints in one collision world."""
        failure = {"ok": False, "reason": "no joint goal search time or candidates remain"}
        if not goals:
            return failure
        idx = self.arm_idx[arm]
        initial = np.asarray(q_start, dtype=float)
        # A path simplified by the backend can fail the timed-path checks.
        # In that case, give the original waypoint geometry a chance.
        for simplify in (True, False):
            seconds = deadline - time.monotonic()
            if seconds <= 0:
                break
            try:
                solution = self.planner[arm].plan_qpos(
                    goals, initial, time_step=SIM_DT, planning_time=seconds, simplify=simplify)
            except (RuntimeError, ValueError, IndexError) as error:
                if simplify:
                    failure["reason"] = f"multi-goal search failed: {error}"
                break
            if solution.get("status") != "Success":
                if simplify:
                    failure["reason"] = str(solution.get("status", "no multi-goal solution"))
                break
            path = np.asarray(solution.get("position"), dtype=float)
            if (path.ndim != 2 or path.shape[1] != len(idx) or len(path) < 2
                    or not np.isfinite(path).all() or np.max(np.abs(path[0] - initial[idx])) > .025):
                return {"ok": False, "reason": "multi-goal search returned an incomplete trajectory"}
            errors = np.max(np.abs(np.asarray(goals)[:, idx] - path[-1]), axis=1)
            selected = int(np.argmin(errors))
            if errors[selected] > .003:
                return {"ok": False, "reason": "multi-goal trajectory did not reach a requested endpoint"}
            hit, fraction = self.check_path(arm, initial, path, env=True)
            if hit:
                collision_q = initial.copy()
                collision_q[idx] = path[round(fraction * (len(path) - 1))]
                failure = {"ok": False, "collision": hit, "collision_q": collision_q,
                           "reason": f"multi-goal trajectory collides at {fraction:.0%}: {hit[1]} vs {hit[2]}"}
                continue
            if steady and self._tumble(arm, initial, path) > .9:
                failure = {"ok": False, "reason": "multi-goal trajectory would swing the payload"}
                continue
            final = initial.copy()
            final[idx] = path[-1]
            velocity = np.asarray(solution.get("velocity"), dtype=float)
            if velocity.shape != path.shape or not np.isfinite(velocity).all():
                velocity = np.gradient(path, SIM_DT, axis=0)
            return dict(ok=True, goal_index=selected, position=path, velocity=velocity, qpos_end=final,
                        kind="checked-multi-goal" if simplify else "checked-multi-goal-unsimplified",
                        duration=len(path) * SIM_DT)
        return failure

    def check_path(self, arm, q_full, arm_path, n=24, env=True):
        q = np.asarray(q_full, dtype=float).copy()
        idx = self.arm_idx[arm]
        ks = np.unique(np.linspace(0, len(arm_path) - 1, min(n, len(arm_path))).astype(int))
        # Parts of the robot that already touch where the arm stands now (two hands that met during a hand-over,
        # a finger against the other wrist) must be allowed to come apart: those same pairs are tolerated over
        # the first third of the path, and must be clear after it.
        q[idx] = arm_path[ks[0]]
        touching = {(c[1], c[2]) for c in self.state_collisions(arm, q, env=False)}
        for k in ks:
            q[idx] = arm_path[k]
            # at the first sample the arm is where it already is: a held object resting on its
            # support, or fingers around a grasped object, are not collisions
            col = self.state_collisions(arm, q, env=env and k != ks[0])
            if touching and k <= ks[-1] / 3:
                col = [c for c in col if (c[1], c[2]) not in touching]
            if col:
                return col[0], float(k) / max(1, len(arm_path) - 1)
        return None, None

    def limit_margin(self, arm, q):
        """Smallest distance (rad) of the arm's joints from their limits at q."""
        idx = self.arm_idx[arm]
        q = np.asarray(q, dtype=float)
        return float(np.minimum(q[idx] - self.qmin[idx], self.qmax[idx] - q[idx]).min())

    def _tumble(self, arm, q_full, arm_path, n=12):
        """Largest angle (rad) by which the hand's orientation strays, along a joint path, from a steady
        turn between its start and end orientations."""
        q = np.asarray(q_full, dtype=float).copy()
        idx = self.arm_idx[arm]
        ks = np.unique(np.linspace(0, len(arm_path) - 1, min(n, len(arm_path))).astype(int))
        Rs = []
        for k in ks:
            q[idx] = arm_path[k]
            Rs.append(self.tcp(arm, q)[:3, :3])
        sl = Slerp([0, 1], Rotation.from_matrix(np.stack([Rs[0], Rs[-1]])))
        worst = 0.0
        for k, R in zip(ks, Rs):
            Rref = sl([k / max(1, ks[-1])]).as_matrix()[0]
            worst = max(worst, G.rot_angle(Rref, R))
        return worst

    def _cu_path(self, arm, q0, T_tcp, carrying, speed, *, deadline=None):
        """cuRobo's trajectory from q0 to T_tcp, timed at the control rate (None if it finds none). It keeps the
        arm and what it holds clear of the scene cloud and of the other arm(s)."""
        idx = self.arm_idx[arm]
        others = [a for a in self.ARMS if a != arm]
        pts = [self.robot_points(q0, arms=others, with_base=False)] if others else []
        pts += [hp for hp in (self.held_points(a, q0) for a in others) if hp is not None]
        remaining = 4.0 if deadline is None else min(4.0, deadline - time.monotonic())
        if remaining <= 0.:
            return None
        path, _ = self.cuplan.plan(arm, q0[idx], T_tcp, held=self.attachments.get(arm),
                                   other_pts=np.concatenate(pts) if pts else None,
                                   dilation=min(1.0, speed), timeout=remaining)
        if path is None or len(path) < 2:
            return None
        # cuRobo stops within its own tolerance of the goal (2 mm): spread the remaining correction to the exact
        # pose over the last half second, so the next straight-line move starts where it expects to
        q = q0.copy()
        q[idx] = path[-1]
        qs, good, _ = self.pin.compute_IK_CLIK_JL(self.link_idx[arm], self._link_goal(arm, T_tcp), q, self.qmin, self.qmax,
                                                  1e-5, 80, 0.1, 1e-6)
        d = np.asarray(qs)[idx] - path[-1]
        if good and np.abs(d).max() < 0.05:
            m = min(len(path), 125)
            s = np.linspace(0.0, 1.0, m)
            path[-m:] += (s * s * (3 - 2 * s))[:, None] * d
        return path

    def plan(self, arm: str, T_tcp, qpos, linear=False, speed=1.0, check_env=True, score=None, partial=False,
             steady=False, goal_check=None, *, deadline=None, search=None):
        """Plan the arm's TCP to T_tcp from the full joint vector qpos.
        A linear move stays on its Cartesian line. Free moves try joint interpolation, lift-over,
        cuRobo, ready postures and RRT in that order. Only independent alternatives share a batch.
        Returns dict(ok, position(N,6), velocity(N,6), qpos_end, reason, kind)."""
        timeout = {"ok": False, "reason": "motion planning deadline reached", "timed_out": True}

        def exhausted():
            return deadline is not None and time.monotonic() >= deadline

        if exhausted():
            return timeout
        q0 = np.asarray(qpos, dtype=float)
        idx = self.arm_idx[arm]
        T_tcp = self.valid_pose(T_tcp, "the target of this move")
        if linear:
            T0 = self.tcp(arm, q0)
            dist = np.linalg.norm(T_tcp[:3, 3] - T0[:3, 3])
            ang = G.rot_angle(T0[:3, :3], T_tcp[:3, :3])
            n = int(max(2, np.ceil(dist / 0.004), np.ceil(ang / 0.03)))
            sl = Slerp([0, 1], Rotation.from_matrix(np.stack([T0[:3, :3], T_tcp[:3, :3]])))
            li = self.link_idx[arm]
            q = q0.copy()
            path = [q0[idx].copy()]
            for k in range(1, n + 1):
                if exhausted():
                    return timeout
                s = k / n
                Tk = np.eye(4)
                Tk[:3, :3] = sl([s]).as_matrix()[0]
                Tk[:3, 3] = T0[:3, 3] + s * (T_tcp[:3, 3] - T0[:3, 3])
                qs, ok, _ = self.pin.compute_IK_CLIK_JL(li, self._link_goal(arm, Tk), q, self.qmin, self.qmax,
                                                        1e-5, 200, 0.1, 1e-6)
                qs = np.asarray(qs)
                if (not ok or np.abs(qs[idx] - q[idx]).max() > 0.35) and partial and (k - 1) / n >= 0.4:
                    reached = (k - 1) / n      # as far as the arm can go along this line
                    break
                if not ok or np.abs(qs[idx] - q[idx]).max() > 0.35:
                    return {"ok": False, "reason": f"no straight-line motion: the arm cannot continue past "
                                                   f"{int(100 * (k - 1) / n)}% of the segment (joint limit or singularity). "
                                                   f"Use a different orientation, the other arm, or a shorter segment."}
                q = q.copy()
                q[idx] = qs[idx]
                path.append(q[idx].copy())
            else:
                reached = 1.0
            path = np.array(path)
            if exhausted():
                return timeout
            col, frac = self.check_path(arm, q0, path, env=check_env)
            if col:
                collision_q = q0.copy()
                collision_q[idx] = path[round(frac * (len(path) - 1))]
                return {"ok": False, "collision_fraction": frac, "collision": col, "collision_q": collision_q,
                        "reason": f"straight-line motion collides at {frac:.0%}: {col[0]} {col[1]} vs {col[2]}"}
            out = self.toppra(arm, path, speed)
            out["reached"] = reached
            kind = "linear"
        else:
            ok, sols, diag = self.ik(arm, T_tcp, q0, check_env=check_env, deadline=deadline)
            if exhausted():
                return timeout
            if not ok:
                return {"ok": False, "reason": f"unreachable: {diag}"}
            checked = {}

            def meets_continuation(q):
                if exhausted():
                    return False
                if goal_check is None:
                    return True
                key = tuple(np.round(np.asarray(q)[idx], 4))
                if key not in checked:
                    checked[key] = goal_check(q)
                return checked[key]

            if goal_check is not None:
                sols = [sol for sol in sols if meets_continuation(sol)]
                if exhausted():
                    return timeout
                if not sols:
                    return {"ok": False, "reason": "no collision-free approach posture can continue into the required next segment"}

            def alternatives(build, options, *args):
                # Workers propose paths only. This planner still checks collision,
                # steadiness, continuation and score in the original order.
                if search is None or len(options) < 2:
                    for option in options:
                        if exhausted():
                            return
                        yield from build(self, option, deadline, arm, q0, *args)
                else:
                    for _, (paths, _) in search(options, _build_paths, build, arm, q0, *args,
                                                first=False, deadline=deadline):
                        yield from paths or ()

            def candidates():
                # 1. straight in joint space to each solution
                for sol in sols[:4]:
                    yield "joint-interp", self._joint_line(arm, q0, sol)
                # 2. up, across, down: the usual way to carry something over a cluttered table
                T0 = self.tcp(arm, q0)
                top = max(T0[2, 3], T_tcp[2, 3])
                for path in alternatives(_over, (top + .10, top + .05), T0, T_tcp, sols[:2]):
                    yield "lift-over", path
                # 2a. when the quick routes are blocked: cuRobo's optimised trajectory, planned with the held object
                # as part of the arm and the other arm as an obstacle (costs a few tenths of a second, so not first)
                if check_env and not exhausted():
                    path = self._cu_path(arm, q0, T_tcp, steady, speed, deadline=deadline)
                    if path is not None:
                        yield "curobo", path
                # 2b. through a neutral ready posture (elbow out, hand over the table in front of the shoulder)
                for qr in self.ready_postures.get(arm, []):
                    for sol in sols[:2]:
                        segs = []
                        for u, v in ((q0[idx], qr), (qr, sol[idx])):
                            d = np.abs(v - u).max()
                            segs.append(np.linspace(u, v, int(max(2, np.ceil(d / 0.03))) + 1))
                        yield "via-ready", np.concatenate([segs[0], segs[1][1:]])
                # 3. sampling-based search
                for path in alternatives(_rrt, sols[:2]):
                    yield "rrt", path

            best, last = None, None
            n_tumble = 0
            for kind_c, path in candidates():
                if exhausted():
                    break
                if (path.ndim != 2 or path.shape[1] != len(idx) or len(path) < 2
                        or not np.isfinite(path).all()):
                    continue
                if goal_check is not None:
                    q_end = q0.copy()
                    q_end[idx] = path[-1]
                    if not meets_continuation(q_end):
                        continue
                col, frac = self.check_path(arm, q0, path, env=check_env)
                if col:
                    last = (col, frac)
                    continue
                if steady and self._tumble(arm, q0, path) > 0.9:
                    n_tumble += 1      # what the hand carries would be swung about: not a way to carry it
                    continue
                rank, info = (2, None) if score is None else score(path)
                if best is None or rank > best[0]:
                    best = (rank, kind_c, path, info)
                if rank >= 2:
                    break
            if exhausted() and (best is None or best[0] < 2):
                return timeout
            if best is None and last is None:
                return {"ok": False, "reason": "reachable, but every path found would swing the hand (and what it holds) "
                                               "far out of its orientation on the way. Try stable intermediate poses together "
                                               "with geo.find_path(arm, [[via1, goal], [via2, goal]]) or regrasp."}
            if best is None:
                col, frac = last
                return {"ok": False, "reason": f"reachable, but no collision-free path was found (direct motion hits "
                                               f"{col[1]} vs {col[2]} at {frac:.0%}). For alternative free approaches, "
                                               "use geo.find_path(arm, [[via1, goal], [via2, goal]])."}
            kind = best[1]
            if kind == "curobo":       # already a timed trajectory at the control rate
                out = {"position": best[2], "velocity": np.gradient(best[2], SIM_DT, axis=0)}
            else:
                out = self.toppra(arm, best[2], speed)
        q_end = q0.copy()
        q_end[idx] = out["position"][-1]
        out.update(ok=True, qpos_end=q_end, kind=kind, duration=len(out["position"]) * SIM_DT)
        return out

    # ------------------------------------------------------------------ clearances
    def clearances(self, arm: str, qpos, path_pos, entity_trees: dict, ignore=(), n_samples=16,
                   separate_payload=False, witnesses=None):
        """Minimum distance from the moving arm (and what it holds) to each entity along a path."""
        q = np.asarray(qpos, dtype=float).copy()
        idx = np.unique(np.linspace(0, len(path_pos) - 1, min(n_samples, len(path_pos))).astype(int))
        arm_frames, payload_frames = [], []
        payload_indices = []
        for k in idx:
            q[self.arm_idx[arm]] = path_pos[k]
            robot, payload = self.moving_parts(arm, q)
            if payload is not None and not separate_payload:
                robot = np.concatenate((robot, payload))
            arm_frames.append(robot)
            if separate_payload and payload is not None:
                payload_frames.append(payload)
                payload_indices.append(k)
        out, carried = {}, {}
        for frames, indices, minimum, component in ((arm_frames, idx, out, "arm"),
                                                     (payload_frames, payload_indices, carried, "payload")):
            if not frames:
                continue
            points = np.concatenate(frames)
            ends = np.cumsum([len(frame) for frame in frames])
            for name, tree in entity_trees.items():
                if name in ignore or not len(points):
                    continue
                # Distance to the cloud's bounding box is a lower bound on
                # distance to any of its points. A sampled measurement supplies
                # an upper bound; only closer candidates need the exact query.
                delta = np.maximum(np.maximum(tree.mins - points, points - tree.maxes), 0.)
                lower_sq = np.einsum("ij,ij->i", delta, delta)
                samples = np.r_[lower_sq.argmin(), np.arange(0, len(points), max(1, len(points) // 48))]
                upper = float(tree.query(points[samples])[0].min())
                possible = np.flatnonzero(lower_sq <= (upper + 1e-12) ** 2)
                distances, nearest = tree.query(points[possible], distance_upper_bound=upper + 1e-12)
                best = int(distances.argmin())
                distance = float(distances[best])
                frame = int(np.searchsorted(ends, possible[best], side="right"))
                minimum[name] = distance, float(indices[frame]) / max(1, len(path_pos) - 1)
                if witnesses is not None and np.isfinite(distance):
                    witnesses[(name, component)] = tree.data[nearest[best]].copy()
        return (out, carried) if separate_payload else out

    def nearby_surface_points(self, arm, qpos, path_pos, tree, radius, component, n_samples=16):
        """Collect all obstacle points inside the clearance band of the checked path."""
        q = np.asarray(qpos, dtype=float).copy()
        frames = np.unique(np.linspace(0, len(path_pos) - 1, min(n_samples, len(path_pos))).astype(int))
        ids = set()
        for k in frames:
            q[self.arm_idx[arm]] = path_pos[k]
            robot, payload = self.moving_parts(arm, q)
            geometry = payload if component == "payload" else robot
            if geometry is None:
                return None
            for found in tree.query_ball_point(geometry, radius):
                ids.update(found)
            if len(ids) > 800:
                return None
        return tree.data[sorted(ids)]


def _build_paths(ctx, option, deadline, build, arm, q0, *args):
    return build(ctx.H.twin, option, deadline, arm, q0, *args), None


def _over(twin, height, deadline, arm, q0, start, target, solutions):
    a, b = start.copy(), target.copy()
    a[2, 3] = b[2, 3] = height
    qa = twin.ik_fast(arm, a, q0, n_seed=4)
    if qa is None or (deadline is not None and time.monotonic() >= deadline):
        return []
    qb = twin.ik_fast(arm, b, qa, n_seed=4)
    if qb is None:
        return []
    idx = twin.arm_idx[arm]
    paths = []
    for goal in solutions:
        parts = []
        for u, v in ((q0[idx], qa[idx]), (qa[idx], qb[idx]), (qb[idx], goal[idx])):
            n = int(max(2, np.ceil(np.abs(v - u).max() / .03)))
            parts.append(np.linspace(u, v, n + 1))
        paths.append(np.concatenate([parts[0], parts[1][1:], parts[2][1:]]))
    return paths


def _rrt(twin, goal, deadline, arm, q0):
    seconds = 2. if deadline is None else min(2., deadline - time.monotonic())
    if seconds <= 0:
        return []
    try:
        result = twin.planner[arm].plan_qpos([goal], q0, time_step=.05, planning_time=seconds)
    except Exception:
        return []
    return [np.asarray(result["position"])] if result["status"] == "Success" else []
