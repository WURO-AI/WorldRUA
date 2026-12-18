"""Free-space motion planning for the twin: cuRobo MotionGen (v0.7.x API), one planner per arm.

cuRobo optimises a smooth joint trajectory to a goal pose that keeps the arm AND what it holds clear of the scene.
The twin treats the result as one more candidate path: it is still checked with the twin's own collision model
and judged by the harness's verdict, which stays the authority.

What each planner sees (everything in its arm's base frame):
* the table as a slab and the scene as a mesh over the point cloud the twin's own collision check uses;
* the other arm(s), and what they hold, as a second mesh over their surface points: a single-arm robot
  description knows nothing of them;
* a held object as spheres on the `attached_object` link of the robot description (fixed to the end link).
"""
from __future__ import annotations

import hashlib
import time

import numpy as np

from ..base import geom as G

DT = 1.0 / 250.0
PITCH = 0.006        # voxel size of the scene mesh: surfaces grow by about half of it
V_MAX = 2.0          # rad/s; the URDF says 1000, which is no limit at all


def _key(*arrays):
    h = hashlib.blake2b(digest_size=8)
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def fit_spheres(points, n, grow=0.003):
    """n spheres (n,4: x,y,z,r) for a held object known by surface points.
    Centres are spread through the inside of the points' convex hull (k-means over points sampled in it), and
    each sphere reaches at most `grow` past the hull: balls centred on the surface itself would fatten the object
    by their whole radius, which is what makes a can not fit through a basket's opening."""
    from scipy.cluster.vq import kmeans2
    from scipy.spatial import ConvexHull, QhullError

    P = np.asarray(points, dtype=float)
    rng = np.random.default_rng(0)
    try:
        hull = ConvexHull(P)
        A, b = hull.equations[:, :3], hull.equations[:, 3]          # inside: A x + b <= 0
        lo, hi = P.min(0), P.max(0)
        S = lo + (hi - lo) * rng.random((6000, 3))
        S = S[(S @ A.T + b).max(1) <= 0][:1500]
        depth = lambda c: -(c @ A.T + b).max(1)                     # distance of inside points to the hull's surface
    except (QhullError, ValueError):                                # flat or tiny: nothing to fill
        S, depth = np.zeros((0, 3)), None
    if len(S) < 4 * n:                                              # a thin object: its points are all there is
        S = np.concatenate([S, P[rng.permutation(len(P))[:1500]]])
    k = int(min(n, len(S)))
    cen, lab = kmeans2(S, k, minit="++", seed=0)
    out = np.zeros((n, 4))
    out[:, 3] = -10.0                                               # cuRobo's "no sphere here"
    for i in range(k):
        m = S[lab == i]
        if not len(m):
            continue
        cover = float(np.linalg.norm(m - cen[i], axis=1).max())
        d = max(0.0, float(depth(cen[i][None])[0])) if depth is not None else 0.0
        out[i, :3] = cen[i]
        out[i, 3] = max(0.004, min(cover, d + grow))
    return out


def _smooth(knots, dt):
    """The optimiser's knots (dt apart) as a trajectory at the control rate.
    cuRobo's own interpolation is linear between knots: constant velocity in between and a jump at every knot
    (0.2 rad/s every 70 ms on a fast move), which shakes the hand and what it holds. A clamped cubic spline
    through the same knots starts and ends at rest and has continuous acceleration."""
    from scipy.interpolate import CubicSpline
    n = len(knots)
    while n > 3 and np.abs(knots[n - 1] - knots[n - 3]).max() < 1e-6:
        n -= 1                                   # the plan idles on its last knots: two of them are enough
    t = np.arange(n) * dt
    out = CubicSpline(t, knots[:n], bc_type="clamped")(np.arange(0.0, t[-1], DT))
    return np.concatenate([out, knots[n - 1:n]])


class CuPlan:
    MAX_MESHES = 12     # distinct meshes kept on the GPU per arm before its cache is emptied

    def __init__(self, cfgs: dict, to_base: dict, T_link_tcp: dict, limits: dict):
        """cfgs[arm]: path of the arm's cuRobo robot description (yml, with an `attached_object` link);
        to_base[arm]: world -> arm base frame (4x4); T_link_tcp[arm]: end link -> TCP;
        limits[arm]: (qmin(6), qmax(6)) of the real arm."""
        from curobo.geom.sdf.world import CollisionCheckerType
        from curobo.geom.types import Cuboid, Mesh, WorldConfig
        from curobo.types.base import TensorDeviceType
        from curobo.types.math import Pose
        from curobo.types.robot import JointState, RobotConfig
        from curobo.util import logger
        from curobo.util_file import load_yaml
        from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig, MotionGenPlanConfig

        logger.setup_logger(level="error", logger_name="curobo")
        self.Pose, self.JointState, self.PlanConfig = Pose, JointState, MotionGenPlanConfig
        self.Cuboid, self.Mesh, self.WorldConfig = Cuboid, Mesh, WorldConfig
        self.ta = TensorDeviceType()
        arms = tuple(cfgs)
        self.to_base = {a: np.asarray(to_base[a], dtype=float) for a in arms}
        self.T_link_tcp = {a: np.asarray(T_link_tcp[a], dtype=float) for a in arms}
        self.limits = {a: (np.asarray(limits[a][0], dtype=float), np.asarray(limits[a][1], dtype=float)) for a in arms}
        self.mg, self.n_sph = {}, {}
        self._scene = np.zeros((0, 3))
        self._meshes = {}                              # key -> (vertices, faces) in the world frame
        self._loaded = {a: None for a in arms}         # what each planner's world currently holds
        self._names = {a: set() for a in arms}
        self._held = {a: None for a in arms}
        self.stats = {"plans": 0, "ok": 0, "plan_s": 0.0, "world_s": 0.0, "world_updates": 0}
        self.last = {}
        far = Cuboid(name="table", dims=[0.1, 0.1, 0.1], pose=[0, 0, -5.0, 1, 0, 0, 0])
        for a in arms:
            cfg = load_yaml(cfgs[a])["robot_cfg"]
            self.n_sph[a] = int(cfg["kinematics"]["extra_collision_spheres"]["attached_object"])
            rc = RobotConfig.from_dict(cfg, self.ta)
            # The URDF gives every arm joint +-10 rad and 1000 rad/s. The real limits go into the robot
            # description here, before any solver is built from it, so IK, the optimiser and the final
            # check all work inside the range the twin enforces.
            lim = rc.kinematics.kinematics_config.joint_limits
            lo, hi = self.limits[a]
            lim.position[0, :] = self.ta.to_device(lo)
            lim.position[1, :] = self.ta.to_device(hi)
            lim.velocity[0, :], lim.velocity[1, :] = -V_MAX, V_MAX
            mg = MotionGen(MotionGenConfig.load_from_robot_config(
                rc, WorldConfig(cuboid=[far]), tensor_args=self.ta, interpolation_dt=DT,
                collision_checker_type=CollisionCheckerType.MESH, collision_cache={"obb": 2, "mesh": 4},
                position_threshold=0.002, rotation_threshold=0.02, use_cuda_graph=True))
            mg.warmup(enable_graph=True, warmup_js_trajopt=False)     # goals are poses: the joint-goal solver stays cold
            self.mg[a] = mg

    # ------------------------------------------------------------------ world
    def set_world(self, points_world):
        """The collision cloud the twin checks robot states against (scene entities plus the table's grid of
        points). Only remembered here: a planner loads it when it next plans, and only if it changed."""
        self._scene = np.asarray(points_world, dtype=float).reshape(-1, 3)

    def plan_in_world(self, cloud, *args, **kwargs):
        """Service one worker without changing the owner's next planning scene."""
        previous = self._scene
        try:
            self.set_world(cloud)
            return self.plan(*args, **kwargs)
        finally:
            self._scene = previous

    def _mesh(self, pts):
        """Surface over a point set (marching cubes), in the world frame; built once per distinct set."""
        key = _key(pts)
        if key not in self._meshes:
            import trimesh
            if len(self._meshes) > 4 * self.MAX_MESHES:
                self._meshes.clear()
            m = trimesh.voxel.ops.points_to_marching_cubes(pts, pitch=PITCH)
            self._meshes[key] = (np.asarray(m.vertices), np.asarray(m.faces))
        return key

    def _pose7(self, arm, T_world=None):
        T = self.to_base[arm] if T_world is None else self.to_base[arm] @ T_world
        return [float(v) for v in T[:3, 3]] + [float(v) for v in G.R_to_quat(T[:3, :3])]

    def _load_world(self, arm, other_pts):
        """Bring the arm's planner up to date with the scene cloud and the other arm."""
        pts = self._scene
        cub, parts = [], []
        if len(pts):
            # the table arrives as a grid of points on one plane: a slab is the better obstacle
            z, cnt = np.unique(np.round(pts[:, 2], 5), return_counts=True)
            if cnt.max() >= 50:
                on = np.abs(pts[:, 2] - z[cnt.argmax()]) < 2e-5
                tb, pts = pts[on], pts[~on]
                lo, hi = tb.min(0), tb.max(0)
                T = G.make_T([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2] - 0.02])
                cub.append(self.Cuboid(name="table", dims=[float(hi[0] - lo[0]) + 0.02, float(hi[1] - lo[1]) + 0.02, 0.04],
                                       pose=self._pose7(arm, T)))
            if len(pts):
                parts.append(("scene", pts))
        if other_pts is not None and len(other_pts):
            parts.append(("arm", np.asarray(other_pts, dtype=float)))
        keys = [(tag, self._mesh(p)) for tag, p in parts]
        want = (_key(*[np.asarray(c.pose + c.dims) for c in cub]), tuple(keys))
        if want == self._loaded[arm]:
            return
        mg = self.mg[arm]
        if len(self._names[arm] | {k for _, k in keys}) > self.MAX_MESHES:
            mg.clear_world_cache()       # cuRobo keeps every mesh it was ever given, by name
            self._names[arm].clear()
        meshes = []
        for tag, k in keys:
            v, f = self._meshes[k]
            meshes.append(self.Mesh(name=f"{tag}_{k}", vertices=v, faces=f, pose=self._pose7(arm)))
            self._names[arm].add(k)
        if not cub:
            cub = [self.Cuboid(name="table", dims=[0.1, 0.1, 0.1], pose=[0, 0, -5.0, 1, 0, 0, 0])]
        mg.update_world(self.WorldConfig(cuboid=cub, mesh=meshes))
        self._loaded[arm] = want
        self.stats["world_updates"] += 1

    def _load_held(self, arm, held):
        """Spheres of the held object on the planner's `attached_object` link (or none)."""
        key = None if held is None else _key(held["points_tcp"])
        if key == self._held[arm]:
            return
        mg = self.mg[arm]
        if held is None:
            mg.detach_spheres_from_robot()
        else:
            sph = fit_spheres(G.transform(self.T_link_tcp[arm], held["points_tcp"]), self.n_sph[arm])
            mg.attach_spheres_to_robot(sphere_tensor=self.ta.to_device(sph))
        self._held[arm] = key

    # ------------------------------------------------------------------ planning
    def plan(self, arm, q_start, T_tcp_goal, held=None, other_pts=None, dilation=1.0, max_attempts=4, timeout=4.0):
        """Collision-free joint trajectory of the arm from q_start (6) to the TCP pose T_tcp_goal (world).
        held: what the arm carries (the twin's record, points in the TCP frame) or None.
        other_pts: surface points of the other arm(s) and what they hold (world).
        dilation: < 1 stretches the trajectory in time (0.5 = half speed).
        Returns (path (N,6) at 250 Hz, None) or (None, reason)."""
        mg = self.mg[arm]
        t0 = t1 = time.time()
        lo, hi = self.limits[arm]
        q = np.asarray(q_start, dtype=float)
        if (q < lo - 0.01).any() or (q > hi + 0.01).any():
            return self._done(arm, None, "the start is outside the joint limits", t0, t1)
        q = np.clip(q, lo + 1e-4, hi - 1e-4)        # an arm resting on a limit reads a hair past it
        T = self.to_base[arm] @ np.asarray(T_tcp_goal, dtype=float) @ G.inv(self.T_link_tcp[arm])
        try:
            self._load_world(arm, other_pts)
            self._load_held(arm, held)
            t1 = time.time()
            goal = self.Pose(self.ta.to_device(T[:3, 3]).view(1, 3), self.ta.to_device(G.R_to_quat(T[:3, :3])).view(1, 4))
            start = self.JointState.from_position(self.ta.to_device(q).view(1, -1), joint_names=mg.kinematics.joint_names)
            res = mg.plan_single(start, goal, self.PlanConfig(
                max_attempts=max_attempts, timeout=timeout, enable_graph=False, enable_graph_attempt=2,
                time_dilation_factor=None if dilation >= 1.0 else float(dilation)))
            if res.success is None or not bool(res.success.view(-1)[0]):
                return self._done(arm, None, str(getattr(res.status, "value", res.status)), t0, t1)
            path = _smooth(res.optimized_plan.position.detach().cpu().numpy().astype(np.float64).reshape(-1, len(q)),
                           float(res.optimized_dt.view(-1)[0]))
        except Exception as e:
            # one failed query (the GPU is shared: memory can run out) must not take the move down with it;
            # the twin goes on to its other candidates, and this planner reloads its world next time
            self._loaded[arm] = self._held[arm] = "?"
            return self._done(arm, None, f"error {e!r}", t0, t1)
        if (path < lo - 1e-3).any() or (path > hi + 1e-3).any():
            return self._done(arm, None, "the trajectory leaves the joint limits", t0, t1)
        return self._done(arm, path, None, t0, t1)

    def _done(self, arm, path, why, t0, t1):
        t2 = time.time()
        s = self.stats
        s["plans"] += 1
        s["ok"] += path is not None
        s["world_s"] += t1 - t0
        s["plan_s"] += t2 - t1
        self.last = {"arm": arm, "ok": path is not None, "why": why, "world_s": round(t1 - t0, 3),
                     "plan_s": round(t2 - t1, 3), "n": 0 if path is None else len(path)}
        print(f"[cuplan] {arm}: {'ok' if path is not None else 'no plan (' + str(why) + ')'}"
              f"{'' if path is None else f', {len(path) * DT:.2f} s of motion'}; world/held {t1 - t0:.3f} s, plan {t2 - t1:.3f} s", flush=True)
        return path, why
