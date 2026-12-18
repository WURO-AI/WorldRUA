"""Inverse kinematics for the twin: cuRobo (v0.7.x API), in batches on the GPU.

cuRobo proposes joint solutions for hundreds of poses in one call; the twin then polishes and checks every
proposal with the same kinematics, joint limits and collision model it uses everywhere else.
"""
from __future__ import annotations

import os
import time

import numpy as np

from ..base import geom as G



class CuIK:
    BATCH = 1024      # fixed batch (padded): the solver's CUDA graph is recorded once for this size

    def __init__(self, cfgs: dict, num_seeds=16):
        """cfgs: arm name -> path of that arm's cuRobo robot description (yml)."""
        arms = tuple(cfgs)
        import torch
        from curobo.types.base import TensorDeviceType
        from curobo.types.math import Pose
        from curobo.util import logger
        from curobo.util_file import load_yaml
        from curobo.wrap.reacher.ik_solver import IKSolver, IKSolverConfig

        logger.setup_logger(level="error", logger_name="curobo")
        self.torch, self.Pose = torch, Pose
        self.ta = TensorDeviceType()
        self.solver, self.base_link, self.ee_link = {}, {}, {}
        self.stats = {"calls": 0, "poses": 0, "seconds": 0.0}
        for a in arms:
            cfg = load_yaml(cfgs[a])["robot_cfg"]
            self.base_link[a] = cfg["kinematics"]["base_link"]
            self.ee_link[a] = cfg["kinematics"]["ee_link"]
            # The yml also carries the motion planner's `attached_object` link (spare spheres for a held object).
            # The IK holds nothing: without that link its self-collision test, memory and speed stay as they were.
            kin = cfg["kinematics"]
            kin["collision_link_names"] = [n for n in kin["collision_link_names"] if n != "attached_object"]
            kin["self_collision_ignore"] = {k: [n for n in v if n != "attached_object"]
                                            for k, v in kin["self_collision_ignore"].items()}
            kin["self_collision_buffer"].pop("attached_object", None)
            kin["extra_collision_spheres"], kin["extra_links"] = {}, None
            ik_cfg = IKSolverConfig.load_from_robot_config(
                cfg, None, tensor_args=self.ta, num_seeds=num_seeds, position_threshold=0.002,
                rotation_threshold=0.02, self_collision_check=True, self_collision_opt=True, use_cuda_graph=True)
            self.solver[a] = IKSolver(ik_cfg)
        # warm up: records the CUDA graphs so that the first real call is fast
        for a in arms:
            q = self.solver[a].sample_configs(self.BATCH)
            while q.shape[0] < self.BATCH:
                q = torch.cat([q, self.solver[a].sample_configs(self.BATCH)], 0)
            kin = self.solver[a].fk(q[: self.BATCH])
            self.solver[a].solve_batch(Pose(kin.ee_position.clone(), kin.ee_quaternion.clone()))

    def solve(self, arm, T_base_ee, q_seed=None):
        """T_base_ee: (N,4,4) goal poses of the arm's end link in its own base frame.
        q_seed is a shared (dof,) vector or one vector per pose (N, dof).
        Returns (success (N,) bool, q (N, dof) float64)."""
        torch = self.torch
        T = np.asarray(T_base_ee, dtype=np.float64)
        N = len(T)
        if q_seed is not None:
            seeds = np.asarray(q_seed, dtype=np.float32)
            if seeds.ndim == 1:
                seeds = np.broadcast_to(seeds, (N, len(seeds)))
            if seeds.ndim != 2 or len(seeds) != N:
                raise ValueError("expected one joint seed or one per goal")
        ok_all, q_all = np.zeros(N, bool), None
        t0 = time.time()
        for s in range(0, N, self.BATCH):
            chunk = T[s:s + self.BATCH]
            n = len(chunk)
            pad = np.concatenate([chunk, np.repeat(chunk[:1], self.BATCH - n, axis=0)]) if n < self.BATCH else chunk
            pos = torch.as_tensor(pad[:, :3, 3], dtype=torch.float32, device=self.ta.device)
            # Padded slots repeat pose 0. Convert only the real rotations.
            rotations = np.stack([G.R_to_quat(m[:3, :3]) for m in chunk])
            if n < self.BATCH:
                rotations = np.concatenate([rotations, np.repeat(rotations[:1], self.BATCH - n, axis=0)])
            quat = torch.as_tensor(rotations, dtype=torch.float32, device=self.ta.device)
            kw = {}
            if q_seed is not None:
                # Match the pose padding, including across a batch boundary.
                rows = np.repeat(seeds[s:s+1], self.BATCH, axis=0)
                rows[:n] = seeds[s:s+n]
                kw["seed_config"] = torch.as_tensor(rows[:, None, :], device=self.ta.device)
            res = self.solver[arm].solve_batch(self.Pose(pos, quat), **kw)
            ok = res.success.view(self.BATCH, -1)[:, 0].detach().cpu().numpy().astype(bool)
            q = res.solution.view(self.BATCH, -1, res.solution.shape[-1])[:, 0].detach().cpu().numpy().astype(np.float64)
            if q_all is None:
                q_all = np.zeros((N, q.shape[-1]))      # the arm's planned joints (6 on aloha, 7 on a Panda)
            ok_all[s:s + n], q_all[s:s + n] = ok[:n], q[:n]
        self.stats["calls"] += 1
        self.stats["poses"] += N
        self.stats["seconds"] += time.time() - t0
        return ok_all, q_all
