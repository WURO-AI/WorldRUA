"""What the harness needs from the outside world, whatever that world is (a simulator, a real robot).

The harness keeps its own model of the scene and plans in it. From outside it takes camera frames and joint
readings, and it sends joint trajectories and gripper commands. That is the whole boundary. A backend never
hands over object poses or any other ground truth; the one exception is `judge()`, which says whether the task
is done and nothing else.

Every platform provides RGB-D, one head camera and one wrist camera per arm. Anything more (a third-person
view, extra fixed cameras) is listed as an extra and used when it helps.
"""
from __future__ import annotations

import numpy as np


class Platform:
    """Interface of a backend. `rsr.platforms.robotwin.RoboTwin` is the reference implementation."""

    sim_steps: int = 0          # control ticks executed so far (a clock for recordings)
    on_step = None              # optional callback the backend calls every `on_step_every` ticks while moving
    on_step_every: int = 50

    def __init__(self, task: str, seed: int = 0, depth_noise: bool = True):
        raise NotImplementedError

    # ---- description -------------------------------------------------------------------------------------
    def spec(self) -> dict:
        """The platform description:
          platform      str, e.g. "robotwin2/aloha-agilex" (also the name of its platform-memory notebook)
          urdf, srdf    files describing the whole robot (srdf may be None)
          joint_names, link_names   in the order `qpos()` and the planner use
          base_pose7    pose of the robot's root in the world (x y z qw qx qy qz); the world frame has z up
          arms          {name: {joints, end_link, T_link_tcp (4x4: TCP in the end link's frame; TCP +x is the
                         approach direction, +y the closing axis), links (every link that moves with this arm),
                         finger_links (two), base_link, shoulder_link, camera_link, wrist_camera (camera name),
                         curobo_cfg (path of this arm's cuRobo robot description)}}   one entry per arm
          cameras       {"head": name, "extra": [names of other fixed cameras, may be empty]}
          joint_limits  {joint name: (lo, hi)}
          home_qpos     the posture the episode starts in
          placement     optional {appliance_keywords: name words of side-opening appliances (their side cavity is
                         fitted from wrist views and reported with their features), panel_keywords: name words of
                         their moving panels, strict_fixture_contact: appliance and panel surfaces stay in a loaded
                         hand's collision checks, stop_on_short_guarded_carry: a guarded carry that stops more than
                         15 mm short ends the program}; absent: none of these apply"""
        raise NotImplementedError

    def link_meshes(self) -> dict:
        """{link name: (vertices (N,3), triangles (M,3))} collision geometry in each link's own frame."""
        raise NotImplementedError

    # ---- sensing -----------------------------------------------------------------------------------------
    def capture(self, cam: str) -> dict:
        """One frame: rgb (H,W,3 uint8), depth (H,W float32, metres along the optical axis, 0 = invalid),
        valid (H,W bool), xyz (H,W,3 world points), K (3x3), cam2world (4x4, OpenGL camera axes: x right,
        y up, looking along -z), qpos (joint vector at capture time)."""
        raise NotImplementedError

    def qpos(self) -> np.ndarray:
        raise NotImplementedError

    def finger_gap(self, arm: str) -> float:
        """Measured opening between the fingers of that arm's gripper, metres."""
        raise NotImplementedError

    # ---- acting ------------------------------------------------------------------------------------------
    def execute(self, paths: dict, guard: dict | None = None) -> dict:
        """Run joint trajectories {arm: {"position": (N,dof), "velocity": (N,dof)}} sampled at the control
        rate. guard={"arm", "err"}: stop when that arm's tracking error exceeds err (it met resistance).
        Returns {"steps", "stopped", "tracking_error"}."""
        raise NotImplementedError

    def gripper(self, arm: str, val: float) -> dict:
        """Open (1.0) or close (0.0) that arm's gripper; returns {"gap": measured opening}."""
        raise NotImplementedError

    def gripper_value(self, arm: str, gap: float) -> float:
        """The gripper command (0 closed .. 1 open) that leaves the fingers gap (m) apart. Default: proportional to
        the gap of a fully open hand (0.088 m unless the platform says otherwise)."""
        return float(np.clip(gap / 0.088, 0.0, 1.0))

    def settle(self, n: int = 100):
        """Let the world come to rest for n control ticks."""
        raise NotImplementedError

    # ---- the task's own verdict --------------------------------------------------------------------------
    def judge(self) -> dict:
        """{"success": bool, "stable": bool}: the benchmark's (or the operator's) answer, nothing more."""
        raise NotImplementedError

    # ---- optional ----------------------------------------------------------------------------------------
    def observer_frame(self):
        """A third-person RGB picture for recordings, or None."""
        return None

    def observer_camera(self):
        """(K, cam2world, width, height) of that third-person view, or None."""
        return None

    def sim_overhead_s(self) -> float:
        """Optional: wall time spent so far that a real robot would not have spent (a simulator slower than real time:
        stepping beyond the simulated time, rendering camera frames). The task clock leaves it out, so it measures
        the time the same episode would take on a robot. 0: the clock is wall time."""
        return 0.0

    def time_limit_s(self) -> float | None:
        """Optional: this task's time limit on the task clock, where the platform sets one per task (for example from
        the benchmark's own step budget). None: the deployment's default. An explicit --time-limit overrides both."""
        return None

    def episode_report(self) -> dict:
        """Optional: what else the benchmark says about the episode, for the result (its own partial score, how much
        of its step budget was used). Never shown to the agent."""
        return {}

    def task_criteria(self) -> str | None:
        """Optional: the benchmark's own success check for this episode, in words, given to the agent with the
        instruction (only where the operator has chosen to do so). None: the instruction alone."""
        return None

    def debug_truth(self) -> dict:
        """Return simulator state for operator diagnostics."""
        return {}
