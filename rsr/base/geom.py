"""Small pose/geometry helpers shared by the harness and by agent programs.

Conventions
-----------
* World frame: x to the robot's right, y away from the robot, z up. Metres, radians.
* A pose is a 4x4 homogeneous matrix (numpy). TCP frame of a gripper: +x is the
  approach direction (fingers point along +x), +y is the closing axis (fingers move
  along +-y), +z completes the right-handed frame.
"""
from __future__ import annotations

import numpy as np


def unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def quat_to_R(q):
    q = np.asarray(q, dtype=float)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def R_to_quat(R):
    R = np.asarray(R, dtype=float)
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def pose7_to_T(v):
    T = np.eye(4)
    T[:3, 3] = v[:3]
    T[:3, :3] = quat_to_R(v[3:7])
    return T


def T_to_pose7(T):
    return np.concatenate([T[:3, 3], R_to_quat(T[:3, :3])])


def make_T(p, R=None):
    T = np.eye(4)
    T[:3, 3] = np.asarray(p, dtype=float)
    if R is not None:
        T[:3, :3] = R
    return T


def inv(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def frame(p, x, y_hint=None, z_hint=None):
    """Pose at p whose +x is `x`. Give y_hint (closing axis) or z_hint to fix the roll."""
    x = unit(x)
    if y_hint is not None:
        y = np.asarray(y_hint, dtype=float)
        y = unit(y - x * (x @ y))
        z = np.cross(x, y)
    else:
        zh = np.array([0, 0, 1.0]) if z_hint is None else np.asarray(z_hint, dtype=float)
        if abs(unit(zh) @ x) > 0.98:
            zh = np.array([0, 1.0, 0])
        y = unit(np.cross(zh, x))
        z = np.cross(x, y)
    return make_T(p, np.stack([x, y, z], axis=1))


def shift(T, dx=0.0, dy=0.0, dz=0.0, local=False):
    """Translate a pose. World axes by default; local=True uses the pose's own axes."""
    T = np.array(T, dtype=float)
    d = np.array([dx, dy, dz], dtype=float)
    T[:3, 3] += T[:3, :3] @ d if local else d
    return T


def rot(axis, angle):
    a = unit(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def rotate_about(T, point, axis, angle):
    """Rotate pose T by `angle` about the line through `point` along `axis` (world frame)."""
    R = rot(axis, angle)
    out = np.eye(4)
    out[:3, :3] = R @ T[:3, :3]
    out[:3, 3] = R @ (T[:3, 3] - np.asarray(point)) + np.asarray(point)
    return out


def arc(T, point, axis, angle, n=8):
    """Poses along a circular arc about a hinge line: n steps up to `angle`."""
    return [rotate_about(T, point, axis, angle * (i + 1) / n) for i in range(n)]


def transform(T, pts):
    pts = np.asarray(pts, dtype=float)
    return pts @ T[:3, :3].T + T[:3, 3]


def angle_between(a, b):
    return float(np.arccos(np.clip(unit(a) @ unit(b), -1, 1)))


def rot_angle(Ra, Rb):
    return float(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))
