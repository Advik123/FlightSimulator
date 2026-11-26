"""Attitude math: angle wrapping and frame-rate independent smoothing."""
from __future__ import annotations

import math


def wrap_angle_deg(angle: float) -> float:
    """Wrap degrees to ``(-180, 180]``."""
    if not math.isfinite(angle):
        return 0.0
    return (angle + 180.0) % 360.0 - 180.0


def angle_delta_deg(from_deg: float, to_deg: float) -> float:
    """Shortest signed delta from ``from_deg`` to ``to_deg`` (degrees)."""
    return wrap_angle_deg(to_deg - from_deg)


def lerp_angle_deg(current: float, target: float, alpha: float) -> float:
    """Step toward ``target`` along the shortest arc (may exceed +-180 for continuity)."""
    a = max(0.0, min(1.0, alpha))
    return current + angle_delta_deg(current, target) * a


def euler_hpr_deg(heading_deg: float, pitch_deg: float, roll_deg: float) -> tuple[float, float, float]:
    """JSBSim ``psi/theta/phi`` (deg) -> Panda ``set_hpr`` heading, pitch, roll."""
    return (-wrap_angle_deg(heading_deg), pitch_deg, roll_deg)


def euler_to_quat(heading_deg: float, pitch_deg: float, roll_deg: float) -> tuple[float, float, float, float]:
    """Build a unit quaternion (w, x, y, z) from JSBSim euler degrees (Z-Y-X / psi-theta-phi).

    This is the intrinsic body rotation in JSBSim order, **not** the same as
    ``NodePath.set_hpr(*euler_hpr_deg(...))``.  Use :func:`jsbsim_to_pose_quat` for aircraft pose.
    """
    h = math.radians(heading_deg)
    p = math.radians(pitch_deg)
    r = math.radians(roll_deg)
    ch, sh = math.cos(h * 0.5), math.sin(h * 0.5)
    cp, sp = math.cos(p * 0.5), math.sin(p * 0.5)
    cr, sr = math.cos(r * 0.5), math.sin(r * 0.5)
    w = ch * cp * cr + sh * sp * sr
    x = ch * cp * sr - sh * sp * cr
    y = sh * cp * sr + ch * sp * cr
    z = sh * cp * cr - ch * sp * sr
    return (w, x, y, z)


def jsbsim_to_pose_quat(heading_deg: float, pitch_deg: float, roll_deg: float):
    """JSBSim ``psi/theta/phi`` -> Panda quaternion for the aircraft root.

    Matches ``NodePath.set_hpr(*euler_hpr_deg(...))``, including ``H = -heading`` and
    Panda's HPR composition (model-frame +Y is nose after any glb correction child).
    """
    from panda3d.core import LQuaternionf, NodePath

    h, p, r = euler_hpr_deg(heading_deg, pitch_deg, roll_deg)
    pose = NodePath("__jsbsim_pose__")
    pose.set_hpr(h, p, r)
    return LQuaternionf(pose.get_quat())