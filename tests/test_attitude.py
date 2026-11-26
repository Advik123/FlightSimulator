"""Tests for f22sim.attitude angle helpers."""
import math

import pytest
from panda3d.core import LQuaternionf, NodePath, Vec3

from f22sim.attitude import (
    angle_delta_deg,
    euler_hpr_deg,
    jsbsim_to_pose_quat,
    lerp_angle_deg,
    wrap_angle_deg,
)
from f22sim.camera import forward_vector


def _root_forward(heading_deg: float, pitch_deg: float, roll_deg: float) -> Vec3:
    root = NodePath("pose")
    root.set_quat(jsbsim_to_pose_quat(heading_deg, pitch_deg, roll_deg))
    return root.get_mat().xform_vec(Vec3(0, 1, 0))


def _heading_match_deg(fwd: Vec3, heading_deg: float) -> float:
    ref = forward_vector(heading_deg, 0.0)
    return math.degrees(
        math.acos(max(-1.0, min(1.0, fwd.dot(ref) / max(fwd.length() * ref.length(), 1e-9))))
    )


def test_wrap_angle_deg():
    assert wrap_angle_deg(0) == 0
    assert wrap_angle_deg(181) == pytest.approx(-179)
    assert wrap_angle_deg(-181) == pytest.approx(179)


def test_angle_delta_shortest_path():
    assert angle_delta_deg(170, -170) == pytest.approx(20)
    assert angle_delta_deg(-170, 170) == pytest.approx(-20)


def test_lerp_angle_crosses_wrap():
    current = 170.0
    target = -170.0
    mid = lerp_angle_deg(current, target, 0.5)
    assert abs(mid) == pytest.approx(180.0, abs=2.0)
    full = lerp_angle_deg(current, target, 1.0)
    assert wrap_angle_deg(full) == pytest.approx(-170.0, abs=0.5)


@pytest.mark.parametrize("heading_deg", [0, 58, 90, 180, 270])
def test_pose_forward_matches_navigation_heading(heading_deg):
    fwd = _root_forward(heading_deg, 0.0, 0.0)
    assert _heading_match_deg(fwd, heading_deg) == pytest.approx(0.0, abs=1.0)


def test_pose_pitch_nose_up():
    fwd = _root_forward(90.0, 20.0, 0.0)
    assert fwd.z == pytest.approx(math.sin(math.radians(20.0)), abs=0.02)
    horiz = math.hypot(fwd.x, fwd.y)
    assert fwd.z / horiz == pytest.approx(math.tan(math.radians(20.0)), rel=0.05)


def test_pose_roll_right_wing_down():
    root = NodePath("pose")
    root.set_quat(jsbsim_to_pose_quat(0.0, 0.0, 30.0))
    right = root.get_mat().xform_vec(Vec3(1, 0, 0))
    left = root.get_mat().xform_vec(Vec3(-1, 0, 0))
    assert right.z < 0 < left.z


@pytest.mark.parametrize(
    "heading_deg,pitch_deg,roll_deg",
    [
        (0, 0, 0),
        (58, 2, -1),
        (210, -5, 8),
        (45, 15, -20),
    ],
)
def test_pose_quat_matches_set_hpr(heading_deg, pitch_deg, roll_deg):
    h, p, r = euler_hpr_deg(heading_deg, pitch_deg, roll_deg)
    ref = NodePath("hpr")
    ref.set_hpr(h, p, r)
    got = NodePath("quat")
    got.set_quat(jsbsim_to_pose_quat(heading_deg, pitch_deg, roll_deg))
    for axis in (Vec3(0, 1, 0), Vec3(1, 0, 0), Vec3(0, 0, 1)):
        v_ref = ref.get_mat().xform_vec(axis)
        v_got = got.get_mat().xform_vec(axis)
        assert v_ref.dot(v_got) == pytest.approx(1.0, abs=1e-4)