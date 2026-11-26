"""Headless tests for CameraRig."""
from types import SimpleNamespace

import pytest
from panda3d.core import NodePath, PerspectiveLens, Point3

from f22sim import camera as cam_mod
from f22sim.attitude import lerp_angle_deg
from f22sim.camera import CameraRig


def make_state(x=0.0, y=0.0, z=1000.0, heading=0.0, pitch=0.0):
    return SimpleNamespace(x_m=x, y_m=y, z_m=z, heading_deg=heading, pitch_deg=pitch)


@pytest.fixture
def panda_base():
    """Lightweight stand-in for ShowBase (no window means no base.camera)."""
    render = NodePath("render")
    camera = render.attach_new_node("camera")
    return SimpleNamespace(render=render, camera=camera, camLens=PerspectiveLens())


@pytest.fixture
def rig(panda_base):
    aircraft = NodePath("aircraft")
    aircraft.reparent_to(panda_base.render)
    aircraft.attach_new_node("Canopy")
    r = CameraRig(panda_base, aircraft)
    return r


def test_smoothing_alpha_bounds():
    assert cam_mod.smoothing_alpha(0.0, 0.2) == 0.0
    assert 0.0 < cam_mod.smoothing_alpha(0.016, 0.2) < 1.0
    assert cam_mod.smoothing_alpha(100.0, 0.2) == pytest.approx(1.0)


def test_forward_vector_headings():
    e = cam_mod.forward_vector(90, 0)
    n = cam_mod.forward_vector(0, 0)
    up = cam_mod.forward_vector(0, 90)
    assert (e.x, e.y) == pytest.approx((1, 0), abs=1e-6)
    assert (n.x, n.y) == pytest.approx((0, 1), abs=1e-6)
    assert up.z == pytest.approx(1.0)


def test_cycle_order(rig):
    assert rig.mode == "chase"
    assert [rig.cycle_mode() for _ in range(4)] == ["cockpit", "orbit", "chase", "cockpit"]


def test_unknown_mode(rig):
    with pytest.raises(ValueError):
        rig.set_mode("bogus")


def test_chase_is_behind_and_above(rig, panda_base):
    s = make_state(heading=0.0)
    rig.update(0.016, s)
    pos = panda_base.camera.get_pos(panda_base.render)
    assert pos.y < -cam_mod.CHASE_DISTANCE_M * 0.9
    assert pos.z > s.z_m + 1.0
    assert abs(pos.x) < 1e-3
    ahead = panda_base.render.get_relative_vector(panda_base.camera, (0, 1, 0))
    assert ahead.y > 0.9


def test_chase_behind_for_east_heading(rig, panda_base):
    rig.update(0.016, make_state(heading=90.0))
    assert panda_base.camera.get_pos(panda_base.render).x < -30.0


def test_chase_smooths_then_converges(rig):
    rig.update(0.016, make_state(heading=0.0))
    start = rig.chase_position
    rig.update(0.016, make_state(x=100.0, heading=0.0))
    partial = rig.chase_position
    assert start.x < partial.x < 100.0 - 1.0
    for _ in range(600):
        rig.update(0.016, make_state(x=100.0, heading=0.0))
    assert rig.chase_position.x == pytest.approx(100.0, abs=0.01)


def test_chase_snaps_on_teleport(rig):
    rig.update(0.016, make_state())
    rig.update(0.016, make_state(x=5000.0))
    assert rig.chase_position.x == pytest.approx(5000.0, abs=1e-3)


def test_chase_snaps_after_mode_change(rig):
    rig.update(0.016, make_state())
    rig.set_mode("orbit")
    rig.set_mode("chase")
    rig.update(0.016, make_state(x=50.0))
    assert rig.chase_position.x == pytest.approx(50.0, abs=1e-3)


def test_cockpit_camera_inside_aircraft(rig, panda_base):
    rig.set_mode("cockpit")
    rig.aircraft_root.set_pos(10, 20, 30)
    rig.update(0.016, make_state(10, 20, 30))
    pos = panda_base.camera.get_pos(panda_base.render)
    assert pos == Point3(10, 20, 30) + cam_mod.COCKPIT_EYE
    assert panda_base.camLens.get_near() == pytest.approx(cam_mod.NEAR_COCKPIT_M)


def test_hide_canopy_only_in_cockpit(panda_base):
    aircraft = NodePath("a2")
    aircraft.reparent_to(panda_base.render)
    canopy = aircraft.attach_new_node("Canopy")
    r = CameraRig(panda_base, aircraft, hide_canopy_in_cockpit=True)
    r.set_mode("cockpit")
    assert canopy.is_hidden()
    r.set_mode("orbit")
    assert not canopy.is_hidden()


def test_orbit_distance_and_drag(rig, panda_base):
    rig.set_mode("orbit")
    s = make_state(x=5, y=6, z=700)
    rig.update(0.016, s)
    d0 = (panda_base.camera.get_pos(panda_base.render) - Point3(5, 6, 700)).length()
    assert d0 == pytest.approx(45.0, rel=0.05)
    before = panda_base.camera.get_pos(panda_base.render)
    rig.orbit_drag(0.2, 0.0)
    rig.update(0.016, s)
    assert panda_base.camera.get_pos(panda_base.render) != before


def test_lerp_angle_wrap_no_instant_flip():
    a = lerp_angle_deg(179.0, -179.0, 0.25)
    b = lerp_angle_deg(a, -179.0, 0.25)
    assert abs(a) <= 180
    assert abs(b - a) < 90


def test_chase_smooths_pitch_flip(rig):
    rig.update(0.016, make_state(pitch=15.0))
    p0 = rig._chase_pitch
    rig.update(0.016, make_state(pitch=-15.0))
    assert abs(rig._chase_pitch - p0) < 25.0


def test_orbit_clamps(rig):
    rig.orbit_zoom(1000.0)
    assert rig._orbit_distance == cam_mod.ORBIT_MAX_M
    rig.orbit_zoom(1e-6)
    assert rig._orbit_distance == cam_mod.ORBIT_MIN_M
    rig.orbit_drag(0.0, -100.0)
    assert rig._orbit_pitch == 85.0


def test_chase_camera_is_lifted_above_high_ground(panda_base):
    root = panda_base.render.attach_new_node("ground_test_aircraft")

    def ground(x, y):
        return 520.0 if y < -10.0 else 0.0

    rig = CameraRig(panda_base, root, ground_fn=ground)
    for _ in range(30):
        rig.update(0.016, make_state(z=500.0))
    assert panda_base.camera.get_z(panda_base.render) >= 520.0 + cam_mod.MIN_CAMERA_CLEARANCE_M - 1e-3
