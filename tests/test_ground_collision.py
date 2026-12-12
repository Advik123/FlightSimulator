"""Flying into the ground must always crash, independent of JSBSim's own AGL."""
from __future__ import annotations

import pytest

from f22sim.types import ControlInputs
from tests.test_flight import _make

FIELD_M = 702.0


def _dive(model, seconds=60.0, pitch=-0.6):
    ctl = ControlInputs(throttle=1.0, afterburner=True, gear_down=False, pitch=pitch)
    s = None
    for _ in range(int(seconds * 60)):
        s = model.step(1 / 60, ctl)
        if s.crashed:
            break
    return s


def _airborne(terrain=lambda x, y: FIELD_M, agl_m=3000.0, cfg=None):
    model = _make(terrain=terrain, cfg=cfg)
    model.reset(34.9, -117.9, FIELD_M + agl_m, 58.0, 450.0, False)
    return model


def test_fast_dive_into_flat_field_crashes_at_the_surface():
    model = _airborne()
    s = _dive(model)
    assert s.crashed and model._crash_reason == "terrain_strike"
    assert s.alt_msl_m / 0.3048 > 2300.0 - 20.0     # stopped at the field, not below it


def test_crash_fires_even_if_jsbsim_agl_is_stale():
    """JSBSim terrain elevation far below the real ground: h-agl would never reach zero."""
    model = _airborne()
    model._update_terrain = lambda: model._fdm.__setitem__("position/terrain-elevation-asl-ft", -30000.0)
    s = _dive(model)
    assert s.crashed and model._crash_reason == "terrain_strike"
    assert s.alt_msl_m > FIELD_M - 50.0


def test_crash_fires_when_terrain_function_starts_failing():
    """A broken terrain query used to make the ground follow the jet (AGL stayed constant)."""
    calls = {"n": 0}

    def flaky(x, y):
        calls["n"] += 1
        if calls["n"] > 300:
            raise RuntimeError("terrain unavailable")
        return FIELD_M

    model = _airborne(terrain=flaky)
    s = _dive(model)
    assert s.crashed and model._crash_reason == "terrain_strike"


def test_non_finite_terrain_keeps_last_good_height():
    model = _make(terrain=lambda x, y: FIELD_M)
    model.reset(34.9, -117.9, FIELD_M + 3000.0, 58.0, 450.0, False)
    model._terrain_fn = lambda x, y: float("nan")
    assert model._terrain_at(0.0, 0.0) == FIELD_M


def test_inverted_dive_crashes():
    model = _airborne(cfg={"flight": {"rate_hz": 120, "roll_hold": False}})
    ctl = lambda t: ControlInputs(throttle=1.0, afterburner=True, gear_down=False,
                                  roll=1.0 if t < 3 else 0.0, pitch=0.0 if t < 3 else 0.5)
    s = None
    for i in range(60 * 60):
        s = model.step(1 / 60, ctl(i / 60))
        if s.crashed:
            break
    assert s.crashed and model._crash_reason == "terrain_strike"


def test_nose_down_on_ground_keeps_wheels_above_terrain():
    from panda3d.core import Vec3

    from f22sim.attitude import jsbsim_to_pose_quat
    from f22sim.model import PROC_GEAR_MAIN_L, PROC_GEAR_MAIN_R, PROC_GEAR_NOSE, wheel_clearance_deficit_m

    model = _make(terrain=lambda x, y: FIELD_M)
    model.reset(34.9, -117.9, FIELD_M, 58.0, 0.0, True)
    ctl = ControlInputs(pitch=-1.0, throttle=0.3, gear_down=True)
    s = None
    for _ in range(120 * 12):
        s = model.step(1 / 120, ctl)
    assert s is not None and s.on_ground and not s.crashed
    cg = model.cg_height_m
    contacts = (PROC_GEAR_NOSE, PROC_GEAR_MAIN_L, PROC_GEAR_MAIN_R)
    quat = jsbsim_to_pose_quat(s.heading_deg, s.pitch_deg, s.roll_deg)
    root = Vec3(s.x_m, s.y_m, s.z_m) - quat.xform(Vec3(0.0, 0.0, cg))
    root.z += wheel_clearance_deficit_m(
        s.x_m, s.y_m, s.z_m, cg, s.heading_deg, s.pitch_deg, s.roll_deg,
        lambda x, y: FIELD_M, s.gear_pos,
    )
    min_agl = float("inf")
    for wx, wy, wz in contacts:
        w = quat.xform(Vec3(wx, wy, wz))
        min_agl = min(min_agl, root.z + w.z - FIELD_M)
    assert min_agl >= -0.005, (s.pitch_deg, min_agl)


def test_no_false_crash_on_the_ground_or_slow_gear_up_scrape():
    model = _make(terrain=lambda x, y: FIELD_M)
    model.reset(34.9, -117.9, FIELD_M, 58.0, 0.0, True)
    for _ in range(60 * 10):
        s = model.step(1 / 60, ControlInputs(throttle=0.0, brakes=1.0))
    assert not s.crashed and s.on_ground
    model = _airborne(agl_m=60.0)
    for _ in range(60 * 5):
        s = model.step(1 / 60, ControlInputs(throttle=0.4, gear_down=True))
        if s.crashed:
            break
    assert not s.crashed or model._crash_reason != "terrain_strike" or s.ias_kts > 150.0
