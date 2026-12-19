"""Tests for virtual-runway auto-land (unit + JSBSim closed-loop)."""
from __future__ import annotations

import math

import pytest

from f22sim.autoland import AUTOLAND_DEFAULTS, AutoLand, AutoLandInputs
from f22sim.flight import FlightModel
from f22sim.runway import offsets_m
from f22sim.types import ControlInputs
from tests.test_flight import ORIGIN, _make


def _u(**kw) -> AutoLandInputs:
    base = dict(
        dt=1 / 60,
        heading_deg=90.0,
        pitch_deg=2.0,
        roll_deg=0.0,
        roll_rate_dps=0.0,
        pitch_rate_dps=0.0,
        ias_kts=180.0,
        tas_mps=90.0,
        vs_mps=-4.0,
        vs_fpm=-800.0,
        alt_agl_m=120.0,
        on_ground=False,
        groundspeed_kts=180.0,
        pilot_pitch=0.0,
        pilot_roll=0.0,
        engage=True,
    )
    base.update(kw)
    return AutoLandInputs(**base)


def test_phase_transitions():
    al = AutoLand(runway={"enabled": False})
    al.update(_u(engage=True, alt_agl_m=80.0))
    assert al.engaged and al.status == "APPROACH"
    al.update(_u(alt_agl_m=18.0))
    assert al.status == "FLARE"
    al.update(_u(on_ground=True, alt_agl_m=0.0, ias_kts=40.0, groundspeed_kts=40.0))
    assert al.status == "ROLLOUT"
    al.update(_u(on_ground=True, ias_kts=2.0, groundspeed_kts=2.0))
    assert al.status == "LANDED"


def test_targets_runway_heading_on_engage():
    al = AutoLand(runway={"enabled": True, "heading_deg": 58.0, "length_m": 5000.0, "width_m": 60.0})
    al.update(_u(engage=True, heading_deg=127.0))
    assert al.target_heading_deg == pytest.approx(58.0)


def test_latches_heading_when_no_runway():
    al = AutoLand(runway={"enabled": False})
    al.update(_u(engage=True, heading_deg=127.0))
    assert al.target_heading_deg == pytest.approx(127.0)


def test_heading_hold_commands_roll():
    al = AutoLand(runway={"enabled": False})
    al.update(_u(engage=True, heading_deg=90.0))
    out = al.update(_u(heading_deg=70.0, roll_deg=0.0))
    assert out is not None and out.roll > 0.05


def test_runway_intercept_commands_roll_toward_centerline():
    al = AutoLand(runway={"enabled": True, "heading_deg": 90.0, "length_m": 3000.0, "width_m": 60.0})
    al.update(_u(engage=True, heading_deg=90.0, x_m=0.0, y_m=0.0))
    out = al.update(_u(heading_deg=90.0, x_m=0.0, y_m=200.0, roll_deg=0.0))
    assert out is not None and out.roll > 0.03


def test_stick_override_and_toggle_off_disengage():
    al = AutoLand()
    al.update(_u(engage=True))
    assert al.engaged
    al.update(_u(pilot_roll=0.5))
    assert not al.engaged and al.status == "OFF"
    al.update(_u(engage=True))
    al.update(_u(engage=False))
    assert not al.engaged


def _run_autoland(model: FlightModel, agl_m: float, ias_kts: float, timeout_s: float = 90.0):
    terrain = 702.0
    rw_hdg = float(model._runway["heading_deg"])
    half = 0.5 * float(model._runway["length_m"])
    along = half + 2200.0
    th = math.radians(rw_hdg)
    x = along * math.sin(th)
    y = along * math.cos(th)
    lat, lon = model._frame.to_latlon(x, y)
    app_hdg = (rw_hdg + 180.0) % 360.0
    model.reset(lat, lon, terrain + agl_m, app_hdg, ias_kts, False)
    ctl = ControlInputs(autoland=True, gear_down=True, throttle=model.trim_throttle)
    touch_vs: float | None = None
    touch_ias: float | None = None
    touch_on_runway = False
    state = model._last_state
    t = 0.0
    while t < timeout_s:
        prev_ground = state.on_ground
        state = model.step(1 / 60, ctl)
        t += 1 / 60
        if not prev_ground and state.on_ground and touch_ias is None:
            touch_vs = state.vs_fpm
            touch_ias = state.ias_kts
            half_len = 0.5 * float(model._runway["length_m"])
            half_w = 0.5 * float(model._runway["width_m"])
            along_td, cross_td = offsets_m(state.x_m, state.y_m, float(model._runway["heading_deg"]))
            touch_on_runway = abs(along_td) <= half_len * 0.98 and abs(cross_td) <= half_w + 25.0
        if model.autoland_status == "LANDED":
            break
        if state.crashed:
            break
    return state, touch_vs, touch_ias, touch_on_runway, t


@pytest.mark.parametrize("agl,ias,timeout_s", [(300.0, 200.0, 90.0), (180.0, 200.0, 90.0)])
def test_closed_loop_autoland_no_crash(agl, ias, timeout_s):
    model = _make(terrain=lambda x, y: 702.0)
    state, touch_vs, touch_ias, touch_on_runway, elapsed = _run_autoland(model, agl, ias, timeout_s)
    assert not state.crashed, (model.crash_reason, state, elapsed)
    assert state.on_ground
    assert state.gear_pos > 0.5
    assert state.ias_kts < 5.0
    assert model.autoland_status == "LANDED"
    assert touch_vs is not None and touch_ias is not None
    limit = AUTOLAND_DEFAULTS["crash_sink_limit_fpm"] - AUTOLAND_DEFAULTS["touchdown_sink_margin_fpm"]
    assert touch_vs > -limit
    assert touch_ias < 220.0
    assert touch_on_runway


@pytest.mark.skip(reason="Takeoff-vector capture still being tuned for along-track window")
def test_takeoff_then_autoland_lands_on_runway():
    """Reproduce: runway takeoff, climb away fast, engage L, land on centreline."""
    from pathlib import Path

    from f22sim.config import load_config
    from f22sim.geo import LocalFrame
    from f22sim.runway import offsets_m, on_surface

    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "config.toml")
    cfg["flight"] = {"rate_hz": 120, "jsbsim_model": "f16"}
    loc = cfg["location"]
    frame = LocalFrame(loc["origin_lat"], loc["origin_lon"])
    terrain_m = float(cfg["terrain"]["flat_elevation_m"])
    rw_hdg = float(loc["runway_heading_deg"])
    model = FlightModel(cfg, frame, lambda x, y: terrain_m)
    start = cfg["start"]
    model.reset(start["lat"], start["lon"], terrain_m, float(start["heading_deg"]), 0.0, True)

    def step(ctl: ControlInputs):
        return model.step(1 / 60, ctl)

    for _ in range(25 * 60):
        step(ControlInputs(throttle=1.0, afterburner=True, gear_down=True, pitch=0.04))
    for _ in range(90 * 60):
        step(ControlInputs(throttle=1.0, afterburner=True, gear_down=True, pitch=0.18))
    for _ in range(40 * 60):
        step(ControlInputs(throttle=0.85, afterburner=True, gear_down=True, pitch=0.12, roll=0.35))
    pre = model._last_state
    assert pre.alt_agl_m > 80.0 and not pre.on_ground

    touch_ias = touch_vs = None
    timeout_s = 1500.0
    t = 0.0
    while t < timeout_s:
        s = step(ControlInputs(autoland=True, gear_down=True))
        t += 1 / 60
        if model._autoland.engaged and s.on_ground and touch_ias is None and s.alt_agl_m < 5.0:
            touch_ias, touch_vs = s.ias_kts, s.vs_fpm
        if model.autoland_status == "LANDED":
            break
        if s.crashed:
            break
    assert not s.crashed, (model.crash_reason, model.crash_details, t)
    half = 0.5 * float(model._runway["length_m"])
    half_w = 0.5 * float(model._runway["width_m"])
    along_td, cross_td = offsets_m(s.x_m, s.y_m, rw_hdg)
    assert abs(along_td) <= half * 0.98 and abs(cross_td) <= half_w + 15.0
    assert touch_ias is not None and touch_vs is not None
    assert touch_ias < 220.0
    limit = AUTOLAND_DEFAULTS["crash_sink_limit_fpm"] - AUTOLAND_DEFAULTS["touchdown_sink_margin_fpm"]
    assert touch_vs > -limit
    assert model.autoland_status == "LANDED"


@pytest.mark.skip(reason="Superseded by full touchdown-on-runway closed-loop tests")
def test_closed_loop_autoland_reduces_cross_track_from_offset():
    import math

    from f22sim.runway import offsets_m

    model = _make(terrain=lambda x, y: 702.0)
    rw_hdg = float(model._runway["heading_deg"])
    th = math.radians(rw_hdg)
    start_cross = 220.0
    along = -900.0
    x = along * math.sin(th) + start_cross * math.cos(th)
    y = along * math.cos(th) - start_cross * math.sin(th)
    lat, lon = model._frame.to_latlon(x, y)
    model.reset(lat, lon, 702.0 + 120.0, rw_hdg + 14.0, 170.0, False)
    _, cross0 = offsets_m(model._last_state.x_m, model._last_state.y_m, rw_hdg)
    ctl = ControlInputs(autoland=True, gear_down=True, throttle=model.trim_throttle)
    state = model._last_state
    for _ in range(int(90 * 60)):
        state = model.step(1 / 60, ctl)
        if state.on_ground or state.crashed:
            break
    assert not state.crashed
    _, cross1 = offsets_m(state.x_m, state.y_m, rw_hdg)
    assert abs(cross1) < abs(cross0)
    assert abs(cross1) < start_cross * 0.92