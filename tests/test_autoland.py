"""Tests for virtual-runway auto-land (unit + JSBSim closed-loop)."""
from __future__ import annotations

import math

import pytest

from f22sim.autoland import AUTOLAND_DEFAULTS, AutoLand, AutoLandInputs
from f22sim.flight import FlightModel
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
    al = AutoLand()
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
    model.reset(*ORIGIN, terrain + agl_m, 90.0, ias_kts, False)
    ctl = ControlInputs(autoland=True, gear_down=True, throttle=model.trim_throttle)
    touch_vs: float | None = None
    touch_ias: float | None = None
    state = model._last_state
    t = 0.0
    while t < timeout_s:
        prev_ground = state.on_ground
        state = model.step(1 / 60, ctl)
        t += 1 / 60
        if not prev_ground and state.on_ground:
            touch_vs = state.vs_fpm
            touch_ias = state.ias_kts
        if model.autoland_status == "LANDED":
            break
        if state.crashed:
            break
    return state, touch_vs, touch_ias, t


@pytest.mark.parametrize("agl,ias", [(300.0, 200.0), (180.0, 240.0)])
def test_closed_loop_autoland_no_crash(agl, ias):
    model = _make(terrain=lambda x, y: 702.0)
    state, touch_vs, touch_ias, elapsed = _run_autoland(model, agl, ias)
    assert not state.crashed, (model.crash_reason, state, elapsed)
    assert state.on_ground
    assert state.gear_pos > 0.5
    assert state.ias_kts < 5.0
    assert model.autoland_status == "LANDED"
    assert touch_vs is not None and touch_ias is not None
    limit = AUTOLAND_DEFAULTS["crash_sink_limit_fpm"] - AUTOLAND_DEFAULTS["touchdown_sink_margin_fpm"]
    assert touch_vs > -limit
    assert touch_ias < 220.0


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