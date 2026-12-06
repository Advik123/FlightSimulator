"""Headless JSBSim: hands-off 1-G hold across the envelope, toggle, stick authority and reset."""
from __future__ import annotations

import math

import pytest

from f22sim.types import ControlInputs
from tests.test_flight import _make

M_TO_FT = 1 / 0.3048
LAT, LON = 36.2, -115.0


def _cas_kts(mach: float, alt_ft: float) -> float:
    """Calibrated airspeed (kt) for a Mach number in the standard atmosphere."""
    h = alt_ft * 0.3048
    if h < 11000.0:
        p = 101325.0 * ((288.15 - 0.0065 * h) / 288.15) ** 5.2559
    else:
        p = 22632.0 * math.exp(-9.80665 * (h - 11000.0) / (287.05 * 216.65))
    qc = p * ((1 + 0.2 * mach**2) ** 3.5 - 1)
    return 340.294 * math.sqrt(5 * ((qc / 101325.0 + 1) ** (2 / 7) - 1)) / 0.514444


def _flight(autotrim: bool, cas_kts: float, alt_ft: float):
    model = _make(terrain=lambda x, y: 0.0,
                  cfg={"flight": {"rate_hz": 120, "autotrim": autotrim}})
    model.reset(LAT, LON, alt_ft * 0.3048, 90.0, cas_kts, False)
    cmd = model._trim_throttle
    ctl = ControlInputs(throttle=min(1.0, cmd / 0.5), afterburner=cmd > 0.5, gear_down=False)
    return model, ctl


def _hands_off(autotrim: bool, cas_kts: float, alt_ft: float, seconds: float = 30.0,
               throttle_scale: float = 1.0) -> dict:
    model, ctl = _flight(autotrim, cas_kts, alt_ft)
    if throttle_scale != 1.0:
        cmd = min(1.0, model._trim_throttle * throttle_scale)
        ctl = ControlInputs(throttle=min(1.0, cmd / 0.5), afterburner=cmd > 0.5, gear_down=False)
    alt0 = None
    max_dalt = max_vs = 0.0
    s = None
    for _ in range(int(seconds * 60)):
        s = model.step(1 / 60, ctl)
        alt = s.alt_msl_m * M_TO_FT
        alt0 = alt if alt0 is None else alt0
        max_dalt = max(max_dalt, abs(alt - alt0))
        max_vs = max(max_vs, abs(s.vs_fpm))
        assert not s.crashed
    return {"max_dalt_ft": max_dalt, "max_vs_fpm": max_vs, "mach": s.mach, "model": model}


CONDITIONS = [
    ("300 kt @ 10k ft", 300.0, 10_000.0),
    ("Mach 0.9 @ 30k ft", _cas_kts(0.9, 30_000.0), 30_000.0),
    ("Mach 1.5 @ 45k ft", _cas_kts(1.5, 45_000.0), 45_000.0),
]


@pytest.mark.parametrize("name,cas,alt", CONDITIONS, ids=[c[0] for c in CONDITIONS])
def test_hands_off_holds_level_flight(name, cas, alt):
    r = _hands_off(True, cas, alt)
    assert r["max_dalt_ft"] < 60.0, (name, r["max_dalt_ft"])
    assert r["max_vs_fpm"] < 150.0, (name, r["max_vs_fpm"])


@pytest.mark.parametrize("name,cas,alt", CONDITIONS, ids=[c[0] for c in CONDITIONS])
@pytest.mark.parametrize("scale", [0.7, 1.3])
def test_autotrim_holds_flight_path_through_speed_change(name, cas, alt, scale):
    """Throttle step -> speed (and Mach) change: the fixed JSBSim trim lets the nose drift."""
    on = _hands_off(True, cas, alt, throttle_scale=scale)
    off = _hands_off(False, cas, alt, throttle_scale=scale)
    assert on["max_dalt_ft"] < 100.0, (name, scale, on["max_dalt_ft"])
    assert on["max_dalt_ft"] < 0.25 * off["max_dalt_ft"], (name, scale, on, off)


def test_stick_keeps_authority_and_one_g_is_recaptured():
    model, ctl = _flight(True, 350.0, 15_000.0)
    pull = ControlInputs(throttle=ctl.throttle, gear_down=False, pitch=0.4)
    peak = 0.0
    for _ in range(3 * 60):
        s = model.step(1 / 60, pull)
        peak = max(peak, s.g_load)
    assert peak > 2.0 and model.autotrim_status == "STICK"
    push = ControlInputs(throttle=ctl.throttle, gear_down=False, pitch=-0.3)
    low = 9.0
    for _ in range(2 * 60):
        low = min(low, model.step(1 / 60, push).g_load)
    assert low < 0.6
    for _ in range(int(25 * 60)):
        s = model.step(1 / 60, ctl)
    assert model.autotrim_status == "ON"
    assert abs(s.g_load - 1.0) < 0.1


def test_toggle_via_controls_and_manual_trim_bias():
    model, ctl = _flight(True, 350.0, 15_000.0)
    off = ControlInputs(throttle=ctl.throttle, gear_down=False, autotrim=False)
    model.step(1 / 60, off)
    assert not model.autotrim_enabled and model.autotrim_status == "OFF"
    assert model._fdm["fcs/pitch-trim-cmd-norm"] == model._native_pitch_trim
    on = ControlInputs(throttle=ctl.throttle, gear_down=False, autotrim=True)
    model.step(1 / 60, on)
    assert model.autotrim_enabled
    biased = ControlInputs(throttle=ctl.throttle, gear_down=False, autotrim=True,
                           pitch=0.5, pitch_trim=0.5)
    for _ in range(20 * 60):
        s = model.step(1 / 60, biased)
    assert model.autotrim_status == "ON"
    assert 1.2 < s.g_load < 1.8, s.g_load


def test_config_default_off_and_reset_restores_it():
    model = _make(terrain=lambda x, y: 0.0, cfg={"flight": {"rate_hz": 120, "autotrim": False}})
    model.reset(LAT, LON, 4500.0, 90.0, 300.0, False)
    assert not model.autotrim_enabled
    model._autotrim.enabled = True
    model.reset(LAT, LON, 4500.0, 90.0, 300.0, False)
    assert not model.autotrim_enabled


def test_reset_clears_autotrim_state_and_seeds_solved_trim():
    model, ctl = _flight(True, 300.0, 10_000.0)
    for _ in range(5 * 60):
        model.step(1 / 60, ControlInputs(throttle=0.3, gear_down=False))
    assert abs(model.autotrim_demand) > 0.0
    model.reset(LAT, LON, 20_000.0 * 0.3048, 90.0, 400.0, False)
    solved = -model._fdm["fcs/pitch-trim-cmd-norm"]
    assert model._autotrim.integrator == pytest.approx(solved)
    assert model._autotrim.n_error == 0.0 and model._autotrim.status == "HOLD"
    model.reset(LAT, LON, 600.0, 58.0, 0.0, True)
    assert model._autotrim.integrator == 0.0 and model.autotrim_demand == 0.0


def test_ground_roll_and_takeoff_do_not_wind_up():
    model = _make(terrain=lambda x, y: 600.0)
    model.reset(LAT, LON, 600.0, 58.0, 0.0, True)
    s = None
    for i in range(60 * 70):
        pitch = 0.3 if (s is not None and s.ias_kts > 150.0 and s.alt_agl_m < 300.0) else 0.0
        s = model.step(1 / 60, ControlInputs(throttle=1.0, afterburner=True, gear_down=False, pitch=pitch))
        assert not s.crashed
        if s.on_ground:
            assert model.autotrim_status in ("GND", "ON", "LOW", "HOLD", "STICK")
    assert not s.on_ground and s.alt_agl_m > 300.0
