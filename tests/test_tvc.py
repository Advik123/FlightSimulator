"""Pitch thrust vectoring on the default JSBSim ``f16`` model (sim-driven nozzle)."""
from __future__ import annotations

import math

import pytest

from f22sim.types import ControlInputs
from tests.test_flight import ORIGIN, _make


def _airborne(kts=200.0, alt_ft=20_000.0, tvc=True):
    model = _make(terrain=lambda x, y: 0.0, cfg={"flight": {"rate_hz": 120, "tvc": tvc}})
    model.reset(*ORIGIN, alt_ft * 0.3048, 90.0, kts, False)
    return model


def _ctl(pitch=0.0, **kw):
    return ControlInputs(throttle=1.0, gear_down=False, pitch=pitch, **kw)


def _run(model, seconds, ctl):
    s = None
    for _ in range(int(seconds * 60)):
        s = model.step(1 / 60, ctl)
    return s


def test_tvc_active_on_f16_by_default():
    model = _airborne()
    assert model.model_name_used == "f16"
    assert model.tvc_enabled


def test_nozzle_deflection_gives_nose_up_pitch_moment():
    """Same stick, same speed: the nozzle adds pitch rate on top of the stabilators."""
    rates = {}
    for tvc in (False, True):
        model = _airborne(tvc=tvc)
        _run(model, 0.5, _ctl(pitch=1.0, aoa_limit_off=True))
        rates[tvc] = math.degrees(model._get("velocities/q-aero-rad_sec"))
    assert rates[True] > rates[False] + 3.0


def test_nozzle_follows_stick_sign():
    up = _airborne()
    _run(up, 0.5, _ctl(pitch=1.0))
    assert up.step(1 / 60, _ctl(pitch=1.0)).nozzle_pitch > 0.3
    down = _airborne()
    _run(down, 0.5, _ctl(pitch=-1.0))
    s = down.step(1 / 60, _ctl(pitch=-1.0))
    assert s.nozzle_pitch < -0.3
    assert down._get("propulsion/engine/pitch-angle-rad") > 0.0


def test_centered_stick_returns_nozzle_to_zero():
    model = _airborne()
    _run(model, 0.7, _ctl(pitch=1.0, aoa_limit_off=True))
    assert model.step(1 / 60, _ctl(pitch=1.0, aoa_limit_off=True)).nozzle_pitch > 0.3
    s = _run(model, 1.5, _ctl(pitch=0.0))
    assert s.nozzle_pitch == pytest.approx(0.0, abs=1e-6)
    assert model._get("propulsion/engine/pitch-angle-rad") == pytest.approx(0.0, abs=1e-6)


def test_nozzle_rate_limited():
    model = _airborne()
    s = model.step(1 / 60, _ctl(pitch=1.0))
    step = 60.0 / 60.0 / 20.0
    assert 0.0 < s.nozzle_pitch <= step + 1e-9


def test_nozzle_authority_fades_at_high_speed():
    model = _airborne(kts=620.0, alt_ft=10_000.0)
    s = _run(model, 0.5, _ctl(pitch=0.3))
    assert abs(s.nozzle_pitch) < 0.05


def test_nozzle_locked_with_gear_down_and_on_ground():
    model = _airborne(kts=160.0, alt_ft=3_000.0)
    s = _run(model, 0.5, ControlInputs(throttle=1.0, gear_down=True, pitch=1.0))
    assert s.nozzle_pitch == 0.0
    ground = _make()
    ground.reset(*ORIGIN, 600.0, 90.0, 0.0, True)
    s = _run(ground, 0.5, ControlInputs(throttle=1.0, gear_down=True, pitch=1.0))
    assert s.nozzle_pitch == 0.0


def test_nozzle_follows_shaped_command_with_limiter_on():
    """With AoA limiter on, TVC never drives AoA past the sim cap."""
    model = _airborne(kts=200.0)
    peak = 0.0
    for _ in range(4 * 60):
        peak = max(peak, model.step(1 / 60, _ctl(pitch=1.0)).aoa_deg)
    assert peak < 25.0


def test_tvc_off_keeps_visual_nozzle_fallback():
    model = _airborne(tvc=False)
    s = _run(model, 0.5, _ctl(pitch=1.0))
    assert not model.tvc_enabled
    assert model._get("propulsion/engine/pitch-angle-rad") == 0.0
    assert s.nozzle_pitch != 0.0
