"""Pitch thrust vectoring on the JSBSim F-16 FDM: nozzle follows stick, adds a real pitch moment."""
from __future__ import annotations

import math

import pytest

from f22sim import animation
from f22sim.flight import MAX_NOZZLE_DEG
from f22sim.types import ControlInputs
from tests.test_flight import ORIGIN, _make

NO_TVC = {"flight": {"rate_hz": 120, "tvc_max_deg": 0.0}}


def _airborne(cfg=None, speed=250.0):
    model = _make(terrain=lambda x, y: 0.0, cfg=cfg)
    model.reset(*ORIGIN, 3000.0, 90.0, speed, False)
    return model


def _ctl(model, pitch, ab=False):
    if ab:
        return ControlInputs(pitch=pitch, throttle=1.0, afterburner=True, gear_down=False)
    return ControlInputs(pitch=pitch, throttle=min(1.0, model.trim_throttle / 0.5),
                         afterburner=model.trim_throttle > 0.5, gear_down=False)


def _engine_angle_deg(model) -> float:
    return math.degrees(model._fdm["propulsion/engine/pitch-angle-rad"])


def test_drawn_travel_matches_animation():
    assert MAX_NOZZLE_DEG == animation.MAX_NOZZLE_DEG


def test_full_back_stick_deflects_nozzle_20_deg_nose_up_moment():
    model = _airborne()
    ctl = _ctl(model, 1.0, ab=True)
    state = None
    for _ in range(33):
        state = model.step(1 / 60, ctl)
    assert state.nozzle_pitch > 0.9
    # JSBSim: positive engine pitch angle is nose-down, so nose-up nozzle is negative.
    assert _engine_angle_deg(model) == pytest.approx(-state.nozzle_pitch * 20.0, abs=0.5)
    assert _engine_angle_deg(model) < -18.0
    assert model._fdm["moments/m-prop-lbsft"] > 50_000.0


def test_full_forward_stick_deflects_nozzle_nose_down():
    model = _airborne()
    ctl = _ctl(model, -1.0, ab=True)
    for _ in range(60):
        state = model.step(1 / 60, ctl)
    assert state.nozzle_pitch < -0.5
    assert model._fdm["moments/m-prop-lbsft"] < -20_000.0


def test_nozzle_moment_adds_pitch_authority():
    on, off = _airborne(), _airborne(NO_TVC)
    for model in (on, off):
        ctl = _ctl(model, 1.0, ab=True)
        for _ in range(30):
            s = model.step(1 / 60, ctl)
        model._last = s
    assert on._last.nozzle_pitch > 0.9
    assert off._last.nozzle_pitch == 0.0
    assert on._last.pitch_deg > off._last.pitch_deg + 1.0


def test_centered_stick_returns_nozzle_to_zero():
    model = _airborne()
    for _ in range(90):
        model.step(1 / 60, _ctl(model, 1.0, ab=True))
    assert model._last_state.nozzle_pitch > 0.5
    for _ in range(60):
        state = model.step(1 / 60, _ctl(model, 0.0, ab=True))
    assert state.nozzle_pitch == 0.0
    assert _engine_angle_deg(model) == 0.0


def test_nozzle_rate_limited_not_a_spike():
    model = _airborne()
    first = model.step(1 / 60, _ctl(model, 1.0))
    assert 0.0 < first.nozzle_pitch <= 40.0 / MAX_NOZZLE_DEG / 60 * 1.5


def test_state_nozzle_equals_real_nozzle_through_sustained_pull():
    model = _airborne()
    peak_late = 0.0
    for i in range(300):
        s = model.step(1 / 60, _ctl(model, 1.0))
        real = -_engine_angle_deg(model) / MAX_NOZZLE_DEG
        assert s.nozzle_pitch == pytest.approx(real, abs=0.02)
        if i > 90:
            peak_late = max(peak_late, s.nozzle_pitch)
    assert peak_late > 0.3   # still deployed after the elevator spike is over


def test_moderate_stick_and_hands_off_leave_nozzle_alone():
    model = _airborne()
    for stick in (0.0, 0.3, -0.3):
        for _ in range(120):
            s = model.step(1 / 60, _ctl(model, stick))
        assert s.nozzle_pitch == 0.0
        assert _engine_angle_deg(model) == 0.0


def test_reset_clears_nozzle():
    model = _airborne()
    for _ in range(60):
        model.step(1 / 60, _ctl(model, 1.0))
    s = model.reset(*ORIGIN, 3000.0, 90.0, 250.0, False)
    assert s.nozzle_pitch == 0.0
    assert _engine_angle_deg(model) == 0.0


def test_nozzle_stays_centered_on_ground():
    model = _make(terrain=lambda x, y: 600.0)
    model.reset(*ORIGIN, 600.0, 90.0, 0.0, True)
    for stick in (1.0, -1.0):
        for _ in range(120):
            s = model.step(1 / 60, ControlInputs(pitch=stick, throttle=0.0))
        assert s.on_ground
        assert s.nozzle_pitch == 0.0
        assert _engine_angle_deg(model) == 0.0


def test_nozzle_fades_out_at_high_speed_so_g_limit_is_untouched():
    model = _airborne(speed=650.0)
    ctl = ControlInputs(pitch=1.0, throttle=1.0, afterburner=True, gear_down=False)
    for _ in range(60 * 3):
        s = model.step(1 / 60, ctl)
        assert s.nozzle_pitch == 0.0
    assert not s.crashed


def test_g_fade_zeroes_nozzle_when_g_is_past_fade_end():
    cfg = {"flight": {"rate_hz": 120, "tvc_g_fade_start_g": 0.2, "tvc_g_fade_end_g": 0.5}}
    model = _airborne(cfg)
    for _ in range(60):
        s = model.step(1 / 60, _ctl(model, 1.0))
    assert s.nozzle_pitch == 0.0
