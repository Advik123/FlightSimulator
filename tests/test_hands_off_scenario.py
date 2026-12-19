"""Regression for the PR #8 flight test: full-AB takeoff, pull up, gear up, then no pilot input.

Before the roll hold the jet developed a steady right roll (divergent spiral mode), went
inverted, dove and passed through the ground without a crash.
"""
from __future__ import annotations

import math

import pytest

from f22sim.types import ControlInputs
from tests.test_flight import _make

FIELD_M = 702.0          # 2,303 ft, the flat ground / Edwards field elevation
HANDS_OFF_S = 120.0


def _takeoff_and_release(cfg=None):
    model = _make(terrain=lambda x, y: FIELD_M, cfg=cfg)
    model.reset(34.9, -117.9, FIELD_M, 58.0, 0.0, True)
    s = None
    for _ in range(60 * 60):
        pitch = 0.15 if (s is not None and s.ias_kts > 150.0 and s.alt_agl_m < 300.0) else 0.0
        gear = not (s is not None and not s.on_ground and s.alt_agl_m > 30.0)
        s = model.step(1 / 60, ControlInputs(throttle=1.0, afterburner=True, gear_down=gear, pitch=pitch))
        assert not s.crashed
        if not s.on_ground and s.alt_agl_m > 300.0 and s.gear_pos == 0.0:
            break
    assert s.alt_agl_m > 300.0 and s.gear_pos == 0.0, s
    return model, s


def _hands_off(model, seconds=HANDS_OFF_S):
    ctl = ControlInputs(throttle=1.0, afterburner=True, gear_down=False)
    log = []
    for i in range(int(seconds * 60)):
        s = model.step(1 / 60, ctl)
        if i % 30 == 0:
            log.append((i / 60, s))
        if s.crashed:
            break
    return log, s


def test_hands_off_120s_after_takeoff_keeps_wings_level_and_does_not_dive():
    model, s0 = _takeoff_and_release()
    log, last = _hands_off(model)
    assert not last.crashed, model._crash_reason
    assert len(log) >= int(HANDS_OFF_S * 2) - 1
    max_bank = max(abs(s.roll_deg) for _, s in log)
    assert max_bank < 3.0, max_bank
    settled = [s for t, s in log if t > 10.0]
    assert max(s.g_load for s in settled) < 1.6, max(s.g_load for s in settled)
    assert min(s.g_load for s in settled) > 0.0
    assert min(s.vs_fpm for _, s in log) > -6000.0
    assert min(s.alt_msl_m for _, s in log) > FIELD_M + 300.0
    assert all(math.isfinite(s.alt_msl_m) for _, s in log)


def test_without_roll_hold_the_bare_airframe_spirals_away():
    """Documents the root cause: the stock FCS has no bank loop and the spiral mode diverges."""
    model, _ = _takeoff_and_release({"flight": {"rate_hz": 120, "roll_hold": False}})
    log, _ = _hands_off(model, 70.0)
    assert max(abs(s.roll_deg) for _, s in log) > 10.0


def test_roll_hold_toggle_through_controls_and_stick_authority():
    model, s0 = _takeoff_and_release()
    base = dict(throttle=1.0, afterburner=True, gear_down=False)
    for _ in range(5 * 60):
        s = model.step(1 / 60, ControlInputs(roll=0.5, **base))
    assert model.rollhold_status == "STICK" and abs(s.roll_deg) > 20.0
    roll_at_release = s.roll_deg
    for _ in range(5 * 60):
        s = model.step(1 / 60, ControlInputs(**base))
    assert model.rollhold_status == "HOLD"
    drift = abs(abs(s.roll_deg) - abs(roll_at_release))
    assert drift < 5.0, drift
    model.step(1 / 60, ControlInputs(roll_hold=False, **base))
    assert model.rollhold_status == "OFF"
    model.reset(34.9, -117.9, FIELD_M, 58.0, 0.0, True)
    assert model.rollhold_status != "OFF"


@pytest.mark.parametrize("target_bank", [45.0, -45.0, 60.0, -60.0])
def test_hands_off_banked_turn_holds_bank_and_altitude(target_bank):
    """Released from a 45 or 60 deg banked turn, bank stays near release without diving."""
    model = _make(terrain=lambda x, y: FIELD_M)
    alt_m = 5000.0 * 0.3048
    model.reset(34.9, -117.9, alt_m, 58.0, 500.0, False)
    cmd = model._trim_throttle
    base = dict(throttle=min(1.0, cmd / 0.5), afterburner=cmd > 0.5, gear_down=False)
    for _ in range(120):
        model.step(1 / 60, ControlInputs(**base))
    sign = 1.0 if target_bank > 0 else -1.0
    for _ in range(60 * 10):
        s = model.step(1 / 60, ControlInputs(roll=sign * 0.5, **base))
        if sign * s.roll_deg >= abs(target_bank):
            break
    bank_at_release = s.roll_deg
    alt_at_release_ft = s.alt_msl_m / 0.3048
    banks = []
    for _ in range(60 * 35):
        s = model.step(1 / 60, ControlInputs(**base))
        assert not s.crashed, model.crash_reason
        banks.append(s.roll_deg)
    assert model.rollhold_status == "HOLD"
    assert abs(banks[-1] - bank_at_release) < 1.5, (bank_at_release, banks[-1])
    assert max(abs(b) for b in banks) < abs(bank_at_release) + 6.0
    assert abs(s.alt_msl_m / 0.3048 - alt_at_release_ft) < 400.0
    assert abs(s.vs_fpm) < 500.0
