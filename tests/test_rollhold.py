"""Unit tests for the FBW bank-attitude hold (no JSBSim)."""
from __future__ import annotations

import math

from f22sim.rollhold import RollHold, RollHoldInputs


def _u(**kw) -> RollHoldInputs:
    base = dict(stick=0.0, bank_deg=0.0, roll_rate_dps=0.0, ias_kts=300.0, pitch_deg=5.0, on_ground=False)
    base.update(kw)
    return RollHoldInputs(**base)


def test_levels_wings_when_released_below_threshold():
    rh = RollHold()
    cmd = rh.update(_u(bank_deg=4.0))
    assert cmd < 0.0 and rh.status == "LVL"
    cmd = rh.update(_u(bank_deg=-4.0))
    assert cmd > 0.0


def test_holds_captured_bank_above_threshold():
    rh = RollHold()
    assert rh.update(_u(bank_deg=40.0)) == 0.0 and rh.status == "HOLD"
    assert rh.update(_u(bank_deg=44.0)) < 0.0      # drifted steeper -> roll back toward 40
    assert rh.update(_u(bank_deg=36.0)) > 0.0
    assert math.isclose(math.degrees(rh.ref_rad), 40.0, abs_tol=1e-6)


def test_captures_bank_predicted_from_roll_rate_on_release():
    rh = RollHold()
    rh.update(_u(bank_deg=20.0, roll_rate_dps=30.0))
    assert math.degrees(rh.ref_rad) > 25.0


def test_stick_disengages_and_recaptures():
    rh = RollHold()
    rh.update(_u(bank_deg=40.0))
    assert rh.update(_u(stick=0.5, bank_deg=60.0)) == 0.0 and rh.status == "STICK"
    assert rh.ref_rad is None
    rh.update(_u(bank_deg=70.0))
    assert math.isclose(math.degrees(rh.ref_rad), 70.0, abs_tol=1e-6)


def test_rate_limit_inverted_wrap_and_inactive_conditions():
    rh = RollHold()
    rh.update(_u(bank_deg=179.0))
    cmd = rh.update(_u(bank_deg=-179.0))              # wraps through 180, tiny error
    assert abs(cmd) < math.radians(5.0)
    rh.reset()
    rh.update(_u(bank_deg=5.0))
    rh.ref_rad = math.radians(120.0)
    assert abs(rh.update(_u(bank_deg=0.0))) <= math.radians(rh.tune["rollhold_max_rate_deg"]) + 1e-9
    for kw in (dict(on_ground=True), dict(ias_kts=60.0), dict(pitch_deg=85.0)):
        assert RollHold().update(_u(bank_deg=30.0, **kw)) == 0.0


def test_disabled_and_bad_inputs():
    rh = RollHold(enabled=False)
    assert rh.update(_u(bank_deg=30.0)) == 0.0 and rh.status == "OFF"
    rh.enabled = True
    assert rh.update(_u(bank_deg=float("nan"))) == 0.0
