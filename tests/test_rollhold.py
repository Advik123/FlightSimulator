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


def test_captures_exact_bank_on_release_by_default_and_supports_lead():
    rh = RollHold()
    rh.update(_u(bank_deg=45.0, roll_rate_dps=90.0))
    assert math.isclose(math.degrees(rh.ref_rad), 45.0, abs_tol=1e-6)
    rh_lead = RollHold(tune={"rollhold_lead_s": 0.1})
    rh_lead.update(_u(bank_deg=20.0, roll_rate_dps=30.0))
    assert math.isclose(math.degrees(rh_lead.ref_rad), 23.0, abs_tol=1e-6)


def test_integrator_eliminates_steady_state_bank_sag_and_resets():
    rh = RollHold()
    rh.update(_u(bank_deg=45.0, dt=1 / 60))
    # Persistent +3 deg sag (simulating dihedral/sideslip moment demanding negative roll rate)
    cmds = [rh.update(_u(bank_deg=48.0, dt=1 / 60)) for _ in range(180)]
    assert cmds[-1] < cmds[0]                        # integrator builds opposing demand
    # Anti-windup caps the integral bias
    for _ in range(600):
        rh.update(_u(bank_deg=55.0, dt=1 / 60))
    i_max = math.radians(rh.tune["rollhold_i_max_deg"])
    assert abs(rh._integrator) <= i_max + 1e-9
    # Stick deflection clears both target and integrator
    rh.update(_u(stick=0.5, bank_deg=55.0, dt=1 / 60))
    assert rh.ref_rad is None and rh._integrator == 0.0
    # Re-capturing starts with a clean integrator
    rh.update(_u(bank_deg=60.0, dt=1 / 60))
    assert math.isclose(math.degrees(rh.ref_rad), 60.0, abs_tol=1e-6)
    assert rh._integrator == 0.0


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
