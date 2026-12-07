"""Unit tests for the F-22 1-G pitch autotrim controller (no JSBSim)."""
from __future__ import annotations

import math

from f22sim.autotrim import AUTOTRIM_DEFAULTS, AutotrimInputs, PitchAutotrim

DT = 1 / 60


def _inp(n_meas=1.0, **kw) -> AutotrimInputs:
    base = dict(dt=DT, n_meas=n_meas, pitch_rate=0.0, stick=0.0, manual_trim=0.0,
                ias_kts=300.0, tas_kts=300.0, aoa_deg=3.0, aoa_limit_deg=16.0)
    base.update(kw)
    return AutotrimInputs(**base)


class _Plant:
    """Toy path-normal load factor plant: n = 1 + gain * (trim_up - trim_needed)."""

    def __init__(self, needed: float, gain: float = 20.0) -> None:
        self.needed, self.gain = needed, gain

    def n(self, trim_up: float) -> float:
        return 1.0 + self.gain * (trim_up - self.needed)


def _closed_loop(ctl: PitchAutotrim, plant: _Plant, seconds: float, **kw) -> float:
    out = ctl.output
    for _ in range(int(seconds / DT)):
        out = ctl.update(_inp(plant.n(out), **kw))
    return out


def test_integrator_converges_to_one_g():
    ctl = PitchAutotrim()
    ctl.reset(0.0)
    plant = _Plant(needed=0.2)
    out = _closed_loop(ctl, plant, 15.0)
    assert abs(plant.n(out) - 1.0) < 0.01
    assert abs(out - 0.2) < 0.01
    assert ctl.status == "ON"


def test_converges_from_either_side_and_tracks_changing_trim_requirement():
    ctl = PitchAutotrim()
    ctl.reset(0.5)
    plant = _Plant(needed=-0.1)
    assert abs(_closed_loop(ctl, plant, 15.0) + 0.1) < 0.01
    plant.needed = 0.3
    assert abs(_closed_loop(ctl, plant, 15.0) - 0.3) < 0.01


def test_manual_trim_biases_the_held_g():
    ctl = PitchAutotrim()
    ctl.reset(0.0)
    plant = _Plant(needed=0.0)
    out = _closed_loop(ctl, plant, 20.0, manual_trim=0.5)
    assert abs(plant.n(out) - 1.5) < 0.02


def test_anti_windup_limits_and_recovers_quickly():
    t = AUTOTRIM_DEFAULTS
    ctl = PitchAutotrim()
    ctl.reset(0.0)
    for _ in range(int(60 / DT)):
        ctl.update(_inp(0.2))          # needs far more nose-up than the limit allows
    assert ctl.integrator == t["autotrim_trim_max"]
    assert ctl.output <= t["autotrim_trim_max"]
    # Once the error flips sign the integrator must leave the limit immediately.
    ctl.update(_inp(3.0))
    assert ctl.integrator < t["autotrim_trim_max"]
    for _ in range(int(60 / DT)):
        ctl.update(_inp(3.0))
    assert ctl.integrator == t["autotrim_trim_min"]


def test_stick_deflection_freezes_integrator():
    ctl = PitchAutotrim()
    ctl.reset(0.1)
    for _ in range(120):
        ctl.update(_inp(2.0, stick=0.3))
    assert ctl.integrator == 0.1
    assert ctl.status == "STICK"
    # P / damping term is also gated out so it never opposes the pilot.
    assert abs(ctl.output - 0.1) < 0.1 * 0.2 + 0.05


def test_freeze_low_speed_aoa_limiter_and_attitude():
    for kw, status in (
        (dict(ias_kts=70.0), "LOW"),
        (dict(aoa_deg=17.0), "AOA"),
        (dict(pitch_deg=-85.0), "ATT"),
    ):
        ctl = PitchAutotrim()
        ctl.reset(0.05)
        for _ in range(120):
            ctl.update(_inp(0.5, **kw))
        assert ctl.integrator == 0.05, (kw, ctl.integrator)
        assert ctl.status == status


def test_ground_bleeds_to_zero_and_never_integrates():
    ctl = PitchAutotrim()
    ctl.reset(0.4)
    for _ in range(int(5 / DT)):
        ctl.update(_inp(0.2, on_ground=True))
    assert abs(ctl.integrator) < 1e-3 and abs(ctl.output) < 1e-3
    assert ctl.status == "GND"


def test_reset_clears_state_and_seeds_trim():
    ctl = PitchAutotrim()
    ctl.reset(0.0)
    _closed_loop(ctl, _Plant(needed=0.3), 5.0)
    assert ctl.integrator != 0.0
    ctl.reset(-0.11)
    assert ctl.integrator == -0.11 and ctl.output == -0.11 and ctl.n_error == 0.0
    ctl.reset(5.0)
    assert ctl.integrator == AUTOTRIM_DEFAULTS["autotrim_trim_max"]


def test_disabled_holds_output_and_ignores_bad_numbers():
    ctl = PitchAutotrim(enabled=False)
    ctl.reset(0.2)
    assert ctl.update(_inp(0.5)) == 0.2 and ctl.status == "OFF"
    ctl.enabled = True
    ctl.reset(0.2)
    assert ctl.update(_inp(float("nan"))) == 0.2
    assert ctl.update(_inp(1.0, dt=0.0)) == 0.2
    assert math.isfinite(ctl.update(_inp(0.9)))


def test_rate_damping_opposes_pitch_rate():
    ctl = PitchAutotrim()
    ctl.reset(0.0)
    for _ in range(60):
        out = ctl.update(_inp(1.0, pitch_rate=0.2))
    assert out < 0.0


def test_bank_compensated_command_is_sane_when_banked_and_inverted():
    ctl = PitchAutotrim()
    assert ctl.n_command(0.0, 0.0) == 1.0
    assert abs(ctl.n_command(0.0, 60.0) - 2.0) < 1e-6
    assert ctl.n_command(0.0, 80.0) == AUTOTRIM_DEFAULTS["autotrim_bank_max_g"]
    assert 0.0 < ctl.n_command(0.0, 105.0) < 2.0
    assert ctl.n_command(0.0, 150.0) == 0.0
    assert ctl.n_command(0.0, 180.0) == 0.0
    assert ctl.n_command(0.0, -180.0) == 0.0
    assert ctl.n_command(0.0, 540.0) == 0.0


def test_frozen_trim_cannot_overpull_as_dynamic_pressure_rises():
    """AoA/attitude freezes block more nose-up trim but never block removing excess pull."""
    for kw, status in ((dict(aoa_deg=17.0), "AOA"), (dict(pitch_deg=85.0), "ATT")):
        ctl = PitchAutotrim()
        ctl.reset(0.3)
        for _ in range(120):                       # needs more pull: must hold, not wind up
            ctl.update(_inp(0.5, **kw))
        assert ctl.integrator == 0.3 and ctl.status == status
        plant = _Plant(needed=0.0, gain=40.0)      # trim now over-pulls (3x the dynamic pressure)
        out = ctl.output
        peak = 0.0
        for _ in range(int(10 / DT)):
            n = plant.n(out)
            peak = max(peak, n)
            out = ctl.update(_inp(n, tas_kts=900.0, **kw))
        assert plant.n(out) < 1.05, (kw, plant.n(out))
        assert ctl.integrator < 0.3


def test_inverted_command_unloads_instead_of_pulling_toward_the_ground():
    ctl = PitchAutotrim()
    ctl.reset(0.0)
    plant = _Plant(needed=0.0, gain=10.0)
    out = _closed_loop(ctl, plant, 10.0, bank_deg=170.0)
    assert plant.n(out) < 0.2
