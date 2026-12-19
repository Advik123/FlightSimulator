"""Pull ~2-3 G for 2 s, release the stick: G / flight path must settle cleanly (no bobble)."""
from __future__ import annotations

import pytest

from f22sim.autotrim import AutotrimInputs, PitchAutotrim
from f22sim.types import ControlInputs
from tests.test_autotrim_flight import _cas_kts
from tests.test_flight import _make

PULL_S = 2.0
# Stick values give ~1.3-3 G pulls with the quick pitch authority (speed-independent, see FLIGHT_TUNING.md).
CASES = [
    ("160 kt @ 2k ft", 160.0, 2_000.0, 0.3),
    ("250 kt @ 3k ft", 250.0, 3_000.0, 0.3),
    ("400 kt @ 10k ft", 400.0, 10_000.0, 0.2),
    ("Mach 0.9 @ 30k ft", _cas_kts(0.9, 30_000.0), 30_000.0, 0.28),
    ("Mach 1.5 @ 45k ft", _cas_kts(1.5, 45_000.0), 45_000.0, 0.4),
]


def _pull_and_release(cas, alt, stick, cfg=None, total=12.0):
    model = _make(terrain=lambda x, y: 0.0, cfg=cfg)
    model.reset(36.2, -115.0, alt * 0.3048, 90.0, cas, False)
    cmd = model._trim_throttle
    base = dict(throttle=min(1.0, cmd / 0.5), afterburner=cmd > 0.5, gear_down=False)
    rows, statuses = [], []
    for i in range(int(total * 60)):
        t = i / 60
        s = model.step(1 / 60, ControlInputs(pitch=stick if t < PULL_S else 0.0, **base))
        rows.append((t - PULL_S, s.g_load, model._get("flight-path/gamma-rad") * 57.2958))
        if t >= PULL_S - 0.1:
            statuses.append(model.autotrim_status)
    return rows, statuses


@pytest.mark.parametrize("name,cas,alt,stick", CASES, ids=[c[0] for c in CASES])
def test_release_settles_without_bobble(name, cas, alt, stick):
    rows, statuses = _pull_and_release(cas, alt, stick)
    peak = max(g for t, g, _ in rows if t < 0)
    assert peak > 1.3, (name, peak)
    post = [(t, g, gam) for t, g, gam in rows if t >= 0.3]
    assert min(g for _, g, _ in post) > 0.8, (name, min(g for _, g, _ in post))
    last_out = max((t for t, g, _ in post if abs(g - 1.0) > 0.1), default=0.0)
    assert last_out < 2.0, (name, last_out)
    crossings, prev = 0, None
    for t, g, _ in post:
        if t < 0.5 or abs(g - 1.0) < 0.05:
            continue
        sign = g > 1.0
        if prev is not None and sign != prev:
            crossings += 1
        prev = sign
    assert crossings <= 1, (name, crossings)
    late = [gam for t, _, gam in rows if t > 6.0]
    assert max(late) - min(late) < 0.3, (name, max(late) - min(late))
    seq = [s for i, s in enumerate(statuses) if i == 0 or s != statuses[i - 1]]
    assert seq == ["STICK", "HOLD", "ON"], (name, seq)


def _inp(**kw):
    base = dict(dt=1 / 60, n_meas=1.0, pitch_rate=0.0, stick=0.0, manual_trim=0.0,
                ias_kts=300.0, tas_kts=300.0, aoa_deg=3.0, aoa_limit_deg=16.0)
    base.update(kw)
    return AutotrimInputs(**base)


def test_release_does_not_step_the_trim_and_stick_has_hysteresis():
    ctl = PitchAutotrim()
    ctl.reset(0.1)
    for _ in range(60):
        ctl.update(_inp(stick=0.5, n_meas=2.5))
    before = ctl.output
    out = ctl.update(_inp(stick=0.0, n_meas=2.5))
    assert abs(out - before) < 0.02 and ctl.status == "HOLD"
    for _ in range(int(0.7 / (1 / 60))):
        ctl.update(_inp(n_meas=2.5))
    assert ctl.integrator == 0.1                  # still inside the post-release delay
    # a stick hovering between the release and engage thresholds must not chatter
    ctl2 = PitchAutotrim()
    ctl2.reset(0.0)
    ctl2.update(_inp(stick=0.2))
    seen = set()
    for stick in (0.04, 0.045, 0.04, 0.035, 0.04):
        ctl2.update(_inp(stick=stick))
        seen.add(ctl2.status)
    assert seen == {"STICK"}
    ctl2.update(_inp(stick=0.02))
    assert ctl2.status == "HOLD"


def test_error_clip_limits_loop_authority_after_the_fade():
    ctl = PitchAutotrim()
    ctl.reset(0.0)
    for _ in range(int(4 / (1 / 60))):
        ctl.update(_inp(n_meas=-5.0))
    assert abs(ctl.n_error) <= ctl.tune["autotrim_err_clip_g"] + 1e-9
