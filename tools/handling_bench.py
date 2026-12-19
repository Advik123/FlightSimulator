"""Headless handling benchmark: roll/pitch response and sustained-turn G.

Usage: python tools/handling_bench.py [--cfg key=val ...] [--section roll|pitch|turn|all]
Flight/input overrides are applied on top of config defaults, e.g.
``--cfg flight.g_limit_soft_g=6.5 --cfg input.keyboard_max_deflection=0.6``.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from f22sim.flight import FlightModel  # noqa: E402
from f22sim.input import DEFAULTS as INPUT_DEFAULTS, InputManager  # noqa: E402
from f22sim.types import ControlInputs  # noqa: E402

ORIGIN = (36.2364, -115.0343)
DT = 1 / 60


class _Frame:
    def to_local(self, lat, lon):
        return ((lon - ORIGIN[1]) * 111320.0 * math.cos(math.radians(ORIGIN[0])), (lat - ORIGIN[0]) * 111320.0)

    def to_latlon(self, x, y):
        return ORIGIN[0] + y / 111320.0, ORIGIN[1] + x / (111320.0 * math.cos(math.radians(ORIGIN[0])))


def make(cfg, kts, alt_m=3000.0):
    m = FlightModel({"flight": dict(cfg.get("flight", {}), rate_hz=120)}, _Frame(), lambda x, y: 600.0)
    m.reset(*ORIGIN, alt_m, 90.0, kts, False)
    ctl = ControlInputs(throttle=m.trim_throttle, gear_down=False)
    for _ in range(int(3 / DT)):
        m.step(DT, ctl)
    return m


class Keyboard:
    """Keyboard shaping for one held key, via the real InputManager._keyboard_axis."""

    def __init__(self, cfg_in, axis):
        t = dict(INPUT_DEFAULTS)
        t.update(cfg_in)
        self.t, self.axis = t, axis
        self.raw, self.hold = 0.0, 0.0

    def step(self, target, dt):
        t = self.t
        self.raw, out, self.hold = InputManager._keyboard_axis(
            None, self.raw, target, t[f"{self.axis}_attack_rate"], t[f"{self.axis}_return_rate"],
            self.hold, dt, t["keyboard_expo"], min(1.0, max(0.2, t["keyboard_max_deflection"])),
            max(0.5, t["keyboard_full_deflection_hold_s"]))
        return out


def roll_test(cfg, kts, mode):
    m = make(cfg, kts)
    kb = Keyboard(cfg.get("input", {}), "roll")
    peak, t30, t60, t90, tt = 0.0, None, None, None, 0.0
    ctl = ControlInputs(throttle=m.trim_throttle, gear_down=False)
    s = None
    for i in range(int(4 / DT)):
        tt = i * DT
        ctl.roll = 1.0 if mode == "stick" else kb.step(1.0, DT)
        s = m.step(DT, ctl)
        p = math.degrees(m._get("velocities/p-aero-rad_sec"))
        peak = max(peak, p)
        if t30 is None and p >= 30: t30 = tt
        if t60 is None and p >= 60: t60 = tt
        if t90 is None and s.roll_deg >= 90: t90 = tt
    return dict(peak=peak, t30=t30, t60=t60, t90bank=t90)


def pitch_test(cfg, kts, mode):
    m = make(cfg, kts)
    kb = Keyboard(cfg.get("input", {}), "pitch")
    ctl = ControlInputs(throttle=m.trim_throttle, gear_down=False)
    peak_q, tq5, tg2, peak_g = 0.0, None, None, 1.0
    for i in range(int(3 / DT)):
        tt = i * DT
        ctl.pitch = 0.5 if mode == "stick" else kb.step(1.0, DT)
        m.step(DT, ctl)
        q = math.degrees(m._get("velocities/q-aero-rad_sec"))
        g = m._get("accelerations/Nz")
        peak_q = max(peak_q, q)
        peak_g = max(peak_g, g)
        if tq5 is None and q >= 5: tq5 = tt
        if tg2 is None and g >= 2: tg2 = tt
    return dict(peak_q=peak_q, t_q5=tq5, t_2g=tg2, peak_g=peak_g)


def turn_test(cfg, kts, defl, secs=25.0, bank=70.0):
    m = make(cfg, kts)
    ctl = ControlInputs(throttle=1.0, afterburner=True, gear_down=False)
    gs, ts, speeds = [], [], []
    rolling = True
    for i in range(int(secs / DT)):
        tt = i * DT
        s = m.step(DT, ctl)
        if rolling:
            ctl.roll = 1.0 if s.roll_deg < bank - 8 else 0.0
            if s.roll_deg >= bank - 8:
                rolling = False
            ctl.pitch = 0.0
        else:
            ctl.roll = max(-1.0, min(1.0, (bank - s.roll_deg) * 0.05))
            ctl.pitch = defl
        gs.append(m._get("accelerations/Nz")); ts.append(tt); speeds.append(s.ias_kts)
        if s.alt_agl_m < 300:
            break
    pull = [(t, g, v) for t, g, v in zip(ts, gs, speeds) if t > 2.0]
    n = int(1.0 / DT)
    # sustained = best 1-s mean over the pull
    best = max((sum(g for _, g, _ in pull[j:j + n]) / n, j) for j in range(0, max(1, len(pull) - n), 6)) if len(pull) > n else (0, 0)
    peak = max(g for _, g, _ in pull)
    trace = [(round(t, 1), round(g, 1), round(v)) for t, g, v in pull[::int(2 / DT)]]
    return dict(peak=peak, sustained_1s=best[0], t_end=ts[-1], speed_end=speeds[-1], trace=trace)


def apply_overrides(items):
    cfg = {"flight": {}, "input": {}}
    for it in items:
        k, v = it.split("=")
        sec, key = k.split(".")
        cfg[sec][key] = float(v)
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", action="append", default=[])
    ap.add_argument("--section", default="all")
    ap.add_argument("--defl", type=float, default=None, help="stick deflection for turn test")
    a = ap.parse_args()
    cfg = apply_overrides(a.cfg)
    t = dict(INPUT_DEFAULTS); t.update(cfg["input"])
    kb_cap = t["keyboard_max_deflection"]
    kb_peak = 1.0
    print("cfg", cfg)
    if a.section in ("roll", "all"):
        for kts in (300, 450, 600):
            for mode in ("stick", "key"):
                print("ROLL", kts, mode, {k: (round(v, 2) if v is not None else None) for k, v in roll_test(cfg, kts, mode).items()})
    if a.section in ("pitch", "all"):
        for kts in (300, 450, 600):
            for mode in ("stick", "key"):
                print("PITCH", kts, mode, {k: (round(v, 2) if v is not None else None) for k, v in pitch_test(cfg, kts, mode).items()})
    if a.section in ("turn", "all"):
        for kts in (300, 450, 600):
            for defl in ([a.defl] if a.defl else [1.0, kb_cap]):
                r = turn_test(cfg, kts, defl)
                print("TURN", kts, "defl", defl, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items() if k != "trace"})
                print("   trace(t,G,kias):", r["trace"])


if __name__ == "__main__":
    main()
