"""Measure pitch-command / stabilator / G oscillation in hard banked turns and roll response.

Usage: python tools/g_limiter_bench.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from f22sim.flight import FlightModel  # noqa: E402
from f22sim.types import ControlInputs  # noqa: E402

ORIGIN = (36.2364, -115.0343)
DT = 1 / 60


class _Frame:
    def __init__(self, lat, lon):
        self.lat, self.lon = lat, lon

    def to_local(self, lat, lon):
        return ((lon - self.lon) * 111320.0 * math.cos(math.radians(self.lat)), (lat - self.lat) * 110540.0)

    def to_geo(self, x, y):
        return (self.lat + y / 110540.0, self.lon + x / (111320.0 * math.cos(math.radians(self.lat))))


def _model():
    return FlightModel({"flight": {"rate_hz": 120}}, _Frame(*ORIGIN), lambda x, y: 0.0)


def _stab(m):
    for p in ("fcs/elevator-pos-deg", "fcs/elevator-pos-rad"):
        v = m._fdm[p]
        if v is not None:
            return math.degrees(v) if p.endswith("rad") else v
    return 0.0


def turn(kts, alt_m, stick=1.0, secs=14.0, window=(6.0, 14.0)):
    m = _model()
    m.reset(*ORIGIN, alt_m, 90.0, kts, False)
    ctl = ControlInputs(throttle=1.0, afterburner=True, gear_down=False)
    for _ in range(180):
        m.step(DT, ctl)
    gs, cmds, stabs = [], [], []
    t = 0.0
    crashed = ""
    for _ in range(int(secs / DT)):
        s = m.step(DT, ctl)
        t += DT
        ctl.roll = 1.0 if s.roll_deg < 62.0 else max(-1.0, min(1.0, (70.0 - s.roll_deg) * 0.05))
        ctl.pitch = stick if s.roll_deg >= 62.0 else 0.0
        if s.crashed:
            crashed = m.crash_reason
            break
        if window[0] <= t <= window[1]:
            gs.append(m._get("accelerations/Nz"))
            cmds.append(m._get("fcs/elevator-cmd-norm"))
            stabs.append(_stab(m))
    if not gs:
        return None
    return dict(kts=kts, alt=alt_m, mach=s.mach if hasattr(s, "mach") else m._get("velocities/mach"),
                g_pp=max(gs) - min(gs), g_peak=max(gs), g_mean=sum(gs) / len(gs),
                cmd_pp=max(cmds) - min(cmds), stab_pp=max(stabs) - min(stabs), crashed=crashed)


def roll_response(kts, alt_m):
    m = _model()
    m.reset(*ORIGIN, alt_m, 90.0, kts, False)
    ctl = ControlInputs(throttle=1.0, afterburner=True, gear_down=False)
    for _ in range(180):
        m.step(DT, ctl)
    ctl.roll = 1.0
    rates = []
    for i in range(60):
        s = m.step(DT, ctl)
        rates.append(math.degrees(m._get("velocities/p-aero-rad_sec")))
    return max(rates), s.roll_deg


if __name__ == "__main__":
    print("kts  alt_m  mach  peakG  meanG  G_p-p  cmd_p-p  stab_p-p(deg)  crash")
    for alt in (300.0, 2200.0):
        for kts in (450, 550, 650, 750, 850):
            r = turn(kts, alt)
            if r:
                print(f"{r['kts']:4d} {r['alt']:6.0f} {r['mach']:5.2f} {r['g_peak']:6.2f} {r['g_mean']:6.2f} "
                      f"{r['g_pp']:6.2f} {r['cmd_pp']:7.2f} {r['stab_pp']:9.1f}       {r['crashed']}")
    print("roll response (max p deg/s, bank after 1 s):")
    for kts in (250, 450, 650, 850):
        print(kts, "%.1f %.1f" % roll_response(kts, 2200.0))
