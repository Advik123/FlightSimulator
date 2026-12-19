"""Headless speedbrake pitch probe: toggle speedbrake and log pitch/AOA/VS/IAS.

Usage: python tools/sb_probe.py [--kts 400] [--climb] [--ab] [--tag before]
"""
from __future__ import annotations

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from f22sim.flight import FlightModel  # noqa: E402
from f22sim.types import ControlInputs  # noqa: E402

ORIGIN = (36.2364, -115.0343)
DT = 1 / 60


class _Frame:
    def to_local(self, lat, lon):
        return ((lon - ORIGIN[1]) * 111320.0 * math.cos(math.radians(ORIGIN[0])),
                (lat - ORIGIN[0]) * 111320.0)

    def to_latlon(self, x, y):
        return ORIGIN[0] + y / 111320.0, ORIGIN[1] + x / (111320.0 * math.cos(math.radians(ORIGIN[0])))


def run(kts, ab=False, climb=False, sb_events=None, total=26.0):
    m = FlightModel({"flight": {"rate_hz": 120}}, _Frame(), lambda x, y: 600.0)
    m.reset(*ORIGIN, 3000.0, 90.0, kts, False)
    ctl = ControlInputs(throttle=1.0 if ab else m.trim_throttle, afterburner=ab, gear_down=False)
    rows = []
    n = int(total / DT)
    for i in range(n):
        t = i * DT
        if sb_events:
            ctl.speedbrake = 1.0 if any(t_on <= t < t_off for (t_on, t_off) in sb_events) else 0.0
        s = m.step(DT, ctl)
        rows.append((t, s.pitch_deg, s.aoa_deg, s.vs_fpm, s.ias_kts,
                     math.degrees(m._get("flight-path/gamma-rad")),
                     m._autotrim.output, m._autotrim.status))
    return rows


def report(rows, tag, marks):
    print(f"--- {tag} ---")
    for label, t in marks:
        # find row nearest t
        row = min(rows, key=lambda r: abs(r[0] - t))
        print(f"  t={row[0]:5.1f}s {label:10s} pitch={row[1]:+7.2f} aoa={row[2]:+6.2f} "
              f"vs={row[3]:+8.0f} ias={row[4]:6.1f} gamma={row[5]:+6.2f} trim={row[6]:+.3f} st={row[7]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kts", type=float, default=400.0)
    ap.add_argument("--ab", action="store_true")
    ap.add_argument("--climb", action="store_true", help="start with positive gamma by holding pitch")
    ap.add_argument("--tag", default="run")
    a = ap.parse_args()
    rows = run(a.kts, ab=a.ab, sb_events=[(4.0, 12.0), (14.0, 20.0), (24.0, 99.0)])
    marks = [
        ("t=3.9 pre1", 3.9), ("t=5.0", 5.0), ("t=8.0", 8.0), ("t=11.9", 11.9),
        ("t=12.5 ret", 12.5), ("t=13.9 pre2", 13.9), ("t=15.0", 15.0), ("t=19.9", 19.9),
        ("t=20.5 ret", 20.5), ("t=23.9 pre3", 23.9), ("t=24.5", 24.5), ("t=25.9", 25.9),
    ]
    report(rows, a.tag, marks)


if __name__ == "__main__":
    main()