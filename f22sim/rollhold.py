"""F-22 style bank-attitude hold for the fly-by-wire roll channel.

The JSBSim F-16 roll law is a pure roll-*rate* command: nothing holds bank. The airframe
has a divergent spiral mode (e-fold of roughly 10 s at Mach 1.1, where the aileron is
scheduled down to 15 %), so a residual 0.2 deg of bank grows into an uncommanded, steady
roll within a minute. This controller closes the missing attitude loop in the command
path, the way the real FBW does:

* stick centred and |bank| below ``rollhold_level_deg``  -> roll to wings level;
* stick centred with a larger bank                       -> hold that bank;
* stick deflected                                        -> pure rate command as before.

The output is a roll-rate demand (rad/s) that the flight model adds to the stick command;
the stock rate loop supplies the roll-rate damping.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Optional

ROLLHOLD_DEFAULTS: dict[str, float] = {
    "rollhold_gain": 2.5,             # 1/s: demanded roll rate per radian of bank error
    "rollhold_ki": 1.0,               # 1/s^2: integral bank-error trim rate (rad/s per rad*s)
    "rollhold_i_max_deg": 25.0,       # cap of the integral roll-rate bias, deg/s
    "rollhold_max_rate_deg": 30.0,    # cap of the hold / levelling roll rate, deg/s
    "rollhold_level_deg": 6.0,        # below this bank at stick release the jet levels the wings
    "rollhold_stick_deadband": 0.04,
    "rollhold_min_ias_kts": 100.0,    # inactive below this IAS (ground roll, rotation)
    "rollhold_max_pitch_deg": 80.0,   # bank is ill-defined near vertical
    "rollhold_lead_s": 0.0,           # release prediction: bank + p * lead is captured
}


def wrap_pi(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


@dataclasses.dataclass
class RollHoldInputs:
    stick: float            # pilot roll stick -1..1
    bank_deg: float
    roll_rate_dps: float    # deg/s
    ias_kts: float
    pitch_deg: float
    on_ground: bool
    dt: float = 0.0


class RollHold:
    def __init__(self, tune: dict[str, float] | None = None, enabled: bool = True) -> None:
        self.tune = dict(ROLLHOLD_DEFAULTS)
        if tune:
            self.tune.update({k: float(v) for k, v in tune.items() if k in ROLLHOLD_DEFAULTS})
        self.enabled = bool(enabled)
        self.ref_rad: Optional[float] = None
        self._integrator = 0.0
        self.status = "OFF"

    def reset(self) -> None:
        self.ref_rad = None
        self._integrator = 0.0
        self.status = "OFF" if not self.enabled else "STBY"

    def update(self, u: RollHoldInputs) -> float:
        """Return the added roll-rate demand in rad/s (positive = roll right)."""
        t = self.tune
        values = (u.stick, u.bank_deg, u.roll_rate_dps, u.ias_kts, u.pitch_deg)
        if not self.enabled:
            self.status = "OFF"
            self.ref_rad = None
            self._integrator = 0.0
            return 0.0
        if not all(math.isfinite(v) for v in values):
            return 0.0
        if u.on_ground or u.ias_kts < t["rollhold_min_ias_kts"] or abs(u.pitch_deg) > t["rollhold_max_pitch_deg"]:
            self.ref_rad = None
            self._integrator = 0.0
            self.status = "STBY"
            return 0.0
        if abs(u.stick) > t["rollhold_stick_deadband"]:
            self.ref_rad = None
            self._integrator = 0.0
            self.status = "STICK"
            return 0.0

        bank = math.radians(u.bank_deg)
        if self.ref_rad is None:
            predicted = bank + math.radians(u.roll_rate_dps) * t["rollhold_lead_s"]
            if abs(math.degrees(wrap_pi(predicted))) < t["rollhold_level_deg"]:
                self.ref_rad = 0.0
            else:
                self.ref_rad = wrap_pi(predicted)
            self._integrator = 0.0
        err = wrap_pi(self.ref_rad - bank)
        limit = math.radians(t["rollhold_max_rate_deg"])
        i_max = math.radians(t["rollhold_i_max_deg"])
        raw_p = t["rollhold_gain"] * err
        if math.isfinite(u.dt) and u.dt > 0.0:
            step = t["rollhold_ki"] * err * u.dt
            cand = raw_p + self._integrator
            sat_hi = (cand >= limit or self._integrator >= i_max) and step > 0.0
            sat_lo = (cand <= -limit or self._integrator <= -i_max) and step < 0.0
            if not (sat_hi or sat_lo):
                self._integrator = max(-i_max, min(i_max, self._integrator + step))
        self.status = "LVL" if self.ref_rad == 0.0 else "HOLD"
        return max(-limit, min(limit, raw_p + self._integrator))
