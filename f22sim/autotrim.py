"""F-22 style fly-by-wire 1-G pitch autotrim.

With the pitch stick centred the F-22 flight control system holds 1 G of
path-normal load factor, so the jet keeps its flight path as speed, altitude
and Mach change instead of drifting with a fixed trim. This module is the
outer loop of that law and is independent of JSBSim so it can be unit tested:

    e        = n_cmd - n_meas                  (G)
    trim_up += Ki(V) * e * dt                  (integrator, gated)
    trim_up  = I + Kp * e - Kq * q             (pitch-rate damping)

``n_cmd`` is 1 G plus a small bias from the manual trim switch. The output is
a nose-up trim demand (-1..1) that the flight model feeds to the pitch
channel as ``fcs/pitch-trim-cmd-norm`` (sign flipped, since JSBSim's elevator
command is negative for nose-up). Pilot stick input is passed through the
normal command path on top of it, so authority is unchanged; the integrator
simply holds while the stick is deflected and re-captures 1 G after release.
"""
from __future__ import annotations

import dataclasses
import math

CORRECTION_TAU_S = 0.3   # smoothing of the P / rate-damping term when it is gated in or out

AUTOTRIM_DEFAULTS: dict[str, float] = {
    "autotrim_ki": 1.5,               # integrator gain, trim/(G*s) at the reference speed
    "autotrim_kp": 0.40,              # proportional gain, trim/G
    "autotrim_kq": 0.30,              # pitch-rate damping, trim/(rad/s)
    "autotrim_ref_kts": 300.0,        # Ki is scaled by ref/TAS (G per trim falls with speed)
    "autotrim_stick_deadband": 0.05,  # integrator holds above this pilot stick deflection
    "autotrim_stick_release": 0.03,   # ...and resumes only below this (hysteresis, no chatter)
    "autotrim_release_delay_s": 0.8,  # after release the airframe settles on its own first
    "autotrim_release_fade_s": 2.0,   # then the loop fades in over this long
    "autotrim_err_clip_g": 0.5,       # |load-factor error| used by the loop is limited to this
    "autotrim_min_ias_kts": 90.0,     # integrator frozen below this IAS
    "autotrim_full_ias_kts": 130.0,   # full integrator rate at/above this IAS
    "autotrim_trim_min": -0.60,       # anti-windup limits on the nose-up demand
    "autotrim_trim_max": 0.60,
    "autotrim_max_pitch_deg": 80.0,   # near-vertical: integrator may only reduce nose-up trim
    "autotrim_bank_comp": 1.0,        # 1 = command 1/cos(bank) G (capped) instead of a flat 1 G
    "autotrim_bank_max_g": 4.0,       # cap of the bank-compensated command
    "autotrim_ground_bleed_s": 0.5,   # time constant of the on-ground decay to zero
    "autotrim_manual_g_per_trim": 1.0,  # G added to the 1 G command per unit manual trim
}


@dataclasses.dataclass
class AutotrimInputs:
    """Per-step measurements and pilot state fed to :meth:`PitchAutotrim.update`."""

    dt: float
    n_meas: float          # path-normal load factor, G (1.0 in level unaccelerated flight)
    pitch_rate: float      # rad/s, nose-up positive
    stick: float           # pilot stick only (no manual trim), -1..1, +1 = back
    manual_trim: float     # manual trim switch, -1..1, +1 = nose-up
    ias_kts: float
    tas_kts: float
    aoa_deg: float
    aoa_limit_deg: float   # limiter active (integrator frozen) above this AoA
    bank_deg: float = 0.0
    pitch_deg: float = 0.0
    on_ground: bool = False


class PitchAutotrim:
    """PI + rate-damping 1-G command autotrim with freeze/bleed logic."""

    def __init__(self, tune: dict[str, float] | None = None, enabled: bool = True) -> None:
        self.tune = dict(AUTOTRIM_DEFAULTS)
        if tune:
            self.tune.update({k: float(v) for k, v in tune.items() if k in AUTOTRIM_DEFAULTS})
        self.enabled = bool(enabled)
        self.integrator = 0.0
        self._correction = 0.0
        self.output = 0.0
        self.n_error = 0.0
        self.status = "OFF"
        self._stick_active = False
        self._since_release = 1e9

    def reset(self, trim_up: float = 0.0) -> None:
        """Clear controller state; ``trim_up`` seeds the integrator (e.g. a solved trim)."""
        t = self.tune
        self.integrator = max(t["autotrim_trim_min"], min(t["autotrim_trim_max"], trim_up))
        self._correction = 0.0
        self._stick_active = False
        self._since_release = 1e9
        self.output = self.integrator
        self.n_error = 0.0
        self.status = "OFF" if not self.enabled else "HOLD"

    def n_command(self, manual_trim: float, bank_deg: float = 0.0) -> float:
        """Held load factor: 1 G (1/cos(bank), capped, below 90 deg bank; unloaded when inverted).

        A flat 1 G in a steep bank or inverted points lift at the ground and pulls the jet
        into a dive, so the command is faded to 0 G between 90 and 120 deg of bank.
        """
        t = self.tune
        n = 1.0
        if t["autotrim_bank_comp"] > 0.0:
            bank = abs(math.degrees(math.atan2(math.sin(math.radians(bank_deg)), math.cos(math.radians(bank_deg)))))
            cap = max(1.0, t["autotrim_bank_max_g"])
            if bank < 90.0:
                n = min(cap, 1.0 / max(1e-3, math.cos(math.radians(bank))))
            n *= max(0.0, min(1.0, (120.0 - bank) / 30.0)) if bank > 90.0 else 1.0
        return n + t["autotrim_manual_g_per_trim"] * max(-1.0, min(1.0, manual_trim))

    def update(self, u: AutotrimInputs) -> float:
        """Advance one step and return the nose-up trim demand."""
        t = self.tune
        lo, hi = t["autotrim_trim_min"], t["autotrim_trim_max"]
        values = (u.dt, u.n_meas, u.pitch_rate, u.stick, u.ias_kts, u.tas_kts, u.aoa_deg)
        if not self.enabled or not all(math.isfinite(v) for v in values) or u.dt <= 0.0:
            self.status = "OFF" if not self.enabled else self.status
            return self.output

        if u.on_ground:
            decay = math.exp(-u.dt / max(1e-3, t["autotrim_ground_bleed_s"]))
            self.integrator *= decay
            self._correction *= decay
            self.output = self.integrator
            self.n_error = 0.0
            self.status = "GND"
            return self.output

        clip = t["autotrim_err_clip_g"]
        self.n_error = max(-clip, min(clip, self.n_command(u.manual_trim, u.bank_deg) - u.n_meas))
        speed_authority = self._speed_authority(u.ias_kts)

        # Schmitt trigger on the stick, then a delay + fade so the loop never resumes with the
        # load-factor error of the pilot's own, still decaying, manoeuvre.
        if abs(u.stick) > t["autotrim_stick_deadband"]:
            self._stick_active = True
        elif abs(u.stick) < t["autotrim_stick_release"]:
            self._stick_active = False
        if self._stick_active:
            self._since_release = 0.0
        else:
            self._since_release += u.dt
        fade = max(0.0, min(1.0, (self._since_release - t["autotrim_release_delay_s"])
                            / max(1e-3, t["autotrim_release_fade_s"])))
        authority = speed_authority * fade

        reason = ""
        if self._stick_active:
            reason = "STICK"
        elif speed_authority <= 0.0:
            reason = "LOW"
        elif fade <= 0.0:
            reason = "HOLD"
        elif u.aoa_deg > u.aoa_limit_deg:
            reason = "AOA"
        elif abs(u.pitch_deg) > t["autotrim_max_pitch_deg"]:
            reason = "ATT"

        # Frozen by the AoA limiter or attitude: still allow *less* nose-up trim so the held
        # value can never over-pull as dynamic pressure rises; only adding pull is blocked.
        reduce_only = reason in ("AOA", "ATT")
        if not reason or reduce_only:
            ref = max(50.0, t["autotrim_ref_kts"])
            rate = t["autotrim_ki"] * ref / max(ref * 0.5, u.tas_kts) * authority
            step = rate * self.n_error * u.dt
            if reduce_only and step > 0.0:
                step = 0.0
            saturated_high = self.integrator >= hi and step > 0.0
            saturated_low = self.integrator <= lo and step < 0.0
            if not (saturated_high or saturated_low):
                self.integrator = max(lo, min(hi, self.integrator + step))
            self.status = reason or ("ON" if fade >= 1.0 else "HOLD")
        else:
            self.status = reason

        target = 0.0
        if not reason or reduce_only:
            target = t["autotrim_kp"] * self.n_error * authority - t["autotrim_kq"] * u.pitch_rate
            if reduce_only:
                target = min(0.0, target)
        self._correction += (target - self._correction) * (1.0 - math.exp(-u.dt / CORRECTION_TAU_S))
        self.output = max(lo, min(hi, self.integrator + self._correction))
        return self.output

    def _speed_authority(self, ias_kts: float) -> float:
        t = self.tune
        lo, hi = t["autotrim_min_ias_kts"], max(t["autotrim_min_ias_kts"] + 1.0, t["autotrim_full_ias_kts"])
        return max(0.0, min(1.0, (ias_kts - lo) / (hi - lo)))
