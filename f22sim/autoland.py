"""Auto-land toward the configured runway centreline and heading.

Four phases: APPROACH -> FLARE -> ROLLOUT -> LANDED, with ``OFF`` when disengaged.
With a runway strip in config, lateral guidance intercepts the centreline; without one
it falls back to the latched heading at engagement.
"""
from __future__ import annotations

import dataclasses
import math

from f22sim.runway import approach_track_deg, downrange_to_threshold_m, offsets_m

AUTOLAND_DEFAULTS: dict[str, float] = {
    "target_ias_kts": 155.0,
    "speedbrake_ias_kts": 190.0,
    "flare_agl_m": 28.0,
    "idle_agl_m": 6.0,
    "preflare_agl_m": 60.0,
    "preflare_ias_kts": 142.0,
    "landed_ias_kts": 4.0,
    "approach_gamma_deg": -3.0,
    "flare_gamma_final_deg": -0.35,
    "max_sink_fpm": 850.0,
    "crash_sink_limit_fpm": 1500.0,
    "touchdown_sink_margin_fpm": 350.0,
    "flare_sink_top_fpm": 820.0,
    "flare_sink_bottom_fpm": 520.0,
    "flare_pitch_min_deg": 4.0,
    "flare_pitch_max_deg": 11.0,
    "max_bank_deg": 15.0,
    "heading_gain": 0.55,           # deg bank per deg heading error
    "roll_gain": 0.12,              # stick per deg bank error
    "roll_rate_damp": 0.04,         # stick per deg/s roll rate
    "gamma_gain": 0.09,             # pitch stick per deg gamma error
    "pitch_gain": 0.055,            # pitch stick per deg pitch error (flare)
    "flare_low_agl_m": 14.0,
    "flare_pitch_boost": 1.75,
    "flare_gamma_gain": 0.14,
    "pitch_rate_damp": 0.08,
    "throttle_kp": 0.018,
    "throttle_ki": 0.0045,
    "yaw_gain": 0.04,
    "stick_override": 0.35,
    "rollout_brake_start": 0.4,
    "cross_track_yaw_gain": 0.028,   # rudder per metre off centreline on the ground
}

FPM_PER_MPS = 196.850394
KTS_TO_MPS = 0.514444


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _wrap_heading_err(heading_deg: float, target_deg: float) -> float:
    return (target_deg - heading_deg + 180.0) % 360.0 - 180.0


def flight_path_angle_deg(vs_mps: float, tas_mps: float) -> float:
    if tas_mps < 1.0:
        return 0.0
    return math.degrees(math.asin(_clamp(vs_mps / tas_mps, -1.0, 1.0)))


@dataclasses.dataclass
class AutoLandInputs:
    dt: float
    heading_deg: float
    pitch_deg: float
    roll_deg: float
    roll_rate_dps: float
    pitch_rate_dps: float
    ias_kts: float
    tas_mps: float
    vs_mps: float
    vs_fpm: float
    alt_agl_m: float
    on_ground: bool
    groundspeed_kts: float
    pilot_pitch: float
    pilot_roll: float
    engage: bool
    x_m: float = 0.0
    y_m: float = 0.0


@dataclasses.dataclass
class AutoLandOutputs:
    pitch: float
    roll: float
    yaw: float
    throttle: float
    speedbrake: float
    gear_down: bool
    brakes: float
    afterburner: bool = False


class AutoLand:
    def __init__(
        self,
        tune: dict[str, float] | None = None,
        runway: dict[str, float | bool] | None = None,
    ) -> None:
        self.tune = dict(AUTOLAND_DEFAULTS)
        if tune:
            self.tune.update({k: float(v) for k, v in tune.items() if k in AUTOLAND_DEFAULTS})
        self._runway = runway or {"enabled": False}
        self.engaged = False
        self.status = "OFF"
        self.target_heading_deg = 0.0
        self._throttle_i = 0.25
        self._rollout_t = 0.0
        self._runway_capture = True

    def reset(self) -> None:
        self.engaged = False
        self.status = "OFF"
        self.target_heading_deg = 0.0
        self._throttle_i = 0.25
        self._rollout_t = 0.0
        self._runway_capture = True

    def _pilot_override(self, u: AutoLandInputs) -> bool:
        t = self.tune
        return abs(u.pilot_pitch) > t["stick_override"] or abs(u.pilot_roll) > t["stick_override"]

    def _sync_engagement(self, u: AutoLandInputs) -> None:
        want = u.engage and not self._pilot_override(u)
        if not want:
            if self.engaged:
                self.disengage()
            return
        if self.engaged:
            return
        if u.on_ground:
            return
        self.engaged = True
        if self._runway.get("enabled", True):
            self.target_heading_deg = float(self._runway["heading_deg"]) % 360.0
        else:
            self.target_heading_deg = u.heading_deg % 360.0
        self._throttle_i = 0.35
        self._rollout_t = 0.0
        self._runway_capture = True
        self.status = "APPROACH"

    def disengage(self) -> None:
        self.engaged = False
        self.status = "OFF"
        self._rollout_t = 0.0

    def _phase(self, u: AutoLandInputs) -> str:
        t = self.tune
        spd = max(u.groundspeed_kts, u.ias_kts)
        if u.on_ground:
            if spd <= t["landed_ias_kts"]:
                return "LANDED"
            return "ROLLOUT"
        if u.alt_agl_m <= t["flare_agl_m"]:
            if self._runway.get("enabled", True):
                _, across, _, along = self._runway_track_components(u)
                half = 0.5 * float(self._runway["length_m"])
                if abs(across) > 45.0 or along > half * 0.9 or along < -half * 1.05:
                    return "APPROACH"
            return "FLARE"
        return "APPROACH"

    def _gamma_for_sink_fpm(self, sink_fpm: float, tas_mps: float) -> float:
        """Flight-path angle (deg) for a descent rate magnitude ``sink_fpm`` (positive number)."""
        vs_mps = -abs(sink_fpm) / FPM_PER_MPS
        return flight_path_angle_deg(vs_mps, max(tas_mps, 15.0))

    def _gamma_cap_deg(self, tas_mps: float, sink_fpm: float | None = None) -> float:
        cap = sink_fpm if sink_fpm is not None else self.tune["max_sink_fpm"]
        return self._gamma_for_sink_fpm(cap, tas_mps)

    def _safe_sink_cap_fpm(self, alt_agl_m: float) -> float:
        """Keep commanded sink below the crash limit with margin, tighter near the ground."""
        t = self.tune
        hard = t["crash_sink_limit_fpm"] - t["touchdown_sink_margin_fpm"]
        if alt_agl_m >= t["flare_agl_m"]:
            return min(t["max_sink_fpm"], hard)
        frac = _clamp(alt_agl_m / t["flare_agl_m"], 0.0, 1.0)
        flare_cap = t["flare_sink_bottom_fpm"] + frac * (t["flare_sink_top_fpm"] - t["flare_sink_bottom_fpm"])
        return min(flare_cap, hard)

    def _runway_track_components(self, u: AutoLandInputs) -> tuple[float, float, float, float]:
        if not self._runway.get("enabled", True):
            return self.target_heading_deg, 0.0, 1.0e6, 0.0
        hdg = float(self._runway["heading_deg"])
        along, across = offsets_m(u.x_m, u.y_m, hdg)
        downrange = downrange_to_threshold_m(along, float(self._runway["length_m"]))
        if abs(across) > 25.0:
            track = approach_track_deg(
                u.x_m,
                u.y_m,
                hdg,
                float(self._runway["length_m"]),
                across,
                downrange,
            )
        else:
            self._runway_capture = False
            track = hdg
        return track, across, downrange, along

    def _runway_track_deg(self, u: AutoLandInputs) -> tuple[float, float, float, float]:
        """Desired track (deg), cross-track (m), downrange to threshold (m), along (m)."""
        return self._runway_track_components(u)

    def _approach_target_ias(self, alt_agl_m: float) -> float:
        t = self.tune
        if alt_agl_m >= t["preflare_agl_m"]:
            return t["target_ias_kts"]
        blend = _clamp(alt_agl_m / t["preflare_agl_m"], 0.0, 1.0)
        return t["preflare_ias_kts"] + blend * (t["target_ias_kts"] - t["preflare_ias_kts"])

    def update(self, u: AutoLandInputs) -> AutoLandOutputs | None:
        """Return control outputs while engaged, else ``None``."""
        self._sync_engagement(u)
        if not self.engaged:
            return None
        if u.dt <= 0.0 or not all(math.isfinite(v) for v in (
            u.heading_deg, u.pitch_deg, u.roll_deg, u.ias_kts, u.tas_mps, u.alt_agl_m,
        )):
            return None

        t = self.tune
        phase = self._phase(u)
        self.status = phase
        gamma = flight_path_angle_deg(u.vs_mps, u.tas_mps)
        track_deg, across_m, downrange_m, along_m = self._runway_track_deg(u)
        half_len = 0.5 * float(self._runway.get("length_m", 3000.0))
        hdg_err = _wrap_heading_err(u.heading_deg, track_deg)
        loc_bank = 0.0
        if self._runway.get("enabled", True) and not u.on_ground:
            loc_bank = -_clamp(across_m / 65.0, -1.0, 1.0) * t["max_bank_deg"] * 0.4

        out = AutoLandOutputs(
            pitch=0.0,
            roll=0.0,
            yaw=0.0,
            throttle=0.0,
            speedbrake=0.0,
            gear_down=True,
            brakes=0.0,
            afterburner=False,
        )

        if phase == "APPROACH":
            bank_tgt = _clamp(
                hdg_err * t["heading_gain"] + loc_bank,
                -t["max_bank_deg"],
                t["max_bank_deg"],
            )
            bank_err = bank_tgt - u.roll_deg
            out.roll = _clamp(
                t["roll_gain"] * bank_err - t["roll_rate_damp"] * u.roll_rate_dps,
                -1.0,
                1.0,
            )
            sink_cap = self._safe_sink_cap_fpm(u.alt_agl_m)
            gamma_tgt = max(t["approach_gamma_deg"], self._gamma_cap_deg(u.tas_mps, sink_cap))
            gamma_err = gamma_tgt - gamma
            out.pitch = _clamp(
                t["gamma_gain"] * gamma_err - t["pitch_rate_damp"] * u.pitch_rate_dps,
                -0.5,
                0.8,
            )
            ias_tgt = self._approach_target_ias(u.alt_agl_m)
            ias_err = ias_tgt - u.ias_kts
            self._throttle_i = _clamp(
                self._throttle_i + t["throttle_ki"] * ias_err * u.dt,
                0.0,
                1.0,
            )
            out.throttle = _clamp(self._throttle_i + t["throttle_kp"] * ias_err, 0.0, 1.0)
            spd_brk_ias = t["speedbrake_ias_kts"]
            if u.alt_agl_m < t["preflare_agl_m"]:
                spd_brk_ias = min(spd_brk_ias, t["preflare_ias_kts"] + 18.0)
            if u.ias_kts > spd_brk_ias:
                out.speedbrake = max(out.speedbrake, 1.0)
            if u.alt_agl_m < t["preflare_agl_m"] and u.ias_kts > ias_tgt + 5.0:
                out.speedbrake = max(out.speedbrake, 1.0)
            out.yaw = _clamp(t["yaw_gain"] * hdg_err + t["cross_track_yaw_gain"] * across_m, -0.45, 0.45)

        elif phase == "FLARE":
            flare_t = 1.0 - _clamp(u.alt_agl_m / t["flare_agl_m"], 0.0, 1.0)
            bank_corr = loc_bank
            gamma_tgt = (
                (1.0 - flare_t) * t["approach_gamma_deg"]
                + flare_t * t["flare_gamma_final_deg"]
            )
            sink_cap = self._safe_sink_cap_fpm(u.alt_agl_m)
            gamma_tgt = max(gamma_tgt, self._gamma_cap_deg(u.tas_mps, sink_cap))
            pitch_tgt = (
                (1.0 - flare_t) * u.pitch_deg
                + flare_t * (
                    t["flare_pitch_min_deg"]
                    + (t["flare_pitch_max_deg"] - t["flare_pitch_min_deg"]) * flare_t
                )
            )
            if u.alt_agl_m < t["flare_low_agl_m"]:
                pitch_tgt = max(pitch_tgt, t["flare_pitch_min_deg"] + 2.0)
            out.roll = _clamp(
                -t["roll_gain"] * (u.roll_deg - bank_corr) - t["roll_rate_damp"] * u.roll_rate_dps,
                -0.7,
                0.7,
            )
            gamma_err = gamma_tgt - gamma
            pitch_err = pitch_tgt - u.pitch_deg
            vs_err_fpm = (-sink_cap) - u.vs_fpm
            if u.vs_fpm < -sink_cap:
                gamma_err += 0.004 * vs_err_fpm
            pitch_scale = t["pitch_gain"]
            if u.alt_agl_m < t["flare_low_agl_m"]:
                pitch_scale *= t["flare_pitch_boost"]
            out.pitch = _clamp(
                t["flare_gamma_gain"] * gamma_err + pitch_scale * pitch_err
                - t["pitch_rate_damp"] * u.pitch_rate_dps,
                -0.1,
                0.98,
            )
            thr = _clamp(0.12 * (u.alt_agl_m / t["flare_agl_m"]), 0.0, 0.18)
            if u.alt_agl_m < t["idle_agl_m"]:
                thr = 0.0
            self._throttle_i = thr
            out.throttle = thr
            out.speedbrake = 1.0 if u.ias_kts > t["preflare_ias_kts"] + 8.0 else 0.0
            out.yaw = _clamp(t["yaw_gain"] * hdg_err * 0.5, -0.25, 0.25)

        elif phase == "ROLLOUT":
            self._rollout_t += u.dt
            out.throttle = 0.0
            out.speedbrake = 1.0
            out.roll = _clamp(-t["roll_gain"] * u.roll_deg, -0.4, 0.4)
            out.pitch = _clamp(t["pitch_gain"] * (2.0 - u.pitch_deg), -0.15, 0.25)
            cross_yaw = t["cross_track_yaw_gain"] * across_m
            if downrange_m < 0.0:
                cross_yaw *= 0.5
            out.yaw = _clamp(t["yaw_gain"] * 1.4 * hdg_err + cross_yaw, -1.0, 1.0)
            brake = t["rollout_brake_start"] + min(1.0, self._rollout_t / 8.0) * (1.0 - t["rollout_brake_start"])
            out.brakes = _clamp(brake, 0.4, 1.0)

        else:  # LANDED
            out.throttle = 0.0
            out.speedbrake = 1.0
            out.brakes = 1.0
            out.pitch = _clamp(-0.05 * u.pitch_deg, -0.1, 0.1)
            out.roll = 0.0
            out.yaw = 0.0

        return out