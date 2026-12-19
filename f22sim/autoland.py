"""Auto-land toward the configured runway centreline and heading.

Phases: VECTOR (maneuver and slow, no glideslope) -> APPROACH (glideslope) ->
FLARE -> ROLLOUT -> LANDED.
"""
from __future__ import annotations

import dataclasses
import math

from f22sim.runway import offsets_m, vector_track_deg, wrap_heading_err

AUTOLAND_DEFAULTS: dict[str, float] = {
    "target_ias_kts": 155.0,
    "speedbrake_ias_kts": 190.0,
    "vector_ias_cap_kts": 210.0,
    "pattern_min_agl_m": 400.0,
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
    "vector_max_bank_deg": 45.0,
    "heading_gain": 0.55,
    "roll_gain": 0.12,
    "roll_rate_damp": 0.04,
    "gamma_gain": 0.09,
    "pitch_gain": 0.055,
    "flare_low_agl_m": 14.0,
    "flare_pitch_boost": 1.75,
    "flare_gamma_gain": 0.14,
    "pitch_rate_damp": 0.08,
    "throttle_kp": 0.018,
    "throttle_ki": 0.0045,
    "yaw_gain": 0.04,
    "stick_override": 0.35,
    "rollout_brake_start": 0.4,
    "cross_track_yaw_gain": 0.028,
    "final_cross_m": 55.0,
    "final_heading_deg": 11.0,
    "final_roll_deg": 28.0,
}

FPM_PER_MPS = 196.850394


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _approach_heading_deg(runway_heading_deg: float) -> float:
    """Inbound track on the extended centreline toward the landing threshold."""
    return (float(runway_heading_deg) + 180.0) % 360.0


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
        self._final_captured = False
        self._vector_hold_agl_m = AUTOLAND_DEFAULTS["pattern_min_agl_m"]
        self._vector_mode = "TO_POINT"

    def reset(self) -> None:
        self.engaged = False
        self.status = "OFF"
        self.target_heading_deg = 0.0
        self._throttle_i = 0.25
        self._rollout_t = 0.0
        self._final_captured = False
        self._vector_hold_agl_m = AUTOLAND_DEFAULTS["pattern_min_agl_m"]
        self._vector_mode = "TO_POINT"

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
        self._final_captured = False
        self._vector_hold_agl_m = max(u.alt_agl_m, self.tune["pattern_min_agl_m"])
        self._vector_mode = "TO_POINT"
        self.status = "VECTOR"

    def disengage(self) -> None:
        self.engaged = False
        self.status = "OFF"
        self._rollout_t = 0.0
        self._final_captured = False
        self._vector_mode = "TO_POINT"

    def _geometry(self, u: AutoLandInputs) -> tuple[float, float, float, float, float]:
        if not self._runway.get("enabled", True):
            return self.target_heading_deg, 0.0, 1.0e6, 0.0, 0.0
        hdg = float(self._runway["heading_deg"])
        along, across = offsets_m(u.x_m, u.y_m, hdg)
        downrange = along + 0.5 * float(self._runway["length_m"])
        hdg_err = wrap_heading_err(u.heading_deg, hdg)
        return hdg, across, downrange, along, hdg_err

    def _track_deg(
        self,
        u: AutoLandInputs,
        phase: str,
        rw_hdg: float,
        across: float,
        along: float,
        downrange: float,
    ) -> float:
        if not self._runway.get("enabled", True):
            return self.target_heading_deg
        length_m = float(self._runway["length_m"])
        if phase == "VECTOR":
            from f22sim.runway import approach_track_deg, bearing_to_m, capture_point_m

            half = 0.5 * length_m
            app_hdg = _approach_heading_deg(rw_hdg)
            tx, ty = capture_point_m(rw_hdg, length_m)
            to_cap = math.hypot(tx - u.x_m, ty - u.y_m)
            if self._vector_mode == "TO_POINT":
                if u.ias_kts > 200.0 or to_cap > 22_000.0:
                    return bearing_to_m(u.x_m, u.y_m, tx, ty)
                if abs(across) <= 150.0 and to_cap <= 2400.0:
                    self._vector_mode = "ON_HEADING"
                    return app_hdg
                return approach_track_deg(
                    u.x_m, u.y_m, app_hdg, length_m, across, downrange,
                )
            if self._vector_mode == "ON_HEADING":
                return app_hdg
            return vector_track_deg(
                u.x_m, u.y_m, rw_hdg, length_m, across, downrange, u.heading_deg,
            )
        from f22sim.runway import approach_track_deg

        app_hdg = _approach_heading_deg(rw_hdg)
        if abs(across) > 25.0:
            return approach_track_deg(
                u.x_m, u.y_m, app_hdg, length_m, across, downrange,
            )
        return app_hdg

    def _can_capture_final(
        self,
        u: AutoLandInputs,
        rw_hdg: float,
        across: float,
        along: float,
        hdg_err: float,
    ) -> bool:
        if not self._runway.get("enabled", True):
            return True
        t = self.tune
        half = 0.5 * float(self._runway["length_m"])
        if u.ias_kts > t["vector_ias_cap_kts"]:
            return False
        if abs(across) > t["final_cross_m"]:
            return False
        app_hdg = _approach_heading_deg(rw_hdg)
        if abs(wrap_heading_err(u.heading_deg, app_hdg)) > t["final_heading_deg"]:
            return False
        if abs(u.roll_deg) > t["final_roll_deg"]:
            return False
        if along < -half * 1.08:
            return False
        if along > half + 4200.0:
            return False
        return u.alt_agl_m >= t["pattern_min_agl_m"] * 0.35

    def _update_capture(self, u: AutoLandInputs, rw_hdg: float, across: float, along: float, hdg_err: float) -> None:
        t = self.tune
        if self._final_captured:
            if abs(across) > t["final_cross_m"] * 2.2 and u.alt_agl_m > 80.0:
                self._final_captured = False
            return
        if self._can_capture_final(u, rw_hdg, across, along, hdg_err):
            self._final_captured = True
            return
        app_hdg = _approach_heading_deg(rw_hdg)
        half = 0.5 * float(self._runway["length_m"])
        if (
            abs(across) < 8.0
            and -half - 250.0 < along < half + 3800.0
            and u.ias_kts < self.tune["vector_ias_cap_kts"]
            and abs(u.roll_deg) < 34.0
        ):
            self._final_captured = True
            return
        lined_up = (
            abs(across) < 65.0
            and abs(wrap_heading_err(u.heading_deg, app_hdg)) < 12.0
            and u.ias_kts < self.tune["vector_ias_cap_kts"]
            and abs(u.roll_deg) < 32.0
        )
        if lined_up:
            self._final_captured = True

    def _phase(self, u: AutoLandInputs, rw_hdg: float, across: float, along: float, hdg_err: float) -> str:
        t = self.tune
        spd = max(u.groundspeed_kts, u.ias_kts)
        if u.on_ground:
            if spd <= t["landed_ias_kts"]:
                return "LANDED"
            return "ROLLOUT"
        if not self._runway.get("enabled", True):
            if u.alt_agl_m <= t["flare_agl_m"]:
                return "FLARE"
            return "APPROACH"
        if not self._final_captured:
            return "VECTOR"
        if u.alt_agl_m <= t["flare_agl_m"] * 1.12:
            half = 0.5 * float(self._runway["length_m"])
            if abs(across) > t["final_cross_m"] * 1.4 or along > half * 0.92:
                return "VECTOR"
            return "FLARE"
        return "APPROACH"

    def _gamma_for_sink_fpm(self, sink_fpm: float, tas_mps: float) -> float:
        vs_mps = -abs(sink_fpm) / FPM_PER_MPS
        return flight_path_angle_deg(vs_mps, max(tas_mps, 15.0))

    def _gamma_cap_deg(self, tas_mps: float, sink_fpm: float | None = None) -> float:
        cap = sink_fpm if sink_fpm is not None else self.tune["max_sink_fpm"]
        return self._gamma_for_sink_fpm(cap, tas_mps)

    def _safe_sink_cap_fpm(self, alt_agl_m: float) -> float:
        t = self.tune
        hard = t["crash_sink_limit_fpm"] - t["touchdown_sink_margin_fpm"]
        if alt_agl_m >= t["flare_agl_m"]:
            return min(t["max_sink_fpm"], hard)
        frac = _clamp(alt_agl_m / t["flare_agl_m"], 0.0, 1.0)
        flare_cap = t["flare_sink_bottom_fpm"] + frac * (t["flare_sink_top_fpm"] - t["flare_sink_bottom_fpm"])
        return min(flare_cap, hard)

    def _approach_target_ias(self, alt_agl_m: float) -> float:
        t = self.tune
        if alt_agl_m >= t["preflare_agl_m"]:
            return t["target_ias_kts"]
        blend = _clamp(alt_agl_m / t["preflare_agl_m"], 0.0, 1.0)
        return t["preflare_ias_kts"] + blend * (t["target_ias_kts"] - t["preflare_ias_kts"])

    def _speed_throttle(self, u: AutoLandInputs, ias_tgt: float, out: AutoLandOutputs, allow_idle: bool) -> None:
        t = self.tune
        ias_err = ias_tgt - u.ias_kts
        if u.ias_kts > ias_tgt + 15.0 or not allow_idle:
            floor = 0.08 if u.ias_kts > ias_tgt + 30.0 else 0.15
            self._throttle_i = _clamp(self._throttle_i + t["throttle_ki"] * ias_err * u.dt, floor, 0.55)
        else:
            self._throttle_i = _clamp(self._throttle_i + t["throttle_ki"] * ias_err * u.dt, 0.0, 1.0)
        out.throttle = _clamp(self._throttle_i + t["throttle_kp"] * ias_err, 0.0, 0.55 if u.ias_kts > ias_tgt else 1.0)
        out.afterburner = False
        if allow_idle and (u.ias_kts > t["speedbrake_ias_kts"] or u.ias_kts > ias_tgt + 8.0):
            out.speedbrake = max(out.speedbrake, 1.0)

    def update(self, u: AutoLandInputs) -> AutoLandOutputs | None:
        self._sync_engagement(u)
        if not self.engaged:
            return None
        if u.dt <= 0.0 or not all(math.isfinite(v) for v in (
            u.heading_deg, u.pitch_deg, u.roll_deg, u.ias_kts, u.tas_mps, u.alt_agl_m,
        )):
            return None

        t = self.tune
        rw_hdg, across_m, downrange_m, along_m, rw_hdg_err = self._geometry(u)
        app_hdg = _approach_heading_deg(rw_hdg)
        app_hdg_err = wrap_heading_err(u.heading_deg, app_hdg)
        self._update_capture(u, rw_hdg, across_m, along_m, app_hdg_err)
        phase = self._phase(u, rw_hdg, across_m, along_m, rw_hdg_err)
        self.status = phase
        gamma = flight_path_angle_deg(u.vs_mps, u.tas_mps)
        track_deg = self._track_deg(u, phase, rw_hdg, across_m, along_m, downrange_m)
        hdg_err = wrap_heading_err(u.heading_deg, track_deg)
        max_bank = t["vector_max_bank_deg"] if phase == "VECTOR" else t["max_bank_deg"]
        loc_bank = 0.0
        if self._runway.get("enabled", True) and not u.on_ground:
            loc_scale = 0.72 if phase == "VECTOR" else 0.45
            loc_bank = -_clamp(across_m / 55.0, -1.0, 1.0) * max_bank * loc_scale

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

        if phase == "VECTOR":
            bank_tgt = _clamp(hdg_err * t["heading_gain"] * 1.15 + loc_bank, -max_bank, max_bank)
            if self._vector_mode == "ON_HEADING" and abs(hdg_err) > 16.0:
                bank_tgt = math.copysign(max_bank, hdg_err) * _clamp(abs(hdg_err) / 40.0, 0.55, 1.0)
            elif abs(hdg_err) > 50.0:
                bank_tgt = math.copysign(max_bank * 0.85, hdg_err)
            bank_err = bank_tgt - u.roll_deg
            out.roll = _clamp(
                t["roll_gain"] * bank_err - t["roll_rate_damp"] * u.roll_rate_dps,
                -1.0,
                1.0,
            )
            pattern_agl = t["pattern_min_agl_m"]
            hold_agl = self._vector_hold_agl_m
            alt_err = hold_agl - u.alt_agl_m
            if alt_err > 40.0:
                gamma_tgt = _clamp(2.5 + 0.006 * alt_err, 3.0, 9.0)
            elif alt_err > 8.0:
                gamma_tgt = 2.0
            elif alt_err > -25.0:
                gamma_tgt = 0.5
            else:
                gamma_tgt = -0.4
            if u.vs_fpm < -700.0 and u.alt_agl_m < hold_agl + 150.0:
                gamma_tgt = max(gamma_tgt, 4.0)
            if u.alt_agl_m < pattern_agl and alt_err > 0.0:
                gamma_tgt = max(gamma_tgt, 5.0)
            gamma_err = gamma_tgt - gamma
            out.pitch = _clamp(
                t["gamma_gain"] * gamma_err - t["pitch_rate_damp"] * u.pitch_rate_dps,
                -0.1,
                0.9,
            )
            decel_tgt = min(t["vector_ias_cap_kts"], t["target_ias_kts"] + 22.0)
            self._speed_throttle(u, decel_tgt, out, allow_idle=False)
            if u.alt_agl_m > hold_agl - 60.0:
                hold_thr = 0.18 if u.ias_kts > decel_tgt + 90.0 else 0.12
                out.throttle = max(out.throttle, hold_thr)
            spd_deploy = decel_tgt + 55.0
            if u.ias_kts > spd_deploy and u.alt_agl_m > hold_agl - 120.0:
                out.speedbrake = 1.0
            elif u.ias_kts <= decel_tgt + 25.0:
                out.speedbrake = 0.0
            if u.ias_kts < 150.0:
                out.speedbrake = 0.0
                out.throttle = max(out.throttle, 0.3)
            out.yaw = _clamp(t["yaw_gain"] * hdg_err + t["cross_track_yaw_gain"] * across_m, -0.55, 0.55)

        elif phase == "APPROACH":
            bank_tgt = _clamp(hdg_err * t["heading_gain"] + loc_bank, -max_bank, max_bank)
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
            self._speed_throttle(u, ias_tgt, out, allow_idle=True)
            out.yaw = _clamp(t["yaw_gain"] * hdg_err + t["cross_track_yaw_gain"] * across_m, -0.45, 0.45)

        elif phase == "FLARE":
            flare_t = 1.0 - _clamp(u.alt_agl_m / t["flare_agl_m"], 0.0, 1.0)
            hdg_err = wrap_heading_err(u.heading_deg, rw_hdg)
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
            out.afterburner = False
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