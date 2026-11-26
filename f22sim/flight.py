"""JSBSim-backed flight model for the F-22 simulator.

``FlightModel`` wraps a JSBSim ``FGFDMExec``. It maps :class:`ControlInputs`
onto the model's flight-control properties, advances the model with fixed
sub-steps, feeds terrain elevation back into JSBSim, and returns an
:class:`AircraftState` expressed in the simulator's conventions.

Model selection (``model_name_used``):
  1. the configured model (default ``f22``) from the bundled ``jsbsim_data``
     directory (a patched copy of the F-22A shipped with the pip ``jsbsim``
     wheel -- see ``jsbsim_data/README.txt`` for why it is patched),
  2. the same name from JSBSim's default data directory,
  3. ``f16`` from JSBSim's default data directory.
"""
from __future__ import annotations

import dataclasses
import math
import os
from typing import Any, Callable, Optional

import jsbsim

from f22sim.attitude import wrap_angle_deg
from f22sim.types import AircraftState, ControlInputs

FT_TO_M = 0.3048
KTS_TO_MPS = 0.514444
FPS_TO_KTS = 1.0 / 1.68781
FPM_PER_FPS = 60.0
STATIONARY_GS_KTS = 3.0
DISPLAY_MACH_VT_KTS = 25.0
CRASH_SINK_FPM = 1500.0
CRASH_TOUCHDOWN_IAS_KTS = 220.0
CRASH_NOSE_DOWN_DEG = 14.0
CRASH_MAX_ROLL_DEG = 35.0
CRASH_MAX_AOA_DEG = 40.0
BUNDLED_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "jsbsim_data")
FALLBACK_MODELS = ("f16",)

DEFAULT_RATE_HZ = 120.0
MAX_FRAME_DT_S = 0.1          # longest wall dt we try to simulate in one call
MIL_THROTTLE = 0.98           # JSBSim F119 augments only above ~0.99 throttle
AFTERBURNER_THROTTLE = 1.0
MAX_SURFACE_DEFLECTION_TEF_DEG = 30.0
GROUND_SETTLE_S = 0.5
TRIM_ITERATIONS = 6
TRIM_RUN_S = 3.0

DIRT_ROLLING_FRICTION_MULT = 3.5
DIRT_EXTRA_BRAKE = 0.12

FLIGHT_TUNING_DEFAULTS: dict[str, float] = {
    "ias_authority_ref_kts": 160.0,
    "ias_authority_floor_kts": 60.0,
    "ias_authority_exponent": 0.65,
    "pitch_authority_min": 0.38,
    "pitch_authority_max": 1.35,
    "roll_authority_min": 0.45,
    "roll_authority_max": 1.15,
    "slow_ias_boost_kts": 120.0,
    "slow_ias_boost_factor": 1.12,
    "pitch_trim_gain": 0.55,
    "max_commanded_g": 9.0,
    "g_limit_soft_g": 6.5,
    "max_pitch_up_aoa_deg": 22.0,
    "aoa_limit_soft_deg": 16.0,
    "high_pitch_attitude_soft_deg": 55.0,
    "high_pitch_attitude_hard_deg": 78.0,
}

TerrainFn = Callable[[float, float], float]


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _finite(value: float, default: float = 0.0) -> float:
    return value if math.isfinite(value) else default


class FlightModel:
    """Flight dynamics wrapper around JSBSim.

    Args:
        config: full config dict (uses ``config["flight"]`` ``jsbsim_model`` and
            ``rate_hz``; both optional).
        frame: object with ``to_local(lat, lon) -> (x, y)``.
        terrain_height_fn: ``(x_m, y_m) -> terrain height MSL in meters``.
    """

    def __init__(self, config: dict, frame: Any, terrain_height_fn: TerrainFn) -> None:
        flight_cfg = (config or {}).get("flight", {}) or {}
        self._requested_model = str(flight_cfg.get("jsbsim_model", "f22"))
        rate = float(flight_cfg.get("rate_hz", DEFAULT_RATE_HZ))
        self._rate_hz = rate if rate > 0 else DEFAULT_RATE_HZ
        self._frame = frame
        self._terrain_fn = terrain_height_fn

        self.model_name_used: str = ""
        self.model_source: str = ""
        self.trim_info: dict = {}
        self.cg_height_m: float = 0.0   # CG height above the wheel contact plane
        self._fdm: Optional[jsbsim.FGFDMExec] = None
        self._root: str = ""
        self._accumulator = 0.0
        self._sim_time = 0.0
        self._missing: set[str] = set()
        self._clamped = False
        self._ground_offset_m = 0.0
        self._last_state = AircraftState()
        self._last_reset: Optional[tuple] = None
        self._trim_throttle = 0.6
        self._crashed = False
        self._was_airborne = False
        self._runway = self._load_runway_config(config)
        self._tune = dict(FLIGHT_TUNING_DEFAULTS)
        for key, default in FLIGHT_TUNING_DEFAULTS.items():
            if key in flight_cfg:
                try:
                    self._tune[key] = float(flight_cfg[key])
                except (TypeError, ValueError):
                    self._tune[key] = default
        self._select_model()

    def _load_runway_config(self, config: dict) -> dict:
        loc = (config or {}).get("location", {}) or {}
        return {
            "enabled": bool(loc.get("runway", True)),
            "heading_deg": float(loc.get("runway_heading_deg", 58.0)),
            "length_m": float(loc.get("runway_length_m", 3000.0)),
            "width_m": float(loc.get("runway_width_m", 60.0)),
        }

    def _on_runway_surface(self, x_m: float, y_m: float) -> bool:
        rw = self._runway
        if not rw["enabled"]:
            return True
        th = math.radians(rw["heading_deg"])
        along = x_m * math.sin(th) + y_m * math.cos(th)
        across = x_m * math.cos(th) - y_m * math.sin(th)
        return (
            abs(along) <= 0.5 * rw["length_m"]
            and abs(across) <= 0.5 * rw["width_m"]
        )

    def _groundspeed_kts(self) -> float:
        vg = max(0.0, self._get("velocities/vg-fps"))
        return vg * FPS_TO_KTS

    def _read_indicated_airspeed_kts(self, on_ground: bool, aoa_deg: float) -> float:
        """IAS for the HUD: JSBSim ``vc-kts`` (``ve-kts`` fallback, capped by GS when slow on ground)."""
        vc = _finite(self._get("velocities/vc-kts"), 0.0)
        ve = _finite(self._get("velocities/ve-kts", vc), vc)
        ias = ve if abs(aoa_deg) > 25.0 else vc
        gs = self._groundspeed_kts()
        if on_ground and gs < STATIONARY_GS_KTS:
            return max(0.0, min(ias, gs))
        if gs < STATIONARY_GS_KTS:
            return max(0.0, min(ias, gs))
        return max(0.0, ias)

    def _read_mach(self, ias_kts: float) -> float:
        mach = _finite(self._get("velocities/mach"), 0.0)
        vt_kts = _finite(self._get("velocities/vtrue-kts"), ias_kts)
        if vt_kts < DISPLAY_MACH_VT_KTS:
            return 0.0
        if mach < 0.0:
            return 0.0
        return mach

    def _read_vs_fpm(self) -> float:
        return _finite(self._get("velocities/h-dot-fps"), 0.0) * FPM_PER_FPS

    def _display_aoa_deg(self, aoa: float) -> float:
        """Keep HUD AoA readable while tumbling."""
        wrapped = wrap_angle_deg(aoa)
        if abs(wrapped) > 90.0:
            wrapped = math.copysign(180.0 - abs(wrapped), wrapped)
        return _clamp(wrapped, -60.0, 60.0)

    def _get(self, name: str, default: float = 0.0) -> float:
        if name in self._missing:
            return default
        try:
            return self._fdm[name]
        except Exception:  # noqa: BLE001 - property absent in this model
            self._missing.add(name)
            return default

    def _set(self, name: str, value: float) -> None:
        if name in self._missing:
            return
        try:
            self._fdm[name] = value
        except Exception:  # noqa: BLE001 - property absent in this model
            self._missing.add(name)

    # ------------------------------------------------------------------ setup
    def _candidate_roots(self) -> list[tuple[str, str]]:
        default_root = jsbsim.get_default_root_dir()
        candidates = [
            (BUNDLED_ROOT, self._requested_model),
            (default_root, self._requested_model),
        ]
        candidates += [(default_root, name) for name in FALLBACK_MODELS]
        return [
            (root, name)
            for root, name in candidates
            if os.path.isfile(os.path.join(root, "aircraft", name, f"{name}.xml"))
        ]

    def _load_fdm(self, root: str, name: str) -> jsbsim.FGFDMExec:
        fdm = jsbsim.FGFDMExec(root)
        fdm.set_debug_level(0)
        if not fdm.load_model(name):
            raise RuntimeError(f"JSBSim could not load model '{name}' from {root}")
        fdm.set_dt(1.0 / self._rate_hz)
        return fdm

    def _select_model(self) -> None:
        errors: list[str] = []
        for root, name in self._candidate_roots():
            try:
                self._fdm = self._load_fdm(root, name)
            except Exception as exc:  # noqa: BLE001 - try next candidate
                errors.append(f"{name}@{root}: {exc}")
                continue
            self._root = root
            self.model_name_used = name
            self.model_source = "bundled" if root == BUNDLED_ROOT else "jsbsim-default"
            return
        raise RuntimeError("No usable JSBSim aircraft model found: " + "; ".join(errors))

    # ------------------------------------------------------------------ reset
    def reset(
        self,
        lat: float,
        lon: float,
        alt_msl_m: float,
        heading_deg: float,
        speed_kts: float,
        on_ground: bool,
    ) -> AircraftState:
        """Re-initialise the aircraft and return its state.

        On the ground the aircraft sits on its gear at local terrain height with
        engines running. Airborne it starts with gear up at ``alt_msl_m``,
        ``speed_kts`` (calibrated) and a best-effort level-flight trim.
        """
        self._fdm = self._load_fdm(self._root, self.model_name_used)
        self._accumulator = 0.0
        self._sim_time = 0.0
        self._crashed = False
        self._was_airborne = not on_ground
        self._last_reset = (lat, lon, alt_msl_m, heading_deg, speed_kts, on_ground)
        x, y = self._frame.to_local(lat, lon)
        terrain_m = self._terrain_at(x, y)
        if on_ground:
            self._reset_on_ground(lat, lon, terrain_m, heading_deg, speed_kts)
        else:
            alt = max(alt_msl_m, terrain_m + 30.0)
            self._reset_airborne(lat, lon, alt, terrain_m, heading_deg, speed_kts)
        self._last_state = self._read_state()
        return self._last_state

    def _terrain_at(self, x_m: float, y_m: float) -> float:
        try:
            value = float(self._terrain_fn(x_m, y_m))
        except Exception:  # noqa: BLE001 - terrain must never kill the sim
            return self._last_state.alt_msl_m - self._last_state.alt_agl_m
        return value if math.isfinite(value) else 0.0

    def _apply_ic(
        self, lat: float, lon: float, alt_m: float, terrain_m: float,
        heading_deg: float, speed_kts: float, gear_down: bool,
        alpha_deg: Optional[float] = None,
    ) -> None:
        f = self._fdm
        f["ic/terrain-elevation-ft"] = terrain_m / FT_TO_M
        f["ic/lat-geod-deg"] = lat
        f["ic/long-gc-deg"] = lon
        f["ic/h-sl-ft"] = alt_m / FT_TO_M
        f["ic/psi-true-deg"] = heading_deg
        f["ic/vc-kts"] = speed_kts
        f["ic/gamma-deg"] = 0.0
        if alpha_deg is not None:
            f["ic/alpha-deg"] = alpha_deg
        gear = 1.0 if gear_down else 0.0
        f["gear/gear-cmd-norm"] = gear
        f["gear/gear-pos-norm"] = gear
        f["propulsion/set-running"] = -1
        f["position/terrain-elevation-asl-ft"] = terrain_m / FT_TO_M
        f.run_ic()
        f["position/terrain-elevation-asl-ft"] = terrain_m / FT_TO_M

    def _min_gear_agl_ft(self) -> float:
        f = self._fdm
        count = int(f["gear/num-units"])
        return min(f[f"gear/unit[{i}]/AGL-ft"] for i in range(count))

    def _reset_on_ground(
        self, lat: float, lon: float, terrain_m: float, heading_deg: float, speed_kts: float
    ) -> None:
        start_alt = terrain_m + 6.0
        self._apply_ic(lat, lon, start_alt, terrain_m, heading_deg, speed_kts, True)
        drop_m = self._min_gear_agl_ft() * FT_TO_M
        self._apply_ic(lat, lon, start_alt - drop_m, terrain_m, heading_deg, speed_kts, True)
        self.cg_height_m = max(0.0, self._fdm["position/h-agl-ft"] * FT_TO_M)
        self._ground_offset_m = self.cg_height_m
        f = self._fdm
        self._set("fcs/throttle-cmd-norm", 0.0)
        self._set("fcs/throttle-cmd-norm[1]", 0.0)
        self._set("fcs/left-brake-cmd-norm", 1.0)
        self._set("fcs/right-brake-cmd-norm", 1.0)
        for _ in range(int(GROUND_SETTLE_S * self._rate_hz)):
            f.run()
        self._set("fcs/left-brake-cmd-norm", 0.0)
        self._set("fcs/right-brake-cmd-norm", 0.0)
        self.trim_info = {"mode": "ground", "settled_s": GROUND_SETTLE_S}

    def _reset_airborne(
        self, lat: float, lon: float, alt_m: float, terrain_m: float,
        heading_deg: float, speed_kts: float,
    ) -> None:
        """Iteratively find alpha + throttle for ~level flight (FCS stays in loop).

        JSBSim's FDM trim cannot converge with the F-22 pitch-rate FCS active, so
        we fly short runs from the initial conditions and adjust alpha from the
        resulting flight-path angle and throttle from the speed trend.
        """
        f = self._fdm
        alpha = 4.5
        throttle = self._trim_throttle
        gamma = 0.0
        accel = 0.0
        for _ in range(TRIM_ITERATIONS):
            self._apply_ic(lat, lon, alt_m, terrain_m, heading_deg, speed_kts, False, alpha)
            self._set("fcs/throttle-cmd-norm", throttle)
            self._set("fcs/throttle-cmd-norm[1]", throttle)
            steps = int(TRIM_RUN_S * self._rate_hz)
            for _s in range(steps):
                f.run()
            gamma = math.degrees(math.atan2(f["velocities/h-dot-fps"], max(f["velocities/vt-fps"], 1.0)))
            accel = (f["velocities/vc-kts"] - speed_kts) / TRIM_RUN_S
            alpha = _clamp(alpha - 0.7 * gamma, 1.0, 12.0)
            throttle = _clamp(throttle - 0.05 * accel, 0.1, MIL_THROTTLE)
        self._trim_throttle = throttle
        self._apply_ic(lat, lon, alt_m, terrain_m, heading_deg, speed_kts, False, alpha)
        self._ground_offset_m = 0.0
        self._set("fcs/throttle-cmd-norm", throttle)
        self._set("fcs/throttle-cmd-norm[1]", throttle)
        self.trim_info = {
            "mode": "airborne", "alpha_deg": alpha, "throttle_cmd": throttle,
            "residual_gamma_deg": gamma, "residual_accel_kts_s": accel,
        }

    @property
    def trim_throttle(self) -> float:
        """Throttle (0..1, non-afterburner) found by the last airborne trim."""
        return self._trim_throttle / MIL_THROTTLE

    # ------------------------------------------------------------------- step
    def step(self, dt: float, controls: ControlInputs) -> AircraftState:
        """Advance the simulation by ``dt`` seconds of wall time and return state."""
        if self._last_reset is None:
            raise RuntimeError("FlightModel.step() called before reset()")
        if controls.paused or not math.isfinite(dt) or dt <= 0.0:
            return self._last_state
        if self._crashed:
            return self._last_state
        dt = min(dt, MAX_FRAME_DT_S)
        self._apply_controls(controls)
        self._update_terrain()
        step_s = 1.0 / self._rate_hz
        self._accumulator += dt
        max_steps = int(math.ceil(MAX_FRAME_DT_S * self._rate_hz)) + 1
        steps = 0
        while self._accumulator >= step_s and steps < max_steps:
            self._fdm.run()
            self._accumulator -= step_s
            self._sim_time += step_s
            steps += 1
        self._accumulator = min(self._accumulator, step_s)
        return self._finish_step()

    def _finish_step(self) -> AircraftState:
        if not self._state_is_finite():
            self.reset(*self._last_reset)
            return self._last_state
        self._clamp_to_terrain()
        self._last_state = self._read_state()
        return self._last_state

    def _state_is_finite(self) -> bool:
        f = self._fdm
        keys = ("position/h-sl-ft", "position/lat-geod-deg", "position/long-gc-deg",
                "attitude/phi-deg", "attitude/theta-deg", "velocities/vt-fps")
        return all(math.isfinite(f[k]) for k in keys)

    def _ias_authority_scale(self, ias_kts: float, axis: str) -> float:
        """Scale stick authority: more at low IAS (rotation), less at high IAS."""
        t = self._tune
        ias = max(ias_kts, t["ias_authority_floor_kts"])
        ref = max(30.0, t["ias_authority_ref_kts"])
        ratio = (ref / ias) ** t["ias_authority_exponent"]
        lo = t["pitch_authority_min"] if axis == "pitch" else t["roll_authority_min"]
        hi = t["pitch_authority_max"] if axis == "pitch" else t["roll_authority_max"]
        scale = _clamp(ratio, lo, hi)
        if ias_kts < t["slow_ias_boost_kts"]:
            scale = min(hi, scale * t["slow_ias_boost_factor"])
        return scale

    def _shape_pitch_command(self, pitch: float, ias_kts: float) -> float:
        """Limit nose-up authority with speed, G, AoA, and extreme pitch attitude."""
        p = _clamp(pitch, -1.0, 1.0)
        scale = self._ias_authority_scale(ias_kts, "pitch")
        p *= scale
        if p <= 0.0:
            return p
        t = self._tune
        g = _finite(self._get("accelerations/Nz", 1.0), 1.0)
        if g > t["g_limit_soft_g"]:
            span = max(0.5, t["max_commanded_g"] - t["g_limit_soft_g"])
            p *= _clamp((t["max_commanded_g"] - g) / span, 0.0, 1.0)
        aoa = self._get("aero/alpha-deg")
        if abs(wrap_angle_deg(aoa)) > 45.0:
            return _clamp(p * 0.15, -1.0, 1.0)
        if aoa > t["aoa_limit_soft_deg"]:
            span = max(2.0, t["max_pitch_up_aoa_deg"] - t["aoa_limit_soft_deg"])
            p *= _clamp((t["max_pitch_up_aoa_deg"] - aoa) / span, 0.0, 1.0)
        theta = self._get("attitude/theta-deg")
        if theta > t["high_pitch_attitude_soft_deg"]:
            span = max(5.0, t["high_pitch_attitude_hard_deg"] - t["high_pitch_attitude_soft_deg"])
            p *= _clamp((t["high_pitch_attitude_hard_deg"] - theta) / span, 0.0, 1.0)
        return _clamp(p, -1.0, 1.0)

    def _shape_roll_command(self, roll: float, ias_kts: float) -> float:
        return _clamp(roll * self._ias_authority_scale(ias_kts, "roll"), -1.0, 1.0)

    def _apply_controls(self, c: ControlInputs) -> None:
        throttle = _clamp(c.throttle, 0.0, 1.0)
        cmd = AFTERBURNER_THROTTLE if c.afterburner else throttle * MIL_THROTTLE
        yaw = _clamp(c.yaw, -1.0, 1.0)
        brakes = _clamp(c.brakes, 0.0, 1.0)
        ias = max(0.0, _finite(self._get("velocities/vc-kts"), self._last_state.ias_kts))
        pitch_cmd = self._shape_pitch_command(_clamp(c.pitch, -1.0, 1.0), ias)
        roll_cmd = self._shape_roll_command(_clamp(c.roll, -1.0, 1.0), ias)
        self._set("fcs/elevator-cmd-norm", -pitch_cmd)
        self._set("fcs/aileron-cmd-norm", roll_cmd)
        self._set("fcs/rudder-cmd-norm", -yaw)
        self._set("fcs/steer-cmd-norm", yaw)
        self._set("fcs/throttle-cmd-norm", cmd)
        self._set("fcs/throttle-cmd-norm[1]", cmd)
        brake_cmd = brakes
        if bool(self._get("gear/wow") > 0.5):
            lat, lon = self._fdm["position/lat-geod-deg"], self._fdm["position/long-gc-deg"]
            x, y = self._frame.to_local(lat, lon)
            if not self._on_runway_surface(x, y):
                brake_cmd = _clamp(brakes + DIRT_EXTRA_BRAKE, 0.0, 1.0)
        self._set("fcs/left-brake-cmd-norm", brake_cmd)
        self._set("fcs/right-brake-cmd-norm", brake_cmd)
        self._set("fcs/speedbrake-cmd-norm", _clamp(c.speedbrake, 0.0, 1.0))
        self._set("gear/gear-cmd-norm", 1.0 if c.gear_down else 0.0)
    def _update_terrain(self) -> None:
        f = self._fdm
        x, y = self._frame.to_local(f["position/lat-geod-deg"], f["position/long-gc-deg"])
        f["position/terrain-elevation-asl-ft"] = self._terrain_at(x, y) / FT_TO_M

    def _clamp_to_terrain(self) -> None:
        """Keep the CG above ground only when gear is up (avoid snapping attitude on contact)."""
        if self._crashed:
            return
        f = self._fdm
        if f["gear/gear-pos-norm"] > 0.05 and f["gear/wow"] > 0.5:
            self._clamped = False
            return
        agl_m = f["position/h-agl-ft"] * FT_TO_M
        min_agl = 0.35 * self._ground_offset_m if self._ground_offset_m else 0.35
        self._clamped = agl_m < min_agl
        if not self._clamped:
            return
        if f["velocities/vt-fps"] * FPS_TO_KTS > CRASH_TOUCHDOWN_IAS_KTS:
            self._trigger_crash("terrain_strike")
            return
        terrain_ft = f["position/terrain-elevation-asl-ft"]
        f["position/h-sl-ft"] = terrain_ft + min_agl / FT_TO_M

    def _trigger_crash(self, reason: str) -> None:
        self._crashed = True
        self._crash_reason = reason

    def _evaluate_landing_crash(self, state: AircraftState) -> None:
        if self._crashed:
            return
        wow = bool(self._get("gear/wow") > 0.5) or state.on_ground
        if state.alt_agl_m > 12.0:
            self._was_airborne = True
        if wow and self._was_airborne:
            sink_fpm = -state.vs_fpm
            if sink_fpm > CRASH_SINK_FPM:
                self._trigger_crash("excessive_sink_rate")
            elif state.gear_pos < 0.5:
                self._trigger_crash("gear_up_landing")
            elif state.ias_kts > CRASH_TOUCHDOWN_IAS_KTS:
                self._trigger_crash("overspeed_touchdown")
            elif state.pitch_deg < -CRASH_NOSE_DOWN_DEG:
                self._trigger_crash("nose_strike")
            elif abs(state.roll_deg) > CRASH_MAX_ROLL_DEG:
                self._trigger_crash("wingtip_strike")
            elif abs(wrap_angle_deg(self._get("aero/alpha-deg"))) > CRASH_MAX_AOA_DEG and sink_fpm > 600:
                self._trigger_crash("belly_strike")
            self._was_airborne = False

    @property
    def crashed(self) -> bool:
        return self._crashed

    # ------------------------------------------------------------------ state
    def _read_state(self) -> AircraftState:
        g = self._get
        lat = g("position/lat-geod-deg")
        lon = g("position/long-gc-deg")
        x, y = self._frame.to_local(lat, lon)
        alt_m = g("position/h-sl-ft") * FT_TO_M
        agl_m = max(0.0, g("position/h-agl-ft") * FT_TO_M - self._ground_offset_m)
        on_ground = bool(g("gear/wow") > 0.5) or agl_m < 0.3 or self._clamped
        aoa_raw = g("aero/alpha-deg")
        aoa = self._display_aoa_deg(aoa_raw)
        elevator = _clamp(g("fcs/elevator-pos-norm"), -1.0, 1.0)
        flaperon = _clamp(-g("fcs/tef-pos-deg") / MAX_SURFACE_DEFLECTION_TEF_DEG, -1.0, 1.0)
        if "fcs/lef-pos-norm" in self._missing:
            lef = _clamp((aoa_raw - 2.0) / 18.0, 0.0, 1.0)
        else:
            lef = _clamp(g("fcs/lef-pos-norm"), 0.0, 1.0)
        if "fcs/tvc-pos-norm" in self._missing:
            nozzle = _clamp(0.5 * elevator, -1.0, 1.0)
        else:
            nozzle = _clamp(g("fcs/tvc-pos-norm"), -1.0, 1.0)
        vs_fpm = self._read_vs_fpm()
        ias_kts = self._read_indicated_airspeed_kts(on_ground, aoa_raw)
        state = AircraftState(
            lat_deg=lat,
            lon_deg=lon,
            alt_msl_m=alt_m,
            alt_agl_m=agl_m,
            x_m=x,
            y_m=y,
            z_m=alt_m,
            heading_deg=g("attitude/psi-deg") % 360.0,
            pitch_deg=g("attitude/theta-deg"),
            roll_deg=g("attitude/phi-deg"),
            tas_mps=g("velocities/vtrue-kts") * KTS_TO_MPS,
            ias_kts=ias_kts,
            mach=self._read_mach(ias_kts),
            vs_mps=vs_fpm / FPM_PER_FPS * FT_TO_M,
            vs_fpm=vs_fpm,
            g_load=_finite(g("accelerations/Nz", 1.0), 1.0),
            aoa_deg=aoa,
            crashed=self._crashed,
            throttle_pos=_clamp(g("fcs/throttle-pos-norm"), 0.0, 1.0),
            on_ground=on_ground,
            elevator=elevator,
            aileron_left=_clamp(-g("fcs/left-aileron-pos-norm"), -1.0, 1.0),
            aileron_right=_clamp(-g("fcs/right-aileron-pos-norm"), -1.0, 1.0),
            flaperon_left=flaperon,
            flaperon_right=flaperon,
            rudder=_clamp(-g("fcs/rudder-pos-norm"), -1.0, 1.0),
            lef=lef,
            nozzle_pitch=nozzle,
            speedbrake=_clamp(g("fcs/speedbrake-pos-norm"), 0.0, 1.0),
            gear_pos=_clamp(g("gear/gear-pos-norm", 1.0), 0.0, 1.0),
            sim_time_s=self._sim_time,
        )
        self._evaluate_landing_crash(state)
        if self._crashed:
            state = dataclasses.replace(state, crashed=True)
        return state