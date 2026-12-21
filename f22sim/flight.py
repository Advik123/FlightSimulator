"""JSBSim-backed flight model for the F-22 simulator.

``FlightModel`` wraps a JSBSim ``FGFDMExec``. It maps :class:`ControlInputs`
onto the model's flight-control properties, advances the model with fixed
sub-steps, feeds terrain elevation back into JSBSim, and returns an
:class:`AircraftState` expressed in the simulator's conventions.

Model selection (``model_name_used``):
  1. the configured model (default ``f16``, JSBSim's official built-in F-16A
     including its fly-by-wire FCS) from the bundled ``jsbsim_data`` directory
     (used when ``jsbsim_model = "f22"`` is selected -- see
     ``jsbsim_data/README.txt``) or JSBSim's default data directory,
  2. ``f16`` from JSBSim's default data directory as fallback.
"""
from __future__ import annotations

import dataclasses
import logging
import math
import os
from typing import Any, Callable, Optional

import jsbsim
import numpy as np

from f22sim.attitude import wrap_angle_deg
from f22sim.rollhold import ROLLHOLD_DEFAULTS, RollHold, RollHoldInputs
from f22sim.autoland import AutoLand, AutoLandInputs
from f22sim.autotrim import AUTOTRIM_DEFAULTS, AutotrimInputs, PitchAutotrim
from f22sim.types import AircraftState, ControlInputs, GearGeometry

log = logging.getLogger("f22sim.flight")

FT_TO_M = 0.3048
G_MPS2 = 9.80665
KTS_TO_MPS = 0.514444
FPS_TO_KTS = 1.0 / 1.68781
FPM_PER_FPS = 60.0
STATIONARY_GS_KTS = 3.0
DISPLAY_MACH_VT_KTS = 25.0
GEAR_UP_POS = 0.05
WOW_MAX_AGL_M = 3.0
CRASH_SINK_FPM = 1500.0
CRASH_TOUCHDOWN_IAS_KTS = 220.0
CRASH_NOSE_DOWN_DEG = 14.0
CRASH_MAX_ROLL_DEG = 35.0
CRASH_MAX_AOA_DEG = 40.0
BUNDLED_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "jsbsim_data")
DEFAULT_MODEL = "f16"
FALLBACK_MODELS = ("f16",)

DEFAULT_RATE_HZ = 120.0
MAX_FRAME_DT_S = 0.1          # longest wall dt we try to simulate in one call
MAX_SURFACE_DEFLECTION_TEF_DEG = 30.0
F16_MAX_AILERON_RAD = 0.375
GROUND_SETTLE_S = 3.0
NOSE_SQUAT_FADE_START_M = 0.25   # nose strut squat where the nose brake starts to fade out
NOSE_SQUAT_FADE_END_M = 0.40     # ... and is fully released
# JSBSim scales the steer command by this ground-speed schedule (fcs/scheduled-steer-pos-deg,
# identical in the bundled F-16 and F-22 models).
NOSE_STEER_SCHEDULE_FPS = (10.0, 50.0, 150.0)
NOSE_STEER_SCHEDULE_DEG = (80.0, 15.0, 2.0)
GROUND_STEER_MAX_DEG = 30.0      # nose-wheel angle the pilot can command on the ground, at any speed
GROUND_STEER_MAX_LAT_G = 0.3     # lateral G that a steered turn on the ground may hold through the CG
GROUND_STEER_FLOOR_KTS = (0.0, 60.0, 80.0, 90.0)
GROUND_STEER_FLOOR_DEG = (0.0, 1.0, 1.0, 2.0)   # minimum nose angle above 60 kt, where the bound is over-tight
TRIM_ITERATIONS = 6
TRIM_RUN_S = 3.0
G_FPS2 = 32.174
OVER_G_LIMIT = 9.5            # G above this accumulates "over-G" time
OVER_G_CRASH_S = 1.5          # sustained over-G time that breaks the airframe
OVER_G_RECOVER_RATE = 0.5     # accumulated time drains at this fraction of real time below the limit
BELOW_GROUND_MARGIN_M = -0.1   # CG this far below the surface is always a collision
ROLL_RATE_NORM_PER_RAD_S = 0.31821   # JSBSim F-16 fcs/roll-rate-norm gain
N_BIAS_TAU_S = 4.0
N_BIAS_MAX_BANK_DEG = 20.0
N_BIAS_LIMIT_G = 0.05    # the real accelerometer-vs-kinematic offset is a few thousandths of a G
F16_SPEEDBRAKE_CD = 0.06            # pure drag ΔCD at full deflection (replaces buggy stock F-16 tables)
F16_SPEEDBRAKE_RATE_PER_S = 1.0     # matches f16.xml 0->60 deg traverse in 1.0 s
F16_SPEEDBRAKE_GEAR_DOWN_MAX = 43.0 / 60.0  # matches f16.xml gear-down 43 deg limit
F16_RUDDER_MAX_RAD = 0.524          # f16.xml ±30 deg rudder travel
F16_RUDDER_RATE_NORM_PER_S = 2.5    # matches f16.xml rudder kinematic (±1 in 0.4 s)
F16_RUDDER_CY_PER_RAD = 0.0860      # CYdr at trim (f16.xml)
F16_RUDDER_CN_PER_RAD = -0.045      # Cndr alpha/beta≈0 (f16.xml)

DIRT_ROLLING_FRICTION_MULT = 3.5
DIRT_EXTRA_BRAKE = 0.12


@dataclasses.dataclass(frozen=True)
class _ModelProfile:
    """Per-aircraft JSBSim FCS and propulsion property mapping."""

    throttle_props: tuple[str, ...]
    mil_throttle_cmd: float          # fcs/throttle-cmd-norm for 100% MIL (non-AB)
    afterburner_throttle_cmd: float  # fcs/throttle-cmd-norm for full AB
    use_native_trim: bool            # True when JSBSim do_trim() converges with FCS active
    elevator_pos_sign: float         # multiplier on fcs/elevator-pos-norm so +1 = TE up
    aileron_rad_max: Optional[float] # if set, normalize left/right-aileron-pos-rad by this
    tef_prop: str                    # trailing-edge flap / flaperon deflection property
    tef_scale: float                 # divisor (with sign) so +1 = TE up
    lef_prop: str                    # leading-edge flap position (0..1, 1 = down)
    speedbrake_binary: bool          # True when FCS switch tests speedbrake-cmd-norm eq 1
    speedbrake_drag_cd: Optional[float] = None  # if set, bypass stock SB aero and apply pure drag
    airborne_rudder_hook_assist: bool = False  # F-16 yaw FBW keeps rudder near neutral; use hook for aero
    sim_tvc: bool = False            # True: this sim drives the nozzle via propulsion/engine/pitch-angle-rad


_F16_PROFILE = _ModelProfile(
    # F100-PW-229 uses augmethod=2 and fcs/throttle1 has gain=2:
    # throttle-cmd-norm 0..0.5 -> throttle-pos-norm 0..1.0 (idle..100% MIL),
    # throttle-cmd-norm 0.5..1.0 -> throttle-pos-norm 1.0..2.0 (afterburner).
    throttle_props=("fcs/throttle-cmd-norm",),
    mil_throttle_cmd=0.5,
    afterburner_throttle_cmd=1.0,
    use_native_trim=True,
    elevator_pos_sign=-1.0,
    aileron_rad_max=F16_MAX_AILERON_RAD,
    tef_prop="fcs/tef-control",
    tef_scale=-1.0,
    lef_prop="fcs/lef-control",
    speedbrake_binary=True,
    speedbrake_drag_cd=F16_SPEEDBRAKE_CD,
    airborne_rudder_hook_assist=True,
    sim_tvc=True,
)

_F22_PROFILE = _ModelProfile(
    # F119-PW-1 uses augmethod=1 (augments only above ~0.99 throttle) on twin engines.
    throttle_props=("fcs/throttle-cmd-norm", "fcs/throttle-cmd-norm[1]"),
    mil_throttle_cmd=0.98,
    afterburner_throttle_cmd=1.0,
    use_native_trim=False,
    elevator_pos_sign=1.0,
    aileron_rad_max=None,
    tef_prop="fcs/tef-pos-deg",
    tef_scale=-MAX_SURFACE_DEFLECTION_TEF_DEG,
    lef_prop="fcs/lef-pos-norm",
    speedbrake_binary=False,
)

_MODEL_PROFILES: dict[str, _ModelProfile] = {
    "f16": _F16_PROFILE,
    "f22": _F22_PROFILE,
}

FLIGHT_TUNING_DEFAULTS: dict[str, float] = {
    "ias_authority_ref_kts": 250.0,
    "ias_authority_floor_kts": 60.0,
    "ias_authority_exponent": 0.65,
    "pitch_authority_min": 1.0,
    "pitch_authority_max": 1.35,
    "roll_authority_min": 0.65,
    "roll_authority_max": 1.15,
    "slow_ias_boost_kts": 120.0,
    "slow_ias_boost_factor": 1.12,
    "pitch_trim_gain": 0.55,
    "max_commanded_g": 9.0,
    "high_speed_pitch_ref_kts": 640.0,
    "g_limit_soft_g": 8.85,
    "g_filter_tau_s": 0.08,
    "g_reg_ki": 0.5,
    "g_reg_kp": 0.4,
    "g_backstop_offset_g": 0.2,
    "g_reg_recover_per_s": 3.0,
    "g_backstop_span_g": 0.6,
    "max_pitch_up_aoa_deg": 22.0,
    "aoa_limit_soft_deg": 16.0,
    "high_pitch_attitude_soft_deg": 55.0,
    "high_pitch_attitude_hard_deg": 78.0,
    "tvc_max_deg": 20.0,
    "tvc_stick_deadband": 0.5,
    "tvc_rate_dps": 60.0,
    "tvc_full_authority_below_kts": 250.0,
    "tvc_zero_authority_above_kts": 500.0,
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
        self._requested_model = str(flight_cfg.get("jsbsim_model", DEFAULT_MODEL))
        rate = float(flight_cfg.get("rate_hz", DEFAULT_RATE_HZ))
        self._rate_hz = rate if rate > 0 else DEFAULT_RATE_HZ
        self._frame = frame
        self._terrain_fn = terrain_height_fn

        self.model_name_used: str = ""
        self.model_source: str = ""
        self.trim_info: dict = {}
        self.cg_height_m: float = 0.0   # CG height above the wheel contact plane
        self.gear_geometry: Optional[GearGeometry] = None   # static-rest reference for strut compression
        self._gear_units: Optional[tuple[int, int, int]] = None   # JSBSim unit index: nose, left, right
        self._fdm: Optional[jsbsim.FGFDMExec] = None
        self._root: str = ""
        self._profile: _ModelProfile = _F16_PROFILE
        self._accumulator = 0.0
        self._sim_time = 0.0
        self._missing: set[str] = set()
        self._last_terrain_m = 0.0
        self._clamped = False
        self._over_g_s = 0.0
        self._g_filt = 1.0
        self._g_reg = 1.0
        self._sb_pos = 0.0
        self._rudder_cmd_norm = 0.0  # slewed pilot rudder (−1..1, JSBSim rudder-cmd sign)
        self._ground_offset_m = 0.0
        self._last_state = AircraftState()
        self._last_reset: Optional[tuple] = None
        self._trim_throttle = 0.25
        self._crashed = False
        self._crash_reason = ""
        self._crash_details = ""
        self._was_airborne = False
        self._aoa_limit_off = False
        self._tvc_pos = 0.0
        self._runway = self._load_runway_config(config)
        self._tune = dict(FLIGHT_TUNING_DEFAULTS)
        for key, default in FLIGHT_TUNING_DEFAULTS.items():
            if key in flight_cfg:
                try:
                    self._tune[key] = float(flight_cfg[key])
                except (TypeError, ValueError):
                    self._tune[key] = default
        self._tvc_enabled = bool(flight_cfg.get("tvc", True))
        autotrim_tune = {k: v for k, v in flight_cfg.items() if k in AUTOTRIM_DEFAULTS}
        self._autotrim_default = bool(flight_cfg.get("autotrim", True))
        self._autotrim = PitchAutotrim(autotrim_tune, enabled=self._autotrim_default)
        self._autotrim_supported = True
        self._native_pitch_trim = 0.0
        rollhold_tune = {k: v for k, v in flight_cfg.items() if k in ROLLHOLD_DEFAULTS}
        self._rollhold_default = bool(flight_cfg.get("roll_hold", True))
        self._rollhold = RollHold(rollhold_tune, enabled=self._rollhold_default)
        self._autoland = AutoLand()
        self._autoland_engaged_prev = False
        self._prev_gamma: Optional[float] = None
        self._n_bias = 0.0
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

    def _weight_on_wheels(self, agl_m: float) -> bool:
        """True while the landing gear is really carrying the aircraft.

        JSBSim only refreshes ``gear/wow`` while the gear is extended; with the
        gear retracted it keeps whatever value it had last. A jet that retracted
        its gear on the ground would therefore report weight-on-wheels for the
        whole flight. Trust the flag only with the gear extended and the CG
        within reach of the ground.
        """
        if self._get("gear/gear-pos-norm", 1.0) <= GEAR_UP_POS:
            return False
        if agl_m > WOW_MAX_AGL_M:
            return False
        return self._get("gear/wow") > 0.5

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

    @property
    def tvc_enabled(self) -> bool:
        """True when the sim drives the pitch nozzle (f16 model with ``[flight] tvc`` on)."""
        return self._profile.sim_tvc and self._tvc_enabled

    def _tvc_authority(self, ias_kts: float) -> float:
        """1 at low speed, fading to 0 at high dynamic pressure where the stabilators are enough."""
        t = self._tune
        lo, hi = t["tvc_full_authority_below_kts"], t["tvc_zero_authority_above_kts"]
        return _clamp((hi - ias_kts) / max(1.0, hi - lo), 0.0, 1.0)

    def _update_tvc(self, shaped_pitch: float, ias_kts: float, dt: float, gear_cmd_down: bool = False) -> None:
        """Slew the pitch nozzle toward the shaped stick command and push it to JSBSim.

        ``_tvc_pos`` is -1..1 with +1 = nose-up thrust deflection. The command is the
        already-limited pitch command beyond ``tvc_stick_deadband``, so normal pulls fly
        exactly as before, a centered stick returns the nozzle to zero,
        and with the AoA limiter on the nozzle fades out together with the stick.
        The nozzle is locked at zero on the ground and while the gear is down or commanded down.
        """
        if not self.tvc_enabled:
            return
        t = self._tune
        locked = gear_cmd_down or self._last_state.on_ground or self._get("gear/gear-pos-norm") > 0.05
        cmd = _clamp(shaped_pitch, -1.0, 1.0)
        db = _clamp(t["tvc_stick_deadband"], 0.0, 0.95)
        cmd = math.copysign(max(0.0, abs(cmd) - db) / (1.0 - db), cmd)
        target = 0.0 if locked else cmd * self._tvc_authority(ias_kts)
        max_step = math.radians(t["tvc_rate_dps"]) * max(0.0, dt) / max(1e-6, math.radians(t["tvc_max_deg"]))
        self._tvc_pos += _clamp(target - self._tvc_pos, -max_step, max_step)
        self._set("propulsion/engine/pitch-angle-rad", -self._tvc_pos * math.radians(t["tvc_max_deg"]))

    @property
    def aoa_limit_off(self) -> bool:
        """True while the AoA/G limiter override is active (airborne only)."""
        return self._aoa_limit_off

    def _display_aoa_deg(self, aoa: float) -> float:
        """True ``aero/alpha-deg`` wrapped to (-180, 180]; post-stall values read as flown."""
        return wrap_angle_deg(aoa)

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
        raw_candidates = [
            (BUNDLED_ROOT, self._requested_model),
            (default_root, self._requested_model),
        ]
        raw_candidates += [(default_root, name) for name in FALLBACK_MODELS]
        seen: set[tuple[str, str]] = set()
        out: list[tuple[str, str]] = []
        for root, name in raw_candidates:
            key = (root, name)
            if key in seen:
                continue
            seen.add(key)
            if os.path.isfile(os.path.join(root, "aircraft", name, f"{name}.xml")):
                out.append(key)
        return out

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
            self._profile = _MODEL_PROFILES.get(name, _F16_PROFILE)
            self._trim_throttle = 0.5 * self._profile.mil_throttle_cmd
            return
        raise RuntimeError("No usable JSBSim aircraft model found: " + "; ".join(errors))

    def _set_throttle(self, cmd: float) -> None:
        for prop in self._profile.throttle_props:
            self._set(prop, cmd)

    def _set_brakes(self, cmd: float) -> None:
        self._set("fcs/left-brake-cmd-norm", cmd)
        self._set("fcs/right-brake-cmd-norm", cmd)
        self._set("fcs/center-brake-cmd-norm", cmd * self._nose_squat_authority())

    def _nose_squat_authority(self) -> float:
        """1 -> 0 as the nose strut squats through its working stroke.

        JSBSim's F-16 nose strut has no bump stop, so hard braking or full nose-down
        stick on the ground at speed squats it by 0.7-0.9 m and pitches the jet to
        -9/-10 deg, further than the drawn F-22 nose gear can follow while staying outside
        the fuselage. The nose brake and nose-down pilot pitch command fade out with squat,
        which acts as the strut's stroke limit.
        """
        geom = self.gear_geometry
        comp = self._read_gear_compression_m()
        if geom is None or comp is None:
            return 1.0
        squat = comp[0] - geom.rest_compression_m[0]
        span = NOSE_SQUAT_FADE_END_M - NOSE_SQUAT_FADE_START_M
        return _clamp((NOSE_SQUAT_FADE_END_M - squat) / span, 0.0, 1.0)

    def _nose_wheelbase_m(self) -> Optional[float]:
        geom = self.gear_geometry
        if geom is None:
            return None
        nose_fwd = geom.contacts_m[0][0]
        main_fwd = 0.5 * (geom.contacts_m[1][0] + geom.contacts_m[2][0])
        return nose_fwd - main_fwd

    def _ground_steer_limit_deg(self) -> float:
        """Largest nose-wheel angle the pilot may command on the ground at the current speed.

        Steering is the only thing that yaws the jet at taxi speed. A steered turn that
        holds more than a few tenths of a G laterally unloads the outer main gear and rolls
        the jet onto a wing (see docs/FLIGHT_TUNING.md, ground steering). The bicycle
        relation ``v^2 * tan(delta) / wheelbase`` bounds that lateral G before the sideslip
        builds. Above 60 kt the bound is tighter than the jet's actual yaw response, so the
        angle is held at ``GROUND_STEER_FLOOR_DEG`` there instead.
        """
        limit = GROUND_STEER_MAX_DEG
        wheelbase = self._nose_wheelbase_m()
        if wheelbase is None or wheelbase <= 0.0:
            return limit
        vg_fps = max(0.0, self._get("velocities/vg-fps"))
        v_mps = max(0.5, vg_fps * FT_TO_M)
        bound_deg = math.degrees(math.atan(GROUND_STEER_MAX_LAT_G * G_MPS2 * wheelbase / (v_mps * v_mps)))
        floor_deg = float(np.interp(vg_fps * FPS_TO_KTS, GROUND_STEER_FLOOR_KTS, GROUND_STEER_FLOOR_DEG))
        return min(limit, max(bound_deg, floor_deg))

    def _ground_steer_command(self, yaw: float) -> float:
        """Nose-steer command on the ground: the pilot's yaw limited to the speed-dependent angle."""
        vg_fps = max(0.0, self._get("velocities/vg-fps"))
        sched_deg = float(np.interp(vg_fps, NOSE_STEER_SCHEDULE_FPS, NOSE_STEER_SCHEDULE_DEG))
        max_cmd = _clamp(self._ground_steer_limit_deg() / sched_deg, 0.0, 1.0)
        return _clamp(yaw, -max_cmd, max_cmd)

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
        self._missing.clear()
        self._accumulator = 0.0
        self._sim_time = 0.0
        self._crashed = False
        self._crash_reason = ""
        self._crash_details = ""
        self._clamped = False
        self._over_g_s = 0.0
        self._g_filt = 1.0
        self._g_reg = 1.0
        self._sb_pos = 0.0
        self._rudder_cmd_norm = 0.0
        self._tvc_pos = 0.0
        self._was_airborne = not on_ground
        self._last_reset = (lat, lon, alt_msl_m, heading_deg, speed_kts, on_ground)
        x, y = self._frame.to_local(lat, lon)
        terrain_m = self._terrain_at(x, y)
        if not on_ground:
            self._ensure_gear_geometry(lat, lon, terrain_m, heading_deg)
        if on_ground:
            self._reset_on_ground(lat, lon, terrain_m, heading_deg, speed_kts)
        else:
            alt = max(alt_msl_m, terrain_m + 30.0)
            self._reset_airborne(lat, lon, alt, terrain_m, heading_deg, speed_kts)
        self._reset_autotrim(on_ground)
        self._rollhold.enabled = self._rollhold_default
        self._rollhold.reset()
        self._autoland.reset()
        self._autoland_engaged_prev = False
        self._last_state = self._read_state()
        return self._last_state

    def _reset_autotrim(self, on_ground: bool) -> None:
        """Restart the autotrim controller from the solved trim (or neutral on the ground)."""
        self._autotrim.enabled = self._autotrim_default
        self._autotrim_supported = "fcs/pitch-trim-cmd-norm" not in self._missing
        trim_cmd = 0.0 if on_ground else self._get("fcs/pitch-trim-cmd-norm")
        self._native_pitch_trim = trim_cmd
        self._autotrim.reset(-trim_cmd)
        self._prev_gamma = None
        self._n_bias = 0.0
        if not on_ground:
            # The solved trim is steady, so the kinematic load factor is cos(gamma).
            gamma = _finite(self._get("flight-path/gamma-rad"), 0.0)
            self._n_bias = _clamp(self._path_normal_load_g(0.0) - math.cos(gamma), -N_BIAS_LIMIT_G, N_BIAS_LIMIT_G)
            self._prev_gamma = None

    def _terrain_at(self, x_m: float, y_m: float) -> float:
        """Ground height MSL; falls back to the last good value rather than following the jet."""
        try:
            value = float(self._terrain_fn(x_m, y_m))
        except Exception:  # noqa: BLE001 - terrain must never kill the sim
            value = float("nan")
        if math.isfinite(value):
            self._last_terrain_m = value
        return self._last_terrain_m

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
        self._set("fcs/fbw-override", 1.0 if self._aoa_limit_off else 0.0)
        f["propulsion/set-running"] = -1
        f["position/terrain-elevation-asl-ft"] = terrain_m / FT_TO_M
        f.run_ic()
        f["position/terrain-elevation-asl-ft"] = terrain_m / FT_TO_M

    def _min_gear_agl_ft(self) -> float:
        f = self._fdm
        count = int(f["gear/num-units"])
        agls: list[float] = []
        for i in range(count):
            # STRUCTURE contact points (e.g. wingtips/intake in F-16) omit AGL-ft;
            # only BOGEY landing-gear units expose it.
            try:
                agls.append(f[f"gear/unit[{i}]/AGL-ft"])
            except KeyError:
                continue
        return min(agls) if agls else f["position/h-agl-ft"]

    def _reset_on_ground(
        self, lat: float, lon: float, terrain_m: float, heading_deg: float, speed_kts: float
    ) -> None:
        start_alt = terrain_m + 6.0
        self._apply_ic(lat, lon, start_alt, terrain_m, heading_deg, speed_kts, True)
        drop_m = self._min_gear_agl_ft() * FT_TO_M
        self._apply_ic(lat, lon, start_alt - drop_m, terrain_m, heading_deg, speed_kts, True)
        f = self._fdm
        self._set_throttle(0.0)
        self._set_brakes(1.0)
        for _ in range(int(GROUND_SETTLE_S * self._rate_hz)):
            f.run()
        self._set_brakes(0.0)
        self.cg_height_m = max(0.0, f["position/h-agl-ft"] * FT_TO_M)
        self._ground_offset_m = self.cg_height_m
        self.trim_info = {"mode": "ground", "settled_s": GROUND_SETTLE_S}
        self._capture_gear_geometry()

    def _find_gear_units(self) -> Optional[tuple[int, int, int]]:
        """JSBSim indices of the nose, left-main and right-main BOGEY units."""
        f = self._fdm
        units = f.get_ground_reactions()
        bogeys: list[tuple[int, float, float]] = []
        for i in range(int(f["gear/num-units"])):
            try:
                f[f"gear/unit[{i}]/compression-ft"]
                f[f"gear/unit[{i}]/AGL-ft"]
            except KeyError:
                continue
            fwd, right = self._gear_unit_offset_m(units.get_gear_unit(i))
            bogeys.append((i, fwd, right))
        if len(bogeys) != 3:
            return None
        nose = max(bogeys, key=lambda b: b[1])
        mains = sorted((b for b in bogeys if b is not nose), key=lambda b: b[2])
        return nose[0], mains[0][0], mains[1][0]

    def _gear_unit_offset_m(self, unit: Any) -> tuple[float, float]:
        """(forward, right) offset in metres of a gear unit from the CG (JSBSim structural frame is aft/right/up)."""
        loc = np.asarray(unit.get_location(), dtype=float).ravel()
        sx, sy = float(loc[0]), float(loc[1])
        cg_x_in = self._get("inertia/cg-x-in")
        return -(sx - cg_x_in) * 0.0254, sy * 0.0254

    def _read_gear_compression_m(self) -> Optional[tuple[float, ...]]:
        if self._gear_units is None:
            return None
        return tuple(self._get(f"gear/unit[{i}]/compression-ft") * FT_TO_M for i in self._gear_units)

    def _capture_gear_geometry(self) -> None:
        """Record the settled on-ground pose and strut compression as the drawn gear's rest reference."""
        self._gear_units = self._find_gear_units()
        self.gear_geometry = None
        if self._gear_units is None:
            return
        comp = self._read_gear_compression_m()
        units = self._fdm.get_ground_reactions()
        contacts = tuple(self._gear_unit_offset_m(units.get_gear_unit(i)) for i in self._gear_units)
        self.gear_geometry = GearGeometry(
            contacts_m=contacts,
            rest_compression_m=tuple(comp),
            rest_pitch_deg=self._get("attitude/theta-deg"),
            rest_roll_deg=self._get("attitude/phi-deg"),
        )

    def _ensure_gear_geometry(self, lat: float, lon: float, terrain_m: float, heading_deg: float) -> None:
        """Measure the static-rest gear reference on a scratch FDM when no ground reset has done so yet."""
        if self.gear_geometry is not None:
            return
        live = self._fdm
        saved = (self.cg_height_m, self._ground_offset_m, self.trim_info, self._missing.copy())
        try:
            self._fdm = self._load_fdm(self._root, self.model_name_used)
            self._reset_on_ground(lat, lon, terrain_m, heading_deg, 0.0)
        finally:
            self._fdm = live
            self.cg_height_m, self._ground_offset_m, self.trim_info, self._missing = saved

    def _reset_airborne(
        self, lat: float, lon: float, alt_m: float, terrain_m: float,
        heading_deg: float, speed_kts: float,
    ) -> None:
        """Trim the aircraft for steady level flight with its FCS active."""
        if self._profile.use_native_trim:
            if self._reset_airborne_native_trim(lat, lon, alt_m, terrain_m, heading_deg, speed_kts):
                return
        self._reset_airborne_iterative(lat, lon, alt_m, terrain_m, heading_deg, speed_kts)

    def _reset_airborne_native_trim(
        self, lat: float, lon: float, alt_m: float, terrain_m: float,
        heading_deg: float, speed_kts: float,
    ) -> bool:
        """Use JSBSim's built-in trim solver (works cleanly with the F-16 FBW FCS)."""
        f = self._fdm
        self._apply_ic(lat, lon, alt_m, terrain_m, heading_deg, speed_kts, False)
        method = ""
        for mode, label in ((1, "jsbsim-full"), (0, "jsbsim-longitudinal")):
            try:
                f.do_trim(mode)
                method = label
                break
            except Exception:  # noqa: BLE001 - fall back to next trim mode
                self._apply_ic(lat, lon, alt_m, terrain_m, heading_deg, speed_kts, False)
        if not method:
            return False
        throttle = _clamp(
            self._get("fcs/throttle-cmd-norm"), 0.0, self._profile.afterburner_throttle_cmd
        )
        self._trim_throttle = throttle
        self._ground_offset_m = 0.0
        self._set_throttle(throttle)
        gamma = math.degrees(
            math.atan2(f["velocities/h-dot-fps"], max(f["velocities/vt-fps"], 1.0))
        )
        self.trim_info = {
            "mode": "airborne",
            "method": method,
            "alpha_deg": self._get("aero/alpha-deg"),
            "throttle_cmd": throttle,
            "pitch_trim_cmd": self._get("fcs/pitch-trim-cmd-norm"),
            "residual_gamma_deg": gamma,
            "residual_accel_kts_s": 0.0,
        }
        return True

    def _reset_airborne_iterative(
        self, lat: float, lon: float, alt_m: float, terrain_m: float,
        heading_deg: float, speed_kts: float,
    ) -> None:
        """Iteratively find alpha + throttle for ~level flight (for FCS loops where do_trim fails)."""
        f = self._fdm
        mil = self._profile.mil_throttle_cmd
        alpha = 4.5
        throttle = _clamp(self._trim_throttle, 0.1 * mil, mil)
        gamma = 0.0
        accel = 0.0
        for _ in range(TRIM_ITERATIONS):
            self._apply_ic(lat, lon, alt_m, terrain_m, heading_deg, speed_kts, False, alpha)
            self._set_throttle(throttle)
            steps = int(TRIM_RUN_S * self._rate_hz)
            for _s in range(steps):
                f.run()
            gamma = math.degrees(math.atan2(f["velocities/h-dot-fps"], max(f["velocities/vt-fps"], 1.0)))
            accel = (f["velocities/vc-kts"] - speed_kts) / TRIM_RUN_S
            alpha = _clamp(alpha - 0.7 * gamma, 1.0, 12.0)
            throttle = _clamp(throttle - 0.05 * accel * mil, 0.1 * mil, mil)
        self._trim_throttle = throttle
        self._apply_ic(lat, lon, alt_m, terrain_m, heading_deg, speed_kts, False, alpha)
        self._ground_offset_m = 0.0
        self._set_throttle(throttle)
        self.trim_info = {
            "mode": "airborne",
            "method": "iterative",
            "alpha_deg": alpha,
            "throttle_cmd": throttle,
            "residual_gamma_deg": gamma,
            "residual_accel_kts_s": accel,
        }

    @property
    def trim_throttle(self) -> float:
        """Throttle (0..1, non-afterburner) found by the last airborne trim."""
        return _clamp(self._trim_throttle / self._profile.mil_throttle_cmd, 0.0, 1.0)

    @property
    def autotrim_enabled(self) -> bool:
        return self._autotrim.enabled and self._autotrim_supported

    @property
    def autotrim_status(self) -> str:
        """Short HUD string: ``OFF`` or the controller state (ON, HOLD, STICK, AOA, ...)."""
        if not self.autotrim_enabled:
            return "OFF"
        return self._autotrim.status

    @property
    def rollhold_status(self) -> str:
        """Short HUD string: ``OFF`` or LVL / HOLD / STICK / STBY."""
        return self._rollhold.status if self._rollhold.enabled else "OFF"

    @property
    def autoland_enabled(self) -> bool:
        return self._autoland.engaged

    @property
    def autoland_status(self) -> str:
        return self._autoland.status

    @property
    def autotrim_demand(self) -> float:
        """Current nose-up trim demand (-1..1) written to the pitch channel."""
        return self._autotrim.output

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
        self._apply_controls(controls, dt)
        self._update_terrain()
        step_s = 1.0 / self._rate_hz
        self._accumulator += dt
        max_steps = int(math.ceil(MAX_FRAME_DT_S * self._rate_hz)) + 1
        steps = 0
        while self._accumulator >= step_s and steps < max_steps:
            if self._profile.speedbrake_drag_cd is not None and self._sb_pos > 0.0:
                self._apply_speedbrake_drag()
            elif (
                self._profile.airborne_rudder_hook_assist
                and not self._weight_on_wheels(self._last_state.alt_agl_m)
                and abs(self._rudder_cmd_norm) > 1e-5
            ):
                self._apply_f16_airborne_rudder()
            elif self._profile.speedbrake_drag_cd is not None:
                self._set("external_reactions/hook/magnitude", 0.0)
            self._fdm.run()
            self._accumulator -= step_s
            self._sim_time += step_s
            steps += 1
        self._accumulator = min(self._accumulator, step_s)
        nz = _finite(self._get("accelerations/Nz", 1.0), 1.0)
        if abs(nz) > OVER_G_LIMIT:
            self._over_g_s += dt
            if self._over_g_s >= OVER_G_CRASH_S:
                self._trigger_crash("over_g", "structural_overload")
        else:
            self._over_g_s = max(0.0, self._over_g_s - dt * OVER_G_RECOVER_RATE)
        return self._finish_step()

    def _finish_step(self) -> AircraftState:
        if not self._state_is_finite():
            self.reset(*self._last_reset)
            return self._last_state
        self._clamp_to_terrain()
        self._check_below_ground()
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

    def _shape_pitch_command(self, pitch: float, ias_kts: float, limit_aoa_g: bool = True) -> float:
        """Limit nose-up authority with speed, G, AoA, and extreme pitch attitude.

        ``limit_aoa_g=False`` (AOA LIMIT OFF) skips the G and AoA limits; the speed
        scaling and the pitch-attitude fade still apply.
        """
        p = _clamp(pitch, -1.0, 1.0)
        t_hs = self._tune
        scale = self._ias_authority_scale(ias_kts, "pitch")
        if ias_kts > t_hs["high_speed_pitch_ref_kts"]:
            scale *= (t_hs["high_speed_pitch_ref_kts"] / ias_kts) ** 3
        p *= scale
        if p <= 0.0:
            return p
        t = self._tune
        if limit_aoa_g:
            over = max(0.0, self._g_filt - t["g_limit_soft_g"])
            p = min(p, _clamp(self._g_reg - t["g_reg_kp"] * over, 0.0, 1.0) * scale)
            bs = t["max_commanded_g"] + t["g_backstop_offset_g"]
            if self._g_filt > bs:
                x = _clamp((self._g_filt - bs) / max(0.1, t["g_backstop_span_g"]), 0.0, 1.0)
                p *= 1.0 - x * x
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

    def _path_normal_load_g(self, dt: float) -> float:
        """Load factor normal to the flight path (1.0 in level unaccelerated flight).

        The fast signal is the accelerometer: body ``Nz``/``Nx`` (aero + thrust, G)
        rotated by the angle of attack, which removes the thrust/drag component along
        the velocity. Its small, condition-dependent bias is removed with a slow
        complementary filter against the kinematic value ``cos(gamma) + V*gamma_dot/g``,
        so that exactly 1.0 means a level (constant flight path angle) trajectory.
        """
        nz = _finite(self._get("accelerations/Nz", 1.0), 1.0)
        nx = _finite(self._get("accelerations/Nx", 0.0), 0.0)
        alpha = math.radians(_clamp(wrap_angle_deg(self._get("aero/alpha-deg")), -60.0, 60.0))
        n_accel = nz * math.cos(alpha) + nx * math.sin(alpha)
        gamma = _finite(self._get("flight-path/gamma-rad"), 0.0)
        phi_deg = wrap_angle_deg(self._get("attitude/phi-deg"))
        bank = abs(phi_deg)
        if bank < 90.0:
            # Sideforce in uncoordinated banked turns adds earth-vertical lift
            # (-Ny * sin(phi) * cos(theta)). Fold it into n_accel scaled by the
            # effective cos(bank) to match autotrim's capped 1/cos(bank) command.
            ny = _finite(self._get("accelerations/Ny", 0.0), 0.0)
            phi = math.radians(phi_deg)
            theta = math.radians(wrap_angle_deg(self._get("attitude/theta-deg")))
            cap = max(1.0, self._autotrim.tune["autotrim_bank_max_g"])
            cos_eff = max(math.cos(phi), 1.0 / cap)
            fade = _clamp((90.0 - bank) / 10.0, 0.0, 1.0)
            n_accel += -ny * math.sin(phi) * math.cos(theta) / cos_eff * fade
        if self._prev_gamma is not None and dt > 0.0 and bank < N_BIAS_MAX_BANK_DEG:
            # The kinematic value only sees the vertical-plane load, so it is a valid
            # reference only in near-level flight; in a bank the estimate is held.
            gamma_dot = (gamma - self._prev_gamma) / dt
            vt = max(0.0, _finite(self._get("velocities/vt-fps")))
            n_kin = math.cos(gamma) + vt * gamma_dot / G_FPS2
            alpha_f = 1.0 - math.exp(-dt / N_BIAS_TAU_S)
            target = _clamp(n_accel - n_kin, -N_BIAS_LIMIT_G, N_BIAS_LIMIT_G)
            self._n_bias += alpha_f * (target - self._n_bias)
        self._prev_gamma = gamma
        return n_accel - self._n_bias

    def _run_autotrim(self, c: ControlInputs, dt: float, stick: float) -> None:
        if not self.autotrim_enabled:
            self._set("fcs/pitch-trim-cmd-norm", self._native_pitch_trim)
            return
        state = self._last_state
        demand = self._autotrim.update(AutotrimInputs(
            dt=dt,
            n_meas=self._path_normal_load_g(dt),
            pitch_rate=_finite(self._get("velocities/q-aero-rad_sec")),
            stick=stick,
            manual_trim=_clamp(c.pitch_trim, -1.0, 1.0),
            ias_kts=_finite(self._get("velocities/vc-kts")),
            tas_kts=_finite(self._get("velocities/vtrue-kts")),
            aoa_deg=wrap_angle_deg(self._get("aero/alpha-deg")),
            aoa_limit_deg=self._tune["aoa_limit_soft_deg"],
            bank_deg=wrap_angle_deg(self._get("attitude/phi-deg")),
            pitch_deg=wrap_angle_deg(self._get("attitude/theta-deg")),
            on_ground=state.on_ground,
        ))
        self._set("fcs/pitch-trim-cmd-norm", -demand)

    def _set_speedbrake(self, cmd: float, gear_down: bool, dt: float) -> None:
        """Apply speedbrake command.

        JSBSim's stock F-16 speedbrake tables inject huge positive lift
        (CLDsb ~= +0.37/rad) and negative drag at low/negative AoA, forcing
        the 1-G loop to drop the nose 4-6 deg on extension. For profiles that
        set ``speedbrake_drag_cd``, keep the stock FCS speedbrake retracted
        and apply pure drag along -V through the CG-located hook reaction.
        """
        p = self._profile
        sb = _clamp(cmd, 0.0, 1.0)
        if p.speedbrake_drag_cd is None:
            if p.speedbrake_binary:
                sb = 1.0 if sb >= 0.5 else 0.0
            self._set("fcs/speedbrake-cmd-norm", sb)
            return
        self._set("fcs/speedbrake-cmd-norm", 0.0)
        target = (1.0 if sb >= 0.5 else 0.0) if p.speedbrake_binary else sb
        if gear_down:
            target *= F16_SPEEDBRAKE_GEAR_DOWN_MAX
        if dt > 0.0:
            step = F16_SPEEDBRAKE_RATE_PER_S * dt
            if self._sb_pos < target:
                self._sb_pos = min(target, self._sb_pos + step)
            elif self._sb_pos > target:
                self._sb_pos = max(target, self._sb_pos - step)
        self._apply_speedbrake_drag()

    def _apply_speedbrake_drag(self) -> None:
        cd_sb = self._profile.speedbrake_drag_cd
        if cd_sb is None:
            return
        if self._sb_pos <= 0.0:
            self._set("external_reactions/hook/magnitude", 0.0)
            return
        qbar = max(0.0, _finite(self._get("aero/qbar-psf"), 0.0))
        sw = max(0.0, _finite(self._get("metrics/Sw-sqft"), 0.0))
        drag_lbs = qbar * sw * cd_sb * self._sb_pos
        alpha = _finite(self._get("aero/alpha-rad"), 0.0)
        beta = _finite(self._get("aero/beta-rad"), 0.0)
        ca, sa = math.cos(alpha), math.sin(alpha)
        cb, sb = math.cos(beta), math.sin(beta)
        self._set("external_reactions/hook/location-x-in", _finite(self._get("inertia/cg-x-in"), 0.0))
        self._set("external_reactions/hook/location-y-in", _finite(self._get("inertia/cg-y-in"), 0.0))
        self._set("external_reactions/hook/location-z-in", _finite(self._get("inertia/cg-z-in"), 0.0))
        self._set("external_reactions/hook/x", -ca * cb)
        self._set("external_reactions/hook/y", -sb)
        self._set("external_reactions/hook/z", -sa * cb)
        self._set("external_reactions/hook/magnitude", drag_lbs)

    def _slew_rudder_command(self, yaw: float, dt: float) -> None:
        """Rate-limit the pilot rudder command to match the F-16 rudder kinematic."""
        target = 0.0 if abs(yaw) < 1e-6 else _clamp(-yaw, -1.0, 1.0)
        if dt <= 0.0:
            self._rudder_cmd_norm = target
            return
        step = F16_RUDDER_RATE_NORM_PER_S * dt
        if self._rudder_cmd_norm < target:
            self._rudder_cmd_norm = min(target, self._rudder_cmd_norm + step)
        elif self._rudder_cmd_norm > target:
            self._rudder_cmd_norm = max(target, self._rudder_cmd_norm - step)

    def _apply_f16_airborne_rudder(self) -> None:
        """Apply rudder aerodynamics the stock F-16 yaw FBW fails to surface-deflect in the air."""
        if not self._profile.airborne_rudder_hook_assist:
            return
        if self._weight_on_wheels(self._last_state.alt_agl_m):
            return
        cmd_rad = self._rudder_cmd_norm * F16_RUDDER_MAX_RAD
        if abs(cmd_rad) < 1e-5:
            return
        qbar = max(0.0, _finite(self._get("aero/qbar-psf"), 0.0))
        sw = max(0.0, _finite(self._get("metrics/Sw-sqft"), 0.0))
        bw = max(0.0, _finite(self._get("metrics/bw-ft"), 0.0))
        if qbar <= 0.0 or sw <= 0.0 or bw <= 0.0:
            return
        side_lbs = F16_RUDDER_CY_PER_RAD * cmd_rad * qbar * sw
        moment_ftlb = F16_RUDDER_CN_PER_RAD * cmd_rad * qbar * sw * bw
        if abs(side_lbs) < 1e-2:
            return
        arm_ft = moment_ftlb / side_lbs
        cg_x = _finite(self._get("inertia/cg-x-in"), 0.0)
        self._set("external_reactions/hook/location-x-in", cg_x + arm_ft * 12.0)
        self._set("external_reactions/hook/location-y-in", 0.0)
        self._set("external_reactions/hook/location-z-in", _finite(self._get("inertia/cg-z-in"), 0.0))
        self._set("external_reactions/hook/x", 0.0)
        # Body +Y is positive; negate side_lbs so yaw-right pedal matches stock JSBSim rudder sign.
        self._set("external_reactions/hook/y", -1.0 if side_lbs >= 0.0 else 1.0)
        self._set("external_reactions/hook/z", 0.0)
        self._set("external_reactions/hook/magnitude", abs(side_lbs))

    def _apply_controls(self, c: ControlInputs, dt: float = 0.0) -> None:
        p = self._profile
        nz_raw = _finite(self._get("accelerations/Nz", 1.0), 1.0)
        tau = max(0.0, self._tune["g_filter_tau_s"])
        if dt > 0.0 and tau > 0.0:
            self._g_filt += (nz_raw - self._g_filt) * (1.0 - math.exp(-dt / tau))
        elif tau <= 0.0:
            self._g_filt = nz_raw
        if dt > 0.0:
            tr = self._tune
            if c.pitch > 0.05 and not self._autoland.engaged:
                self._g_reg -= tr["g_reg_ki"] * (self._g_filt - tr["g_limit_soft_g"]) * dt
            else:
                self._g_reg += tr["g_reg_recover_per_s"] * dt
            self._g_reg = _clamp(self._g_reg, 0.0, 1.0)
        ias = max(0.0, _finite(self._get("velocities/vc-kts"), self._last_state.ias_kts))
        state = self._last_state
        vs_mps = state.vs_mps
        tas_mps = max(state.tas_mps, 1.0)
        engage = bool(c.autoland) if c.autoland is not None else False
        al_out = self._autoland.update(AutoLandInputs(
            dt=max(0.0, dt),
            heading_deg=_finite(wrap_angle_deg(self._get("attitude/psi-deg"))),
            pitch_deg=_finite(wrap_angle_deg(self._get("attitude/theta-deg"))),
            roll_deg=_finite(wrap_angle_deg(self._get("attitude/phi-deg"))),
            roll_rate_dps=math.degrees(_finite(self._get("velocities/p-aero-rad_sec"))),
            pitch_rate_dps=math.degrees(_finite(self._get("velocities/q-aero-rad_sec"))),
            ias_kts=ias,
            tas_mps=tas_mps,
            vs_mps=vs_mps,
            vs_fpm=state.vs_fpm,
            alt_agl_m=state.alt_agl_m,
            on_ground=state.on_ground,
            groundspeed_kts=self._groundspeed_kts(),
            pilot_pitch=_clamp(c.pitch, -1.0, 1.0),
            pilot_roll=_clamp(c.roll, -1.0, 1.0),
            engage=engage,
        ))
        if self._autoland_engaged_prev and not self._autoland.engaged:
            trim_seed = 0.0 if state.on_ground else self._get("fcs/pitch-trim-cmd-norm")
            self._autotrim.reset(-trim_seed)
            self._rollhold.reset()
        self._autoland_engaged_prev = self._autoland.engaged
        if al_out is not None:
            pitch_cmd = self._shape_pitch_command(al_out.pitch, ias)
            self._update_tvc(0.0, ias, dt)
            roll_cmd = self._shape_roll_command(al_out.roll, ias)
            yaw = _clamp(al_out.yaw, -1.0, 1.0)
            self._set("fcs/elevator-cmd-norm", -pitch_cmd)
            self._set("fcs/aileron-cmd-norm", roll_cmd)
            self._set("fcs/rudder-cmd-norm", -yaw)
            self._set("fcs/steer-cmd-norm", yaw)
            self._set_throttle(_clamp(al_out.throttle, 0.0, 1.0) * p.mil_throttle_cmd)
            brake_cmd = _clamp(al_out.brakes, 0.0, 1.0)
            if state.on_ground:
                lat, lon = self._fdm["position/lat-geod-deg"], self._fdm["position/long-gc-deg"]
                x, y = self._frame.to_local(lat, lon)
                if not self._on_runway_surface(x, y):
                    brake_cmd = _clamp(brake_cmd + DIRT_EXTRA_BRAKE, 0.0, 1.0)
            self._set_brakes(brake_cmd)
            self._set_speedbrake(al_out.speedbrake, al_out.gear_down, dt)
            self._set("gear/gear-cmd-norm", 1.0 if al_out.gear_down else 0.0)
            self._set("fcs/pitch-trim-cmd-norm", self._native_pitch_trim)
            self._slew_rudder_command(yaw, dt)
            return

        throttle = _clamp(c.throttle, 0.0, 1.0)
        cmd = p.afterburner_throttle_cmd if c.afterburner else throttle * p.mil_throttle_cmd
        yaw = _clamp(c.yaw, -1.0, 1.0)
        brakes = _clamp(c.brakes, 0.0, 1.0)
        if c.autotrim is not None:
            self._autotrim.enabled = bool(c.autotrim)
        stick = _clamp(c.pitch, -1.0, 1.0)
        if self.autotrim_enabled:
            # Manual trim becomes a G-command bias in the autotrim loop, not a stick offset.
            stick = _clamp(stick - c.pitch_trim, -1.0, 1.0)
        self._aoa_limit_off = bool(c.aoa_limit_off) and not state.on_ground
        self._set("fcs/fbw-override", 1.0 if self._aoa_limit_off else 0.0)
        pitch_cmd = self._shape_pitch_command(stick, ias, limit_aoa_g=not self._aoa_limit_off)
        if pitch_cmd < 0.0 and state.on_ground:
            pitch_cmd *= self._nose_squat_authority()
        self._update_tvc(pitch_cmd, ias, dt, bool(c.gear_down))
        if dt > 0.0:
            self._run_autotrim(c, dt, stick)
        roll_cmd = self._shape_roll_command(_clamp(c.roll, -1.0, 1.0), ias)
        if c.roll_hold is not None:
            self._rollhold.enabled = bool(c.roll_hold)
        hold_rate = self._rollhold.update(RollHoldInputs(
            stick=_clamp(c.roll, -1.0, 1.0),
            bank_deg=_finite(wrap_angle_deg(self._get("attitude/phi-deg"))),
            roll_rate_dps=math.degrees(_finite(self._get("velocities/p-aero-rad_sec"))),
            ias_kts=ias,
            pitch_deg=_finite(wrap_angle_deg(self._get("attitude/theta-deg"))),
            on_ground=self._last_state.on_ground,
            dt=dt,
        ))
        roll_cmd = _clamp(roll_cmd + hold_rate * ROLL_RATE_NORM_PER_RAD_S, -1.0, 1.0)
        self._set("fcs/elevator-cmd-norm", -pitch_cmd)
        self._set("fcs/aileron-cmd-norm", roll_cmd)
        self._set("fcs/rudder-cmd-norm", -yaw)
        steer = self._ground_steer_command(yaw) if self._last_state.on_ground else yaw
        self._set("fcs/steer-cmd-norm", steer)
        self._set_throttle(cmd)
        brake_cmd = brakes
        if self._weight_on_wheels(self._last_state.alt_agl_m):
            lat, lon = self._fdm["position/lat-geod-deg"], self._fdm["position/long-gc-deg"]
            x, y = self._frame.to_local(lat, lon)
            if not self._on_runway_surface(x, y):
                brake_cmd = _clamp(brakes + DIRT_EXTRA_BRAKE, 0.0, 1.0)
        self._set_brakes(brake_cmd)
        # Weight on wheels holds the gear down, including after auto-land hands
        # control back with a leftover gear-up handle from the previous flight.
        gear_down = bool(c.gear_down) or bool(state.on_ground)
        self._set_speedbrake(c.speedbrake, gear_down, dt)
        self._set("gear/gear-cmd-norm", 1.0 if gear_down else 0.0)
        self._slew_rudder_command(yaw, dt)

    def _update_terrain(self) -> None:
        f = self._fdm
        x, y = self._frame.to_local(f["position/lat-geod-deg"], f["position/long-gc-deg"])
        f["position/terrain-elevation-asl-ft"] = self._terrain_at(x, y) / FT_TO_M

    def _clamp_to_terrain(self) -> None:
        """Keep the CG above ground only when gear is up (avoid snapping attitude on contact)."""
        if self._crashed:
            return
        f = self._fdm
        agl_m = f["position/h-agl-ft"] * FT_TO_M
        if self._weight_on_wheels(agl_m - self._ground_offset_m):
            self._clamped = False
            return
        min_agl = 0.35 * self._ground_offset_m if self._ground_offset_m else 0.35
        self._clamped = agl_m < min_agl
        if not self._clamped:
            return
        if f["velocities/vt-fps"] * FPS_TO_KTS > CRASH_TOUCHDOWN_IAS_KTS:
            self._trigger_crash("terrain_strike", "clamp_to_terrain")
            return
        terrain_ft = f["position/terrain-elevation-asl-ft"]
        f["position/h-sl-ft"] = terrain_ft + min_agl / FT_TO_M

    def _check_below_ground(self) -> None:
        """Crash whenever the CG is below the ground surface.

        This uses MSL height against the terrain function directly instead of JSBSim's
        ``position/h-agl-ft``, so it still fires if JSBSim's own terrain elevation or AGL
        is stale or wrong. A resting jet always has its CG above the surface (by
        ``cg_height_m``) and the slow gear-up scrape is held above it by the clamp.
        """
        if self._crashed:
            return
        f = self._fdm
        x, y = self._frame.to_local(f["position/lat-geod-deg"], f["position/long-gc-deg"])
        height_m = f["position/h-sl-ft"] * FT_TO_M - self._terrain_at(x, y)
        if height_m < BELOW_GROUND_MARGIN_M:
            self._trigger_crash("terrain_strike", "below_ground")

    def _trigger_crash(self, reason: str, source: str = "") -> None:
        if self._crashed:
            return
        self._crashed = True
        self._crash_reason = reason
        self._crash_details = self._format_crash_details(source)
        log.warning("CRASH [%s] (%s): %s", reason, source, self._crash_details)

    def _format_crash_details(self, source: str) -> str:
        f = self._fdm
        lat = f["position/lat-geod-deg"]
        lon = f["position/long-gc-deg"]
        x, y = self._frame.to_local(lat, lon)
        terrain_m = self._terrain_at(x, y)
        alt_msl_m = f["position/h-sl-ft"] * FT_TO_M
        agl_m = max(0.0, f["position/h-agl-ft"] * FT_TO_M - self._ground_offset_m)
        gear_pos = _clamp(self._get("gear/gear-pos-norm", 1.0), 0.0, 1.0)
        gear_raw = self._get("gear/gear-pos-norm", 1.0)
        wow_raw = self._get("gear/wow", 0.0)
        vs_fpm = self._read_vs_fpm()
        aoa_raw = f["aero/alpha-deg"]
        ias_kts = self._read_indicated_airspeed_kts(
            self._weight_on_wheels(agl_m) or agl_m < 0.3 or self._clamped, aoa_raw
        )
        return (
            f"source={source!r} t={self._sim_time:.2f}s "
            f"agl={agl_m:.1f}m msl={alt_msl_m:.1f}m terr={terrain_m:.1f}m "
            f"ias={ias_kts:.0f}kts vs={vs_fpm:+.0f}fpm "
            f"pitch={f['attitude/theta-deg']:.1f} roll={f['attitude/phi-deg']:.1f} "
            f"aoa={self._display_aoa_deg(aoa_raw):.1f} gear={gear_pos:.2f} "
            f"gear_raw={gear_raw:.3f} wow_raw={wow_raw:.3f} "
            f"was_airborne={self._was_airborne} clamped={self._clamped}"
        )

    def _evaluate_landing_crash(self, state: AircraftState) -> None:
        if self._crashed:
            return
        wow = self._weight_on_wheels(state.alt_agl_m) or state.on_ground
        if state.alt_agl_m > 12.0:
            self._was_airborne = True
        if wow and self._was_airborne:
            sink_fpm = -state.vs_fpm
            if sink_fpm > CRASH_SINK_FPM:
                self._trigger_crash("excessive_sink_rate", "landing_check")
            elif state.gear_pos < 0.5:
                self._trigger_crash("gear_up_landing", "landing_check")
            elif state.ias_kts > CRASH_TOUCHDOWN_IAS_KTS:
                self._trigger_crash("overspeed_touchdown", "landing_check")
            elif state.pitch_deg < -CRASH_NOSE_DOWN_DEG:
                self._trigger_crash("nose_strike", "landing_check")
            elif abs(state.roll_deg) > CRASH_MAX_ROLL_DEG:
                self._trigger_crash("wingtip_strike", "landing_check")
            elif abs(wrap_angle_deg(self._get("aero/alpha-deg"))) > CRASH_MAX_AOA_DEG and sink_fpm > 600:
                self._trigger_crash("belly_strike", "landing_check")
            self._was_airborne = False

    @property
    def crashed(self) -> bool:
        return self._crashed

    @property
    def crash_reason(self) -> str:
        return self._crash_reason

    @property
    def crash_details(self) -> str:
        return self._crash_details

    # ------------------------------------------------------------------ state
    def _gear_strut_state(self) -> tuple[tuple[float, float, float], tuple[bool, bool, bool]]:
        """Strut compression (m, vs static rest) and weight-on-wheels for nose, left and right main."""
        zero = ((0.0, 0.0, 0.0), (False, False, False))
        geom = self.gear_geometry
        comp = self._read_gear_compression_m()
        if geom is None or comp is None or self._gear_units is None:
            return zero
        if self._get("gear/gear-pos-norm", 1.0) < 0.95:
            return zero
        loaded = tuple(self._get(f"gear/unit[{i}]/WOW") > 0.5 for i in self._gear_units)
        delta = tuple(
            _finite(c - c0, 0.0) if wow else 0.0
            for c, c0, wow in zip(comp, geom.rest_compression_m, loaded)
        )
        return delta, loaded  # type: ignore[return-value]

    def _read_state(self) -> AircraftState:
        g = self._get
        p = self._profile
        lat = g("position/lat-geod-deg")
        lon = g("position/long-gc-deg")
        x, y = self._frame.to_local(lat, lon)
        alt_m = g("position/h-sl-ft") * FT_TO_M
        agl_m = max(0.0, g("position/h-agl-ft") * FT_TO_M - self._ground_offset_m)
        on_ground = self._weight_on_wheels(agl_m) or agl_m < 0.3 or self._clamped
        aoa_raw = g("aero/alpha-deg")
        aoa = self._display_aoa_deg(aoa_raw)
        elevator = _clamp(p.elevator_pos_sign * g("fcs/elevator-pos-norm"), -1.0, 1.0)
        if p.aileron_rad_max:
            ail_l = _clamp(-g("fcs/left-aileron-pos-rad") / p.aileron_rad_max, -1.0, 1.0)
            ail_r = _clamp(-g("fcs/right-aileron-pos-rad") / p.aileron_rad_max, -1.0, 1.0)
        else:
            ail_l = _clamp(-g("fcs/left-aileron-pos-norm"), -1.0, 1.0)
            ail_r = _clamp(-g("fcs/right-aileron-pos-norm"), -1.0, 1.0)
        flaperon = _clamp(g(p.tef_prop) / p.tef_scale, -1.0, 1.0)
        lef_val = g(p.lef_prop)
        if p.lef_prop in self._missing:
            lef = _clamp((aoa_raw - 2.0) / 18.0, 0.0, 1.0)
        else:
            lef = _clamp(lef_val, 0.0, 1.0)
        tvc_val = g("fcs/tvc-pos-norm")
        if self.tvc_enabled:
            nozzle = _clamp(self._tvc_pos, -1.0, 1.0)
        elif "fcs/tvc-pos-norm" in self._missing:
            nozzle = _clamp(0.5 * elevator, -1.0, 1.0)
        else:
            nozzle = _clamp(tvc_val, -1.0, 1.0)
        vs_fpm = self._read_vs_fpm()
        ias_kts = self._read_indicated_airspeed_kts(on_ground, aoa_raw)
        gear_compression, gear_loaded = self._gear_strut_state()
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
            crash_reason=self._crash_reason,
            crash_details=self._crash_details,
            throttle_pos=_clamp(g("fcs/throttle-pos-norm"), 0.0, 1.0),
            on_ground=on_ground,
            elevator=elevator,
            aileron_left=ail_l,
            aileron_right=ail_r,
            flaperon_left=flaperon,
            flaperon_right=flaperon,
            rudder=(
                _clamp(-self._rudder_cmd_norm, -1.0, 1.0)
                if p.airborne_rudder_hook_assist
                else _clamp(-g("fcs/rudder-pos-norm"), -1.0, 1.0)
            ),
            lef=lef,
            nozzle_pitch=nozzle,
            speedbrake=_clamp(
                self._sb_pos if p.speedbrake_drag_cd is not None else g("fcs/speedbrake-pos-norm"),
                0.0, 1.0,
            ),
            gear_pos=_clamp(g("gear/gear-pos-norm", 1.0), 0.0, 1.0),
            gear_compression_m=gear_compression,
            gear_loaded=gear_loaded,
            sim_time_s=self._sim_time,
        )
        self._evaluate_landing_crash(state)
        if self._crashed:
            state = dataclasses.replace(
                state,
                crashed=True,
                crash_reason=self._crash_reason,
                crash_details=self._crash_details,
            )
        return state