"""SimApp: the Panda3D application wiring every subsystem together.

Optional subsystems (flight, input, HUD, animation) are imported defensively;
if one is unavailable a clear log line is emitted and a minimal fallback from
``fallbacks.py`` (or nothing, for HUD/animation) is used. Terrain is always
built through ``create_terrain`` and is not optional.
"""
from __future__ import annotations

import logging
from typing import Any, Callable

from direct.showbase.ShowBase import ShowBase
from panda3d.core import (
    AmbientLight, CardMaker, DirectionalLight, Fog, Point3, TransparencyAttrib, Vec3,
    loadPrcFileData,
)

from f22sim.shaders.material import DEFAULT_FOG, DEFAULT_HORIZON, flag, fnum, rgb3, toward_sun

from f22sim import fallbacks
from f22sim.attitude import jsbsim_to_pose_quat
from f22sim.camera import CameraRig
from f22sim.config import load_config
from f22sim.model import drawn_strut_compression_m, load_aircraft
from f22sim.nozzles import NOZZLE_EXIT_M
from f22sim.terrain import create_terrain
from f22sim.types import ControlInputs

log = logging.getLogger("f22sim.app")

FIXED_DT = 1.0 / 60.0
MAX_FRAME_DT = 0.1
MAX_STEPS_PER_FRAME = 8
def _optional_import(module: str, attr: str, what: str) -> Any:
    """Import ``module.attr`` or log a clear message and return ``None``."""
    try:
        return getattr(__import__(module, fromlist=[attr]), attr)
    except ImportError as exc:
        log.warning("%s unavailable (%s: %s); using fallback", what, type(exc).__name__, exc)
        return None


def _build(what: str, factory: Callable[[], Any] | None, fallback: Callable[[], Any] | None) -> Any:
    """Construct a subsystem; on any failure log and use ``fallback``."""
    if factory is not None:
        try:
            return factory()
        except Exception:  # noqa: BLE001 - a broken optional module must not kill the sim
            log.exception("%s failed to initialise; using fallback", what)
    return fallback() if fallback else None


class SimApp(ShowBase):
    """Flight simulator application."""

    def __init__(self, config: dict | None = None, offscreen: bool = False, view: str = "chase") -> None:
        self.start_view = view
        self.sim_config = config if config is not None else load_config()
        gfx = self.sim_config["graphics"]
        loadPrcFileData("", f"win-size {int(gfx['width'])} {int(gfx['height'])}")
        loadPrcFileData("", f"fullscreen {'true' if gfx['fullscreen'] else 'false'}")
        loadPrcFileData("", "window-title F-22 Raptor Flight Simulator")
        loadPrcFileData("", "sync-video true")
        if offscreen:
            loadPrcFileData("", "window-type offscreen")
            loadPrcFileData("", "audio-library-name null")
        super().__init__()
        self.disableMouse()

        self.paused = False
        self.crashed = False
        self.muted = False
        self._prev_autoland_status = "OFF"
        self._accumulator = 0.0
        self.terrain = create_terrain(self, self.sim_config)
        self._build_environment()
        self._build_subsystems()
        self.camera_rig = CameraRig(self, self.aircraft, mode=self.start_view, hide_canopy_in_cockpit=True,
                                    hide_airframe_in_cockpit=True)
        self._sync_cockpit()
        self.hud_info: dict[str, Any] = {}
        self._reset_flight()
        self._pose_aircraft()
        log.info("Subsystems loaded: %s", self.implementations())
        self.taskMgr.add(self._frame_task, "sim-frame", sort=10)

    def _build_environment(self) -> None:
        """Desert sun, fill, haze, and a gradient sky. Colors come from ``[graphics]`` with defaults."""
        gfx = self.sim_config.get("graphics", {}) or {}
        view = self.terrain.view_distance_m
        heading = fnum(gfx, "sun_heading_deg", 40.0, -360.0, 360.0)
        pitch = fnum(gfx, "sun_pitch_deg", -32.0, -89.0, 89.0)
        self.sun_direction = toward_sun(heading, pitch)
        horizon = rgb3(gfx, "horizon_color", DEFAULT_HORIZON)
        fog_color = rgb3(gfx, "fog_color", DEFAULT_FOG)
        self.setBackgroundColor(*horizon, 1.0)
        self.camLens.set_near_far(1.0, view * 1.05)

        start = view * fnum(gfx, "fog_start_ratio", 0.12, 0.0, 1.0)
        end = view * fnum(gfx, "fog_end_ratio", 0.96, 0.05, 2.0)
        fog = Fog("haze")
        fog.set_color(*fog_color)
        fog.set_linear_range(start, max(end, start + 1.0))
        self.render.set_fog(fog)

        # The F-22 paint albedo is ~0.04. Fixed-function lights need to be bright
        # or the jet renders as a silhouette. Terrain uses its own shader lights.
        sun = DirectionalLight("sun")
        sun.set_color((*rgb3(gfx, "sun_color", (1.55, 1.38, 1.15)), 1.0))
        sun_np = self.render.attach_new_node(sun)
        sun_np.set_hpr(heading, pitch, 0)
        ambient = AmbientLight("ambient")
        ambient.set_color((*rgb3(gfx, "ambient_color", (0.88, 0.85, 0.78)), 1.0))
        fill = DirectionalLight("fill")
        fill.set_color((*rgb3(gfx, "fill_color", (0.55, 0.58, 0.64)), 1.0))
        fill_np = self.render.attach_new_node(fill)
        fill_np.set_hpr(heading + 180.0, -18.0, 0)
        self.render.set_light(sun_np)
        self.render.set_light(self.render.attach_new_node(ambient))
        self.render.set_light(fill_np)
        try:
            from f22sim.shaders.sky import attach_sky

            self.sky = attach_sky(self.camera, self.render, view, gfx, self.sun_direction)
        except Exception:  # noqa: BLE001 - a broken sky must not kill the sim
            log.exception("Sky dome failed; using the clear color only")
            self.sky = None

    def _build_subsystems(self) -> None:
        cfg = self.sim_config
        loc = cfg["location"]

        frame_cls = _optional_import("f22sim.geo", "LocalFrame", "Geo (LocalFrame)")
        self.frame = _build(
            "LocalFrame", (lambda: frame_cls(loc["origin_lat"], loc["origin_lon"])) if frame_cls else None, None
        )

        flight_cls = _optional_import("f22sim.flight", "FlightModel", "Flight model")
        self.flight = _build(
            "FlightModel",
            (lambda: flight_cls(cfg, self.frame, self.terrain.height_at)) if flight_cls and self.frame else None,
            lambda: fallbacks.KinematicFlight(cfg, self.frame, self.terrain.height_at),
        )

        self.aircraft = load_aircraft(self, cfg["model"]["glb_path"])
        proc_gear = bool(cfg["model"].get("procedural_gear", True))
        # The procedural overlay sits at its own fixed contacts; without it the drawn gear is the model's own.
        self.drawn_gear_contacts = None if proc_gear else self.aircraft.get_python_tag("report").gear_contacts
        exposure = fnum(cfg.get("graphics", {}) or {}, "aircraft_exposure", 2.6, 0.5, 8.0)
        self.aircraft.set_color_scale(exposure, exposure, exposure, 1.0)
        self._build_contact_shadow()

        input_cls = _optional_import("f22sim.input", "InputManager", "Input manager")
        self.input = _build(
            "InputManager",
            (lambda: input_cls(self, cfg)) if input_cls else None,
            lambda: fallbacks.KeyboardInput(self, cfg),
        )

        hud_cls = _optional_import("f22sim.hud", "Hud", "HUD")
        self.hud = _build("Hud", (lambda: hud_cls(self)) if hud_cls else None, None)
        cockpit_cls = _optional_import("f22sim.cockpit", "CockpitOverlay", "Cockpit overlay")
        self.cockpit = _build(
            "CockpitOverlay", (lambda: cockpit_cls(self, self.hud)) if cockpit_cls else None, None
        )

        anim_cls = _optional_import("f22sim.animation", "SurfaceAnimator", "Surface animation")
        glb = self.aircraft.get_python_tag("report").glb_path
        self.animator = _build(
            "SurfaceAnimator",
            (lambda: anim_cls(self.aircraft, glb, procedural_gear=proc_gear)) if anim_cls else None,
            None,
        )

        fx_cfg = cfg.get("effects", {}) or {}
        effects_cls = _optional_import("f22sim.effects", "FlightEffects", "Flight effects")
        self.effects = _build(
            "FlightEffects",
            (lambda: effects_cls(self.render, self.aircraft, smoke=flag(fx_cfg, "smoke", True),
                                 glow=flag(fx_cfg, "afterburner_glow", True))) if effects_cls else None,
            None,
        )
        nozzles = getattr(self.animator, "nozzles", None)
        if nozzles is not None and getattr(self.effects, "glow", None) is not None:
            self.effects.glow.fit_flat_nozzles(NOZZLE_EXIT_M)

        audio_cls = _optional_import("f22sim.audio", "EngineAudio", "Engine audio")
        self.audio = _build(
            "EngineAudio",
            (lambda: audio_cls(self.loader)) if audio_cls else None,
            None,
        )
        self._boom_seen = 0 if self.audio is None else int(getattr(self.audio, "boom_play_count", 0))

        boomfx_cls = _optional_import("f22sim.boomfx", "BoomFx", "Sonic boom effects")
        self.boomfx = _build(
            "BoomFx",
            (lambda: boomfx_cls(self, self.aircraft)) if boomfx_cls else None,
            None,
        )

    def implementations(self) -> dict[str, str]:
        """Loaded subsystem classes, to tell real modules from fallbacks."""
        def name(obj: Any) -> str:
            return "none" if obj is None else f"{type(obj).__module__}.{type(obj).__name__}"

        return {
            "terrain": name(self.terrain),
            "flight": name(self.flight) + f"[{getattr(self.flight, 'model_name_used', '?')}]",
            "input": name(self.input), "hud": name(self.hud), "animation": name(self.animator),
        }

    def _start_params(self) -> dict:
        start = self.sim_config["start"]
        on_runway = bool(start["on_runway"])
        x, y = self.frame.to_local(start["lat"], start["lon"]) if self.frame else (0.0, 0.0)
        alt = self.terrain.height_at(x, y) if on_runway else float(start["alt_msl_m"])
        return dict(
            lat=start["lat"], lon=start["lon"], alt_msl_m=alt,
            heading_deg=float(start["heading_deg"]),
            speed_kts=0.0 if on_runway else float(start["speed_kts"]),
            on_ground=on_runway,
        )

    def _reset_flight(self) -> None:
        p = self._start_params()
        self.state = self.flight.reset(
            p["lat"], p["lon"], p["alt_msl_m"], p["heading_deg"], p["speed_kts"], p["on_ground"]
        )
        self.crashed = bool(getattr(self.state, "crashed", False))
        self.paused = False
        self._prev_autoland_status = "OFF"
        self._accumulator = 0.0
        self.aircraft.show()
        reset_controls = getattr(self.input, "reset_controls", None)
        if reset_controls is not None:
            reset_controls()
        self._sync_input_throttle(p["on_ground"])
        self._sync_input_ground()
        if self.animator is not None:
            self.animator.reset()
        if self.effects is not None:
            self.effects.reset()
        if getattr(self, "audio", None) is not None:
            self.audio.reset(
                throttle_pos=float(getattr(self.state, "throttle_pos", 0.0) or 0.0),
                mach=float(getattr(self.state, "mach", 0.0) or 0.0),
            )
            self._boom_seen = int(getattr(self.audio, "boom_play_count", 0))
        if getattr(self, "boomfx", None) is not None:
            self.boomfx.reset()
        camera_reset = getattr(self.camera_rig, "reset", None)
        if camera_reset is not None:
            camera_reset(self.start_view)
        if self.hud is not None and not self.hud.visible:
            self.hud.set_visible(True)
        self._pose_aircraft()
        if self.animator is not None:
            self.animator.apply(self.state, 0.0, self._drawn_strut_compression())

    def _sync_input_throttle(self, on_ground: bool) -> None:
        """Start the throttle at the flight model's trim value so neutral controls hold level flight."""
        trim = 0.0 if on_ground else getattr(self.flight, "trim_throttle", None)
        if trim is None:
            return
        trim = max(0.0, min(1.0, float(trim)))
        self.input.set_throttle(trim)

    def _sync_input_ground(self) -> None:
        """Keep the gear handle in step with weight-on-wheels."""
        set_ground = getattr(self.input, "set_on_ground", None)
        if set_ground is not None:
            set_ground(bool(getattr(self.state, "on_ground", False)))

    def _drawn_strut_compression(self) -> tuple[float, float, float]:
        if self.state.crashed:
            return (0.0, 0.0, 0.0)
        return drawn_strut_compression_m(
            self.state, getattr(self.flight, "gear_geometry", None), self.drawn_gear_contacts,
        )

    def _pose_aircraft(self) -> None:
        s = self.state
        cg = float(getattr(self.flight, "cg_height_m", 0.0) or 0.0)
        quat = jsbsim_to_pose_quat(s.heading_deg, s.pitch_deg, s.roll_deg)
        cg_world = Vec3(s.x_m, s.y_m, s.z_m)
        root = cg_world - quat.xform(Vec3(0.0, 0.0, cg))
        self.aircraft.set_pos(root)
        self.aircraft.set_quat(quat)

    def advance(self, dt: float) -> None:
        """Run one frame of simulation + presentation for ``dt`` wall seconds."""
        dt = max(0.0, min(dt, MAX_FRAME_DT))
        self._sync_input_ground()
        controls = self.input.poll(dt)
        if self.input.quit_requested():
            self.userExit()
            return
        if self.input.camera_mode_toggle_requested():
            self.camera_rig.cycle_mode()
        if self.hud is not None and getattr(self.input, "hud_toggle_requested", lambda: False)():
            self.hud.set_visible(not self.hud.visible)
        if getattr(self.input, "mute_toggle_requested", lambda: False)():
            self.muted = not self.muted
        self.paused = bool(controls.paused)

        if controls.reset:
            self._reset_flight()
            controls = ControlInputs()
        crashed = bool(getattr(self.state, "crashed", False) or getattr(self.flight, "crashed", False))
        self.crashed = crashed
        if crashed:
            self.paused = True
        if not self.paused and not crashed:
            self._accumulator += dt
            steps = 0
            while self._accumulator >= FIXED_DT and steps < MAX_STEPS_PER_FRAME:
                self.state = self.flight.step(FIXED_DT, controls)
                self._accumulator -= FIXED_DT
                steps += 1
                self.crashed = bool(getattr(self.state, "crashed", False))
                if self.crashed:
                    self.paused = True
                    break
            if steps == MAX_STEPS_PER_FRAME:
                self._accumulator = 0.0
            self._sync_input_ground()

        self._pose_aircraft()
        if self.animator is not None:
            self.animator.apply(self.state, 0.0 if self.paused else dt, self._drawn_strut_compression(),
                                afterburner=controls.afterburner)
        self.camera_rig.update(dt, self.state)
        if self.effects is not None:
            nozzles = getattr(self.animator, "nozzles", None)
            if nozzles is not None and getattr(self.effects, "glow", None) is not None:
                self.effects.glow.set_vector_angle(nozzles.angle_deg)
            self.effects.update(dt, self.state.tas_mps, controls.afterburner,
                                self.camera.get_pos(self.render), paused=self.paused)
        if getattr(self, "audio", None) is not None:
            self.audio.update(
                dt,
                float(getattr(self.state, "throttle_pos", 0.0) or 0.0),
                float(getattr(self.state, "mach", 0.0) or 0.0),
                bool(controls.afterburner),
                paused=self.paused,
                crashed=self.crashed,
                muted=self.muted,
            )
            boom_count = int(getattr(self.audio, "boom_play_count", 0))
            if boom_count > getattr(self, "_boom_seen", 0) and getattr(self, "boomfx", None) is not None:
                self.boomfx.trigger()
            self._boom_seen = boom_count
        if getattr(self, "boomfx", None) is not None:
            self.boomfx.update(
                dt,
                self.camera_rig.mode,
                paused=self.paused,
                crashed=self.crashed,
            )
        self._sync_cockpit()
        self._update_contact_shadow()
        self.terrain.update(Point3(self.camera.get_pos(self.render)))
        if self.hud is not None or self.cockpit is not None:
            self.hud_info = {
                "fps": self.clock.get_average_frame_rate(),
                "model_name": getattr(self.flight, "model_name_used", ""),
                "camera": self.camera_rig.mode,
                "location": self.sim_config["location"]["name"],
                "brakes": float(controls.brakes),
                "paused": self.paused or self.crashed,
                "crashed": self.crashed,
                "afterburner": controls.afterburner,
                "pitch_trim": float(controls.pitch_trim),
                "autotrim": getattr(self.flight, "autotrim_status", "OFF"),
                "rollhold": getattr(self.flight, "rollhold_status", "OFF"),
                "autoland": getattr(self.flight, "autoland_status", "OFF"),
                "gear_locked": bool(getattr(self.input, "gear_locked_notice", lambda: False)()),
                "crash_reason": getattr(self.state, "crash_reason", ""),
                "crash_details": getattr(self.state, "crash_details", ""),
            }
            if self.hud is not None:
                self.hud.update(self.state, self.hud_info)
            if self.cockpit is not None:
                self.cockpit.update(self.state, self.hud_info)

        al_st = getattr(self.flight, "autoland_status", "OFF")
        if getattr(self.flight, "autoland_enabled", False):
            self.input.set_throttle(max(0.0, min(1.0, float(self.state.throttle_pos))))
            self.input.set_afterburner(False)
        elif self._prev_autoland_status != "OFF" and al_st == "OFF":
            self.input.set_throttle(max(0.0, min(1.0, float(self.state.throttle_pos))))
            self.input.set_afterburner(False)
        self._prev_autoland_status = al_st

    def _sync_cockpit(self) -> None:
        """Show the screen-space cockpit only while the camera is in cockpit mode."""
        cockpit = getattr(self, "cockpit", None)
        if cockpit is not None:
            want = self.camera_rig.mode == "cockpit"
            if cockpit.active != want:
                cockpit.set_active(want)

    def _build_contact_shadow(self) -> None:
        """A soft oval under the jet on the ground. Hidden once it is airborne."""
        gfx = self.sim_config.get("graphics", {}) or {}
        if not flag(gfx, "contact_shadow", True):
            self.contact_shadow = None
            return
        card_maker = CardMaker("contact-shadow")
        card_maker.set_frame(-11.0, 11.0, -16.0, 10.0)
        card = self.render.attach_new_node(card_maker.generate())
        card.set_p(-90)
        card.set_texture(self._shadow_texture())
        card.set_transparency(TransparencyAttrib.M_alpha)
        card.set_depth_write(False)
        card.set_depth_offset(8)
        card.set_light_off(1)
        card.set_shader_off(1)
        card.set_bin("transparent", 20)
        self.contact_shadow = card

    @staticmethod
    def _shadow_texture():
        import numpy as np
        from panda3d.core import SamplerState, Texture

        size = 64
        axis = np.linspace(-1.0, 1.0, size, dtype=np.float32)
        x, y = np.meshgrid(axis, axis)
        alpha = np.clip(1.0 - np.sqrt(x * x + y * y), 0.0, 1.0) ** 1.7
        bgra = np.zeros((size, size, 4), dtype=np.uint8)
        bgra[..., 3] = np.clip(alpha * 150.0, 0.0, 255.0).astype(np.uint8)
        tex = Texture("contact-shadow")
        tex.setup_2d_texture(size, size, Texture.T_unsigned_byte, Texture.F_rgba8)
        tex.set_ram_image(np.ascontiguousarray(bgra).tobytes())
        tex.set_wrap_u(SamplerState.WM_clamp)
        tex.set_wrap_v(SamplerState.WM_clamp)
        tex.set_minfilter(SamplerState.FT_linear)
        tex.set_magfilter(SamplerState.FT_linear)
        return tex

    def _update_contact_shadow(self) -> None:
        card = getattr(self, "contact_shadow", None)
        if card is None:
            return
        agl = float(getattr(self.state, "alt_agl_m", 0.0) or 0.0)
        if agl > 40.0:
            card.hide()
            return
        pos = self.aircraft.get_pos(self.render)
        ground = float(self.terrain.height_at(float(pos.x), float(pos.y)))
        card.set_pos(float(pos.x), float(pos.y), ground + 0.3)
        card.set_h(self.aircraft.get_h())
        card.show()
        card.set_color_scale(1.0, 1.0, 1.0, max(0.0, 1.0 - agl / 40.0))

    def _frame_task(self, task):
        self.advance(self.clock.get_dt())
        return task.cont
