"""SimApp: the Panda3D application wiring every subsystem together.

Optional subsystems (terrain, flight, input, HUD, animation) are imported
defensively; if one is unavailable a clear log line is emitted and a minimal
fallback from ``fallbacks.py`` (or nothing, for HUD/animation) is used.
"""
from __future__ import annotations

import dataclasses
import logging
from typing import Any, Callable

from direct.showbase.ShowBase import ShowBase
from panda3d.core import (
    AmbientLight, DirectionalLight, Fog, Point3, loadPrcFileData,
)

from f22sim import fallbacks
from f22sim.camera import CameraRig
from f22sim.config import load_config
from f22sim.model import load_aircraft

log = logging.getLogger("f22sim.app")

FIXED_DT = 1.0 / 60.0
MAX_FRAME_DT = 0.1
MAX_STEPS_PER_FRAME = 8
SKY_COLOR = (0.55, 0.72, 0.92, 1.0)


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

    def __init__(self, config: dict | None = None, offscreen: bool = False) -> None:
        self.sim_config = config if config is not None else load_config()
        gfx = self.sim_config["graphics"]
        loadPrcFileData("", f"win-size {int(gfx['width'])} {int(gfx['height'])}")
        loadPrcFileData("", f"fullscreen {'true' if gfx['fullscreen'] else 'false'}")
        loadPrcFileData("", "window-title F-22 Raptor Flight Simulator")
        loadPrcFileData("", "audio-library-name null")
        loadPrcFileData("", "sync-video true")
        if offscreen:
            loadPrcFileData("", "window-type offscreen")
        super().__init__()
        self.disableMouse()

        self.paused = False
        self._accumulator = 0.0
        self._build_environment()
        self._build_subsystems()
        self.camera_rig = CameraRig(self, self.aircraft, hide_canopy_in_cockpit=True)
        self.hud_info: dict[str, Any] = {}
        self._reset_flight()
        self._pose_aircraft()
        log.info("Subsystems loaded: %s", self.implementations())
        self.taskMgr.add(self._frame_task, "sim-frame", sort=10)

    def _build_environment(self) -> None:
        gfx = self.sim_config["graphics"]
        view = float(gfx["view_distance_m"])
        self.setBackgroundColor(*SKY_COLOR)
        self.camLens.set_near_far(1.0, view * 1.05)
        fog = Fog("haze")
        fog.set_color(*SKY_COLOR[:3])
        fog.set_linear_range(view * 0.3, view * 0.98)
        self.render.set_fog(fog)

        sun = DirectionalLight("sun")
        sun.set_color((1.0, 0.96, 0.88, 1))
        sun_np = self.render.attach_new_node(sun)
        sun_np.set_hpr(-35, -50, 0)
        ambient = AmbientLight("ambient")
        ambient.set_color((0.38, 0.42, 0.5, 1))
        self.render.set_light(sun_np)
        self.render.set_light(self.render.attach_new_node(ambient))

    def _build_subsystems(self) -> None:
        cfg = self.sim_config
        loc = cfg["location"]

        frame_cls = _optional_import("f22sim.geo", "LocalFrame", "Geo (LocalFrame)")
        self.frame = _build(
            "LocalFrame", (lambda: frame_cls(loc["origin_lat"], loc["origin_lon"])) if frame_cls else None, None
        )

        terrain_cls = _optional_import("f22sim.terrain", "Terrain", "Terrain")
        self.terrain = _build(
            "Terrain",
            (lambda: terrain_cls(self, cfg, self.frame)) if terrain_cls and self.frame else None,
            lambda: fallbacks.FlatTerrain(self, cfg, self.frame),
        )

        flight_cls = _optional_import("f22sim.flight", "FlightModel", "Flight model")
        self.flight = _build(
            "FlightModel",
            (lambda: flight_cls(cfg, self.frame, self.terrain.height_at)) if flight_cls and self.frame else None,
            lambda: fallbacks.KinematicFlight(cfg, self.frame, self.terrain.height_at),
        )

        self.aircraft = load_aircraft(self, cfg["model"]["glb_path"])

        input_cls = _optional_import("f22sim.input", "InputManager", "Input manager")
        self.input = _build(
            "InputManager",
            (lambda: input_cls(self, cfg)) if input_cls else None,
            lambda: fallbacks.KeyboardInput(self, cfg),
        )

        hud_cls = _optional_import("f22sim.hud", "Hud", "HUD")
        self.hud = _build("Hud", (lambda: hud_cls(self)) if hud_cls else None, None)

        anim_cls = _optional_import("f22sim.animation", "SurfaceAnimator", "Surface animation")
        glb = self.aircraft.get_python_tag("report").glb_path
        self.animator = _build(
            "SurfaceAnimator", (lambda: anim_cls(self.aircraft, glb)) if anim_cls else None, None
        )

    def implementations(self) -> dict[str, str]:
        """Loaded subsystem classes, to tell real modules from fallbacks."""
        def name(obj: Any) -> str:
            return "none" if obj is None else f"{type(obj).__module__}.{type(obj).__name__}"

        return {
            "terrain": name(self.terrain) + f"[{getattr(self.terrain, 'backend', '?')}]",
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
        self._accumulator = 0.0
        self._sync_input_throttle(p["on_ground"])
        self.camera_rig.set_mode(self.camera_rig.mode)

    def _sync_input_throttle(self, on_ground: bool) -> None:
        """Start the throttle at the flight model's trim value so neutral controls hold level flight."""
        trim = 0.0 if on_ground else getattr(self.flight, "trim_throttle", None)
        if trim is None:
            return
        trim = max(0.0, min(1.0, float(trim)))
        self.input.set_throttle(trim)

    def _pose_aircraft(self) -> None:
        s = self.state
        cg = float(getattr(self.flight, "cg_height_m", 0.0) or 0.0)
        self.aircraft.set_pos(s.x_m, s.y_m, s.z_m - cg)
        self.aircraft.set_hpr(-s.heading_deg, s.pitch_deg, s.roll_deg)

    def advance(self, dt: float) -> None:
        """Run one frame of simulation + presentation for ``dt`` wall seconds."""
        dt = max(0.0, min(dt, MAX_FRAME_DT))
        controls = self.input.poll(dt)
        if self.input.quit_requested():
            self.userExit()
            return
        if self.input.camera_mode_toggle_requested():
            self.camera_rig.cycle_mode()
        if self.hud is not None and getattr(self.input, "hud_toggle_requested", lambda: False)():
            self.hud.set_visible(not self.hud.visible)
        self.paused = bool(controls.paused)

        if controls.reset:
            self._reset_flight()
            controls = dataclasses.replace(controls, reset=False)
        if not self.paused:
            self._accumulator += dt
            steps = 0
            while self._accumulator >= FIXED_DT and steps < MAX_STEPS_PER_FRAME:
                self.state = self.flight.step(FIXED_DT, controls)
                self._accumulator -= FIXED_DT
                steps += 1
            if steps == MAX_STEPS_PER_FRAME:
                self._accumulator = 0.0

        self._pose_aircraft()
        if self.animator is not None:
            self.animator.apply(self.state, 0.0 if self.paused else dt)
        self.camera_rig.update(dt, self.state)
        self.terrain.update(Point3(self.camera.get_pos(self.render)))
        if self.hud is not None:
            self.hud_info = {
                "fps": self.clock.get_average_frame_rate(),
                "model_name": getattr(self.flight, "model_name_used", ""),
                "camera": self.camera_rig.mode,
                "location": self.sim_config["location"]["name"],
                "brakes": float(controls.brakes),
                "paused": self.paused,
                "afterburner": controls.afterburner,
            }
            self.hud.update(self.state, self.hud_info)

    def _frame_task(self, task):
        self.advance(self.clock.get_dt())
        return task.cont
