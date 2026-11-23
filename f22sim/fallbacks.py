"""Minimal stand-ins used by ``app.py`` when an optional subsystem is missing.

* ``FlatTerrain``   - flat green ground plane that follows the camera.
* ``KinematicFlight`` - simple kinematic flight driven by ``ControlInputs``.
* ``KeyboardInput`` - keyboard-only ``InputManager`` replacement.

They implement the same interfaces as the real modules.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from panda3d.core import CardMaker, KeyboardButton, NodePath, Vec3

try:
    from f22sim.types import AircraftState, ControlInputs
except ImportError:  # pragma: no cover - only when types.py is absent

    @dataclass
    class ControlInputs:  # type: ignore[no-redef]
        pitch: float = 0.0
        roll: float = 0.0
        yaw: float = 0.0
        throttle: float = 0.0
        afterburner: bool = False
        gear_down: bool = True
        brakes: float = 0.0
        speedbrake: float = 0.0
        paused: bool = False
        reset: bool = False

    @dataclass
    class AircraftState:  # type: ignore[no-redef]
        lat_deg: float = 0.0
        lon_deg: float = 0.0
        alt_msl_m: float = 0.0
        alt_agl_m: float = 0.0
        x_m: float = 0.0
        y_m: float = 0.0
        z_m: float = 0.0
        heading_deg: float = 0.0
        pitch_deg: float = 0.0
        roll_deg: float = 0.0
        tas_mps: float = 0.0
        ias_kts: float = 0.0
        mach: float = 0.0
        vs_mps: float = 0.0
        g_load: float = 1.0
        aoa_deg: float = 0.0
        throttle_pos: float = 0.0
        on_ground: bool = True
        elevator: float = 0.0
        aileron_left: float = 0.0
        aileron_right: float = 0.0
        flaperon_left: float = 0.0
        flaperon_right: float = 0.0
        rudder: float = 0.0
        lef: float = 0.0
        nozzle_pitch: float = 0.0
        speedbrake: float = 0.0
        gear_pos: float = 1.0
        sim_time_s: float = 0.0

MPS_TO_KTS = 1.0 / 0.514444
KTS_TO_MPS = 0.514444


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


class FlatTerrain:
    """Flat green ground at a fixed MSL elevation."""

    def __init__(self, base, config: dict, frame=None, elevation_m: float = 0.0) -> None:
        self.elevation_at_origin = elevation_m
        self._z = elevation_m
        size = float(config["graphics"]["view_distance_m"]) * 2.5
        cm = CardMaker("flat_ground")
        cm.set_frame(-size, size, -size, size)
        self.node: NodePath = base.render.attach_new_node(cm.generate())
        self.node.set_p(-90)
        self.node.set_pos(0, 0, elevation_m)
        self.node.set_color(0.25, 0.45, 0.2, 1)
        self.node.set_light_off()

    def height_at(self, x_m: float, y_m: float) -> float:
        return self._z

    def update(self, camera_pos) -> None:
        self.node.set_pos(camera_pos.x, camera_pos.y, self._z)


class KinematicFlight:
    """Crude kinematic flight model with the ``FlightModel`` interface."""

    model_name_used = "kinematic-fallback"
    cg_height_m = 0.0

    def __init__(self, config: dict, frame, terrain_height_fn) -> None:
        self._frame = frame
        self._ground = terrain_height_fn
        self._s = AircraftState()

    def reset(self, lat, lon, alt_msl_m, heading_deg, speed_kts, on_ground) -> AircraftState:
        x, y = self._frame.to_local(lat, lon) if self._frame else (0.0, 0.0)
        self._s = AircraftState(
            lat_deg=lat, lon_deg=lon, x_m=x, y_m=y, z_m=alt_msl_m, alt_msl_m=alt_msl_m,
            heading_deg=heading_deg % 360.0, tas_mps=speed_kts * KTS_TO_MPS,
            on_ground=on_ground, gear_pos=1.0 if on_ground else 0.0,
        )
        return self._finalize(self._s)

    def _finalize(self, s: AircraftState) -> AircraftState:
        if self._frame:
            s.lat_deg, s.lon_deg = self._frame.to_latlon(s.x_m, s.y_m)
        s.alt_msl_m = s.z_m
        s.alt_agl_m = s.z_m - self._ground(s.x_m, s.y_m)
        s.ias_kts = s.tas_mps * MPS_TO_KTS
        s.mach = s.tas_mps / 340.0
        return s

    def step(self, dt: float, c: ControlInputs) -> AircraftState:
        s = self._s
        top = 220.0 + (150.0 if c.afterburner else 0.0)
        target = c.throttle * top * (1.0 - 0.6 * c.brakes)
        s.tas_mps += (target - s.tas_mps) * min(1.0, dt * 0.4)
        s.throttle_pos = c.throttle + (1.0 if c.afterburner and c.throttle > 0.95 else 0.0)

        if s.on_ground:
            s.roll_deg = 0.0
            s.heading_deg = (s.heading_deg + c.yaw * 15.0 * min(1.0, s.tas_mps / 30.0) * dt) % 360.0
            if s.tas_mps > 70.0:
                s.pitch_deg = _clamp(s.pitch_deg + c.pitch * 12.0 * dt, 0.0, 20.0)
                if s.pitch_deg > 3.0:
                    s.on_ground = False
            else:
                s.pitch_deg = 0.0
        else:
            s.roll_deg = _clamp(s.roll_deg + c.roll * 100.0 * dt, -85.0, 85.0)
            s.pitch_deg = _clamp(s.pitch_deg + c.pitch * 30.0 * dt, -85.0, 85.0)
            v = max(s.tas_mps, 30.0)
            turn = math.degrees(9.81 * math.tan(math.radians(s.roll_deg)) / v)
            s.heading_deg = (s.heading_deg + (turn + c.yaw * 8.0) * dt) % 360.0

        h, p = math.radians(s.heading_deg), math.radians(s.pitch_deg)
        fwd = Vec3(math.sin(h) * math.cos(p), math.cos(h) * math.cos(p), math.sin(p))
        s.x_m += fwd.x * s.tas_mps * dt
        s.y_m += fwd.y * s.tas_mps * dt
        s.z_m += fwd.z * s.tas_mps * dt
        ground = self._ground(s.x_m, s.y_m)
        if s.z_m <= ground:
            s.z_m = ground
            s.on_ground = True
            s.pitch_deg = max(s.pitch_deg, 0.0)
        s.vs_mps = fwd.z * s.tas_mps
        s.g_load = _clamp(1.0 / max(math.cos(math.radians(s.roll_deg)), 0.2), 1.0, 9.0)
        s.elevator = c.pitch
        s.aileron_right, s.aileron_left = c.roll, -c.roll
        s.flaperon_right, s.flaperon_left = c.roll * 0.5, -c.roll * 0.5
        s.rudder = c.yaw
        s.speedbrake = c.speedbrake
        want_gear = 1.0 if c.gear_down else 0.0
        s.gear_pos += _clamp(want_gear - s.gear_pos, -dt / 4.0, dt / 4.0)
        s.sim_time_s += dt
        return self._finalize(s)


class KeyboardInput:
    """Keyboard-only input with the ``InputManager`` interface."""

    def __init__(self, base, config: dict | None = None) -> None:
        self.base = base
        self._throttle = 0.0
        self._ab = False
        self._gear = True
        self._speedbrake = 0.0
        self._paused = False
        self._flags = {"camera": False, "hud": False, "quit": False, "reset": False}
        for key, flag in (("c", "camera"), ("h", "hud"), ("escape", "quit"), ("r", "reset")):
            base.accept(key, self._set_flag, [flag])
        base.accept("p", self._toggle_pause)
        base.accept("g", self._toggle_gear)
        base.accept("tab", self._toggle_ab)
        base.accept("v", self._toggle_speedbrake)

    def set_throttle(self, value: float) -> None:
        self._throttle = _clamp(float(value), 0.0, 1.0)

    def _set_flag(self, name: str) -> None:
        self._flags[name] = True

    def _toggle_pause(self) -> None:
        self._paused = not self._paused

    def _toggle_gear(self) -> None:
        self._gear = not self._gear

    def _toggle_ab(self) -> None:
        self._ab = not self._ab

    def _toggle_speedbrake(self) -> None:
        self._speedbrake = 0.0 if self._speedbrake else 1.0

    def _down(self, button) -> bool:
        mw = getattr(self.base, "mouseWatcherNode", None)
        return bool(mw and mw.is_button_down(button))

    def _key(self, ch: str) -> bool:
        return self._down(KeyboardButton.ascii_key(ch.encode()))

    def _consume(self, name: str) -> bool:
        val, self._flags[name] = self._flags[name], False
        return val

    def camera_mode_toggle_requested(self) -> bool:
        return self._consume("camera")

    def hud_toggle_requested(self) -> bool:
        return self._consume("hud")

    def quit_requested(self) -> bool:
        return self._flags["quit"]

    def poll(self, dt: float) -> ControlInputs:
        axis = lambda pos, neg: float(self._key(pos)) - float(self._key(neg))  # noqa: E731
        up = self._down(KeyboardButton.shift()) or self._key("=")
        down = self._down(KeyboardButton.control()) or self._key("-")
        self._throttle = _clamp(self._throttle + (float(up) - float(down)) * 0.5 * dt, 0.0, 1.0)
        return ControlInputs(
            pitch=axis("s", "w"), roll=axis("d", "a"), yaw=axis("e", "q"),
            throttle=self._throttle, afterburner=self._ab, gear_down=self._gear,
            brakes=1.0 if self._key("b") else 0.0, speedbrake=self._speedbrake,
            paused=self._paused, reset=self._consume("reset"),
        )
