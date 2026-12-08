"""Chase / cockpit / orbit camera rig.

``CameraRig.update(dt, state)`` expects the aircraft root to already be
posed for ``state``; only ``state`` attributes ``x_m, y_m, z_m, heading_deg,
pitch_deg`` are read, so any duck-typed object works in tests.
"""
from __future__ import annotations

import math
from typing import Any

from panda3d.core import MouseButton, NodePath, Point3, Vec3

from f22sim.attitude import angle_delta_deg, lerp_angle_deg

MODES = ("chase", "cockpit", "orbit")

CHASE_DISTANCE_M = 34.0
CHASE_HEIGHT_M = 8.0
CHASE_LOOK_AHEAD_M = 60.0
CHASE_TAU_S = 0.18
ATTITUDE_TAU_S = 0.12
SNAP_DISTANCE_M = 250.0
ATTITUDE_SNAP_DEG = 120.0
COCKPIT_EYE = Point3(0.0, 2.3, 2.72)
ORBIT_MIN_M = 12.0
ORBIT_MAX_M = 200.0
ORBIT_SENSITIVITY = 160.0
NEAR_CHASE_M = 1.0
NEAR_COCKPIT_M = 0.04
COCKPIT_HFOV_DEG = 82.0
COCKPIT_VFOV_DEG = 50.0


def smoothing_alpha(dt: float, tau: float) -> float:
    """Frame-rate independent exponential smoothing factor in [0, 1]."""
    if dt <= 0.0:
        return 0.0
    return 1.0 - math.exp(-dt / tau)


def forward_vector(heading_deg: float, pitch_deg: float) -> Vec3:
    """Unit nose direction in the local ENU frame (X east, Y north, Z up)."""
    h, p = math.radians(heading_deg), math.radians(pitch_deg)
    return Vec3(math.sin(h) * math.cos(p), math.cos(h) * math.cos(p), math.sin(p))


class CameraRig:
    """Owns ``base.camera`` and positions it according to the active mode."""

    def __init__(self, base, aircraft_root: NodePath, mode: str = "chase",
                 hide_canopy_in_cockpit: bool = False, default_mode: str | None = None) -> None:
        self.base = base
        self.aircraft_root = aircraft_root
        self.hide_canopy_in_cockpit = hide_canopy_in_cockpit
        self._default_mode = default_mode if default_mode in MODES else "chase"
        self.cam: NodePath = base.camera
        self._cockpit_mount = aircraft_root.attach_new_node("CockpitMount")
        self._cockpit_mount.set_pos(COCKPIT_EYE)
        self._cockpit_head_h = 0.0
        self._cockpit_head_p = 0.0
        self._cockpit: Any = None
        self._canopy = aircraft_root.find("**/Canopy")
        self._chase_pos = Point3(0, 0, 0)
        self._chase_ready = False
        self._chase_heading = 0.0
        self._chase_pitch = 0.0
        self._chase_attitude_ready = False
        self._orbit_heading = 150.0
        self._orbit_pitch = 15.0
        self._orbit_distance = 45.0
        self._last_mouse: tuple[float, float] | None = None
        self._chase_fov = tuple(float(x) for x in self.base.camLens.get_fov())
        self.mode = mode
        self.set_mode(mode)

    def attach_cockpit(self, cockpit: Any) -> None:
        """Bind a :class:`~f22sim.cockpit.CockpitInterior` for show/hide on mode changes."""
        self._cockpit = cockpit
        cockpit.set_active(self.mode == "cockpit")

    def set_mode(self, mode: str) -> None:
        """Switch camera mode; raises ``ValueError`` for unknown names."""
        if mode not in MODES:
            raise ValueError(f"unknown camera mode {mode!r}; expected one of {MODES}")
        previous = self.mode
        self.mode = mode
        self._chase_ready = False
        self._chase_attitude_ready = False
        self._last_mouse = None
        self._cockpit_head_h = 0.0
        self._cockpit_head_p = 0.0
        if mode == "cockpit":
            if previous != "cockpit":
                self._chase_fov = tuple(float(x) for x in self.base.camLens.get_fov())
            self.cam.reparent_to(self._cockpit_mount)
            self.cam.set_pos_hpr(0, 0, 0, 0, 0, 0)
            self._set_near(NEAR_COCKPIT_M)
            self._apply_cockpit_fov()
            if self.hide_canopy_in_cockpit and not self._canopy.is_empty():
                self._canopy.hide()
        else:
            self.cam.reparent_to(self.base.render)
            self._set_near(NEAR_CHASE_M)
            self._restore_chase_fov()
            if not self._canopy.is_empty():
                self._canopy.show()
        if self._cockpit is not None:
            self._cockpit.set_active(mode == "cockpit")
        self._set_exterior_visible(mode != "cockpit")

    def _set_exterior_visible(self, visible: bool) -> None:
        for child in self.aircraft_root.get_children():
            if child.get_name() == "CockpitMount":
                continue
            if visible:
                child.show()
            else:
                child.hide()

    def reset(self, mode: str | None = None) -> None:
        """Restore the startup mode and orbit view, and re-snap to the aircraft."""
        self._orbit_heading = 150.0
        self._orbit_pitch = 15.0
        self._orbit_distance = 45.0
        self.set_mode(self._default_mode if mode is None else mode)

    def cycle_mode(self) -> str:
        """Advance to the next mode and return its name."""
        nxt = MODES[(MODES.index(self.mode) + 1) % len(MODES)]
        self.set_mode(nxt)
        return nxt

    def _set_near(self, near: float) -> None:
        lens = self.base.camLens
        lens.set_near(near)

    def _apply_cockpit_fov(self) -> None:
        self.base.camLens.set_fov(COCKPIT_HFOV_DEG, COCKPIT_VFOV_DEG)

    def _restore_chase_fov(self) -> None:
        if self._chase_fov:
            h, v = self._chase_fov
            self.base.camLens.set_fov(h, v)

    @property
    def chase_fov(self) -> tuple[float, float]:
        """Horizontal and vertical FOV (degrees) used outside cockpit mode."""
        return tuple(self._chase_fov)

    def orbit_drag(self, dx: float, dy: float) -> None:
        """Rotate the orbit camera by normalized mouse deltas."""
        self._orbit_heading = (self._orbit_heading - dx * ORBIT_SENSITIVITY) % 360.0
        self._orbit_pitch = max(-85.0, min(85.0, self._orbit_pitch - dy * ORBIT_SENSITIVITY))

    def orbit_zoom(self, factor: float) -> None:
        """Multiply the orbit radius by ``factor`` (clamped)."""
        self._orbit_distance = max(ORBIT_MIN_M, min(ORBIT_MAX_M, self._orbit_distance * factor))

    def _poll_mouse(self) -> None:
        mw = getattr(self.base, "mouseWatcherNode", None)
        if mw is None or not mw.has_mouse():
            self._last_mouse = None
            return
        cur = (mw.get_mouse_x(), mw.get_mouse_y())
        if mw.is_button_down(MouseButton.one()) and self._last_mouse is not None:
            self.orbit_drag(cur[0] - self._last_mouse[0], cur[1] - self._last_mouse[1])
        if mw.is_button_down(MouseButton.wheel_up()):
            self.orbit_zoom(0.97)
        if mw.is_button_down(MouseButton.wheel_down()):
            self.orbit_zoom(1.03)
        self._last_mouse = cur

    def update(self, dt: float, state) -> None:
        """Position the camera for the current frame."""
        pos = Point3(state.x_m, state.y_m, state.z_m)
        if self.mode == "chase":
            self._update_chase(dt, pos, state)
        elif self.mode == "orbit":
            self._poll_mouse()
            self._update_orbit(pos)
        elif self.mode == "cockpit":
            self._poll_cockpit_mouse()

    def _poll_cockpit_mouse(self) -> None:
        mw = getattr(self.base, "mouseWatcherNode", None)
        if mw is None or not mw.has_mouse():
            self._last_mouse = None
            return
        cur = (mw.get_mouse_x(), mw.get_mouse_y())
        if mw.is_button_down(MouseButton.two()) and self._last_mouse is not None:
            dx = cur[0] - self._last_mouse[0]
            dy = cur[1] - self._last_mouse[1]
            self._cockpit_head_h = max(-35.0, min(35.0, self._cockpit_head_h - dx * 90.0))
            self._cockpit_head_p = max(-25.0, min(25.0, self._cockpit_head_p - dy * 70.0))
        self.cam.set_hpr(self._cockpit_head_h, self._cockpit_head_p, 0)
        self._last_mouse = cur

    def _smooth_attitude(self, dt: float, heading_deg: float, pitch_deg: float) -> tuple[float, float]:
        if not self._chase_attitude_ready:
            self._chase_heading = heading_deg
            self._chase_pitch = pitch_deg
            self._chase_attitude_ready = True
            return heading_deg, pitch_deg
        if (
            abs(angle_delta_deg(self._chase_heading, heading_deg)) > ATTITUDE_SNAP_DEG
            or abs(pitch_deg - self._chase_pitch) > ATTITUDE_SNAP_DEG
        ):
            self._chase_heading = heading_deg
            self._chase_pitch = pitch_deg
            return heading_deg, pitch_deg
        alpha = smoothing_alpha(dt, ATTITUDE_TAU_S)
        self._chase_heading = lerp_angle_deg(self._chase_heading, heading_deg, alpha)
        self._chase_pitch = self._chase_pitch + (pitch_deg - self._chase_pitch) * alpha
        return self._chase_heading, self._chase_pitch

    def _update_chase(self, dt: float, pos: Point3, state) -> None:
        heading, pitch = self._smooth_attitude(dt, state.heading_deg, state.pitch_deg)
        fwd = forward_vector(heading, pitch * 0.5)
        desired = pos - fwd * CHASE_DISTANCE_M + Vec3(0, 0, CHASE_HEIGHT_M)
        if not self._chase_ready or (desired - self._chase_pos).length() > SNAP_DISTANCE_M:
            self._chase_pos = Point3(desired)
            self._chase_ready = True
        else:
            a = smoothing_alpha(dt, CHASE_TAU_S)
            self._chase_pos = self._chase_pos + (desired - self._chase_pos) * a
        look_at = pos + forward_vector(heading, pitch) * CHASE_LOOK_AHEAD_M
        self.cam.set_pos(self._chase_pos)
        self.cam.look_at(look_at, Vec3(0, 0, 1))

    def _update_orbit(self, pos: Point3) -> None:
        h, p = math.radians(self._orbit_heading), math.radians(self._orbit_pitch)
        offset = Vec3(math.sin(h) * math.cos(p), math.cos(h) * math.cos(p), math.sin(p))
        self.cam.set_pos(pos + offset * self._orbit_distance)
        self.cam.look_at(pos + Vec3(0, 0, 2.5), Vec3(0, 0, 1))

    @property
    def chase_position(self) -> Point3:
        """Current smoothed chase camera position (for tests/inspection)."""
        return Point3(self._chase_pos)
