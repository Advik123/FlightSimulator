"""Input mapping: keyboard, joystick/gamepad (Panda3D InputDevice) and optional mouse flight.

Controls (keyboard)
-------------------
W/S or Up/Down  pitch (W/Up = nose down / stick forward, S/Down = nose up / stick back)
A/D or Left/Right  roll left/right
Q/E             yaw left/right
Shift / +       throttle up (held, ramps)
Ctrl / -        throttle down (held, ramps)
Tab             afterburner toggle
G               gear toggle
B               wheel brakes (held)
V               speedbrake toggle
P               pause toggle
R               reset (one-shot)
C               camera toggle (one-shot)
H               HUD toggle (one-shot)
Esc             quit
"""
from __future__ import annotations

import logging
import math
from typing import Any, Callable, Mapping, Optional

from panda3d.core import ButtonHandle, KeyboardButton

from .types import ControlInputs

log = logging.getLogger(__name__)

DEFAULTS: dict[str, float] = {
    "pitch_rate": 2.5,        # axis units/s while key held
    "roll_rate": 3.0,
    "yaw_rate": 3.0,
    "return_rate": 4.0,       # axis units/s returning to centre
    "throttle_rate": 0.4,     # throttle units/s
    "brake_rate": 4.0,
    "speedbrake_rate": 2.0,
    "deadzone": 0.08,
    "expo": 0.35,
    "mouse_sensitivity": 1.0,
}


def clamp(value: float, lo: float, hi: float) -> float:
    """Clamp ``value`` to ``[lo, hi]`` (NaN becomes ``lo``)."""
    if value != value:
        return lo
    return max(lo, min(hi, value))


def approach(current: float, target: float, rate: float, dt: float) -> float:
    """Move ``current`` toward ``target`` by at most ``rate * dt``."""
    step = max(0.0, rate) * max(0.0, dt)
    if abs(target - current) <= step:
        return target
    return current + math.copysign(step, target - current)


def shape_axis(value: float, deadzone: float = 0.08, expo: float = 0.35) -> float:
    """Apply a deadzone (rescaled so output is continuous) and expo curve.

    ``expo`` blends linear and cubic response: ``(1-e)*x + e*x^3``.
    """
    v = clamp(value, -1.0, 1.0)
    dz = clamp(deadzone, 0.0, 0.95)
    mag = abs(v)
    if mag <= dz:
        return 0.0
    mag = (mag - dz) / (1.0 - dz)
    e = clamp(expo, 0.0, 1.0)
    mag = (1.0 - e) * mag + e * mag ** 3
    return math.copysign(mag, v)


class InputManager:
    """Collects pilot input and turns it into :class:`ControlInputs` each frame."""

    def __init__(self, base: Any, config: Optional[Mapping[str, Any]] = None) -> None:
        self.base = base
        cfg = dict(config or {})
        inp = cfg.get("input", {}) or {}
        self._use_joystick = bool(inp.get("joystick", True))
        self._mouse_flight = bool(inp.get("mouse_flight", False))
        self._tune = dict(DEFAULTS)
        for key in DEFAULTS:
            if key in inp:
                try:
                    self._tune[key] = float(inp[key])
                except (TypeError, ValueError):
                    log.warning("Ignoring invalid input setting %s=%r", key, inp[key])

        self._pitch = 0.0
        self._roll = 0.0
        self._yaw = 0.0
        self._throttle = 0.0
        self._brakes = 0.0
        self._speedbrake = 0.0
        self._afterburner = False
        self._gear_down = True
        self._speedbrake_on = False
        self._paused = False
        self._reset = False
        self._camera_toggle = False
        self._hud_toggle = False
        self._quit = False

        self._device: Any = None
        self._prev_buttons: dict[str, bool] = {}
        self._key_cache: dict[str, ButtonHandle] = {}
        self._register_events()

    # ------------------------------------------------------------------ events
    def _register_events(self) -> None:
        accept: Optional[Callable[..., Any]] = getattr(self.base, "accept", None)
        if accept is None:
            return
        for key, handler in (
            ("tab", self.toggle_afterburner),
            ("g", self.toggle_gear),
            ("v", self.toggle_speedbrake),
            ("p", self.toggle_pause),
            ("r", self.request_reset),
            ("c", self.request_camera_toggle),
            ("h", self.request_hud_toggle),
            ("escape", self.request_quit),
        ):
            accept(key, handler)
        if self._use_joystick:
            accept("connect-device", self._on_device_connect)
            accept("disconnect-device", self._on_device_disconnect)
            self._attach_first_device()

    def set_throttle(self, value: float) -> None:
        """Set the throttle lever position (clamped to 0..1)."""
        self._throttle = clamp(float(value), 0.0, 1.0)

    def toggle_afterburner(self) -> None:
        """Toggle afterburner."""
        self._afterburner = not self._afterburner

    def toggle_gear(self) -> None:
        """Toggle landing gear."""
        self._gear_down = not self._gear_down

    def toggle_speedbrake(self) -> None:
        """Toggle speedbrake."""
        self._speedbrake_on = not self._speedbrake_on

    def toggle_pause(self) -> None:
        """Toggle pause."""
        self._paused = not self._paused

    def request_reset(self) -> None:
        """Latch a one-shot reset request."""
        self._reset = True

    def request_camera_toggle(self) -> None:
        """Latch a one-shot camera toggle request."""
        self._camera_toggle = True

    def request_hud_toggle(self) -> None:
        """Latch a one-shot HUD toggle request."""
        self._hud_toggle = True

    def request_quit(self) -> None:
        """Latch a quit request."""
        self._quit = True

    def camera_mode_toggle_requested(self) -> bool:
        """Return True once per camera-toggle press."""
        value, self._camera_toggle = self._camera_toggle, False
        return value

    def hud_toggle_requested(self) -> bool:
        """Return True once per HUD-toggle press."""
        value, self._hud_toggle = self._hud_toggle, False
        return value

    def quit_requested(self) -> bool:
        """Return True once the quit key was pressed."""
        return self._quit

    # ---------------------------------------------------------------- joystick
    @property
    def device(self) -> Any:
        """The currently attached joystick/gamepad, or None."""
        return self._device

    def _attach_first_device(self) -> None:
        devices = getattr(self.base, "devices", None)
        if devices is None:
            return
        try:
            from panda3d.core import InputDevice

            for cls in (InputDevice.DeviceClass.flight_stick, InputDevice.DeviceClass.gamepad):
                found = devices.getDevices(cls)
                if len(found) > 0:
                    self._device = found[0]
                    log.info("Input device attached: %s", self._device.name)
                    return
        except Exception:  # noqa: BLE001 - device layer varies by platform
            log.exception("Could not enumerate input devices")

    def _device_class(self, device: Any) -> Any:
        return getattr(device, "device_class", None)

    def _is_supported(self, device: Any) -> bool:
        from panda3d.core import InputDevice

        return self._device_class(device) in (
            InputDevice.DeviceClass.flight_stick,
            InputDevice.DeviceClass.gamepad,
        )

    def _on_device_connect(self, device: Any) -> None:
        if self._device is None and self._is_supported(device):
            self._device = device
            self._prev_buttons.clear()
            log.info("Input device connected: %s", device.name)

    def _on_device_disconnect(self, device: Any) -> None:
        if device is self._device:
            log.info("Input device disconnected: %s", device.name)
            self._device = None
            self._prev_buttons.clear()
            self._attach_first_device()

    def _axis(self, axis: Any) -> Optional[float]:
        from panda3d.core import InputDevice

        try:
            state = self._device.findAxis(axis)
        except Exception:  # noqa: BLE001
            return None
        return float(state.value) if state is not None and state.axis != InputDevice.Axis.none else None

    def _button(self, name: str, handle: Any) -> bool:
        """Edge-detected press (True only on the frame the button goes down)."""
        try:
            state = self._device.findButton(handle)
            down = bool(state.pressed) if state is not None else False
        except Exception:  # noqa: BLE001
            down = False
        was = self._prev_buttons.get(name, False)
        self._prev_buttons[name] = down
        return down and not was

    def _held_button(self, handle: Any) -> bool:
        try:
            state = self._device.findButton(handle)
            return bool(state.pressed) if state is not None else False
        except Exception:  # noqa: BLE001
            return False

    def _read_joystick(self) -> Optional[dict[str, float]]:
        """Return shaped joystick axes (missing axes omitted) and process buttons."""
        if self._device is None:
            return None
        from panda3d.core import GamepadButton, InputDevice

        axis = InputDevice.Axis
        dz, ex = self._tune["deadzone"], self._tune["expo"]
        out: dict[str, float] = {}
        roll = self._axis(axis.left_x)
        pitch = self._axis(axis.left_y)
        if roll is None:
            roll = self._axis(axis.x)
        if roll is None:
            roll = self._axis(axis.roll)
        if pitch is None:
            pitch = self._axis(axis.y)
        if pitch is None:
            pitch = self._axis(axis.pitch)
        yaw = self._axis(axis.rudder)
        if yaw is None:
            yaw = self._axis(axis.yaw)
        if yaw is None:
            yaw = self._axis(axis.right_x)
        if roll is not None:
            out["roll"] = shape_axis(roll, dz, ex)
        if pitch is not None:
            out["pitch"] = shape_axis(-pitch, dz, ex)  # Panda: up on stick is +1
        if yaw is not None:
            out["yaw"] = shape_axis(yaw, dz, ex)
        throttle = self._axis(axis.throttle)
        if throttle is not None:
            out["throttle"] = clamp((throttle + 1.0) * 0.5, 0.0, 1.0)
        else:
            rt = self._axis(axis.right_trigger) or 0.0
            lt = self._axis(axis.left_trigger) or 0.0
            out["throttle_rate"] = clamp(rt, 0.0, 1.0) - clamp(lt, 0.0, 1.0)
        if self._button("gear", GamepadButton.face_a()) or self._button(
            "gear_js", GamepadButton.joystick(1)
        ):
            self.toggle_gear()
        if self._button("ab", GamepadButton.face_b()) or self._button(
            "ab_js", GamepadButton.trigger()
        ):
            self.toggle_afterburner()
        if self._button("sb", GamepadButton.face_x()):
            self.toggle_speedbrake()
        if self._held_button(GamepadButton.face_y()) or self._held_button(
            GamepadButton.joystick(2)
        ):
            out["brake"] = 1.0
        return out

    # ---------------------------------------------------------------- keyboard
    def _handle(self, name: str) -> ButtonHandle:
        handle = self._key_cache.get(name)
        if handle is None:
            specials = {
                "up": KeyboardButton.up,
                "down": KeyboardButton.down,
                "left": KeyboardButton.left,
                "right": KeyboardButton.right,
                "shift": KeyboardButton.shift,
                "control": KeyboardButton.control,
            }
            handle = specials[name]() if name in specials else KeyboardButton.asciiKey(name)
            self._key_cache[name] = handle
        return handle

    def _key_down(self, name: str) -> bool:
        """True while the named key is held. Override/patch in tests."""
        watcher = getattr(self.base, "mouseWatcherNode", None)
        if watcher is None:
            return False
        try:
            return bool(watcher.isButtonDown(self._handle(name)))
        except Exception:  # noqa: BLE001
            return False

    def _any(self, *names: str) -> bool:
        return any(self._key_down(n) for n in names)

    def _axis_target(self, neg: bool, pos: bool) -> float:
        return float(pos) - float(neg)

    def _mouse_axes(self) -> Optional[tuple[float, float]]:
        watcher = getattr(self.base, "mouseWatcherNode", None)
        if watcher is None or not self._mouse_flight:
            return None
        try:
            if not watcher.hasMouse():
                return None
            s = self._tune["mouse_sensitivity"]
            return (
                clamp(watcher.getMouseX() * s, -1.0, 1.0),
                clamp(watcher.getMouseY() * s, -1.0, 1.0),
            )
        except Exception:  # noqa: BLE001
            return None

    # -------------------------------------------------------------------- poll
    def poll(self, dt: float) -> ControlInputs:
        """Advance smoothing by ``dt`` seconds and return the current controls."""
        dt = clamp(dt, 0.0, 0.25)
        t = self._tune

        # Key bindings: W/Up pushes the stick forward (nose down) per convention.
        pitch_t = self._axis_target(self._any("w", "up"), self._any("s", "down"))
        roll_t = self._axis_target(self._any("a", "left"), self._any("d", "right"))
        yaw_t = self._axis_target(self._any("q"), self._any("e"))
        # Flight-sim convention: pitch +1 = stick back (nose up) = S/Down.
        keys_active = (pitch_t, roll_t, yaw_t) != (0.0, 0.0, 0.0)

        def ramp(cur: float, target: float, rate: float) -> float:
            speed = rate if target != 0.0 else t["return_rate"]
            return approach(cur, target, speed, dt)

        self._pitch = ramp(self._pitch, pitch_t, t["pitch_rate"])
        self._roll = ramp(self._roll, roll_t, t["roll_rate"])
        self._yaw = ramp(self._yaw, yaw_t, t["yaw_rate"])

        up = self._any("shift", "+", "=")
        down = self._any("control", "-")
        throttle_dir = float(up) - float(down)
        self._throttle = clamp(self._throttle + throttle_dir * t["throttle_rate"] * dt, 0.0, 1.0)

        brake_t = 1.0 if self._key_down("b") else 0.0
        js = self._read_joystick()
        if js is not None and "brake" in js:
            brake_t = max(brake_t, js["brake"])
        self._brakes = approach(self._brakes, brake_t, t["brake_rate"], dt)
        self._speedbrake = approach(
            self._speedbrake, 1.0 if self._speedbrake_on else 0.0, t["speedbrake_rate"], dt
        )

        pitch, roll, yaw = self._pitch, self._roll, self._yaw
        if js is not None:
            if "throttle" in js:
                self._throttle = js["throttle"]
            else:
                self._throttle = clamp(
                    self._throttle + js.get("throttle_rate", 0.0) * t["throttle_rate"] * dt,
                    0.0,
                    1.0,
                )
            pitch = pitch if abs(pitch) > 1e-6 else js.get("pitch", 0.0)
            roll = roll if abs(roll) > 1e-6 else js.get("roll", 0.0)
            yaw = yaw if abs(yaw) > 1e-6 else js.get("yaw", 0.0)
        mouse = self._mouse_axes()
        if mouse is not None and not keys_active:
            mx, my = mouse
            roll = roll if abs(roll) > 1e-6 else shape_axis(mx, 0.02, t["expo"])
            pitch = pitch if abs(pitch) > 1e-6 else shape_axis(my, 0.02, t["expo"])

        reset, self._reset = self._reset, False
        return ControlInputs(
            pitch=clamp(pitch, -1.0, 1.0),
            roll=clamp(roll, -1.0, 1.0),
            yaw=clamp(yaw, -1.0, 1.0),
            throttle=self._throttle,
            afterburner=self._afterburner,
            gear_down=self._gear_down,
            brakes=clamp(self._brakes, 0.0, 1.0),
            speedbrake=clamp(self._speedbrake, 0.0, 1.0),
            paused=self._paused,
            reset=reset,
        )
