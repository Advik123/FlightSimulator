"""Input mapping: keyboard, joystick/gamepad (Panda3D InputDevice) and optional mouse flight.

Controls (keyboard)
-------------------
W/S or Up/Down  pitch (W/Up = nose down / stick forward, S/Down = nose up / stick back)
A/D or Left/Right  roll left/right
Q/E             yaw left/right
[ / ] or Home/End  pitch trim down / up (a 1-G bias while autotrim is on)
T               1-G autotrim toggle
Y               roll (bank) hold toggle
O               AoA limiter override toggle (default on; off shows "AOA LIMIT OFF")
L               auto-land toggle (virtual runway along current heading)
Shift / +       throttle up (held, ramps)
Ctrl / -        throttle down (held, ramps)
Tab             afterburner toggle
G               gear toggle (locked down while on the ground)
B               wheel brakes (held)
V               speedbrake toggle
P               pause toggle
R               reset (one-shot)
C               camera toggle (one-shot)
H               HUD toggle (one-shot)
M               mute all sound (one-shot); sonic boom visuals still play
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
    "pitch_attack_rate": 2.5,
    "pitch_return_rate": 2.0,
    "roll_attack_rate": 3.0,
    "roll_return_rate": 2.2,
    "yaw_attack_rate": 1.8,
    "yaw_return_rate": 2.4,
    "throttle_rate": 0.4,
    "brake_rate": 4.0,
    "speedbrake_rate": 2.0,
    "deadzone": 0.08,
    "expo": 0.35,
    "keyboard_expo": 0.25,
    "keyboard_max_deflection": 0.9,
    "keyboard_full_deflection_hold_s": 1.0,
    "trim_rate": 0.35,
    "mouse_sensitivity": 1.0,
    # Legacy aliases (config may still use these names)
    "pitch_rate": 1.35,
    "roll_rate": 1.6,
    "yaw_rate": 1.8,
    "return_rate": 2.0,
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
        self._autotrim_default = bool((cfg.get("flight", {}) or {}).get("autotrim", True))
        self._autotrim = self._autotrim_default
        self._rollhold_default = bool((cfg.get("flight", {}) or {}).get("roll_hold", True))
        self._rollhold = self._rollhold_default
        self._autoland = False
        self._aoa_limit_off = False
        self._tune = dict(DEFAULTS)
        for key in DEFAULTS:
            if key in inp:
                try:
                    self._tune[key] = float(inp[key])
                except (TypeError, ValueError):
                    log.warning("Ignoring invalid input setting %s=%r", key, inp[key])
        # Map legacy single-rate names onto attack rates when explicit keys omitted
        if "pitch_attack_rate" not in inp and "pitch_rate" in inp:
            self._tune["pitch_attack_rate"] = self._tune["pitch_rate"]
        if "roll_attack_rate" not in inp and "roll_rate" in inp:
            self._tune["roll_attack_rate"] = self._tune["roll_rate"]
        if "yaw_attack_rate" not in inp and "yaw_rate" in inp:
            self._tune["yaw_attack_rate"] = self._tune["yaw_rate"]
        for axis, leg in (("pitch", "pitch_return_rate"), ("roll", "roll_return_rate"), ("yaw", "yaw_return_rate")):
            if leg not in inp and "return_rate" in inp:
                self._tune[leg] = self._tune["return_rate"]

        self._pitch_raw = 0.0
        self._roll_raw = 0.0
        self._yaw_raw = 0.0
        self._throttle = 0.0
        self._brakes = 0.0
        self._speedbrake = 0.0
        self._pitch_trim = 0.0
        self._pitch_hold_s = 0.0
        self._roll_hold_s = 0.0
        self._yaw_hold_s = 0.0
        self._afterburner = False
        self._gear_down = True
        self._on_ground = False
        self._gear_locked_s = 0.0
        self._speedbrake_on = False
        self._paused = False
        self._reset = False
        self._camera_toggle = False
        self._hud_toggle = False
        self._mute_toggle = False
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
            ("m", self.request_mute_toggle),
            ("t", self.toggle_autotrim),
            ("y", self.toggle_rollhold),
            ("l", self.toggle_autoland),
            ("o", self.toggle_aoa_limit),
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

    def set_afterburner(self, on: bool) -> None:
        """Set afterburner toggle state (auto-land forces this off while engaged)."""
        self._afterburner = bool(on)

    def reset_controls(self) -> None:
        """Return every control to its fresh-startup value (called on Reset).

        Pending one-shot requests other than quit are dropped and held-key
        smoothing restarts from neutral.
        """
        self._pitch_raw = self._roll_raw = self._yaw_raw = 0.0
        self._pitch_hold_s = self._roll_hold_s = self._yaw_hold_s = 0.0
        self._throttle = 0.0
        self._brakes = 0.0
        self._speedbrake = 0.0
        self._pitch_trim = 0.0
        self._autotrim = self._autotrim_default
        self._rollhold = self._rollhold_default
        self._autoland = False
        self._afterburner = False
        self._gear_down = True
        self._gear_locked_s = 0.0
        self._speedbrake_on = False
        self._paused = False
        self._reset = False
        self._camera_toggle = False
        self._hud_toggle = False
        self._mute_toggle = False
        self._prev_buttons.clear()

    def toggle_autotrim(self) -> None:
        """Toggle the F-22 1-G pitch autotrim."""
        self._autotrim = not self._autotrim

    def toggle_rollhold(self) -> None:
        """Toggle the roll (bank) hold."""
        self._rollhold = not self._rollhold

    def toggle_aoa_limit(self) -> None:
        """Toggle the AoA/G limiter override. Survives Reset, like a cockpit switch."""
        self._aoa_limit_off = not self._aoa_limit_off

    def toggle_autoland(self) -> None:
        """Toggle virtual-runway auto-land along current heading."""
        if self._autoland:
            self._autoland = False
            self._afterburner = False
        else:
            self._afterburner = False
            self._autoland = True

    def toggle_afterburner(self) -> None:
        """Toggle afterburner."""
        self._afterburner = not self._afterburner

    def set_on_ground(self, on_ground: bool) -> None:
        """Tell the gear handle whether the jet is on the ground."""
        self._on_ground = bool(on_ground)
        if self._on_ground:
            self._gear_down = True

    def set_gear_down(self, down: bool) -> None:
        """Set the landing-gear handle (used after landing / reset)."""
        self._gear_down = bool(down)

    def gear_locked_notice(self) -> bool:
        """True while the HUD should show that the gear is locked down."""
        return self._gear_locked_s > 0.0

    def toggle_gear(self) -> None:
        """Toggle landing gear. On the ground the gear stays down and locked."""
        if self._on_ground and self._gear_down:
            self._gear_locked_s = 2.0
            return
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

    def request_mute_toggle(self) -> None:
        """Latch a one-shot mute toggle request."""
        self._mute_toggle = True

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

    def mute_toggle_requested(self) -> bool:
        """Return True once per mute-toggle press."""
        value, self._mute_toggle = self._mute_toggle, False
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
                "home": KeyboardButton.home,
                "end": KeyboardButton.end,
                "[": KeyboardButton.asciiKey("["),
                "]": KeyboardButton.asciiKey("]"),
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

    def _keyboard_axis(
        self,
        raw: float,
        target: float,
        attack_rate: float,
        return_rate: float,
        hold_s: float,
        dt: float,
        expo: float,
        max_defl: float,
        full_hold_s: float,
    ) -> tuple[float, float, float]:
        """Ramp keyboard axis, track hold time, apply progressive max + expo."""
        if target != 0.0:
            hold_s = min(full_hold_s * 2.0, hold_s + dt)
            rate = attack_rate
        else:
            hold_s = 0.0
            rate = return_rate
        raw = approach(raw, target, rate, dt)
        blend = clamp(hold_s / full_hold_s, 0.0, 1.0) if target != 0.0 else 0.0
        cap = max_defl + (1.0 - max_defl) * blend
        shaped = shape_axis(raw, 0.0, expo) * cap
        return raw, shaped, hold_s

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
        self._gear_locked_s = max(0.0, self._gear_locked_s - dt)
        if self._on_ground:
            self._gear_down = True

        pitch_t = self._axis_target(self._any("w", "up"), self._any("s", "down"))
        roll_t = self._axis_target(self._any("a", "left"), self._any("d", "right"))
        yaw_t = self._axis_target(self._any("q"), self._any("e"))
        keys_active = (pitch_t, roll_t, yaw_t) != (0.0, 0.0, 0.0)

        k_expo = t["keyboard_expo"]
        k_max = clamp(t["keyboard_max_deflection"], 0.2, 1.0)
        k_hold = max(0.5, t["keyboard_full_deflection_hold_s"])

        self._pitch_raw, pitch, self._pitch_hold_s = self._keyboard_axis(
            self._pitch_raw, pitch_t, t["pitch_attack_rate"], t["pitch_return_rate"],
            self._pitch_hold_s, dt, k_expo, k_max, k_hold,
        )
        self._roll_raw, roll, self._roll_hold_s = self._keyboard_axis(
            self._roll_raw, roll_t, t["roll_attack_rate"], t["roll_return_rate"],
            self._roll_hold_s, dt, k_expo, k_max, k_hold,
        )
        self._yaw_raw, yaw, self._yaw_hold_s = self._keyboard_axis(
            self._yaw_raw, yaw_t, t["yaw_attack_rate"], t["yaw_return_rate"],
            self._yaw_hold_s, dt, k_expo, k_max, k_hold,
        )

        trim_rate = t["trim_rate"] * dt
        if self._any("]", "end"):
            self._pitch_trim = clamp(self._pitch_trim + trim_rate, -1.0, 1.0)
        if self._any("[", "home"):
            self._pitch_trim = clamp(self._pitch_trim - trim_rate, -1.0, 1.0)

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

        pitch, roll, yaw = pitch, roll, yaw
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

        pitch = clamp(pitch + self._pitch_trim, -1.0, 1.0)

        if self._autoland and (abs(pitch) > 0.35 or abs(roll) > 0.35):
            self._autoland = False
            self._afterburner = False

        ab = self._afterburner and not self._autoland
        reset, self._reset = self._reset, False
        return ControlInputs(
            pitch=pitch,
            roll=clamp(roll, -1.0, 1.0),
            yaw=clamp(yaw, -1.0, 1.0),
            throttle=self._throttle,
            afterburner=ab,
            gear_down=self._gear_down,
            brakes=clamp(self._brakes, 0.0, 1.0),
            speedbrake=clamp(self._speedbrake, 0.0, 1.0),
            pitch_trim=self._pitch_trim,
            autotrim=self._autotrim,
            roll_hold=self._rollhold,
            autoland=self._autoland,
            aoa_limit_off=self._aoa_limit_off,
            paused=self._paused,
            reset=reset,
        )