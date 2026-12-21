"""Headless tests for f22sim.input."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from panda3d.core import loadPrcFileData  # noqa: E402

loadPrcFileData("", "window-type offscreen\naudio-library-name null")

from f22sim.input import InputManager, approach, shape_axis  # noqa: E402
from f22sim.types import ControlInputs  # noqa: E402


class FakeBase:
    def __init__(self):
        self.events = {}
        self.mouseWatcherNode = None
        self.devices = None

    def accept(self, name, fn):
        self.events[name] = fn


class Keys(InputManager):
    held: set = set()

    def _key_down(self, name):
        return name in self.held


def settle(mgr, n=40):
    for _ in range(n):
        out = mgr.poll(0.1)
    return out


def make(held=(), cfg=None):
    mgr = Keys(FakeBase(), cfg or {"input": {"joystick": False}})
    mgr.held = set(held)
    return mgr


def test_poll_headless_real_showbase_ranges():
    from direct.showbase.ShowBase import ShowBase

    base = ShowBase(windowType="offscreen")
    try:
        mgr = InputManager(base, {"input": {"joystick": True, "mouse_flight": True}})
        out = mgr.poll(0.016)
        assert isinstance(out, ControlInputs)
        assert -1 <= out.pitch <= 1 and -1 <= out.roll <= 1 and -1 <= out.yaw <= 1
        assert 0 <= out.throttle <= 1 and 0 <= out.brakes <= 1
        assert out.gear_down and not out.paused and not out.reset
    finally:
        base.destroy()


def test_axes_ramp_and_center():
    mgr = make({"d"})
    first = mgr.poll(0.1).roll
    assert 0 < first < 0.35
    for _ in range(45):
        out = mgr.poll(0.1)
    assert out.roll >= 0.85
    mgr.held = set()
    for _ in range(25):
        out = mgr.poll(0.1)
    assert out.roll == 0.0


def test_pitch_direction_and_yaw():
    out = settle(make({"s"}), n=45)
    assert out.pitch >= 0.55
    out = settle(make({"up", "q"}), n=45)
    assert out.pitch <= -0.55 and out.yaw <= -0.55


def test_keyboard_progressive_authority():
    mgr = make({"d"})
    short = mgr.poll(0.15).roll
    for _ in range(50):
        out = mgr.poll(0.1)
    assert short < out.roll


def test_pitch_trim_keys():
    mgr = make({"]"})
    for _ in range(30):
        out = mgr.poll(0.1)
    assert out.pitch > 0.2
    assert out.pitch_trim > 0.2


def test_pitch_trim_holds_after_key_release():
    mgr = make({"]"})
    for _ in range(20):
        mgr.poll(0.1)
    held = mgr.poll(0.1).pitch_trim
    assert held > 0.15
    mgr.held = set()
    out = mgr.poll(0.5)
    assert out.pitch_trim == pytest.approx(held)
    assert "TRIM" not in str(out) or out.pitch_trim > 0.1


def test_separate_attack_return_rates():
    mgr = make({"d"}, {"input": {"joystick": False, "roll_attack_rate": 0.5, "roll_return_rate": 8.0}})
    for _ in range(20):
        mgr.poll(0.1)
    mgr.held = set()
    mid = mgr.poll(0.05).roll
    assert 0.0 < mid < 0.95
    assert settle(mgr, n=5).roll == 0.0


def test_throttle_held_value():
    mgr = make({"shift"})
    for _ in range(10):
        out = mgr.poll(0.1)
    assert out.throttle == pytest.approx(0.4)
    mgr.held = set()
    assert mgr.poll(1.0).throttle == pytest.approx(0.4)
    mgr.held = {"control"}
    assert settle(mgr).throttle == 0.0


def test_autoland_clears_afterburner():
    mgr = make()
    mgr.base.events["tab"]()
    mgr.toggle_autoland()
    assert mgr.poll(0.1).afterburner is False and mgr.poll(0.1).autoland is True
    mgr._afterburner = True
    assert mgr.poll(0.1).afterburner is False
    mgr.held = {"s"}
    out = settle(mgr, n=8)
    assert not out.autoland and not out.afterburner


def test_gear_locked_on_ground():
    mgr = make()
    mgr.set_on_ground(True)
    mgr.toggle_gear()
    out = mgr.poll(0.1)
    assert out.gear_down
    assert mgr.gear_locked_notice()
    mgr.set_on_ground(False)
    mgr.toggle_gear()
    assert not mgr.poll(0.1).gear_down
    mgr.toggle_gear()
    assert mgr.poll(0.1).gear_down


def test_landing_latches_gear_handle_down():
    mgr = make()
    mgr.toggle_gear()
    assert not mgr.poll(0.1).gear_down
    mgr.set_on_ground(True)
    assert mgr.poll(0.1).gear_down
    mgr.set_on_ground(False)
    assert mgr.poll(0.1).gear_down


def test_toggles_and_one_shots():
    mgr = make()
    ev = mgr.base.events
    ev["tab"](); ev["g"](); ev["v"](); ev["p"](); ev["r"](); ev["c"](); ev["h"](); ev["m"]()
    out = mgr.poll(0.1)
    assert out.afterburner and not out.gear_down and out.paused and out.reset
    assert 0 < out.speedbrake <= 1
    assert not mgr.poll(0.1).reset
    assert mgr.camera_mode_toggle_requested() and not mgr.camera_mode_toggle_requested()
    assert mgr.hud_toggle_requested() and not mgr.hud_toggle_requested()
    assert mgr.mute_toggle_requested() and not mgr.mute_toggle_requested()
    assert not mgr.quit_requested()
    ev["escape"]()
    assert mgr.quit_requested()


def test_brakes_held():
    mgr = make({"b"})
    assert mgr.poll(1.0).brakes == 1.0
    mgr.held = set()
    assert mgr.poll(1.0).brakes == 0.0


def test_shape_axis_deadzone_expo():
    assert shape_axis(0.05) == 0.0
    assert shape_axis(1.0) == pytest.approx(1.0)
    assert shape_axis(-1.0) == pytest.approx(-1.0)
    assert 0 < shape_axis(0.5) < 0.5
    assert shape_axis(2.0) == pytest.approx(1.0)


def test_approach():
    assert approach(0, 1, 1, 0.25) == 0.25
    assert approach(0.9, 1, 1, 0.25) == 1
    assert approach(0, -1, 2, 0.25) == -0.5


def test_dt_extremes_safe():
    mgr = make({"d"})
    assert mgr.poll(-1.0).roll == 0.0
    assert mgr.poll(1e9).roll <= 1.0
    assert mgr.poll(float("nan")).roll <= 1.0


class FakeState:
    def __init__(self, value, axis):
        self.value, self.axis = value, axis


class FakeDevice:
    name = "fake"

    def __init__(self, axes=None):
        from panda3d.core import InputDevice

        self.device_class = InputDevice.DeviceClass.flight_stick
        self.axes = axes or {}

    def findAxis(self, axis):
        from panda3d.core import InputDevice

        v = self.axes.get(axis)
        return FakeState(v, axis) if v is not None else FakeState(0.0, InputDevice.Axis.none)

    def findButton(self, handle):
        return None


def test_joystick_connect_disconnect():
    from panda3d.core import InputDevice

    mgr = Keys(FakeBase(), {"input": {"joystick": True}})
    mgr.base.devices = SimpleNamespace(getDevices=lambda cls: [])
    dev = FakeDevice({InputDevice.Axis.x: 1.0, InputDevice.Axis.y: 1.0, InputDevice.Axis.throttle: 1.0})
    mgr.base.events["connect-device"](dev)
    assert mgr.device is dev
    out = mgr.poll(0.016)
    assert out.roll > 0.9 and out.pitch < -0.9 and out.throttle == 1.0
    mgr.base.events["disconnect-device"](dev)
    assert mgr.device is None
    assert mgr.poll(0.016).roll == 0.0


def test_set_throttle_clamps():
    from f22sim.input import InputManager
    m = InputManager.__new__(InputManager)
    m.set_throttle(1.7)
    assert m._throttle == 1.0
    m.set_throttle(-0.2)
    assert m._throttle == 0.0
    m.set_throttle(0.4)
    assert m._throttle == 0.4


def test_autotrim_toggle_key_and_reset_controls():
    mgr = make()
    assert mgr.poll(0.1).autotrim is True
    mgr.base.events["t"]()
    assert mgr.poll(0.1).autotrim is False
    mgr.reset_controls()
    assert mgr.poll(0.1).autotrim is True


def test_autotrim_config_default_off():
    mgr = make(cfg={"input": {"joystick": False}, "flight": {"autotrim": False}})
    assert mgr.poll(0.1).autotrim is False
    mgr.base.events["t"]()
    mgr.reset_controls()
    assert mgr.poll(0.1).autotrim is False


def test_aoa_limit_toggle_key_survives_reset():
    mgr = make()
    assert mgr.poll(0.1).aoa_limit_off is False
    mgr.base.events["o"]()
    assert mgr.poll(0.1).aoa_limit_off is True
    mgr.reset_controls()
    assert mgr.poll(0.1).aoa_limit_off is True
    mgr.base.events["o"]()
    assert mgr.poll(0.1).aoa_limit_off is False
