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
    assert 0 < first < 1
    for _ in range(20):
        out = mgr.poll(0.1)
    assert out.roll == 1.0
    mgr.held = set()
    for _ in range(20):
        out = mgr.poll(0.1)
    assert out.roll == 0.0


def test_pitch_direction_and_yaw():
    out = settle(make({"s"}))
    assert out.pitch == 1.0
    out = settle(make({"up", "q"}))
    assert out.pitch == -1.0 and out.yaw == -1.0


def test_throttle_held_value():
    mgr = make({"shift"})
    for _ in range(10):
        out = mgr.poll(0.1)
    assert out.throttle == pytest.approx(0.4)
    mgr.held = set()
    assert mgr.poll(1.0).throttle == pytest.approx(0.4)
    mgr.held = {"control"}
    assert settle(mgr).throttle == 0.0


def test_toggles_and_one_shots():
    mgr = make()
    ev = mgr.base.events
    ev["tab"](); ev["g"](); ev["v"](); ev["p"](); ev["r"](); ev["c"](); ev["h"]()
    out = mgr.poll(0.1)
    assert out.afterburner and not out.gear_down and out.paused and out.reset
    assert 0 < out.speedbrake <= 1
    assert not mgr.poll(0.1).reset
    assert mgr.camera_mode_toggle_requested() and not mgr.camera_mode_toggle_requested()
    assert mgr.hud_toggle_requested() and not mgr.hud_toggle_requested()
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
