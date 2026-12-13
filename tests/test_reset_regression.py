"""Regression: crash -> Reset must restore a clean startup, and a later takeoff must not false-crash."""
from __future__ import annotations

import subprocess
import sys

from f22sim.flight import FlightModel
from f22sim.types import ControlInputs
from tests.conftest import ROOT
from tests.test_flight import _make

GROUND_M = 600.0


def test_stale_weight_on_wheels_does_not_crash_after_gear_up_takeoff():
    """JSBSim latches gear/wow=1 when the gear is retracted on the ground."""
    model: FlightModel = _make(terrain=lambda x, y: GROUND_M)
    model.reset(34.9, -117.9, GROUND_M, 58.0, 0.0, True)
    s = None
    for i in range(60 * 90):
        pitch = 0.3 if (s is not None and s.ias_kts > 150.0) else 0.0
        s = model.step(1 / 60, ControlInputs(throttle=1.0, afterburner=True, gear_down=False, pitch=pitch))
        assert not s.crashed, (i / 60, s)
    assert not s.on_ground and s.alt_agl_m > 300.0, s


SCRIPT = """
from f22sim.app import SimApp
from f22sim.config import load_config

cfg = load_config('config.toml')
cfg['graphics'].update(width=320, height=180)
cfg['model']['glb_path'] = {glb!r}
cfg['start']['on_runway'] = True
app = SimApp(cfg, offscreen=True)
keys = set()
app.input._key_down = lambda name: name in keys
app.input._read_joystick = lambda: None
inp = app.input


def run(seconds, until=None):
    for _ in range(int(round(seconds * 60))):
        app.advance(1 / 60)
        if app.crashed or (until and until()):
            return


def gear_nodes_angles():
    return {{n: app.animator.current_angle(n) for n in ('Gear_Nose', 'Gear_L', 'Gear_R')}}


def assert_fresh(tag):
    s = app.state
    assert not app.crashed and not app.paused and not s.crashed, tag
    assert inp._throttle == 0.0 and not inp._afterburner, (tag, inp._throttle, inp._afterburner)
    assert inp._gear_down and not inp._speedbrake_on and not inp._paused, tag
    assert inp._pitch_trim == 0.0 and inp._brakes == 0.0 and inp._speedbrake == 0.0, tag
    assert inp._pitch_raw == inp._roll_raw == inp._yaw_raw == 0.0, tag
    assert s.gear_pos == 1.0 and s.throttle_pos == 0.0 and s.speedbrake == 0.0, (tag, s)
    assert app.flight._fdm['gear/gear-cmd-norm'] == 1.0, tag
    assert app.camera_rig.mode == 'chase', tag
    assert s.on_ground and s.ias_kts < 0.5, (tag, s)
    assert abs(app.aircraft.get_z(app.render) - cfg['terrain']['flat_elevation_m']) < 0.05, tag
    for name, angle in baseline_gear.items():
        assert abs(app.animator.current_angle(name) - angle) < 1e-6, (tag, name)
    assert abs(app.state.vs_fpm) < 1.0 and abs(s.pitch_deg) < 0.5, tag


run(0.1)
baseline_gear = gear_nodes_angles()
assert_fresh('startup')
assert app.hud_info.get('afterburner') is False

inp.set_throttle(1.0)
inp.toggle_afterburner()
run(60, lambda: app.state.ias_kts > 150.0)
keys.add('s')
run(20, lambda: not app.state.on_ground and app.state.alt_agl_m > 5.0)
keys.discard('s')
assert not app.crashed
inp.toggle_gear()
run(8)
assert app.state.gear_pos == 0.0 and not app.crashed
assert any(abs(a - baseline_gear[n]) > 10.0 for n, a in gear_nodes_angles().items()), gear_nodes_angles()
keys.add('w')
run(60, lambda: app.crashed)
keys.clear()
assert app.crashed and app.paused, 'expected a crash into the ground'

inp.request_reset()
app.advance(1 / 60)
assert_fresh('after reset')
app.advance(1 / 60)
assert_fresh('one frame after reset')
run(2.0)
assert_fresh('2 s idle after reset')

inp.set_throttle(1.0)
inp.toggle_afterburner()
run(60, lambda: app.state.ias_kts > 150.0)
assert app.state.on_ground and app.state.ias_kts > 150.0, app.state
keys.add('s')
run(20, lambda: not app.state.on_ground and app.state.alt_agl_m > 5.0)
assert not app.state.on_ground, app.state
inp.toggle_gear()
for _ in range(60 * 40):
    app.advance(1 / 60)
    assert not app.crashed, (app.flight._crash_reason, app.state)
assert app.state.alt_agl_m > 300.0 and app.state.gear_pos == 0.0, app.state

# Reset with the gear retracted must bring the gear back; then fly out again with the gear raised.
inp.request_reset()
app.advance(1 / 60)
assert_fresh('second reset')
inp.set_throttle(1.0)
inp.toggle_afterburner()
run(60, lambda: app.state.ias_kts > 150.0)
keys.add('s')
run(20, lambda: not app.state.on_ground and app.state.alt_agl_m > 5.0)
inp.toggle_gear()
for _ in range(60 * 20):
    app.advance(1 / 60)
    assert not app.crashed, (app.flight._crash_reason, app.state)
assert app.state.gear_pos == 0.0, app.state
print('RESET_REGRESSION_OK')
"""


def test_crash_reset_restores_startup_and_next_takeoff_has_no_false_crash():
    glb = str(ROOT / "F-22 Model" / "F22_Raptor_v3.glb")
    out = subprocess.run(
        [sys.executable, "-c", SCRIPT.format(glb=glb)], cwd=ROOT, capture_output=True, text=True, timeout=900,
    )
    assert "RESET_REGRESSION_OK" in out.stdout, out.stdout[-1500:] + out.stderr[-2500:]
