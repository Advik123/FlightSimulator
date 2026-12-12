"""App-level spawn, reset and airborne checks on the flat terrain (offscreen, in a subprocess)."""
from __future__ import annotations

import subprocess
import sys

import pytest

from tests.conftest import ROOT

SCRIPT = """
import dataclasses
from f22sim.app import SimApp
from f22sim.config import load_config
from f22sim.types import ControlInputs

cfg = load_config('config.toml')
cfg['graphics'].update(width=320, height=180)
cfg['model']['glb_path'] = {glb!r}
cfg['start']['on_runway'] = {on_runway}
ground = cfg['terrain']['flat_elevation_m']
app = SimApp(cfg, offscreen=True)

live = {{'controls': ControlInputs(gear_down=True)}}
app.input.poll = lambda dt: live['controls']


def run(seconds):
    for _ in range(int(round(seconds * 60))):
        app.advance(1 / 60)


def check_on_runway(tag):
    from panda3d.core import Vec3

    from f22sim.attitude import jsbsim_to_pose_quat
    from f22sim.model import PROC_GEAR_MAIN_L, PROC_GEAR_MAIN_R, PROC_GEAR_NOSE, wheel_clearance_deficit_m

    s = app.state
    cg = float(getattr(app.flight, 'cg_height_m', 0.0) or 0.0)
    quat = jsbsim_to_pose_quat(s.heading_deg, s.pitch_deg, s.roll_deg)
    root = Vec3(s.x_m, s.y_m, s.z_m) - quat.xform(Vec3(0.0, 0.0, cg))
    if s.gear_pos > 0.5 and s.on_ground and cg > 0.0:
        root.z += wheel_clearance_deficit_m(
            s.x_m, s.y_m, s.z_m, cg, s.heading_deg, s.pitch_deg, s.roll_deg,
            app.terrain.height_at, s.gear_pos,
        )
    min_wheel = float('inf')
    for wx, wy, wz in (PROC_GEAR_NOSE, PROC_GEAR_MAIN_L, PROC_GEAR_MAIN_R):
        w = quat.xform(Vec3(wx, wy, wz))
        min_wheel = min(min_wheel, root.z + w.z)
    assert min_wheel >= ground - 0.01, (tag, min_wheel - ground)
    assert abs(s.roll_deg) < 0.1 and abs(s.pitch_deg) < 0.5, (tag, s.pitch_deg, s.roll_deg)
    assert s.on_ground and s.ias_kts < 0.5, (tag, s.ias_kts)
    assert not app.aircraft.is_hidden(), tag
    for name in ('velocities/p-rad_sec', 'velocities/q-rad_sec', 'velocities/r-rad_sec'):
        assert abs(app.flight._fdm[name]) < 1e-4, (tag, name)


if {on_runway}:
    check_on_runway('spawn')
    x0, y0 = app.state.x_m, app.state.y_m
    live['controls'] = ControlInputs(throttle=1.0, afterburner=True, gear_down=True)
    run(8.0)
    moved = ((app.state.x_m - x0) ** 2 + (app.state.y_m - y0) ** 2) ** 0.5
    assert moved > 100.0 and app.state.on_ground, (moved, app.state)
    app.aircraft.hide()
    live['controls'] = ControlInputs(reset=True, gear_down=True)
    run(1 / 60)
    live['controls'] = ControlInputs(gear_down=True)
    run(1 / 60)
    check_on_runway('reset')
    live['controls'] = ControlInputs(throttle=1.0, afterburner=True, gear_down=True)
    for _ in range(60 * 60):
        app.advance(1 / 60)
        if app.state.ias_kts >= 160.0:
            break
    assert app.state.ias_kts >= 160.0 and app.state.on_ground, app.state
    live['controls'] = ControlInputs(throttle=1.0, afterburner=True, pitch=0.25, gear_down=True)
    run(10.0)
    assert not app.state.on_ground and app.state.alt_agl_m > 30.0, app.state
    print('TAKEOFF_OK')
else:
    s = app.state
    assert not s.on_ground and abs(s.alt_msl_m - cfg['start']['alt_msl_m']) < 5.0, s
    live['controls'] = ControlInputs(throttle=app.flight.trim_throttle, gear_down=False)
    for _ in range(120 * 60):
        app.advance(1 / 60)
        assert not app.crashed, app.state
    assert not app.state.on_ground and app.state.alt_agl_m > 500.0, app.state
    print('AIRBORNE_OK', round(app.state.alt_agl_m))
"""


@pytest.mark.parametrize("on_runway, marker", [(True, "TAKEOFF_OK"), (False, "AIRBORNE_OK")])
def test_app_spawn_reset_and_airborne_no_crash(on_runway, marker):
    glb = str(ROOT / "F-22 Model" / "F22_Raptor_v3.glb")
    script = SCRIPT.format(glb=glb, on_runway=on_runway)
    out = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert marker in out.stdout, out.stdout[-1500:] + out.stderr[-2500:]
