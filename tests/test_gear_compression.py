"""Drawn landing gear telescopes with the physics strut compression (no whole-aircraft lift)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

BRAKE_SCENARIO = """
import json, os
from panda3d.core import loadPrcFileData
loadPrcFileData('', 'window-type offscreen\\nwin-size 320 180')
from f22sim.app import SimApp
from f22sim.config import load_config
from f22sim.types import ControlInputs

cfg = load_config('config.toml')
cfg['start']['on_runway'] = True
cfg['model']['glb_path'] = os.path.abspath('F-22 Model/F22_Raptor_v3.glb')
ground = cfg['terrain']['flat_elevation_m']
app = SimApp(cfg, offscreen=True)
live = {'c': ControlInputs()}
app.input.poll = lambda dt: live['c']


def wheels():
    glb = []
    for name in ('Gear_Nose', 'Gear_L', 'Gear_R'):
        lo, _ = app.aircraft.find('**/' + name).get_tight_bounds(app.render)
        glb.append(lo.z - ground)
    proc = []
    for unit in app.aircraft.find_all_matches('**/ProceduralGear/gear_unit'):
        lo, _ = unit.get_tight_bounds(app.render)
        proc.append(lo.z - ground)
    return glb, proc


def run(seconds, controls):
    live['c'] = controls
    for _ in range(int(seconds * 60)):
        app.advance(1 / 60)


out = {'rest': wheels(), 'rest_root_z': app.aircraft.get_z()}
burner = ControlInputs(throttle=1.0, afterburner=True)
while app.state.ias_kts < 150.0:
    run(1.0, burner)
run(1.0, burner)
out['rolling'] = wheels()
out['rolling_pitch'] = app.state.pitch_deg
run(2.5, ControlInputs(throttle=1.0, afterburner=True, brakes=1.0))
s = app.state
out['braking'] = wheels()
out['braking_pitch'] = s.pitch_deg
out['braking_on_ground'] = s.on_ground
out['braking_comp'] = list(app.animator.strut_compression_m)
out['braking_phys_comp'] = list(s.gear_compression_m)
out['braking_root_z'] = app.aircraft.get_z()
out['braking_cg_z'] = s.z_m
out['cg_height'] = app.flight.cg_height_m
run(3.0, ControlInputs())
out['released'] = wheels()
out['released_pitch'] = app.state.pitch_deg
print('RESULT' + json.dumps(out))
"""


@pytest.fixture(scope="module")
def brake_run():
    proc = subprocess.run(
        [sys.executable, "-c", BRAKE_SCENARIO], cwd=ROOT, capture_output=True, text=True, timeout=300,
    )
    line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT")), None)
    assert line, proc.stdout[-800:] + proc.stderr[-1500:]
    return json.loads(line[len("RESULT"):])


def test_braking_nose_down_keeps_all_drawn_wheels_on_terrain(brake_run):
    r = brake_run
    assert r["braking_on_ground"]
    assert r["braking_pitch"] < r["rolling_pitch"] - 3.0     # the body really squats nose-down
    for key in ("rest", "rolling", "braking", "released"):
        glb, proc = r[key]
        for z in glb + proc:
            assert abs(z) < 0.05, (key, glb, proc)


def test_braking_compresses_nose_strut_and_does_not_lift_the_aircraft(brake_run):
    r = brake_run
    nose, left, right = r["braking_comp"]
    assert nose > 0.3 and left < 0.0 and right < 0.0
    assert r["braking_phys_comp"][0] > 0.15            # compression comes from the physics strut
    # root stays tied to the physics CG; no ground-clearance lift
    assert r["braking_root_z"] == pytest.approx(r["braking_cg_z"] - r["cg_height"] * 0.9967, abs=0.02)


RETRACT_SCENARIO = """
import json, os
from panda3d.core import loadPrcFileData
loadPrcFileData('', 'window-type offscreen\\nwin-size 320 180')
from f22sim.app import SimApp
from f22sim.config import load_config
from f22sim.types import ControlInputs

cfg = load_config('config.toml')
cfg['start']['on_runway'] = False
cfg['start']['alt_msl_m'] = 2500.0
cfg['start']['speed_kts'] = 250.0
cfg['model']['glb_path'] = os.path.abspath('F-22 Model/F22_Raptor_v3.glb')
app = SimApp(cfg, offscreen=True)
live = {'c': ControlInputs(gear_down=True)}
app.input.poll = lambda dt: live['c']


def gear_z():
    return [app.aircraft.find('**/' + n).get_z(app.aircraft) for n in ('Gear_Nose', 'Gear_L', 'Gear_R')]


def run(seconds):
    for _ in range(int(seconds * 60)):
        app.advance(1 / 60)


live['c'] = ControlInputs(gear_down=True)
run(8.0)
down = gear_z()
down_angle = [app.animator.current_angle(n) for n in ('Gear_Nose', 'Gear_L', 'Gear_R')]
live['c'] = ControlInputs(gear_down=False)
run(8.0)
up_angle = [app.animator.current_angle(n) for n in ('Gear_Nose', 'Gear_L', 'Gear_R')]
print('RESULT' + json.dumps({'down': down, 'down_angle': down_angle, 'up_angle': up_angle,
                              'comp': list(app.animator.strut_compression_m),
                              'gear_pos': app.state.gear_pos, 'airborne': not app.state.on_ground}))
"""


def test_airborne_gear_unchanged_and_retraction_still_works():
    proc = subprocess.run(
        [sys.executable, "-c", RETRACT_SCENARIO], cwd=ROOT, capture_output=True, text=True, timeout=300,
    )
    line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT")), None)
    assert line, proc.stdout[-800:] + proc.stderr[-1500:]
    r = json.loads(line[len("RESULT"):])
    assert r["airborne"]
    assert r["down_angle"] == [0.0, 0.0, 0.0]
    assert all(abs(a) > 60.0 for a in r["up_angle"])           # gear swung up
    assert r["gear_pos"] < 0.05
    assert r["comp"] == [0.0, 0.0, 0.0]                         # no strut compression in the air


def test_drawn_compression_is_zero_airborne_and_with_gear_up():
    from f22sim.model import drawn_strut_compression_m
    from f22sim.types import AircraftState, GearGeometry

    geom = GearGeometry(((2.7, 0.0), (-0.85, -1.2), (-0.85, 1.2)), (0.1, 0.06, 0.06), -0.36, 0.0)
    loaded = (True, True, True)
    base = dict(pitch_deg=-5.0, gear_compression_m=(0.3, 0.0, 0.0), gear_loaded=loaded)
    assert drawn_strut_compression_m(AircraftState(on_ground=False, **base), geom) == (0.0, 0.0, 0.0)
    assert drawn_strut_compression_m(AircraftState(on_ground=True, gear_pos=0.5, **base), geom) == (0.0, 0.0, 0.0)
    assert drawn_strut_compression_m(AircraftState(on_ground=True, **base), None) == (0.0, 0.0, 0.0)
    nose, left, right = drawn_strut_compression_m(AircraftState(on_ground=True, **base), geom)
    assert nose > 0.3 and left == pytest.approx(right)


def test_flight_reports_physics_strut_compression_nose_down_when_braking():
    from tests.test_flight import _make
    from f22sim.types import ControlInputs

    model = _make(terrain=lambda x, y: 702.0)
    start = model.reset(34.9, -117.9, 702.0, 58.0, 0.0, True)
    assert model.gear_geometry is not None
    assert start.gear_loaded == (True, True, True)
    assert all(abs(c) < 0.02 for c in start.gear_compression_m)
    ctl = ControlInputs(throttle=1.0, afterburner=True)
    for _ in range(60 * 8):
        s = model.step(1 / 60, ctl)
    for _ in range(60 * 3):
        s = model.step(1 / 60, ControlInputs(throttle=1.0, afterburner=True, brakes=1.0))
    assert s.pitch_deg < -3.0
    assert s.gear_compression_m[0] > 0.15 > abs(s.gear_compression_m[1])


def test_airborne_start_gets_a_gear_rest_reference():
    from tests.test_flight import _make

    model = _make()
    s = model.reset(34.9, -117.9, 3000.0, 90.0, 250.0, False)
    assert model.gear_geometry is not None
    assert not s.on_ground and s.gear_compression_m == (0.0, 0.0, 0.0)
    assert model.cg_height_m == 0.0
