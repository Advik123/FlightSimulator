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

TARGET_KTS = {target}
cfg = load_config('config.toml')
cfg['start']['on_runway'] = True
cfg['model']['glb_path'] = os.path.abspath('F-22 Model/{glb}')
cfg['model']['procedural_gear'] = {proc}
ground = cfg['terrain']['flat_elevation_m']
app = SimApp(cfg, offscreen=True)
live = {{'c': ControlInputs()}}
app.input.poll = lambda dt: live['c']
GEAR = ('Gear_Nose', 'Gear_L', 'Gear_R')


def wheels():
    glb = []
    for name in GEAR:
        node = app.aircraft.find('**/' + name)
        worst['hidden'] += int(node.is_hidden())
        glb.append(node.get_tight_bounds(app.render)[0].z - ground)
    proc = []
    for unit in app.aircraft.find_all_matches('**/ProceduralGear/gear_unit'):
        worst['hidden'] += int(unit.is_hidden())
        proc.append(unit.get_tight_bounds(app.render)[0].z - ground)
    return glb, proc


def body_low():
    low = 9.0
    for geom in app.aircraft.find_all_matches('**/+GeomNode'):
        if 'Gear' in str(geom):
            continue
        lo, _ = geom.get_tight_bounds(app.render)
        low = min(low, lo.z - ground)
    return low


def doors_low():
    low = 9.0
    for n in ('GearDoor_Nose_L', 'GearDoor_Nose_R'):
        node = app.aircraft.find('**/' + n)
        if node.is_empty():
            continue
        worst['hidden'] += int(node.is_hidden())
        low = min(low, node.get_tight_bounds(app.render)[0].z - ground)
    return low


worst = {{'low': 0.0, 'high': 0.0, 'pitch': 0.0, 'doors': 9.0, 'skin': 9.0, 'nose': 9.0, 'hidden': 0}}



def run(seconds, controls, track=False):
    live['c'] = controls
    for _ in range(int(seconds * 60)):
        app.advance(1 / 60)
        if track:
            glb, proc = wheels()
            skin = body_low()
            doors = doors_low()
            worst['low'] = min(worst['low'], min(glb + proc + [skin, doors]))
            worst['high'] = max(worst['high'], max(glb + proc))
            worst['pitch'] = min(worst['pitch'], app.state.pitch_deg)
            worst['doors'] = min(worst['doors'], doors)
            worst['skin'] = min(worst['skin'], skin)
            worst['nose'] = min([worst['nose'], glb[0]] + proc[:1])


out = {{'rest': wheels(), 'rest_comp': list(app.animator.strut_compression_m)}}
burner = ControlInputs(throttle=1.0, afterburner=True)
while app.state.ias_kts < TARGET_KTS:
    run(1.0, burner)
run(1.0, burner)
out['rolling_pitch'] = app.state.pitch_deg
PUSH = {push}
run(4.0, ControlInputs(throttle=1.0, afterburner=True, brakes=0.0 if PUSH else 1.0, pitch=-1.0 if PUSH else 0.0), track=True)
out['braking_comp'] = list(app.animator.strut_compression_m)
out['braking_phys_comp'] = list(app.state.gear_compression_m)
out['braking_on_ground'] = app.state.on_ground
out['braking_root_z'] = app.aircraft.get_z()
out['braking_cg_z'] = app.state.z_m
out['cg_height'] = app.flight.cg_height_m
run(3.0, ControlInputs(), track=True)
out['released'] = wheels()
out['worst'] = worst
print('RESULT' + json.dumps(out))
"""


V3_GLB, V3_PROC = "F22_Raptor_v3.glb", True    # v3 with the procedural overlay tuned to its gear
GAME_GLB, GAME_PROC = "F22Raptor_game.glb", False  # default game model, its own glTF gear only


def _run_brake(target_kts, push=False, glb=V3_GLB, proc=V3_PROC):
    proc_run = subprocess.run(
        [sys.executable, "-c", BRAKE_SCENARIO.format(target=target_kts, push=push, glb=glb, proc=proc)],
        cwd=ROOT, capture_output=True, text=True, timeout=300,
    )
    line = next((ln for ln in proc_run.stdout.splitlines() if ln.startswith("RESULT")), None)
    assert line, proc_run.stdout[-800:] + proc_run.stderr[-1500:]
    return json.loads(line[len("RESULT"):])


@pytest.fixture(
    scope="module",
    params=[(150.0, V3_GLB, V3_PROC), (320.0, V3_GLB, V3_PROC),
            (150.0, GAME_GLB, GAME_PROC), (320.0, GAME_GLB, GAME_PROC)],
    ids=["v3_moderate_150kt", "v3_hard_320kt", "game_moderate_150kt", "game_hard_320kt"],
)
def brake_run(request):
    kts, glb, proc = request.param
    return _run_brake(kts, glb=glb, proc=proc)


def test_braking_nose_down_keeps_drawn_nose_and_wheels_on_terrain(brake_run):
    r = brake_run
    assert r["braking_on_ground"]
    assert r["worst"]["pitch"] < r["rolling_pitch"] - 3.0     # the body really squats nose-down
    # lowest drawn point (gear + fuselage) never sinks into the terrain; wheels never hover
    assert r["worst"]["low"] > -0.05, r["worst"]
    assert r["worst"]["high"] < 0.05, r["worst"]
    for z in r["rest"][0] + r["rest"][1] + r["released"][0] + r["released"][1]:
        assert abs(z) < 0.05, r


@pytest.mark.parametrize("glb, proc", [(V3_GLB, V3_PROC), (GAME_GLB, GAME_PROC)], ids=["v3", "game"])
def test_full_nose_down_stick_at_400kt_keeps_nose_wheel_doors_and_skin_on_terrain(glb, proc):
    r = _run_brake(400.0, push=True, glb=glb, proc=proc)
    w = r["worst"]
    assert r["braking_on_ground"] and w["pitch"] < -3.0       # really pitched nose-down on the ground
    assert w["hidden"] == 0, w                                 # nose wheel, doors and struts drawn throughout
    assert w["nose"] > -0.05, w                                # glTF nose wheel (and procedural when drawn)
    assert w["doors"] > 0.1, w                                 # nose gear doors stay clear of the ground
    assert w["skin"] > -0.05, w                                # fuselage skin
    assert w["high"] < 0.05, w                                 # no wheel hovering
    assert w["low"] > -0.05, w
    assert r["braking_comp"][0] - r["rest_comp"][0] > 0.4      # nose strut visibly squatted vs its rest pose
    assert w["pitch"] > -6.5, w                                # nose strut stroke limit holds the pitch
    assert r["braking_root_z"] == pytest.approx(r["braking_cg_z"] - r["cg_height"] * 0.99, abs=0.03)


def test_braking_compresses_nose_strut_and_does_not_lift_the_aircraft(brake_run):
    r = brake_run
    nose, left, right = (b - a for b, a in zip(r["braking_comp"], r["rest_comp"]))
    assert nose > 0.3 and left < 0.1 and right < 0.1
    assert r["braking_phys_comp"][0] > 0.15            # compression comes from the physics strut
    # root stays tied to the physics CG; no ground-clearance lift
    assert r["braking_root_z"] == pytest.approx(r["braking_cg_z"] - r["cg_height"] * 0.99, abs=0.03)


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
