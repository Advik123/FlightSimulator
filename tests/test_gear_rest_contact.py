"""At rest on the runway, every drawn wheel of the configured model touches the ground (no float, no sink)."""
from __future__ import annotations

import json
import math
import subprocess
import sys

import pytest

from f22sim import model as model_mod
from f22sim.types import AircraftState, GearGeometry
from tests.conftest import ROOT

REST_TOL_M = 0.01           # each drawn gear group's lowest point vs the ground plane at rest
NOSE_VS_MAIN_TOL_M = 0.005  # nose and main wheels sit the same way on the ground

REST_SCENARIO = """
import json
from panda3d.core import loadPrcFileData
loadPrcFileData('', 'window-type offscreen\\nwin-size 320 180')
loadPrcFileData('', 'audio-library-name null')
from f22sim.app import SimApp
from f22sim.config import load_config
from f22sim.types import ControlInputs

cfg = load_config('config.toml')
cfg['graphics'].update(width=320, height=180)
cfg['start']['on_runway'] = True
{overrides}
ground = cfg['terrain']['flat_elevation_m']
app = SimApp(cfg, offscreen=True)
app.input.poll = lambda dt: ControlInputs()
for _ in range(120):
    app.advance(1 / 60)
lows = {{}}
for name in ('Gear_Nose', 'Gear_L', 'Gear_R'):
    lows[name] = app.aircraft.find('**/' + name).get_tight_bounds(app.render)[0].z - ground
print('RESULT' + json.dumps({{'lows': lows, 'on_ground': app.state.on_ground,
                             'glb': cfg['model']['glb_path'], 'procedural': cfg['model']['procedural_gear']}}))
"""


def _rest_run(overrides: str = "") -> dict:
    script = REST_SCENARIO.format(overrides=overrides)
    proc = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, timeout=300)
    line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT")), None)
    assert line, proc.stdout[-800:] + proc.stderr[-1500:]
    return json.loads(line[len("RESULT"):])


def _assert_on_ground(result: dict) -> None:
    lows = result["lows"]
    assert result["on_ground"], result
    for name, z in lows.items():
        assert abs(z) <= REST_TOL_M, (name, z, result)
    assert abs(lows["Gear_Nose"] - lows["Gear_L"]) <= NOSE_VS_MAIN_TOL_M, result
    assert abs(lows["Gear_L"] - lows["Gear_R"]) <= NOSE_VS_MAIN_TOL_M, result


def test_configured_model_wheels_touch_ground_at_rest():
    _assert_on_ground(_rest_run())


def test_v3_model_with_procedural_overlay_still_touches_ground_at_rest():
    result = _rest_run("cfg['model']['glb_path'] = 'F-22 Model/F22_Raptor_v3.glb'\n"
                       "cfg['model']['procedural_gear'] = True")
    _assert_on_ground(result)


def test_measured_contacts_put_the_game_nose_bottom_above_the_mains(panda_base):
    game = model_mod.load_aircraft(panda_base, ROOT / "F-22 Model" / "F22Raptor_game.glb")
    try:
        nose, left, right = game.get_python_tag("report").gear_contacts
        assert nose[2] == pytest.approx(0.095, abs=0.01)
        assert left[2] == pytest.approx(0.0, abs=0.002) and right[2] == pytest.approx(0.0, abs=0.002)
        assert nose[1] == pytest.approx(3.38, abs=0.05)                   # forward of the CG
        assert left[1] < 0.0 < nose[1] and left[0] < 0.0 < right[0]
    finally:
        game.remove_node()


def test_v3_measured_contacts_sit_on_the_root_plane(panda_base):
    v3 = model_mod.load_aircraft(panda_base, ROOT / "F-22 Model" / "F22_Raptor_v3.glb")
    try:
        assert all(abs(c[2]) < 0.002 for c in v3.get_python_tag("report").gear_contacts)
    finally:
        v3.remove_node()


def test_seat_puts_authored_nose_bottom_on_the_ground_at_rest():
    """At the static-rest attitude with no strut compression, bottom + compression + fwd*theta is zero."""
    rest_pitch = -0.36
    geom = GearGeometry(((2.7, 0.0), (-0.85, -1.2), (-0.85, 1.2)), (0.1, 0.06, 0.06), rest_pitch, 0.0)
    contacts = ((0.0, 3.38, 0.095), (-1.58, -2.68, 0.0), (1.58, -2.68, 0.0))
    state = AircraftState(on_ground=True, pitch_deg=rest_pitch, gear_loaded=(True, True, True))
    comp = model_mod.drawn_strut_compression_m(state, geom, contacts)
    for (_, fwd, bottom), c in zip(contacts, comp):
        world_z = bottom + c + fwd * math.sin(math.radians(rest_pitch))
        assert world_z == pytest.approx(0.0, abs=1e-3), (fwd, world_z)


def test_unloaded_strut_hangs_droop_below_its_seated_rest():
    geom = GearGeometry(((2.7, 0.0), (-0.85, -1.2), (-0.85, 1.2)), (0.1, 0.06, 0.06), -0.36, 0.0)
    contacts = ((0.0, 3.38, 0.095), (-1.58, -2.68, 0.0), (1.58, -2.68, 0.0))
    state = AircraftState(on_ground=True, pitch_deg=-0.36, gear_loaded=(False, True, True))
    nose, _, _ = model_mod.drawn_strut_compression_m(state, geom, contacts)
    assert nose == pytest.approx(-model_mod.STRUT_DROOP_M - 0.095)


def test_loaded_strut_may_extend_far_enough_to_follow_a_nose_down_pitch():
    geom = GearGeometry(((2.7, 0.0), (-0.85, -1.2), (-0.85, 1.2)), (0.1, 0.06, 0.06), -0.36, 0.0)
    contacts = ((0.0, 3.38, 0.095), (-1.58, -2.68, 0.0), (1.58, -2.68, 0.0))
    state = AircraftState(on_ground=True, pitch_deg=-4.7, gear_loaded=(True, True, True),
                          gear_compression_m=(0.25, -0.02, -0.02))
    _, left, _ = model_mod.drawn_strut_compression_m(state, geom, contacts)
    assert left > -model_mod.LOADED_EXTENSION_M
    assert left < -model_mod.STRUT_DROOP_M
