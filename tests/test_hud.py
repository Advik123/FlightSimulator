"""Headless tests for f22sim.hud."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from panda3d.core import loadPrcFileData  # noqa: E402

loadPrcFileData("", "window-type offscreen\naudio-library-name null")

from f22sim.hud import Hud, flight_path_angle_deg, heading_label, wrap_heading  # noqa: E402
from f22sim.types import AircraftState  # noqa: E402


@pytest.fixture(scope="module")
def base():
    from direct.showbase.ShowBase import ShowBase

    b = ShowBase(windowType="offscreen")
    yield b
    b.destroy()


def sample(**kw):
    s = AircraftState(alt_msl_m=3000, ias_kts=350, mach=0.8, tas_mps=200, vs_mps=5,
                      heading_deg=45, pitch_deg=7.3, roll_deg=30, g_load=2.2, aoa_deg=5,
                      throttle_pos=0.8, gear_pos=0.0)
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def test_update_various_states(base):
    hud = Hud(base)
    infos = [{}, {"fps": 60, "model_name": "F-22", "camera": "chase", "location": "KNLC",
                  "brakes": 1.0, "paused": True, "afterburner": True}]
    for state in (sample(), sample(pitch_deg=-90, roll_deg=-170, heading_deg=359.9),
                  sample(pitch_deg=90, tas_mps=0), AircraftState(), sample(heading_deg=-10, throttle_pos=1.2)):
        for info in infos:
            hud.update(state, info)
    base.graphicsEngine.renderFrame()


def test_annunciators_and_text(base):
    hud = Hud(base)
    hud.update(sample(gear_pos=1.0, speedbrake=1.0, throttle_pos=1.5),
               {"brakes": 1.0, "paused": True, "fps": 59.6, "model_name": "F-22", "pitch_trim": 0.42})
    assert hud.annun.getText() == "GEAR  BRAKE  SPDBRK"
    assert hud.pause.getText() == "PAUSED"
    assert "AB" in hud.thr.getText() and "100%" in hud.thr.getText()
    assert "60 FPS" in hud.infoline.getText()
    assert hud.ias.getText().strip() == "350"
    assert hud.alt.getText().strip() == "9843"
    assert hud.hdg.getText() == "045"
    assert hud.trim.getText() == "TRIM +0.42"


def test_ladder_rolls_and_moves(base):
    hud = Hud(base)
    hud.update(sample(roll_deg=30, pitch_deg=0), {})
    assert hud.ladder_root.getR() == pytest.approx(-30)
    p = hud.ladder_root.getRelativePoint(hud.ladder_root, (1, 0, 0))
    assert p.x == pytest.approx(1)
    first = hud._ladder_geom
    hud.update(sample(roll_deg=45, pitch_deg=0), {})
    assert hud._ladder_geom is first  # unchanged pitch: geometry reused
    hud.update(sample(pitch_deg=10), {})
    assert hud._ladder_geom is not first


def test_visibility(base):
    hud = Hud(base)
    hud.set_visible(False)
    assert hud.root.isHidden() and not hud.visible
    hud.update(sample(), {})
    hud.set_visible(True)
    assert not hud.root.isHidden()


def test_crashed_annunciator(base):
    hud = Hud(base)
    hud.update(sample(crashed=True), {})
    assert "CRASHED" in hud.annun.getText()


def test_helpers():
    assert wrap_heading(-10) == 350
    assert heading_label(90) == "09" and heading_label(-10) == "35" and heading_label(360) == "00"
    assert flight_path_angle_deg(0, 0) == 0
    assert flight_path_angle_deg(100, 100) == pytest.approx(90)
    assert flight_path_angle_deg(500, 100) == pytest.approx(90)


def test_aoa_readout_shows_true_alpha(base):
    hud = Hud(base)
    hud.update(sample(aoa_deg=25.3), {})
    assert hud.aoa.getText() == "AOA 25.3"
    hud.update(sample(aoa_deg=-3.4), {})
    assert hud.aoa.getText() == "AOA -3.4"
    hud.update(sample(aoa_deg=100.8), {})
    assert hud.aoa.getText() == "AOA 100.8"


def test_aoa_limit_off_annunciator(base):
    hud = Hud(base)
    hud.update(sample(gear_pos=1.0), {"aoa_limit_off": True})
    assert hud.annun.getText() == "AOA LIMIT OFF  GEAR"
    hud.update(sample(gear_pos=1.0), {"aoa_limit_off": False})
    assert hud.annun.getText() == "GEAR"
