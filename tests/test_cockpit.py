"""Tests for the screen-space cockpit overlay (layout, visibility, readouts)."""
import subprocess
import sys
from itertools import combinations

import pytest
from panda3d.core import loadPrcFileData

from tests.conftest import ROOT

loadPrcFileData("", "window-type offscreen\naudio-library-name null")

from f22sim.cockpit import (  # noqa: E402
    BOW_THICKNESS, CockpitOverlay, Rect, compute_layout, horizon_polygons,
)
from f22sim.hud import Hud  # noqa: E402
from f22sim.types import AircraftState  # noqa: E402

ASPECTS = [16 / 9, 4 / 3, 21 / 9, 1.0, 0.75]


@pytest.fixture(scope="module")
def base():
    from direct.showbase.ShowBase import ShowBase

    b = ShowBase(windowType="offscreen")
    yield b
    b.destroy()


def sample(**kw):
    s = AircraftState(alt_msl_m=3000, ias_kts=350, mach=0.8, tas_mps=200, vs_mps=5, heading_deg=45,
                      pitch_deg=7.3, roll_deg=30, g_load=2.2, aoa_deg=5, throttle_pos=0.8, gear_pos=0.0)
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def bounds_rect(np_, other):
    lo, hi = np_.get_tight_bounds(other)
    return Rect(lo.x, hi.x, lo.z, hi.z)


# ----------------------------------------------------------------- pure layout
@pytest.mark.parametrize("aspect", ASPECTS)
def test_layout_on_screen_and_non_overlapping(aspect):
    L = compute_layout(aspect)
    panels = L.opaque_panels()
    for name, r in {**panels, "combiner": L.combiner, "hud_panel": L.dash_panel}.items():
        assert r.inside(L.screen), name
    for (an, a), (bn, b) in combinations(panels.items(), 2):
        assert not a.overlaps(b), f"{an} overlaps {bn}"
    assert not L.combiner.overlaps(L.ufc) and not L.combiner.overlaps(L.mfd_center)
    for name, r in panels.items():
        assert not r.overlaps(L.combiner), name
        assert not r.overlaps(L.minimap), name
    assert not L.combiner.overlaps(L.minimap)
    # Cosmetic details: on screen, clear of the combiner, the MFDs, the UFC and the glareshield.
    for name, r in (("annun_left", L.annun_left), ("annun_right", L.annun_right), ("aoa", L.aoa_indexer)):
        assert r.inside(L.screen), name
        assert not r.overlaps(L.combiner), name
        for pn, p in panels.items():
            assert not r.overlaps(p), (name, pn)
    assert not L.annun_left.overlaps(L.annun_right)
    assert not L.aoa_indexer.overlaps(L.minimap)
    assert not L.minimap.overlaps(L.top_bow) and not L.minimap.overlaps(L.mfd_right)


def test_layout_1600x900():
    L = compute_layout(1600 / 900)
    assert L.aspect == pytest.approx(16 / 9)
    # Opaque cockpit parts stay in the lower band; the upper ~60 % is open.
    open_fraction = (1.0 - L.open_z) / 2.0
    assert open_fraction >= 0.60
    for name, r in L.opaque_panels().items():
        assert r.t <= L.open_z + 1e-9, name
    # MFDs sit in the lower ~35 % band and the centre MFD is under the UFC.
    for r in (L.mfd_left, L.mfd_center, L.mfd_right):
        assert r.t <= -0.30 and r.b >= -1.0
    assert L.ufc.b >= L.mfd_center.t
    assert L.mfd_left.r < L.mfd_center.l and L.mfd_center.r < L.mfd_right.l
    # Combiner: centred, transparent, narrow and above the glareshield.
    assert abs(L.combiner.cx) < 1e-9 and L.combiner.w / (2 * L.aspect) < 0.30
    assert L.combiner.b >= L.glareshield.t - 1e-9
    # Frame is thin and never reaches into the screen centre.
    assert L.top_bow.h <= 0.08 and BOW_THICKNESS <= 0.08
    assert L.rail_left.w <= 0.2 and L.rail_right.w <= 0.2


def test_layout_resizes_and_shrinks_uniformly():
    wide, narrow = compute_layout(16 / 9), compute_layout(1.0)
    assert narrow.k < 1.0 == wide.k
    assert narrow.mfd_left.w < wide.mfd_left.w
    assert narrow.open_z <= wide.open_z


def test_horizon_polygons():
    sky, gnd = horizon_polygons(0, 0, 0.16, 0.14, 0.006)
    assert max(p[1] for p in gnd) == pytest.approx(0, abs=1e-9)
    assert min(p[1] for p in sky) == pytest.approx(0, abs=1e-9)
    sky, gnd = horizon_polygons(10, 0, 0.16, 0.14, 0.006)    # nose up -> horizon moves down
    assert max(p[1] for p in gnd) == pytest.approx(-0.06)
    sky, gnd = horizon_polygons(0, 90, 0.16, 0.14, 0.006)    # right wing down -> sky on the left
    assert max(p[0] for p in sky) == pytest.approx(0, abs=1e-9) and min(p[0] for p in sky) < -0.15
    sky, gnd = horizon_polygons(80, 0, 0.16, 0.14, 0.006)    # steep nose-up -> all sky
    assert len(gnd) < 3 and len(sky) == 4


# ------------------------------------------------------------- visibility
def test_overlay_hidden_until_active(base):
    hud = Hud(base)
    ov = CockpitOverlay(base, hud)
    assert ov.root.is_hidden() and not ov.active
    ov.set_active(True)
    assert not ov.root.is_hidden()
    assert hud.root.get_sx() == pytest.approx(ov.layout.hud_scale)
    ov.set_active(False)
    assert ov.root.is_hidden()
    assert hud.root.get_sx() == pytest.approx(1.0) and hud.root.get_z() == 0.0
    ov.destroy()
    hud.root.remove_node()


def test_camera_modes_drive_overlay(base):
    """The CameraRig + overlay pairing used by SimApp: only cockpit mode shows it."""
    from panda3d.core import NodePath

    from f22sim.camera import CameraRig

    aircraft = NodePath("aircraft")
    aircraft.reparent_to(base.render)
    aircraft.attach_new_node("Canopy")
    rig = CameraRig(base, aircraft, hide_canopy_in_cockpit=True, hide_airframe_in_cockpit=True)
    ov = CockpitOverlay(base)
    seen = []
    for _ in range(4):
        rig.cycle_mode()
        ov.set_active(rig.mode == "cockpit")
        seen.append((rig.mode, not ov.root.is_hidden(), aircraft.is_hidden()))
    assert seen == [("cockpit", True, True), ("orbit", False, False),
                    ("chase", False, False), ("cockpit", True, True)]
    ov.destroy()


# ---------------------------------------------------- real node bounds
@pytest.mark.parametrize("aspect", [16 / 9, 4 / 3, 1.0])
def test_built_geometry_matches_layout(base, aspect):
    hud = Hud(base)
    ov = CockpitOverlay(base, hud)
    ov.build(aspect)
    ov.set_active(True)
    L = ov.layout
    for state in (sample(), sample(pitch_deg=-60, roll_deg=-170, heading_deg=359, throttle_pos=1.2,
                                   gear_pos=0.5, speedbrake=1.0, crashed=True, sim_time_s=1.7)):
        info = {"afterburner": True, "brakes": 1.0, "paused": True, "pitch_trim": 0.3,
                "autotrim": "ON", "rollhold": "ON"}
        ov.update(state, info)
        hud.update(state, info)
        for name, rect in (("mfd_left", L.mfd_left), ("mfd_center", L.mfd_center),
                           ("mfd_right", L.mfd_right), ("ufc", L.ufc)):
            got = bounds_rect(ov.panels[name], base.aspect2d)
            assert got.inside(rect, 2e-3), (name, got, rect)
        for (an, a), (bn, b) in combinations(
                [(n, bounds_rect(ov.panels[n], base.aspect2d))
                 for n in ("mfd_left", "mfd_center", "mfd_right", "ufc")], 2):
            assert not a.overlaps(b), (an, bn)
        # HUD symbology lives entirely inside the combiner glass.
        got = bounds_rect(hud.root, base.aspect2d)
        assert got.inside(L.combiner, 2e-3), (got, L.combiner)
        assert not got.overlaps(L.ufc) and not got.overlaps(L.mfd_center)
    base.graphicsEngine.render_frame()
    ov.destroy()
    hud.root.remove_node()


def test_readouts_follow_state(base):
    ov = CockpitOverlay(base)
    ov.set_active(True)
    ov.update(sample(), {"afterburner": False})
    assert ov._pfd["ias"].node.get_text().strip() == "350"
    assert ov._pfd["alt"].node.get_text().strip() == "9843"
    assert "045" in ov._ufc_texts[0].node.get_text()
    assert ov._tac_hdg.node.get_text() == "HDG 045"
    assert ov._st["GEAR"].node.get_text() == "UP"
    ov.update(sample(heading_deg=270, gear_pos=1.0, throttle_pos=1.1, ias_kts=210), {"afterburner": True})
    assert ov._tac_hdg.node.get_text() == "HDG 270"
    assert ov._st["GEAR"].node.get_text() == "DOWN"
    assert "AB" in ov._st["THR"].node.get_text()
    assert ov._pfd["ias"].node.get_text().strip() == "210"
    ov.destroy()


def test_aspect_event_rebuilds(base):
    ov = CockpitOverlay(base)
    ov.build(1.0)
    assert ov.layout.aspect == pytest.approx(1.0)
    ov.build(16 / 9)
    assert ov.layout.aspect == pytest.approx(16 / 9)
    ov.destroy()


# ------------------------------------------------------------------ full app
APP_SCRIPT = """
from f22sim.app import SimApp
from f22sim.config import load_config

cfg = load_config('config.toml')
cfg['graphics'].update(width=1600, height=900)
cfg['model']['glb_path'] = {glb!r}
app = SimApp(cfg, offscreen=True, view='cockpit')
app.advance(1 / 60)
assert app.camera_rig.mode == 'cockpit' and app.cockpit.active and not app.cockpit.root.is_hidden()
assert app.aircraft.is_hidden()
modes = []
for _ in range(3):
    app.camera_rig.cycle_mode()
    app.advance(1 / 60)
    modes.append((app.camera_rig.mode, app.cockpit.active, app.aircraft.is_hidden()))
assert modes == [('orbit', False, False), ('chase', False, False), ('cockpit', True, True)], modes
assert 'PFD' in str([n.node().get_text() for n in app.cockpit.panels['mfd_left'].find_all_matches('**/+TextNode')])
print('COCKPIT_OK')
"""


def test_app_starts_in_cockpit_and_cycles():
    glb = str(ROOT / "F-22 Model" / "F22_Raptor_v3.glb")
    out = subprocess.run([sys.executable, "-c", APP_SCRIPT.format(glb=glb)], cwd=ROOT,
                         capture_output=True, text=True, timeout=600)
    assert "COCKPIT_OK" in out.stdout, out.stdout[-1500:] + out.stderr[-2500:]
