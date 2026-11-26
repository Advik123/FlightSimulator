"""Tests for model loading, config loading and an app smoke run (all headless)."""
import subprocess
import sys

import numpy as np
import pytest
from panda3d.core import NodePath, Point3

from f22sim import config as cfg_mod
from f22sim import model as model_mod
from tests.conftest import ROOT


@pytest.fixture(scope="module")
def aircraft(panda_base):
    return model_mod.load_aircraft(panda_base, ROOT / "F-22 Model" / "F22_Raptor_v3.glb")


def test_length_and_scale(aircraft):
    lo, hi = aircraft.get_tight_bounds()
    assert hi.y - lo.y == pytest.approx(18.92, abs=0.05)
    assert hi.x - lo.x == pytest.approx(13.56, abs=0.05)
    assert hi.z - lo.z == pytest.approx(5.0, abs=0.05)
    assert lo.z == pytest.approx(0.0, abs=0.05)


def test_nose_points_plus_y(aircraft):
    canopy = aircraft.find("**/Canopy").get_pos(aircraft)
    nozzle = aircraft.find("**/Nozzle_Pitch").get_pos(aircraft)
    assert canopy.y > nozzle.y + 5.0
    assert aircraft.find("**/Wing_R").get_pos(aircraft).x > 0 > aircraft.find("**/Wing_L").get_pos(aircraft).x


def test_procedural_gear_visible_on_runway(panda_base, aircraft):
    from f22sim.model import ProceduralGear, attach_procedural_gear

    gear = attach_procedural_gear(aircraft)
    gear.update(1.0)
    unit = aircraft.find("**/ProceduralGear/gear_unit")
    assert not unit.is_empty()
    lo, hi = aircraft.get_tight_bounds(aircraft)
    assert lo.z == pytest.approx(0.0, abs=0.05)
    gear.update(0.0)
    assert unit.is_hidden()


def test_node_names_preserved(aircraft):
    for name in ("F22_Root", "Fuselage", "Canopy", "Wing_L", "Wing_R", "Aileron_L", "Rudder_R",
                 "Stabilator_L", "Nozzle_Pitch", "Gear_Nose", "GearDoor_Nose_L"):
        assert not aircraft.find(f"**/{name}").is_empty(), name


def test_report_and_root_parent(aircraft, panda_base):
    report = aircraft.get_python_tag("report")
    assert report.glb_path.endswith(".glb")
    assert report.scale_factor == 1.0
    assert aircraft.get_parent() == panda_base.render


def _synthetic(nose, right, up):
    """Skeleton with nose/right/up expressed as the given model-frame axes."""
    root = NodePath("m")
    nose, right, up = (np.array(v, float) for v in (nose, right, up))
    spots = {
        "Canopy": nose * 3,
        "Nozzle_Pitch": -nose * 9,
        "Wing_L": -right,
        "Wing_R": right,
    }
    for name, p in spots.items():
        root.attach_new_node(name).set_pos(*p)
    return root, up


@pytest.mark.parametrize("nose,right,up", [
    ((0, 1, 0), (1, 0, 0), (0, 0, 1)),     # already correct
    ((0, -1, 0), (-1, 0, 0), (0, 0, 1)),   # yawed 180
    ((0, 0, -1), (1, 0, 0), (0, 1, 0)),    # raw Y-up glTF style
    ((1, 0, 0), (0, -1, 0), (0, 0, 1)),    # yawed 90
])
def test_correction_maps_axes(nose, right, up):
    root, _ = _synthetic(nose, right, up)
    c, _ = model_mod.compute_correction(root)
    assert np.allclose(c @ np.array(nose, float), [0, 1, 0])
    assert np.allclose(c @ np.array(right, float), [1, 0, 0])
    assert np.allclose(c @ np.array(up, float), [0, 0, 1])


def test_panda_matrix_matches_numpy_convention():
    nose, right = (0, 0, -1), (1, 0, 0)
    root, _ = _synthetic(nose, right, (0, 1, 0))
    c, _ = model_mod.compute_correction(root)
    parent = NodePath("p")
    root.reparent_to(parent)
    root.set_mat(model_mod._to_panda_matrix(c))
    p = parent.get_relative_point(root, Point3(*nose))
    assert (p.x, p.y, p.z) == pytest.approx((0, 1, 0), abs=1e-5)


def test_missing_node_raises():
    with pytest.raises(ValueError, match="missing required node"):
        model_mod.compute_correction(NodePath("empty"))


def test_resolve_falls_back_to_model_dir():
    assert model_mod.resolve_glb_path("does/not/exist.glb").suffix == ".glb"


def test_resolve_raises_when_no_models(tmp_path, monkeypatch):
    monkeypatch.setattr(model_mod, "MODEL_DIR", tmp_path)
    with pytest.raises(FileNotFoundError):
        model_mod.resolve_glb_path(None)


def test_resolve_newest_when_default_absent(tmp_path, monkeypatch):
    (tmp_path / "a.glb").write_bytes(b"x")
    (tmp_path / "b.glb").write_bytes(b"x")
    import os
    os.utime(tmp_path / "a.glb", (1, 1))
    monkeypatch.setattr(model_mod, "MODEL_DIR", tmp_path)
    assert model_mod.resolve_glb_path(None).name == "b.glb"


# ---- config -----------------------------------------------------------------

def test_config_defaults_when_missing(tmp_path):
    c = cfg_mod.load_config(tmp_path / "nope.toml")
    assert c["start"]["lat"] == c["location"]["origin_lat"] == pytest.approx(34.906712)
    assert c["start"]["on_runway"] is False
    assert c["graphics"]["width"] == 1600 and c["flight"]["rate_hz"] == 120


def test_config_partial_override(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('[location]\norigin_lat = 40.0\norigin_lon = -105.0\n[graphics]\nwidth = 800\n')
    c = cfg_mod.load_config(p)
    assert c["graphics"]["width"] == 800 and c["graphics"]["height"] == 900
    assert c["start"]["lat"] == 40.0 and c["start"]["lon"] == -105.0


def test_config_does_not_mutate_defaults(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text("[graphics]\nwidth = 640\n")
    cfg_mod.load_config(p)
    assert cfg_mod.DEFAULTS["graphics"]["width"] == 1600


@pytest.mark.parametrize("text", ["[location]\norigin_lat = 123\n", "[flight]\nrate_hz = 'fast'\n",
                                  "[graphics]\nwidth = true\n"])
def test_config_validation(tmp_path, text):
    p = tmp_path / "c.toml"
    p.write_text(text)
    with pytest.raises(ValueError):
        cfg_mod.load_config(p)


def test_config_bad_toml(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text("[oops")
    with pytest.raises(ValueError, match="Invalid TOML"):
        cfg_mod.load_config(p)


def test_repo_config_toml_loads():
    c = cfg_mod.load_config(ROOT / "config.toml")
    name = c["location"]["name"]
    assert isinstance(name, str) and name.strip()
    assert -90.0 <= c["location"]["origin_lat"] <= 90.0


# ---- end-to-end smoke ---------------------------------------------------------

SMOKE = """
import os
from f22sim.app import SimApp
from f22sim.config import load_config
cfg = load_config('config.toml')
cfg['graphics'].update(width=640, height=360)
cfg['start']['on_runway'] = {on_runway}
app = SimApp(cfg, offscreen=True)
for _ in range(60):
    app.advance(1/60)
    app.graphicsEngine.render_frame()
s = app.state
assert s.z_m > 0 and abs(s.x_m) < 1e5, s
from panda3d.core import ConfigVariableString
assert ConfigVariableString('window-title').get_value() == '{title}', ConfigVariableString('window-title').get_value()
cg = getattr(app.flight, 'cg_height_m', 0.0)
assert abs(app.aircraft.get_z() - (s.z_m - cg)) < 1e-3
if not {on_runway}:
    assert abs(s.z_m - 1500) < 150, s.z_m
app.camera_rig.cycle_mode(); app.advance(1/60)
print('SMOKE_OK', round(s.z_m))
"""


@pytest.mark.parametrize("on_runway", [False, True])
def test_app_smoke_offscreen(on_runway):
    out = subprocess.run(
        [sys.executable, "-c", SMOKE.format(on_runway=on_runway, title="F-16 Flight Simulator")],
        cwd=ROOT, capture_output=True, text=True, timeout=180,
    )
    assert "SMOKE_OK" in out.stdout, out.stdout[-800:] + out.stderr[-1500:]


def test_window_title_follows_configured_model():
    from f22sim.app import configured_model, window_title_for

    assert window_title_for(configured_model({"flight": {"jsbsim_model": "f16"}})) == "F-16 Flight Simulator"
    assert window_title_for(configured_model({"flight": {"jsbsim_model": "f22"}})) == "F-22 Raptor Flight Simulator"
    assert configured_model({}) == "f16"


def test_f22_gear_is_hidden_when_fully_up(panda_base):
    from f22sim.animation import SurfaceAnimator
    from f22sim.types import AircraftState

    model = model_mod.load_aircraft(panda_base, ROOT / "F-22 Model" / "F22_Raptor_v3.glb")
    gear = model.find("**/Gear_L")
    anim = SurfaceAnimator(model, str(ROOT / "F-22 Model" / "F22_Raptor_v3.glb"))
    anim.apply(AircraftState(gear_pos=1.0), 0.0)
    assert not gear.is_hidden()
    anim.reset()
    anim.apply(AircraftState(gear_pos=0.0), 0.0)
    assert gear.is_hidden()
    model.remove_node()


def test_f16_proxy_wheels_on_ground_and_gear_hides_when_up(panda_base):
    from f22sim.f16_model import F16Proxy
    from f22sim.types import AircraftState

    proxy = F16Proxy(panda_base)
    lo, hi = proxy.root.get_tight_bounds(proxy.root)
    assert lo.z == pytest.approx(0.0, abs=0.01)
    assert hi.y - lo.y == pytest.approx(14.8, abs=0.5)
    _, canopy_hi = proxy.canopy.get_tight_bounds(proxy.root)
    assert canopy_hi.z > 2.0
    assert not proxy.canopy.is_empty()
    proxy.apply(AircraftState(gear_pos=0.0), 0.0)
    assert all(u.is_hidden() for u in proxy.root.find_all_matches("**/gear_unit"))
    proxy.apply(AircraftState(gear_pos=1.0), 0.0)
    assert all(not u.is_hidden() for u in proxy.root.find_all_matches("**/gear_unit"))
    proxy.root.remove_node()
