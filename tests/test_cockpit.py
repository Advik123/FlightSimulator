"""Headless tests for procedural cockpit view (subprocess — one ShowBase)."""
from __future__ import annotations

import subprocess
import sys

import pytest

from f22sim.config import load_config
from tests.conftest import ROOT

SCRIPT = """
from f22sim.app import SimApp
from f22sim.camera import COCKPIT_HFOV_DEG, COCKPIT_VFOV_DEG
from f22sim.cockpit_projection import assert_mfd_pixels_not_occluded, assert_parts_in_view
from f22sim.config import load_config

cfg = load_config('config.toml')
cfg['graphics'].update(width=1600, height=900)
cfg['model']['glb_path'] = '__GLB_PATH__'
cfg.setdefault('camera', {})['default_view'] = 'cockpit'
app = SimApp(cfg, offscreen=True)
chase_fov = app.camera_rig.chase_fov
for _ in range(30):
    app.advance(1 / 60)
assert app.camera_rig.mode == 'cockpit'
h, v = app.camLens.get_fov()
assert abs(h - COCKPIT_HFOV_DEG) < 0.5 and abs(v - COCKPIT_VFOV_DEG) < 0.5
parts = {k: app.cockpit.parts[k] for k in app.cockpit.REQUIRED_PARTS}
assert_parts_in_view(app, parts, margin=0.02)
for _ in range(3):
    app.advance(1 / 60)
assert_mfd_pixels_not_occluded(app, app.cockpit)
app.camera_rig.set_mode('chase')
restored = tuple(float(x) for x in app.camLens.get_fov())
assert abs(restored[0] - chase_fov[0]) < 0.5 and abs(restored[1] - chase_fov[1]) < 0.5
assert not app.cockpit.active
app.camera_rig.set_mode('cockpit')
app.advance(1 / 60)
assert app.cockpit.active
print('COCKPIT_VIEW_OK')
"""


def test_cockpit_view_projection_and_fov_headless():
    glb = str(ROOT / "F-22 Model" / "F22_Raptor_v3.glb")
    out = subprocess.run(
        [sys.executable, "-c", SCRIPT.replace("__GLB_PATH__", glb.replace("\\", "\\\\"))],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert "COCKPIT_VIEW_OK" in out.stdout, out.stdout[-800:] + out.stderr[-2000:]


def test_config_default_view_validation():
    cfg = load_config(ROOT / "config.toml")
    assert cfg["camera"]["default_view"] in ("chase", "cockpit", "orbit")

    bad = ROOT / "tests" / "_bad_camera.toml"
    bad.write_text('[camera]\ndefault_view = "nope"\n', encoding="utf-8")
    try:
        with pytest.raises(ValueError):
            load_config(bad)
    finally:
        bad.unlink(missing_ok=True)