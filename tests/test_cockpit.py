"""Headless tests for procedural cockpit view (subprocess — one ShowBase)."""
from __future__ import annotations

import subprocess
import sys

import pytest

from f22sim.config import load_config
from tests.conftest import ROOT

SCRIPT = """
from f22sim.app import SimApp
from f22sim.config import load_config

cfg = load_config('config.toml')
cfg['graphics'].update(width=320, height=200)
cfg['model']['glb_path'] = '__GLB_PATH__'
cfg.setdefault('camera', {})['default_view'] = 'cockpit'
app = SimApp(cfg, offscreen=True)
for _ in range(12):
    app.advance(1 / 60)
assert app.camera_rig.mode == 'cockpit'
assert app.cockpit.active
correction = app.aircraft.find('**/F22_Correction')
assert not correction.is_empty() and correction.is_hidden()
app.camera_rig.cycle_mode()
assert app.camera_rig.mode == 'orbit'
app.camera_rig.set_mode('cockpit')
app.advance(1 / 60)
assert app.cockpit.active
print('COCKPIT_VIEW_OK')
"""


def test_cockpit_view_toggle_headless():
    glb = str(ROOT / "F-22 Model" / "F22_Raptor_v3.glb")
    out = subprocess.run(
        [sys.executable, "-c", SCRIPT.replace("__GLB_PATH__", glb.replace("\\", "\\\\"))],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert "COCKPIT_VIEW_OK" in out.stdout, out.stdout[-800:] + out.stderr[-1200:]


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