"""Capture before/after style screenshots for visual fixes."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import os

os.chdir(ROOT)

from panda3d.core import Filename, loadPrcFileData

from f22sim.app import SimApp
from f22sim.config import load_config


def shot(app: SimApp, path: Path) -> None:
    for _ in range(4):
        app.graphicsEngine.render_frame()
    if not app.win.save_screenshot(Filename.from_os_specific(str(path))):
        raise RuntimeError(f"screenshot failed: {path}")


def main() -> int:
    loadPrcFileData("", "window-type offscreen\nwin-size 1280 720")
    cfg = load_config(ROOT / "config.toml")
    cfg["model"]["glb_path"] = str(ROOT / "F-22 Model" / "F22_Raptor_v3.glb")
    cfg["graphics"].update(width=1280, height=720)
    cfg["start"]["on_runway"] = True
    app = SimApp(cfg, offscreen=True)
    app.camera_rig.set_mode("chase")
    for _ in range(90):
        app.advance(1 / 60)
    shot(app, ROOT / "screenshots_fix_visuals_runway_chase.png")
    pos = app.aircraft.get_pos()
    app.camera.set_pos(pos.x - 25, pos.y - 12, pos.z + 3.5)
    app.camera.look_at(pos.x, pos.y + 8, pos.z + 0.4)
    shot(app, ROOT / "screenshots_fix_visuals_gear_chase.png")
    app.camera.set_pos(pos.x + 800, pos.y - 400, pos.z + 120)
    app.camera.look_at(pos.x + 20000, pos.y, pos.z + 30)
    shot(app, ROOT / "screenshots_fix_visuals_horizon.png")
    app.destroy()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())