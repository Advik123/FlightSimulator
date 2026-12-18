"""Render a side-view clip of the on-ground brake squat (accelerate, hold brakes, release).

Usage: python tools/record_brake_squat.py OUT_DIR [TARGET_KTS] [nosedown]   (then encode OUT_DIR/f*.png with ffmpeg)
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from panda3d.core import Filename, loadPrcFileData

W, H, FPS = 1280, 720, 30


def main(out_dir: str, target_kts: float = 120.0, nose_down: bool = False) -> int:
    loadPrcFileData("", f"window-type offscreen\nwin-size {W} {H}")
    from f22sim.app import SimApp
    from f22sim.config import load_config
    from f22sim.types import ControlInputs

    cfg = load_config(ROOT / "config.toml")
    cfg["model"]["glb_path"] = str(ROOT / "F-22 Model" / "F22_Raptor_v3.glb")
    cfg["graphics"].update(width=W, height=H)
    cfg["start"]["on_runway"] = True
    app = SimApp(cfg, offscreen=True)
    live = {"c": ControlInputs()}
    app.input.poll = lambda dt: live["c"]
    app.camLens.set_fov(28)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    frame = 0

    def side_view() -> None:
        pos = app.aircraft.get_pos()
        h = math.radians(app.state.heading_deg)
        right = (math.cos(h), -math.sin(h))
        app.camera.set_pos(pos.x + right[0] * 45, pos.y + right[1] * 45, pos.z + 1.4)
        app.camera.look_at(pos.x, pos.y, pos.z + 1.6)

    def record(seconds: float, controls) -> None:
        nonlocal frame
        live["c"] = controls
        for _ in range(int(seconds * FPS)):
            app.advance(1 / FPS)
            side_view()
            app.graphicsEngine.render_frame()
            app.graphicsEngine.render_frame()
            app.win.save_screenshot(Filename.from_os_specific(str(out / f"f{frame:05d}.png")))
            frame += 1

    burner = ControlInputs(throttle=1.0, afterburner=True)
    record(1.0, ControlInputs())
    while app.state.ias_kts < target_kts:
        record(0.5, burner)
    record(1.5, burner)
    if nose_down:
        record(4.0, ControlInputs(throttle=1.0, afterburner=True, pitch=-1.0))
        record(3.0, ControlInputs())
        print("frames", frame)
        return 0
    record(3.0, ControlInputs(throttle=1.0, afterburner=True, brakes=1.0))
    record(1.0, burner)
    record(3.0, ControlInputs(throttle=1.0, afterburner=True, brakes=1.0))
    record(3.0, ControlInputs())
    print("frames", frame)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/brake_frames", float(sys.argv[2]) if len(sys.argv) > 2 else 120.0, "nosedown" in sys.argv[3:]))
