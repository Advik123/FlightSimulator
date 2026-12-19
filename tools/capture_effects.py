"""Render offscreen screenshots of the smoke trail and afterburner glow.

Each scene runs in its own interpreter because the app is a ShowBase singleton.
PNGs go to ``--out-dir`` (default ``/opt/cursor/artifacts/effects``), never into the repo.

    python tools/capture_effects.py                 # all scenes
    python tools/capture_effects.py --scene rear_ab_on
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = Path("/opt/cursor/artifacts/effects")
SETTLE_S = 8.0
ROLL_SETTLE_S = 12.0  # takeoff roll from the threshold, reaching about 280 kt on the ground
BANK_STICK_S = 2.0    # roll stick held this long for banked scenes, then released so roll hold keeps the bank

# kts, afterburner, camera mode, aircraft-relative pose (cam_xyz, look_xyz) or None for the rig's own pose
SCENES: dict[str, dict] = {
    "chase_smoke_low_150kt": dict(kts=150.0, ab=False, mode="chase", pose=None),
    "chase_smoke_medium_300kt": dict(kts=300.0, ab=False, mode="chase", pose=None),
    "chase_smoke_high_450kt": dict(kts=450.0, ab=False, mode="chase", pose=None),
    "chase_smoke_high_612kt": dict(kts=612.0, ab=False, mode="chase", pose=None),
    "chase_banked_612kt": dict(kts=612.0, ab=False, mode="chase", pose=None, roll=0.2),
    "chase_high_690kt_ab_on": dict(kts=690.0, ab=True, mode="chase", pose=None),
    "rear_ab_on_769kt": dict(kts=769.0, ab=True, mode="chase", pose=None),
    "rear_ab_off": dict(kts=300.0, ab=False, mode="chase",
                        pose=((0.0, -26.0, 2.5), (0.0, -9.0, 2.0))),
    "rear_ab_on": dict(kts=300.0, ab=True, mode="chase",
                       pose=((0.0, -26.0, 2.5), (0.0, -9.0, 2.0))),
    "rear34_ab_off": dict(kts=300.0, ab=False, mode="chase",
                          pose=((9.0, -24.0, 4.5), (0.0, -9.0, 2.0))),
    "rear34_ab_on": dict(kts=300.0, ab=True, mode="chase",
                         pose=((9.0, -24.0, 4.5), (0.0, -9.0, 2.0))),
    "chase_smoke_and_ab_high_450kt": dict(kts=450.0, ab=True, mode="chase", pose=None),
    "cockpit_high_450kt_ab_on": dict(kts=450.0, ab=True, mode="cockpit", pose=None),
    "orbit_high_450kt_ab_on": dict(kts=450.0, ab=True, mode="orbit", pose=None),
    "runway_roll_280kt_ab_on": dict(kts=0.0, ab=True, mode="chase", pose=None, runway=True),
}


def run_scene(name: str, out_dir: Path) -> int:
    spec = SCENES[name]
    from panda3d.core import Filename, loadPrcFileData

    loadPrcFileData("", "window-type offscreen\naudio-library-name null")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))

    from f22sim.app import SimApp
    from f22sim.config import load_config
    from f22sim.types import ControlInputs

    cfg = load_config(ROOT / "config.toml")
    runway = spec.get("runway", False)
    cfg["start"].update(on_runway=runway, speed_kts=spec["kts"], alt_msl_m=2500.0)
    cfg["model"]["glb_path"] = str(ROOT / cfg["model"]["glb_path"])
    cfg["graphics"].update(width=1280, height=720)
    app = SimApp(cfg, offscreen=True)
    app.camera_rig.set_mode(spec["mode"])
    ctl = ControlInputs(throttle=app.flight.trim_throttle, afterburner=spec["ab"], roll=spec.get("roll", 0.0))
    app.input.poll = lambda dt: ctl
    settle_s = ROLL_SETTLE_S if runway else SETTLE_S
    roll_hold_frames = int(BANK_STICK_S * 60)
    for frame in range(int(settle_s * 60)):
        if frame == roll_hold_frames:
            ctl.roll = 0.0
        app.advance(1 / 60)

    pose = spec["pose"]
    if pose is not None:
        cam, look = pose
        app.camera.reparent_to(app.aircraft)
        app.camera.set_pos(app.aircraft, *cam)
        app.camera.look_at(app.aircraft, *look)

    for _ in range(4):
        app.graphicsEngine.render_frame()
    out = out_dir / f"{name}.png"
    if not app.win.save_screenshot(Filename.from_os_specific(str(out))):
        print(f"FAILED {name}", flush=True)
        app.destroy()
        return 1
    print(
        f"OK {name}: TAS={app.state.tas_mps / 0.514444:.0f} kt IAS={app.state.ias_kts:.0f} "
        f"puffs={app.effects.smoke_puffs} AB_level={app.effects.afterburner_level:.2f} "
        f"roll={app.state.roll_deg:.0f} camera={app.camera_rig.mode} -> {out}",
        flush=True,
    )
    app.destroy()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", choices=sorted(SCENES), action="append",
                        help="scene to render (repeatable); default all")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--_run", choices=sorted(SCENES), help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._run:
        return run_scene(args._run, args.out_dir)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    for name in args.scene or list(SCENES):
        rc = subprocess.run([sys.executable, __file__, "--_run", name, "--out-dir", str(args.out_dir)],
                            cwd=ROOT).returncode
        if rc != 0:
            failed.append(name)
    if failed:
        print("failed scenes: " + ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
