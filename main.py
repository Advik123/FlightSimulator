"""Launch the F-22 flight simulator: ``.venv\\Scripts\\python main.py [config.toml]``.

Extra flags: ``--smoke`` (offscreen scripted checks + screenshots),
``--frames N`` (windowed run of N frames that prints FPS and RAM),
``--view chase|cockpit|orbit`` (startup camera), and ``--screenshot`` (save one
frame to ``screenshots/`` then exit; pairs with offscreen / xvfb).
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    args = list(argv[1:])
    smoke = "--smoke" in args
    screenshot_exit = "--screenshot" in args
    offscreen = "--offscreen" in args or screenshot_exit
    startup_view = None
    if "--view" in args:
        i = args.index("--view")
        try:
            startup_view = args[i + 1].lower()
        except IndexError:
            logging.getLogger("f22sim").error("--view needs chase, cockpit, or orbit")
            return 2
        del args[i:i + 2]
    frames = 0
    if "--frames" in args:
        i = args.index("--frames")
        try:
            frames = int(args[i + 1])
        except (IndexError, ValueError):
            logging.getLogger("f22sim").error("--frames needs an integer")
            return 2
        del args[i:i + 2]
    for flag in ("--smoke", "--screenshot", "--offscreen"):
        while flag in args:
            args.remove(flag)

    from f22sim.config import load_config

    config_path = args[0] if args else ROOT / "config.toml"
    try:
        config = load_config(config_path)
    except ValueError as exc:
        logging.getLogger("f22sim").error("%s", exc)
        return 2
    if startup_view:
        config.setdefault("camera", {})["default_view"] = startup_view
    if smoke:
        from f22sim.smoke import smoke as run_smoke
        return run_smoke(config, ROOT)
    if frames:
        from f22sim.smoke import benchmark
        return benchmark(config, frames)
    from f22sim.app import SimApp
    from f22sim.cockpit import save_screenshot

    app = SimApp(config, offscreen=offscreen)
    if screenshot_exit:
        for _ in range(30):
            app.advance(1 / 60)
        path = save_screenshot(app)
        if not path:
            logging.getLogger("f22sim").error("screenshot failed")
            return 1
        print(path)
        return 0
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))