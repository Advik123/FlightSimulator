"""Launch the F-22 flight simulator: ``.venv\\Scripts\\python main.py [config.toml]``.

Extra flags: ``--smoke`` (offscreen scripted checks + screenshots) and
``--frames N`` (windowed run of N frames that prints FPS and RAM).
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
    args = argv[1:]
    smoke = "--smoke" in args
    frames = 0
    if "--frames" in args:
        i = args.index("--frames")
        try:
            frames = int(args[i + 1])
        except (IndexError, ValueError):
            logging.getLogger("f22sim").error("--frames needs an integer")
            return 2
        del args[i:i + 2]
    args = [a for a in args if a != "--smoke"]
    view = "chase"
    if "--view" in args:
        i = args.index("--view")
        view = args[i + 1] if i + 1 < len(args) else ""
        if view not in ("chase", "cockpit", "orbit"):
            logging.getLogger("f22sim").error("--view needs one of: chase, cockpit, orbit")
            return 2
        del args[i:i + 2]

    from f22sim.config import load_config

    config_path = args[0] if args else ROOT / "config.toml"
    try:
        config = load_config(config_path)
    except ValueError as exc:
        logging.getLogger("f22sim").error("%s", exc)
        return 2
    if smoke:
        from f22sim.smoke import smoke as run_smoke
        return run_smoke(config, ROOT)
    if frames:
        from f22sim.smoke import benchmark
        return benchmark(config, frames)
    from f22sim.app import SimApp
    SimApp(config, view=view).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
