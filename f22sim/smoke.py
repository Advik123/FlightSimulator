"""Scripted smoke / benchmark runs: ``main.py --smoke`` and ``main.py --frames N``."""
from __future__ import annotations

import ctypes
import dataclasses
import logging
import time
from ctypes import wintypes
from pathlib import Path

from f22sim.types import ControlInputs

log = logging.getLogger("f22sim.smoke")
DT = 1.0 / 60.0
KT_PER_MPS = 1.0 / 0.514444


def rss_mb() -> float:
    """Working-set size of this process in MiB (Windows)."""

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

    c = Counters()
    c.cb = ctypes.sizeof(c)
    handle = ctypes.windll.kernel32.GetCurrentProcess()
    ctypes.windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(handle), ctypes.byref(c), c.cb)
    return c.WorkingSetSize / 2**20


class Script:
    """Replaces the input manager's poll() with scripted controls."""

    def __init__(self, app) -> None:
        self.app = app
        self.controls = ControlInputs()
        self._real_poll = app.input.poll
        app.input.poll = self.poll

    def set(self, **kw) -> None:
        self.controls = dataclasses.replace(self.controls, **kw)

    def poll(self, dt: float) -> ControlInputs:
        return self.controls


def _run(app, script: Script, seconds: float, render_every: int = 6, until=None) -> float:
    steps = int(seconds / DT)
    for i in range(steps):
        app.advance(DT)
        if i % render_every == 0:
            app.graphicsEngine.render_frame()
        if until is not None and until(app.state):
            return (i + 1) * DT
    return seconds


def _hud_texts(app) -> list[str]:
    from panda3d.core import TextNode
    return [n.node().get_text() for n in app.aspect2d.find_all_matches('**/+TextNode') if isinstance(n.node(), TextNode)]


def _shot(app, name: str, out_dir: Path, *, filename: str | None = None) -> str:
    for _ in range(3):
        app.graphicsEngine.render_frame()
    path = out_dir / (filename or f"screenshots_integration_{name}.png")
    from panda3d.core import Filename
    if not app.win.save_screenshot(Filename.from_os_specific(str(path))):
        raise RuntimeError(f"could not save {path}")
    return str(path)


def _check(results: list, name: str, ok: bool, detail: str) -> None:
    results.append((name, ok, detail))
    log.info("[%s] %s: %s", "PASS" if ok else "FAIL", name, detail)


def smoke(config: dict, out_dir: Path) -> int:
    """Offscreen scripted checks for runway and airborne starts. Returns process exit code."""
    from f22sim.app import SimApp

    results: list = []
    for on_runway in (True, False):
        cfg = {k: dict(v) if isinstance(v, dict) else v for k, v in config.items()}
        cfg["start"] = {**config["start"], "on_runway": on_runway}
        cfg["graphics"] = {**config["graphics"], "width": 1280, "height": 720}
        app = SimApp(cfg, offscreen=True)
        tag = "runway" if on_runway else "air"
        impl = app.implementations()
        _check(results, f"{tag}: real subsystems", all("fallbacks" not in v and v != "none" for v in impl.values())
               and "geomip" in impl["terrain"], str(impl))
        script = Script(app)
        script.set(gear_down=True)
        if on_runway:
            _run(app, script, 3.0)
            s = app.state
            _check(results, "runway: sits wheels-down", s.on_ground and abs(s.alt_agl_m) < 1.5 and abs(s.pitch_deg) < 3,
                   f"on_ground={s.on_ground} agl={s.alt_agl_m:.2f} pitch={s.pitch_deg:.2f} gear={s.gear_pos}")
            _shot(app, "runway_chase", out_dir)
            _shot(app, "edwards_runway", out_dir, filename="screenshots_edwards_runway.png")
            script.set(throttle=1.0, afterburner=True)
            t = _run(app, script, 60.0, until=lambda st: st.ias_kts >= 160)
            _check(results, "runway: roll reaches rotation speed", app.state.ias_kts >= 160,
                   f"IAS={app.state.ias_kts:.0f} kt after {t:.1f}s, x/y=({app.state.x_m:.0f},{app.state.y_m:.0f})")
            script.set(pitch=0.25)
            _run(app, script, 10.0)
            s = app.state
            _check(results, "runway: climbs with stick back", not s.on_ground and s.alt_agl_m > 30,
                   f"AGL={s.alt_agl_m:.0f} m IAS={s.ias_kts:.0f} kt pitch={s.pitch_deg:.1f}")
            script.set(pitch=0.0, gear_down=False)
            _run(app, script, 1.0)
            g0 = app.state.gear_pos
            _run(app, script, 8.0)
            _check(results, "runway: gear retract animates", g0 > 0.0 and app.state.gear_pos < 0.05,
                   f"gear_pos {g0:.2f} -> {app.state.gear_pos:.2f}")
            _shot(app, "gear_up_chase", out_dir)
            info = app.hud_info
            _check(results, "hud info updated", info.get("camera") == "chase" and "afterburner" in info,
                   f"{info}")
        else:
            trim = app.flight.trim_throttle
            alt0 = app.state.alt_msl_m
            _run(app, script, 1.0)
            script.set(throttle=trim)
            _run(app, script, 30.0)
            s = app.state
            _check(results, "air: holds altitude, neutral controls", abs(s.alt_msl_m - alt0) < 200 and s.ias_kts > 150,
                   f"alt {alt0:.0f}->{s.alt_msl_m:.0f} m IAS={s.ias_kts:.0f} trim={trim:.2f}")
            _shot(app, "air_chase_terrain", out_dir)
            modes = [app.camera_rig.mode]
            for _ in range(3):
                app.camera_rig.cycle_mode()
                app.advance(DT)
                modes.append(app.camera_rig.mode)
                if app.camera_rig.mode == "cockpit":
                    _shot(app, "cockpit", out_dir)
                if app.camera_rig.mode == "orbit":
                    _shot(app, "orbit", out_dir)
            _check(results, "camera cycles", len(set(modes)) == 3 and modes[0] == modes[-1], str(modes))
            h0 = _hud_texts(app)
            script.set(throttle=min(1.0, trim + 0.3))
            _run(app, script, 5.0)
            _check(results, "air: state responds to throttle", app.state.ias_kts > s.ias_kts,
                   f"IAS {s.ias_kts:.0f}->{app.state.ias_kts:.0f}")
            h1 = _hud_texts(app)
            _check(results, "HUD values update", h0 != h1 and len(h1) > 5, f"{len(h1)} text nodes; before={sorted(h0)[:4]} after={sorted(h1)[:4]}")
        app.destroy()
        import builtins
        if hasattr(builtins, "base"):
            del builtins.base
    failed = [r for r in results if not r[1]]
    print(f"SMOKE: {len(results) - len(failed)}/{len(results)} checks passed")
    return 1 if failed else 0


def benchmark(config: dict, frames: int) -> int:
    """Windowed run for ``frames`` frames; report FPS and RAM."""
    from f22sim.app import SimApp

    app = SimApp(config)
    script = Script(app)
    script.set(throttle=getattr(app.flight, "trim_throttle", 0.6) or 0.6)
    for _ in range(30):
        app.taskMgr.step()
    t0 = time.perf_counter()
    times = []
    for _ in range(frames):
        t = time.perf_counter()
        app.taskMgr.step()
        times.append(time.perf_counter() - t)
    wall = time.perf_counter() - t0
    times.sort()
    print(f"BENCH: {frames} frames, avg {frames / wall:.1f} FPS, 1%-low {1 / times[int(len(times) * 0.99) - 1]:.1f} FPS, "
          f"RSS {rss_mb():.0f} MiB, subsystems {app.implementations()}")
    app.destroy()
    return 0
