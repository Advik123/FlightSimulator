"""Headless tests for the visual-only smoke trail and afterburner glow (no window, no flight model)."""
from __future__ import annotations

import subprocess
import sys

import math

import numpy as np
import pytest
from panda3d.core import NodePath, Vec3

from f22sim import effects as fx
from f22sim.effects import (
    AB_PLUME_ALPHA, AB_SPRITE_ALPHA, AfterburnerGlow, FlightEffects, SmokeTrail,
    SMOKE_EMITTERS_M, speed_factor,
)
from tests.conftest import ROOT

KT = 0.514444
DT = 1.0 / 60.0


@pytest.fixture
def scene():
    render = NodePath("render")
    aircraft = render.attach_new_node("aircraft")
    return render, aircraft


def _emitters_at(origin: np.ndarray) -> np.ndarray:
    """Shedding points for a jet whose reference point is ``origin`` (aircraft axes = world axes here)."""
    return np.array([origin + np.array(p, np.float32) for p in SMOKE_EMITTERS_M], np.float32)


def _run_smoke(trail: SmokeTrail, seconds: float, speed_mps: float, *, start=(0.0, 0.0, 800.0)) -> None:
    fwd = np.array([0.0, 1.0, 0.0], np.float32)
    cam = np.array([0.0, -40.0, 812.0], np.float32)
    origin = np.array(start, np.float32)
    for _ in range(int(round(seconds / DT))):
        origin = origin + fwd * speed_mps * DT
        trail.update(DT, _emitters_at(origin), speed_mps, cam, fwd)


def test_speed_factor_is_zero_when_slow_and_one_when_fast():
    assert speed_factor(0.0) == 0.0
    assert speed_factor(-5.0) == 0.0
    assert speed_factor(float("nan")) == 0.0
    assert speed_factor(fx.SMOKE_LOW_TAS_MPS) == 0.0
    assert speed_factor(fx.SMOKE_FULL_TAS_MPS) == pytest.approx(1.0)
    assert speed_factor(1000.0) == 1.0


def test_speed_factor_is_monotonic_and_bounded():
    speeds = np.linspace(0.0, 300.0, 200)
    values = np.array([speed_factor(v) for v in speeds])
    assert np.all(np.diff(values) >= -1e-12)
    assert values.min() >= 0.0 and values.max() <= 1.0


def test_no_smoke_at_taxi_or_stopped(scene):
    render, aircraft = scene
    trail = SmokeTrail(render)
    _run_smoke(trail, 6.0, 0.0)
    assert trail.live_count == 0
    _run_smoke(trail, 6.0, 100.0 * KT, start=(500.0, 0.0, 800.0))
    assert trail.live_count == 0


def test_smoke_grows_with_speed(scene):
    render, _ = scene
    slow = SmokeTrail(render)
    fast = SmokeTrail(render)
    _run_smoke(slow, 6.0, 150.0 * KT)
    _run_smoke(fast, 6.0, 450.0 * KT)
    assert fast.live_count > slow.live_count > 0
    live_slow = slow._age < slow._life
    live_fast = fast._age < fast._life
    assert fast._stretch[live_fast].mean() > slow._stretch[live_slow].mean() >= 0.0
    assert fast._size1[live_fast].mean() > slow._size1[live_slow].mean() > 0.0
    assert fast._peak[live_fast].mean() > 3.0 * slow._peak[live_slow].mean()
    assert fast._life[live_fast].mean() > slow._life[live_slow].mean()


def test_puff_texture_fades_to_zero_at_every_edge():
    tex = fx._puff_texture()
    size = tex.get_x_size()
    alpha = np.frombuffer(bytes(tex.get_ram_image()), np.uint8).reshape(tex.get_y_size(), size, 4)[..., 3]
    border = np.concatenate([alpha[0], alpha[-1], alpha[:, 0], alpha[:, -1]])
    assert border.max() == 0
    assert alpha[size // 2, size // 2] > 100


def test_puff_quads_face_the_camera_and_stay_round_at_speed(scene):
    render, _ = scene
    trail = SmokeTrail(render)
    fwd = np.array([0.0, 1.0, 0.0], np.float32)
    cam = np.array([0.0, -40.0, 800.0], np.float32)
    emit = _emitters_at(np.array([0.0, 0.0, 800.0], np.float32))
    for _ in range(20):
        trail.update(DT, emit, 450.0 * KT, cam, fwd)
    live = np.flatnonzero(trail._age < trail._life)
    rows = trail._rows[live]
    width = np.linalg.norm(rows[:, 2, 0:3] - rows[:, 0, 0:3], axis=1)
    assert live.size > 0 and np.all(width > 0.5)
    normal = np.cross(rows[:, 1, 0:3] - rows[:, 0, 0:3], rows[:, 3, 0:3] - rows[:, 0, 0:3])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    view = cam[None, :] - (rows[:, 0, 0:3] + rows[:, 2, 0:3]) * 0.5
    view /= np.linalg.norm(view, axis=1, keepdims=True)
    assert np.all(np.abs(np.sum(normal * view, axis=1)) > 0.999)
    assert np.all(rows[:, :, 6] == rows[:, :1, 6])


def test_fresh_puffs_are_opaque_right_behind_the_jet(scene):
    render, _ = scene
    trail = SmokeTrail(render)
    _run_smoke(trail, 3.0, 450.0 * KT)
    young = (trail._age >= DT) & (trail._age < 0.1) & (trail._age < trail._life)
    assert young.sum() > 0
    assert np.all(trail._rows[young, 0, 6] >= 0.5 * trail._peak[young])


def test_full_speed_emission_reaches_the_tail_emitter(scene):
    render, _ = scene
    trail = SmokeTrail(render)
    fwd = np.array([0.0, 1.0, 0.0], np.float32)
    cam = np.array([0.0, -40.0, 812.0], np.float32)
    speed = 450.0 * KT
    origin = np.array([0.0, 0.0, 800.0], np.float32)
    for _ in range(int(10.0 / DT)):
        origin = origin + fwd * speed * DT
        trail.update(DT, _emitters_at(origin), speed, cam, fwd)
    live = trail._age < trail._life
    x = trail._pos[live, 0]
    wing_each = np.count_nonzero(np.abs(x) > 4.0) / 2.0
    tail = np.count_nonzero(np.abs(x) < 2.5)
    assert wing_each > 0 and tail >= 0.93 * wing_each


def test_puffs_stay_in_world_space(scene):
    render, _ = scene
    trail = SmokeTrail(render)
    fwd = np.array([0.0, 1.0, 0.0], np.float32)
    cam = np.array([0.0, -40.0, 812.0], np.float32)
    origin = np.zeros(3, np.float32)
    emit = _emitters_at(origin)
    for _ in range(30):
        trail.update(DT, emit, 200.0, cam, fwd)
    old = np.flatnonzero((trail._age > 0.4) & (trail._age < trail._life))
    before = trail._pos[old].copy()
    moved = emit + np.array([0.0, 500.0, 0.0], np.float32)
    trail.update(DT, moved, 200.0, cam, fwd)
    assert old.size > 0
    assert np.max(np.linalg.norm(trail._pos[old] - before, axis=1)) < 1.0


def test_no_emission_while_paused(scene):
    render, _ = scene
    trail = SmokeTrail(render)
    _run_smoke(trail, 1.0, 400.0 * KT)
    count = trail.live_count
    assert count > 0
    fwd = np.array([0.0, 1.0, 0.0], np.float32)
    for _ in range(60):
        trail.update(0.0, _emitters_at(np.zeros(3, np.float32)), 400.0 * KT,
                     [0.0, -40.0, 812.0], fwd, emitting=False)
    assert trail.live_count == count


def test_reset_clears_puffs(scene):
    render, _ = scene
    trail = SmokeTrail(render)
    _run_smoke(trail, 2.0, 400.0 * KT)
    assert trail.live_count > 0
    trail.reset()
    assert trail.live_count == 0
    assert not np.any(trail._rows)


def test_afterburner_glow_is_off_when_dry_and_bright_when_lit(scene):
    _, aircraft = scene
    glow = AfterburnerGlow(aircraft)
    for _ in range(180):
        glow.update(DT, False)
    assert glow.level < 0.01
    dry = [p.get_color_scale()[3] for p in glow._plumes]
    assert all(a == pytest.approx(0.0, abs=1e-6) for a in dry)
    assert all(p.get_color_scale()[3] == pytest.approx(0.0, abs=1e-6) for p in glow._sprites)

    for _ in range(120):
        glow.update(DT, True)
    assert glow.level > 0.99
    lit = [p.get_color_scale()[3] for p in glow._plumes]
    assert all(a == pytest.approx(AB_PLUME_ALPHA, abs=1e-3) for a in lit)
    assert all(p.get_color_scale()[3] == pytest.approx(AB_SPRITE_ALPHA, abs=1e-3) for p in glow._sprites)


def test_afterburner_glow_ramps_up_and_down(scene):
    _, aircraft = scene
    glow = AfterburnerGlow(aircraft)
    levels = []
    for _ in range(12):
        glow.update(DT, True)
        levels.append(glow.level)
    assert all(b >= a for a, b in zip(levels, levels[1:]))
    assert 0.0 < levels[0] < 0.6
    for _ in range(60):
        glow.update(DT, True)
    down = []
    for _ in range(12):
        glow.update(DT, False)
        down.append(glow.level)
    assert all(b <= a for a, b in zip(down, down[1:]))
    assert 0.2 < down[0] < 1.0


def test_glow_has_two_nozzles_aft_and_symmetric(scene):
    _, aircraft = scene
    glow = AfterburnerGlow(aircraft)
    positions = [n.get_pos(aircraft) for n in glow.nozzles]
    assert len(positions) == 2
    xs = sorted(p.x for p in positions)
    assert xs[0] == pytest.approx(-xs[1])
    assert xs[0] < -0.5 and xs[1] > 0.5
    for p in positions:
        assert p.y < -8.0
        assert 1.5 < p.z < 3.0


def test_glow_is_child_of_airframe_and_smoke_is_world_space(scene):
    render, aircraft = scene
    effects = FlightEffects(render, aircraft)
    assert effects.glow.root.get_parent() == aircraft
    assert effects.smoke.node.get_parent() == render


def test_flight_effects_teleport_resets_the_trail(scene):
    render, aircraft = scene
    effects = FlightEffects(render, aircraft)
    aircraft.set_pos(0.0, 0.0, 800.0)
    for _ in range(120):
        aircraft.set_pos(aircraft.get_pos() + (0.0, 4.0, 0.0))
        effects.update(DT, 400.0 * KT, False, (0.0, -40.0, 812.0))
    assert effects.smoke_puffs > 0
    jump = np.array([5000.0, 5000.0, 800.0], np.float32)
    aircraft.set_pos(*jump)
    for _ in range(60):
        aircraft.set_pos(aircraft.get_pos() + (0.0, 4.0, 0.0))
        effects.update(DT, 400.0 * KT, False, (0.0, -40.0, 812.0))
    live = effects.smoke._age < effects.smoke._life
    assert live.any()
    d_new = np.linalg.norm(effects.smoke._pos[live] - jump, axis=1)
    assert np.max(d_new) < 300.0
    assert np.min(np.linalg.norm(effects.smoke._pos[live] - np.array([0.0, 480.0, 800.0], np.float32), axis=1)) > 1000.0


def test_flight_effects_disabled_by_config(scene):
    render, aircraft = scene
    effects = FlightEffects(render, aircraft, smoke=False, glow=False)
    assert effects.smoke is None and effects.glow is None
    effects.update(DT, 400.0 * KT, True, (0.0, -40.0, 812.0))
    effects.reset()
    assert effects.smoke_puffs == 0 and effects.afterburner_level == 0.0


APP_SCRIPT = """
import sys
from f22sim.app import SimApp
from f22sim.config import load_config
from f22sim.types import ControlInputs

cfg = load_config('config.toml')
cfg['graphics'].update(width=320, height=180)
cfg['model']['glb_path'] = GLB_PATH
cfg['start'].update(on_runway=False, speed_kts=450.0, alt_msl_m=2500.0)
app = SimApp(cfg, offscreen=True)
assert app.effects is not None and app.effects.smoke is not None and app.effects.glow is not None, 'effects not built'
live = {'controls': ControlInputs(throttle=app.flight.trim_throttle)}
app.input.poll = lambda dt: live['controls']
for _ in range(60 * 6):
    app.advance(1 / 60)
puffs = app.effects.smoke_puffs
assert puffs > 0, 'no smoke at 450 kt'
live['controls'] = ControlInputs(throttle=app.flight.trim_throttle, afterburner=True)
for _ in range(60 * 2):
    app.advance(1 / 60)
assert app.effects.afterburner_level > 0.99, app.effects.afterburner_level
app._reset_flight()
assert app.effects.smoke_puffs == 0, 'reset did not clear smoke'
print('APP_EFFECTS_OK', puffs)
"""


def test_app_wires_effects_and_resets_them():
    result = subprocess.run(
        [sys.executable, "-c", APP_SCRIPT.replace("GLB_PATH", repr(str(ROOT / "F-22 Model" / "F22Raptor_game.glb")))],
        cwd=ROOT, capture_output=True, text=True, timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "APP_EFFECTS_OK" in result.stdout


def test_flat_nozzle_flame_starts_at_the_exit_and_follows_the_flaps(scene):
    render, aircraft = scene
    glow = AfterburnerGlow(aircraft)
    glow.fit_flat_nozzles((0.64, -7.55, 2.05))
    glow.set_vector_angle(-20.0)   # flaps trailing edge up
    for nozzle in glow.nozzles:
        assert abs(nozzle.get_x(aircraft)) == pytest.approx(0.64)
        aft = aircraft.get_relative_vector(nozzle, Vec3(0.0, -1.0, 0.0))
        assert aft.z == pytest.approx(math.sin(math.radians(20.0)), abs=1e-3)
    glow.update(DT, True)
    width, _, height = glow._plumes[0].get_scale()
    assert height < width
