"""Sonic-boom ripple and camera-shake behaviour. No window audio."""
from __future__ import annotations

from types import SimpleNamespace

from panda3d.core import NodePath, loadPrcFileData

loadPrcFileData("", "window-type none")
loadPrcFileData("", "audio-library-name null")

from f22sim.boomfx import SHAKE_S, BoomFx  # noqa: E402


def _base():
    render = NodePath("render")
    aspect2d = NodePath("aspect2d")
    camera = render.attach_new_node("camera")
    aircraft = render.attach_new_node("aircraft")
    aircraft.set_pos(10, 20, 30)
    return SimpleNamespace(render=render, aspect2d=aspect2d, camera=camera), aircraft


def test_boom_fx_ripples_and_shake_then_clears():
    base, aircraft = _base()
    fx = BoomFx(base, aircraft)
    assert not fx.active
    fx.trigger()
    assert fx.active
    assert not fx.flash.is_hidden()
    fx.update(0.05, "chase")
    pos, hpr = fx.shake_offset()
    assert pos.length() > 0.0 or hpr.length() > 0.0
    assert fx.world_ring.get_scale().x > 8.0
    fx.update(SHAKE_S + 0.4, "chase")
    assert not fx.active
    assert fx.flash.is_hidden()
    assert fx.world_ring.is_hidden()


def test_pause_and_reset_stop_boom_fx():
    base, aircraft = _base()
    fx = BoomFx(base, aircraft)
    fx.trigger()
    fx.update(0.05, "cockpit")
    assert fx._cockpit_shaken
    fx.update(0.05, "cockpit", paused=True)
    assert not fx.active
    assert base.camera.get_pos().length() == 0.0
    fx.trigger()
    fx.reset()
    assert not fx.active
    assert fx.ripples[0].is_hidden()
