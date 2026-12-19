"""Sonic-boom visuals: expanding ripples and a short camera shake.

Triggered once when the boom sound fires. Nothing here feeds back into flight
or camera modes; shake is a decaying offset applied after the camera rig.
"""
from __future__ import annotations

import math

import numpy as np
from panda3d.core import (
    CardMaker,
    NodePath,
    SamplerState,
    Texture,
    TransparencyAttrib,
    Vec3,
)

SHAKE_S = 0.62
RIPPLE_S = 0.85
FLASH_S = 0.14
WORLD_RING_S = 0.90
CHASE_SHAKE_M = 0.55
COCKPIT_SHAKE_M = 0.045
SHAKE_HPR_DEG = 1.35


def _ring_texture(name: str, radius: float = 0.70, width: float = 0.08) -> Texture:
    size = 128
    axis = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    x, y = np.meshgrid(axis, axis)
    r = np.sqrt(x * x + y * y)
    band = np.exp(-((r - radius) ** 2) / (2.0 * width * width))
    alpha = np.clip(band, 0.0, 1.0)
    bgra = np.zeros((size, size, 4), dtype=np.uint8)
    bgra[..., 0] = 255
    bgra[..., 1] = 255
    bgra[..., 2] = 255
    bgra[..., 3] = (alpha * 255.0).astype(np.uint8)
    tex = Texture(name)
    tex.setup_2d_texture(size, size, Texture.T_unsigned_byte, Texture.F_rgba8)
    tex.set_ram_image(np.ascontiguousarray(bgra).tobytes())
    tex.set_wrap_u(SamplerState.WM_clamp)
    tex.set_wrap_v(SamplerState.WM_clamp)
    tex.set_minfilter(SamplerState.FT_linear)
    tex.set_magfilter(SamplerState.FT_linear)
    return tex


def _card(name: str, frame: tuple[float, float, float, float]) -> NodePath:
    maker = CardMaker(name)
    maker.set_frame(*frame)
    node = NodePath(maker.generate())
    node.set_transparency(TransparencyAttrib.M_alpha)
    node.set_depth_write(False)
    node.set_light_off(1)
    node.set_bin("fixed", 40)
    return node


class BoomFx:
    """Screen ripples, a world shockwave ring, and camera shake for one boom."""

    def __init__(self, base, aircraft: NodePath) -> None:
        self.base = base
        self.aircraft = aircraft
        self.active = False
        self.t = 0.0
        self._cockpit_shaken = False
        self.flash = _card("boom-flash", (-2.0, 2.0, -1.0, 1.0))
        self.flash.reparent_to(base.aspect2d)
        self.flash.set_color(1.0, 1.0, 1.0, 0.0)
        self.flash.hide()
        ring_tex = _ring_texture("boom-ripple")
        self.ripples = []
        for i in range(2):
            ripple = _card(f"boom-ripple-{i}", (-0.5, 0.5, -0.5, 0.5))
            ripple.reparent_to(base.aspect2d)
            ripple.set_texture(ring_tex)
            ripple.hide()
            self.ripples.append(ripple)
        self.world_ring = _card("boom-world-ring", (-0.5, 0.5, -0.5, 0.5))
        self.world_ring.reparent_to(base.render)
        self.world_ring.set_texture(ring_tex)
        self.world_ring.set_billboard_point_eye()
        self.world_ring.hide()

    def trigger(self) -> None:
        self.active = True
        self.t = 0.0
        self.flash.show()
        for ripple in self.ripples:
            ripple.show()
        self.world_ring.show()

    def reset(self) -> None:
        self.active = False
        self.t = 0.0
        self.flash.hide()
        self.flash.set_color(1.0, 1.0, 1.0, 0.0)
        for ripple in self.ripples:
            ripple.hide()
        self.world_ring.hide()
        self._restore_cockpit_camera()

    def update(self, dt: float, camera_mode: str, *, paused: bool = False, crashed: bool = False) -> None:
        if paused or crashed:
            if self.active or self._cockpit_shaken:
                self.reset()
            return
        if not self.active:
            self._restore_cockpit_camera()
            return
        self.t += max(0.0, float(dt))
        self._update_flash()
        self._update_ripples()
        self._update_world_ring()
        self._apply_shake(camera_mode)
        if self.t >= max(SHAKE_S, RIPPLE_S, WORLD_RING_S):
            self.reset()

    def shake_offset(self) -> tuple[Vec3, Vec3]:
        """Current camera position and HPR offsets. Zero when idle."""
        if not self.active or self.t >= SHAKE_S:
            return Vec3(0, 0, 0), Vec3(0, 0, 0)
        fade = (1.0 - self.t / SHAKE_S) ** 1.4
        wobble = math.sin(self.t * 62.0)
        wobble2 = math.cos(self.t * 47.0)
        pos = Vec3(wobble * fade, wobble2 * fade * 0.55, math.sin(self.t * 71.0) * fade)
        hpr = Vec3(wobble2 * fade, wobble * fade * 0.7, math.sin(self.t * 53.0) * fade)
        return pos, hpr

    def _update_flash(self) -> None:
        if self.t >= FLASH_S:
            self.flash.hide()
            return
        alpha = 0.38 * (1.0 - self.t / FLASH_S)
        self.flash.set_color(1.0, 1.0, 1.0, alpha)

    def _update_ripples(self) -> None:
        for i, ripple in enumerate(self.ripples):
            local_t = self.t - 0.10 * i
            if local_t < 0.0 or local_t >= RIPPLE_S:
                ripple.hide()
                continue
            ripple.show()
            u = local_t / RIPPLE_S
            scale = 0.25 + 2.15 * u
            ripple.set_scale(scale)
            ripple.set_color(0.92, 0.96, 1.0, 0.72 * (1.0 - u) ** 1.2)

    def _update_world_ring(self) -> None:
        if self.t >= WORLD_RING_S:
            self.world_ring.hide()
            return
        u = self.t / WORLD_RING_S
        pos = self.aircraft.get_pos(self.base.render)
        self.world_ring.set_pos(pos)
        self.world_ring.set_scale(8.0 + 70.0 * u)
        self.world_ring.set_color(0.95, 0.97, 1.0, 0.55 * (1.0 - u))

    def _apply_shake(self, camera_mode: str) -> None:
        cam = self.base.camera
        pos, hpr = self.shake_offset()
        amp = COCKPIT_SHAKE_M if camera_mode == "cockpit" else CHASE_SHAKE_M
        if camera_mode == "cockpit":
            cam.set_pos(pos * amp)
            cam.set_hpr(hpr * SHAKE_HPR_DEG)
            self._cockpit_shaken = True
            return
        cam.set_pos(cam.get_pos() + pos * amp)
        cam.set_hpr(cam.get_hpr() + hpr * SHAKE_HPR_DEG)

    def _restore_cockpit_camera(self) -> None:
        if not self._cockpit_shaken:
            return
        self.base.camera.set_pos_hpr(0, 0, 0, 0, 0, 0)
        self._cockpit_shaken = False
