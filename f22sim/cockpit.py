"""Procedural F-22 cockpit interior parented to the pilot camera.

All geometry is built from cards and simple meshes; MFD/UFC/minimap textures are
updated from numpy buffers (no external assets).
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
from panda3d.core import (
    CardMaker,
    Filename,
    NodePath,
    SamplerState,
    TextNode,
    Texture,
    TransparencyAttrib,
)

from .types import AircraftState

PANEL = (0.07, 0.07, 0.08, 1.0)
FRAME = (0.02, 0.02, 0.03, 1.0)
RAIL = (0.38, 0.39, 0.42, 1.0)
GLARE = (0.05, 0.05, 0.06, 1.0)
GREEN = (20, 240, 60)
GREEN_DIM = (15, 170, 45)
HUD_TINT = (0.55, 0.62, 0.58, 0.12)
M_TO_FT = 3.280839895


class _RamTexture:
    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.rgba = np.zeros((height, width, 4), dtype=np.uint8)
        self.tex = Texture(f"ram-{width}x{height}")
        self.tex.setup_2d_texture(width, height, Texture.T_unsigned_byte, Texture.F_rgba8)
        for axis in "uv":
            getattr(self.tex, f"set_wrap_{axis}")(SamplerState.WM_clamp)
            getattr(self.tex, f"set_minfilter")(SamplerState.FT_linear)
            getattr(self.tex, f"set_magfilter")(SamplerState.FT_linear)
        self.push()

    def push(self) -> None:
        self.tex.set_ram_image(np.ascontiguousarray(self.rgba).tobytes())


def _card(parent: NodePath, name: str, w: float, h: float, color: tuple[float, ...],
          *, y: float, z: float, x: float = 0.0, hpr: tuple[float, float, float] = (0, 0, 0),
          alpha: bool = False) -> NodePath:
    cm = CardMaker(name)
    cm.set_frame(-w * 0.5, w * 0.5, -h * 0.5, h * 0.5)
    np_ = parent.attach_new_node(cm.generate())
    np_.set_pos(x, y, z)
    np_.set_hpr(*hpr)
    np_.set_color(*color)
    if alpha:
        np_.set_transparency(TransparencyAttrib.M_alpha)
    np_.set_light_off(1)
    np_.set_shader_off(1)
    np_.set_depth_write(not alpha)
    return np_


def _draw_mfd_bezel(tex: _RamTexture) -> None:
    tex.rgba[:] = (8, 10, 12, 255)
    h, w = tex.height, tex.width
    edge = np.array((22, 24, 28, 255), dtype=np.uint8)
    tex.rgba[:, :4] = edge
    tex.rgba[:, -4:] = edge
    tex.rgba[:4, :] = edge
    tex.rgba[-4:, :] = edge
    btn = np.array((40, 42, 48, 255), dtype=np.uint8)
    step = max(8, w // 16)
    for i in range(0, w, step):
        tex.rgba[2:6, i:i + 4] = btn
        tex.rgba[h - 6:h - 2, i:i + 4] = btn


def _line(tex: _RamTexture, x0: int, y0: int, x1: int, y1: int, rgb: tuple[int, int, int]) -> None:
    dx, dy = abs(x1 - x0), abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    while True:
        if 0 <= x0 < tex.width and 0 <= y0 < tex.height:
            tex.rgba[y0, x0, :3] = rgb
            tex.rgba[y0, x0, 3] = 255
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x0 += sx
        if e2 < dx:
            err += dx
            y0 += sy


def _fill_rect(tex: _RamTexture, x0: int, y0: int, x1: int, y1: int, rgb: tuple[int, int, int]) -> None:
    x0, x1 = max(0, min(x0, x1)), min(tex.width, max(x0, x1))
    y0, y1 = max(0, min(y0, y1)), min(tex.height, max(y0, y1))
    tex.rgba[y0:y1, x0:x1, :3] = rgb
    tex.rgba[y0:y1, x0:x1, 3] = 255


def _draw_pfd(tex: _RamTexture, roll_deg: float, pitch_deg: float, ias: float, alt_ft: float) -> None:
    _draw_mfd_bezel(tex)
    h, w = tex.height, tex.width
    cx, cy = w // 2, h // 2
    horizon = int(cy - pitch_deg * (h / 70.0))
    roll = math.radians(roll_deg)
    cos_r, sin_r = math.cos(roll), math.sin(roll)
    for dy in range(-cy, h - cy):
        y = cy + dy
        if y < 4 or y >= h - 4:
            continue
        for dx in range(-cx, w - cx):
            x = cx + dx
            if x < 4 or x >= w - 4:
                continue
            rx = int((dx * cos_r - dy * sin_r)) + cx
            ry = int((dx * sin_r + dy * cos_r)) + horizon
            if 4 <= rx < w - 4 and 4 <= ry < h - 4:
                sky = ry < horizon
                tex.rgba[y, x, :3] = (24, 56, 110) if sky else (92, 70, 42)
                tex.rgba[y, x, 3] = 255
    _line(tex, 4, horizon, w - 4, horizon, GREEN)
    _fill_rect(tex, 6, 8, 54, 28, (12, 14, 18))
    _fill_rect(tex, w - 54, 8, w - 6, 28, (12, 14, 18))
    for i, ch in enumerate(f"{ias:4.0f}"):
        _fill_rect(tex, 12 + i * 8, 12, 18 + i * 8, 24, GREEN)
    for i, ch in enumerate(f"{alt_ft:5.0f}"):
        _fill_rect(tex, w - 50 + i * 7, 12, w - 44 + i * 7, 24, GREEN_DIM)


def _draw_radar(tex: _RamTexture, heading_deg: float) -> None:
    _draw_mfd_bezel(tex)
    h, w = tex.height, tex.width
    cx, cy = w // 2, h // 2 + 8
    radius = min(cx, cy) - 18
    _fill_rect(tex, 8, 8, w - 8, 22, (10, 12, 14))
    for r in (radius, int(radius * 0.66), int(radius * 0.33)):
        pts = 72
        for i in range(pts):
            a0 = 2 * math.pi * i / pts
            a1 = 2 * math.pi * (i + 1) / pts
            x0 = int(cx + math.sin(a0) * r)
            y0 = int(cy - math.cos(a0) * r)
            x1 = int(cx + math.sin(a1) * r)
            y1 = int(cy - math.cos(a1) * r)
            _line(tex, x0, y0, x1, y1, GREEN_DIM)
    hdg = math.radians(heading_deg)
    _line(tex, cx, cy, int(cx + math.sin(hdg) * radius), int(cy - math.cos(hdg) * radius), GREEN)
    for ang, dist in ((25, 0.55), (-40, 0.72), (110, 0.4)):
        a = math.radians(heading_deg + ang)
        px = int(cx + math.sin(a) * radius * dist)
        py = int(cy - math.cos(a) * radius * dist)
        _fill_rect(tex, px - 3, py - 3, px + 3, py + 3, GREEN)


def _draw_stores(tex: _RamTexture, state: AircraftState, info: Mapping[str, Any]) -> None:
    _draw_mfd_bezel(tex)
    h, w = tex.height, tex.width
    cx, cy = w // 2, h // 2 + 6
    # Top-down F-22 silhouette (stylized)
    body = [
        (cx, cy + 70), (cx + 18, cy + 40), (cx + 55, cy + 10), (cx + 70, cy - 20),
        (cx + 50, cy - 55), (cx, cy - 75), (cx - 50, cy - 55), (cx - 70, cy - 20),
        (cx - 55, cy + 10), (cx - 18, cy + 40),
    ]
    for i in range(len(body)):
        _line(tex, body[i][0], body[i][1], body[(i + 1) % len(body)][0], body[(i + 1) % len(body)][1], GREEN_DIM)
    fuel = max(0.0, min(1.0, 1.0 - state.alt_msl_m / 12000.0))  # placeholder fuel curve
    ab = bool(info.get("afterburner", False)) or state.throttle_pos > 1.0
    lines = [
        f"FUEL {fuel * 100:4.0f}%",
        f"THR {state.throttle_pos * 100:4.0f}" + (" AB" if ab else ""),
        f"GEAR {'DOWN' if state.gear_pos > 0.5 else 'UP  '}",
        f"SPD BRK {state.speedbrake * 100:3.0f}%",
        "BAY  CLOSED",
        "CHAFF 30",
        "FLARE 15",
    ]
    y = 14
    for text in lines:
        for i, _ in enumerate(text[:18]):
            _fill_rect(tex, 12 + i * 6, y, 16 + i * 6, y + 10, GREEN if i < len(text) else GREEN_DIM)
        y += 14


def _draw_minimap(tex: _RamTexture, heading_deg: float, gs_kts: float) -> None:
    tex.rgba[:] = (36, 58, 32, 220)
    h, w = tex.height, tex.width
    cx, cy = w // 2, h // 2
    for r in range(10, min(cx, cy), 14):
        for i in range(64):
            a0 = 2 * math.pi * i / 64
            a1 = 2 * math.pi * (i + 1) / 64
            _line(tex, int(cx + math.sin(a0) * r), int(cy + math.cos(a0) * r),
                  int(cx + math.sin(a1) * r), int(cy + math.cos(a1) * r), (28, 48, 26))
    hdg = math.radians(heading_deg)
    _line(tex, cx, cy, int(cx + math.sin(hdg) * 30), int(cy - math.cos(hdg) * 30), GREEN)
    _fill_rect(tex, cx - 3, cy - 3, cx + 3, cy + 3, GREEN)
    _fill_rect(tex, 4, h - 18, w - 4, h - 4, (12, 14, 16))
    label = f"TRK {int(round(heading_deg)) % 360:03d}  GS {gs_kts:3.0f}kt"
    for i in range(min(len(label), 22)):
        _fill_rect(tex, 8 + i * 5, h - 16, 11 + i * 5, h - 6, GREEN_DIM)


class CockpitInterior:
    """Pilot-view cockpit shell and live instrument textures."""

    def __init__(self, base: Any, camera: NodePath) -> None:
        self.base = base
        self.root = camera.attach_new_node("cockpit_interior")
        self.root.set_bin("fixed", 40)
        self._active = False
        self._mfd_l = _RamTexture(256, 256)
        self._mfd_c = _RamTexture(320, 320)
        self._mfd_r = _RamTexture(256, 256)
        self._ufc = _RamTexture(256, 64)
        self._minimap = _RamTexture(128, 128)
        self._aux_l = _RamTexture(128, 96)
        self._aux_r = _RamTexture(128, 96)
        self._build_shell()
        self._ufc_text = self._make_ufc_text()
        self.root.hide()

    def _make_ufc_text(self) -> NodePath:
        tn = TextNode("ufc_overlay")
        tn.set_text_color(0.1, 0.95, 0.25, 1.0)
        tn.set_align(TextNode.ACenter)
        np_ = self.root.attach_new_node(tn)
        np_.set_pos(0, 0.41, -0.14)
        np_.set_hpr(0, 0, 0)
        np_.set_scale(0.028)
        return np_

    def _build_shell(self) -> None:
        y_frame, z_top = 0.52, 0.36
        # Side rails
        _card(self.root, "rail_l", 0.14, 0.95, RAIL, y=0.38, z=-0.05, x=-0.62)
        _card(self.root, "rail_r", 0.14, 0.95, RAIL, y=0.38, z=-0.05, x=0.62)
        # Canopy bow
        _card(self.root, "bow_top", 1.15, 0.1, FRAME, y=y_frame, z=z_top)
        _card(self.root, "bow_l", 0.08, 0.45, FRAME, y=0.46, z=0.12, x=-0.58, hpr=(-8, 0, 0))
        _card(self.root, "bow_r", 0.08, 0.45, FRAME, y=0.46, z=0.12, x=0.58, hpr=(8, 0, 0))
        _card(self.root, "glare", 1.0, 0.22, GLARE, y=0.43, z=-0.12)
        # HUD combiner glass
        _card(self.root, "hud_glass", 0.36, 0.24, HUD_TINT, y=0.405, z=0.02, alpha=True)
        _card(self.root, "hud_frame_t", 0.38, 0.012, FRAME, y=0.405, z=0.14)
        _card(self.root, "hud_frame_b", 0.38, 0.012, FRAME, y=0.405, z=-0.1)
        _card(self.root, "hud_frame_l", 0.012, 0.24, FRAME, y=0.405, z=0.02, x=-0.19)
        _card(self.root, "hud_frame_r", 0.012, 0.24, FRAME, y=0.405, z=0.02, x=0.19)
        # UFC keypad
        for row in range(3):
            for col in range(5):
                _card(
                    self.root, f"ufc_{row}_{col}", 0.038, 0.032, (0.18, 0.2, 0.22, 1.0),
                    y=0.41, z=-0.155 - row * 0.038, x=-0.11 + col * 0.042,
                )
        _card(self.root, "ufc_disp", 0.28, 0.11, (0.02, 0.03, 0.02, 1.0), y=0.41, z=-0.135, x=0.16)
        self._tex_card(self.root, "mfd_l", self._mfd_l.tex, 0.26, 0.26, y=0.48, z=-0.38, x=-0.34)
        self._tex_card(self.root, "mfd_c", self._mfd_c.tex, 0.34, 0.34, y=0.5, z=-0.38, x=0.0)
        self._tex_card(self.root, "mfd_r", self._mfd_r.tex, 0.26, 0.26, y=0.48, z=-0.38, x=0.34)
        self._tex_card(self.root, "aux_l", self._aux_l.tex, 0.14, 0.1, y=0.44, z=0.0, x=-0.34)
        self._tex_card(self.root, "aux_r", self._aux_r.tex, 0.14, 0.1, y=0.44, z=0.0, x=0.34)
        _card(self.root, "main_panel", 1.22, 0.52, PANEL, y=0.47, z=-0.38)
        self._tex_card(self.root, "minimap", self._minimap.tex, 0.18, 0.18, y=0.42, z=0.22, x=0.48)

    @staticmethod
    def _tex_card(parent: NodePath, name: str, texture: Texture,
                  w: float, h: float, *, y: float, z: float, x: float = 0.0) -> NodePath:
        np_ = _card(parent, name, w, h, (1, 1, 1, 1), y=y, z=z, x=x)
        np_.set_texture(texture)
        return np_

    def set_active(self, active: bool) -> None:
        self._active = bool(active)
        if self._active:
            self.root.show()
        else:
            self.root.hide()

    @property
    def active(self) -> bool:
        return self._active

    def update(self, state: AircraftState, info: Mapping[str, Any] | None = None) -> None:
        if not self._active:
            return
        info = info or {}
        alt_ft = state.alt_msl_m * M_TO_FT
        _draw_pfd(self._mfd_l, state.roll_deg, state.pitch_deg, state.ias_kts, alt_ft)
        _draw_radar(self._mfd_c, state.heading_deg)
        _draw_stores(self._mfd_r, state, info)
        gs_kts = state.tas_mps * 1.94384
        _draw_minimap(self._minimap, state.heading_deg, gs_kts)
        for aux in (self._aux_l, self._aux_r):
            aux.rgba[:] = (8, 10, 12, 255)
            _fill_rect(aux, 4, 4, aux.width - 4, aux.height - 4, (16, 18, 22))
        _fill_rect(self._aux_l, 6, 6, self._aux_l.width - 6, 24, (10, 12, 14))
        _fill_rect(self._aux_r, 6, 6, self._aux_r.width - 6, 24, (10, 12, 14))
        for tex in (self._mfd_l, self._mfd_c, self._mfd_r, self._minimap, self._aux_l, self._aux_r):
            tex.push()
        ab = bool(info.get("afterburner", False)) or state.throttle_pos > 1.0
        self._ufc_text.node().setText(
            f"COMM 1  ALT {int(round(alt_ft)):5d}\n"
            f"HDG {int(round(state.heading_deg)) % 360:03d}  IAS {state.ias_kts:3.0f}\n"
            f"{'A/B ON ' if ab else 'A/B OFF'}  G {state.g_load:3.1f}"
        )


def save_screenshot(base: Any, directory: str = "screenshots") -> str | None:
    """Save a PNG under ``directory``; returns the path or ``None`` on failure."""
    from pathlib import Path
    import time

    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"cockpit_{int(time.time())}.png"
    for _ in range(3):
        base.graphicsEngine.render_frame()
    ok = base.win.save_screenshot(Filename.from_os_specific(str(path)))
    return str(path) if ok else None