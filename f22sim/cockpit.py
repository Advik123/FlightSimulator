"""Procedural F-22 cockpit interior parented to the pilot camera."""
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

# Distance from the pilot eye along the camera +Y view axis.
COCKPIT_Y = 0.50

PANEL = (0.07, 0.07, 0.08, 1.0)
FRAME = (0.04, 0.04, 0.05, 1.0)
RAIL = (0.40, 0.41, 0.44, 1.0)
GLARE = (0.06, 0.06, 0.07, 1.0)
KEY = (0.16, 0.18, 0.20, 1.0)
GREEN = (20, 240, 60)
GREEN_DIM = (15, 170, 45)
HUD_TINT = (0.45, 0.55, 0.48, 0.15)
M_TO_FT = 3.280839895


class _RamTexture:
    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.rgba = np.zeros((height, width, 4), dtype=np.uint8)
        self.tex = Texture(f"ram-{width}x{height}")
        self.tex.setup_2d_texture(width, height, Texture.T_unsigned_byte, Texture.F_rgba8)
        self.tex.set_wrap_u(SamplerState.WM_clamp)
        self.tex.set_wrap_v(SamplerState.WM_clamp)
        self.tex.set_minfilter(SamplerState.FT_linear)
        self.tex.set_magfilter(SamplerState.FT_linear)
        self.push()

    def push(self) -> None:
        self.tex.set_ram_image(np.ascontiguousarray(self.rgba).tobytes())


def _face_card(
    parent: NodePath,
    name: str,
    width: float,
    height: float,
    color: tuple[float, ...],
    *,
    x: float = 0.0,
    z: float = 0.0,
    y: float = COCKPIT_Y,
    alpha: bool = False,
) -> NodePath:
    cm = CardMaker(name)
    cm.set_frame(-width * 0.5, width * 0.5, -height * 0.5, height * 0.5)
    np_ = parent.attach_new_node(cm.generate())
    np_.set_pos(x, y, z)
    np_.set_billboard_point_eye()
    np_.set_color(*color)
    if alpha:
        np_.set_transparency(TransparencyAttrib.M_alpha)
    np_.set_light_off(1)
    np_.set_shader_off(1)
    np_.set_depth_write(not alpha)
    np_.set_two_sided(True)
    return np_


def _label3d(parent: NodePath, name: str, scale: float = 0.022) -> TextNode:
    tn = TextNode(name)
    tn.set_align(TextNode.ACenter)
    tn.set_text_color(0.12, 0.95, 0.3, 1.0)
    np_ = parent.attach_new_node(tn)
    np_.set_billboard_point_eye()
    np_.set_scale(scale)
    np_.set_light_off(1)
    return tn


def _draw_mfd_bezel(tex: _RamTexture) -> None:
    tex.rgba[:] = (12, 14, 16, 255)
    edge = np.array((28, 30, 34, 255), dtype=np.uint8)
    tex.rgba[:, :3] = edge
    tex.rgba[:, -3:] = edge
    tex.rgba[:3, :] = edge
    tex.rgba[-3:, :] = edge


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
    xa, xb = max(0, min(x0, x1)), min(tex.width, max(x0, x1))
    ya, yb = max(0, min(y0, y1)), min(tex.height, max(y0, y1))
    tex.rgba[ya:yb, xa:xb, :3] = rgb
    tex.rgba[ya:yb, xa:xb, 3] = 255


def _draw_pfd(tex: _RamTexture, roll_deg: float, pitch_deg: float) -> None:
    _draw_mfd_bezel(tex)
    h, w = tex.height, tex.width
    cx, cy = w // 2, h // 2
    horizon = int(cy - pitch_deg * (h / 65.0))
    roll = math.radians(roll_deg)
    cos_r, sin_r = math.cos(roll), math.sin(roll)
    for dy in range(-cy + 6, h - cy - 6):
        y = cy + dy
        for dx in range(-cx + 6, w - cx - 6):
            x = cx + dx
            rx = int(dx * cos_r - dy * sin_r) + cx
            ry = int(dx * sin_r + dy * cos_r) + horizon
            if 6 <= rx < w - 6 and 6 <= ry < h - 6:
                tex.rgba[y, x, :3] = (28, 70, 130) if ry < horizon else (98, 74, 44)
                tex.rgba[y, x, 3] = 255
    _line(tex, 8, horizon, w - 8, horizon, GREEN)


def _draw_radar(tex: _RamTexture, heading_deg: float) -> None:
    _draw_mfd_bezel(tex)
    h, w = tex.height, tex.width
    cx, cy = w // 2, h // 2 + 4
    radius = min(cx, cy) - 22
    for r in (radius, int(radius * 0.66), int(radius * 0.33)):
        for i in range(56):
            a0 = 2 * math.pi * i / 56
            a1 = 2 * math.pi * (i + 1) / 56
            _line(
                tex,
                int(cx + math.sin(a0) * r),
                int(cy - math.cos(a0) * r),
                int(cx + math.sin(a1) * r),
                int(cy - math.cos(a1) * r),
                GREEN_DIM,
            )
    hdg = math.radians(heading_deg)
    _line(tex, cx, cy, int(cx + math.sin(hdg) * radius), int(cy - math.cos(hdg) * radius), GREEN)
    for ang, dist in ((25, 0.55), (-40, 0.72), (110, 0.4)):
        a = math.radians(heading_deg + ang)
        px = int(cx + math.sin(a) * radius * dist)
        py = int(cy - math.cos(a) * radius * dist)
        _fill_rect(tex, px - 3, py - 3, px + 3, py + 3, GREEN)


def _draw_stores(tex: _RamTexture) -> None:
    _draw_mfd_bezel(tex)
    w = tex.width
    cx, cy = w // 2, tex.height // 2 + 4
    body = [
        (cx, cy + 72), (cx + 16, cy + 42), (cx + 52, cy + 12), (cx + 68, cy - 18),
        (cx + 48, cy - 52), (cx, cy - 72), (cx - 48, cy - 52), (cx - 68, cy - 18),
        (cx - 52, cy + 12), (cx - 16, cy + 42),
    ]
    for i in range(len(body)):
        _line(tex, body[i][0], body[i][1], body[(i + 1) % len(body)][0], body[(i + 1) % len(body)][1], GREEN_DIM)


def _draw_minimap(tex: _RamTexture, heading_deg: float) -> None:
    tex.rgba[:] = (34, 56, 30, 235)
    h, w = tex.height, tex.width
    cx, cy = w // 2, h // 2
    for r in range(8, min(cx, cy) - 2, 12):
        for i in range(40):
            a0 = 2 * math.pi * i / 40
            a1 = 2 * math.pi * (i + 1) / 40
            _line(tex, int(cx + math.sin(a0) * r), int(cy + math.cos(a0) * r),
                  int(cx + math.sin(a1) * r), int(cy + math.cos(a1) * r), (26, 46, 24))
    hdg = math.radians(heading_deg)
    _line(tex, cx, cy, int(cx + math.sin(hdg) * 28), int(cy - math.cos(hdg) * 28), GREEN)
    _fill_rect(tex, cx - 3, cy - 3, cx + 3, cy + 3, GREEN)


class CockpitInterior:
    """Pilot-view cockpit shell and live instrument textures."""

    REQUIRED_PARTS = (
        "bow_top", "rail_l", "rail_r", "hud_glass", "hud_frame",
        "glareshield", "mfd_l", "mfd_c", "mfd_r", "ufc_display",
    )

    def __init__(self, base: Any, camera: NodePath) -> None:
        self.base = base
        self.parts: dict[str, NodePath] = {}
        self.root = camera.attach_new_node("cockpit_interior")
        self.root.set_bin("fixed", 40)
        self._active = False
        self._mfd_l = _RamTexture(256, 256)
        self._mfd_c = _RamTexture(320, 320)
        self._mfd_r = _RamTexture(256, 256)
        self._minimap = _RamTexture(160, 160)
        self._aux_l = _RamTexture(128, 72)
        self._aux_r = _RamTexture(128, 72)
        self._build_shell()
        self._build_overlay_minimap()
        self._pfd_text = _label3d(self.root, "pfd_hud")
        self._pfd_text_np = NodePath.any_path(self._pfd_text)
        self._stores_text = _label3d(self.root, "stores_hud", scale=0.017)
        self._stores_text_np = NodePath.any_path(self._stores_text)
        self._stores_text.set_align(TextNode.ALeft)
        self._ufc_text = _label3d(self.root, "ufc_disp_text", scale=0.016)
        self._ufc_text_np = NodePath.any_path(self._ufc_text)
        self._pos_labels()
        self.root.hide()

    def _register(self, name: str, np_: NodePath) -> NodePath:
        self.parts[name] = np_
        return np_

    def _pos_labels(self) -> None:
        self._pfd_text_np.set_pos(-0.29, COCKPIT_Y + 0.002, -0.08)
        self._stores_text_np.set_pos(0.22, COCKPIT_Y + 0.002, -0.10)
        self._ufc_text_np.set_pos(0.13, COCKPIT_Y + 0.002, -0.055)

    def _build_overlay_minimap(self) -> None:
        cm = CardMaker("minimap_overlay")
        cm.set_frame(-0.5, 0.5, -0.5, 0.5)
        self._minimap_overlay = self.base.aspect2d.attach_new_node(cm.generate())
        self._minimap_overlay.set_texture(self._minimap.tex)
        self._minimap_overlay.set_pos(0.74, 0, 0.58)
        self._minimap_overlay.set_scale(0.16)
        self._minimap_caption = self.base.aspect2d.attach_new_node(TextNode("minimap_cap"))
        tn = self._minimap_caption.node()
        tn.set_align(TextNode.ACenter)
        tn.set_text_color(0.1, 0.85, 0.28, 1.0)
        tn.set_text("")
        self._minimap_caption.set_scale(0.032)
        self._minimap_caption.set_pos(0.74, 0, 0.47)
        self._minimap_overlay.hide()
        self._minimap_caption.hide()

    def _build_shell(self) -> None:
        y = COCKPIT_Y
        self._register("bow_top", _face_card(self.root, "bow_top", 0.88, 0.065, FRAME, z=0.17, y=y))
        self._register("rail_l", _face_card(self.root, "rail_l", 0.11, 0.44, RAIL, x=-0.43, z=0.02, y=y))
        self._register("rail_r", _face_card(self.root, "rail_r", 0.11, 0.44, RAIL, x=0.43, z=0.02, y=y))
        self._register("hud_glass", _face_card(self.root, "hud_glass", 0.28, 0.14, HUD_TINT, z=0.08, y=y, alpha=True))
        frame = self.root.attach_new_node("hud_frame")
        _face_card(frame, "hf_t", 0.30, 0.008, FRAME, z=0.15, y=y)
        _face_card(frame, "hf_b", 0.30, 0.008, FRAME, z=0.01, y=y)
        _face_card(frame, "hf_l", 0.008, 0.14, FRAME, x=-0.15, z=0.08, y=y)
        _face_card(frame, "hf_r", 0.008, 0.14, FRAME, x=0.15, z=0.08, y=y)
        self._register("hud_frame", frame)
        self._register("glareshield", _face_card(self.root, "glare", 0.72, 0.06, GLARE, z=-0.02, y=y))
        for row in range(3):
            for col in range(5):
                _face_card(
                    self.root, f"ufc_k{row}_{col}", 0.032, 0.026, KEY,
                    x=-0.11 + col * 0.036, z=-0.08 - row * 0.03, y=y,
                )
        self._register(
            "ufc_display",
            _face_card(self.root, "ufc_disp", 0.24, 0.075, (0.03, 0.04, 0.03, 1.0), x=0.13, z=-0.065, y=y),
        )
        self._register("mfd_l", self._tex_face("mfd_l", self._mfd_l.tex, 0.27, 0.30, x=-0.30, z=-0.14, y=y))
        self._register("mfd_c", self._tex_face("mfd_c", self._mfd_c.tex, 0.34, 0.34, x=0.0, z=-0.15, y=y))
        self._register("mfd_r", self._tex_face("mfd_r", self._mfd_r.tex, 0.27, 0.30, x=0.30, z=-0.14, y=y))
        self._register("aux_l", self._tex_face("aux_l", self._aux_l.tex, 0.11, 0.055, x=-0.33, z=0.03, y=y))
        self._register("aux_r", self._tex_face("aux_r", self._aux_r.tex, 0.11, 0.055, x=0.33, z=0.03, y=y))
        self._register("panel_base", _face_card(self.root, "panel_base", 0.92, 0.28, PANEL, z=-0.19, y=y - 0.01))

    def _tex_face(self, name: str, texture: Texture, w: float, h: float, **kwargs) -> NodePath:
        np_ = _face_card(self.root, name, w, h, (1, 1, 1, 1), **kwargs)
        np_.set_texture(texture)
        return np_

    def set_active(self, active: bool) -> None:
        self._active = bool(active)
        if self._active:
            self.root.show()
            self._minimap_overlay.show()
            self._minimap_caption.show()
        else:
            self.root.hide()
            self._minimap_overlay.hide()
            self._minimap_caption.hide()

    @property
    def active(self) -> bool:
        return self._active

    def update(self, state: AircraftState, info: Mapping[str, Any] | None = None) -> None:
        if not self._active:
            return
        info = info or {}
        alt_ft = state.alt_msl_m * M_TO_FT
        _draw_pfd(self._mfd_l, state.roll_deg, state.pitch_deg)
        _draw_radar(self._mfd_c, state.heading_deg)
        _draw_stores(self._mfd_r)
        gs_kts = state.tas_mps * 1.94384 if state.tas_mps > 0 else state.ias_kts
        _draw_minimap(self._minimap, state.heading_deg)
        for aux in (self._aux_l, self._aux_r):
            aux.rgba[:] = (10, 12, 14, 255)
            _fill_rect(aux, 4, 4, aux.width - 4, aux.height - 4, (18, 20, 24))
        _fill_rect(self._aux_l, 10, 10, 118, 22, GREEN)
        _fill_rect(self._aux_r, 10, 10, 118, 22, GREEN_DIM)
        for tex in (self._mfd_l, self._mfd_c, self._mfd_r, self._minimap, self._aux_l, self._aux_r):
            tex.push()
        self._pfd_text.set_text(f"IAS {state.ias_kts:4.0f}\nALT {alt_ft:5.0f}")
        ab = bool(info.get("afterburner", False)) or state.throttle_pos > 1.0
        fuel = max(0.0, min(1.0, 0.85 - state.alt_msl_m / 15000.0))
        self._stores_text.set_text(
            f"FUEL {fuel * 100:4.0f}%\n"
            f"THR {state.throttle_pos * 100:4.0f}" + ("  AB\n" if ab else "\n") +
            f"GEAR {'DN' if state.gear_pos > 0.5 else 'UP'}\n"
            f"BRK {state.speedbrake * 100:3.0f}%\n"
            "CHAFF 30  FLARE 15"
        )
        self._ufc_text.set_text(
            f"COMM1 ALT {int(round(alt_ft)):5d}\n"
            f"HDG {int(round(state.heading_deg)) % 360:03d}  GS {gs_kts:3.0f}\n"
            f"{'A/B ON ' if ab else 'A/B OFF'}  G {state.g_load:3.1f}"
        )
        self._minimap_caption.node().set_text(
            f"TRK {int(round(state.heading_deg)) % 360:03d}  GS {gs_kts:3.0f}kt"
        )


def save_screenshot(base: Any, directory: str = "screenshots") -> str | None:
    """Save a PNG under ``directory``; returns the path or ``None`` on failure."""
    from pathlib import Path
    import time

    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"cockpit_{int(time.time())}.png"
    for _ in range(6):
        base.graphicsEngine.render_frame()
    ok = base.win.save_screenshot(Filename.from_os_specific(str(path)))
    return str(path) if ok else None