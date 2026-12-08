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

# Pilot-camera space: larger Y = farther from the eye (cards use billboard +Y as depth).
Y_MFD = 0.488
Y_LABEL = 0.486
Y_HUD = 0.492
Y_GLARE = 0.500
Y_PANEL = 0.522
Y_STRUCTURE = 0.505

PANEL = (0.06, 0.06, 0.07, 1.0)
FRAME = (0.035, 0.036, 0.04, 1.0)
RAIL = (0.20, 0.21, 0.23, 1.0)
GLARE = (0.05, 0.05, 0.06, 1.0)
KEY = (0.14, 0.16, 0.18, 1.0)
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
    y: float = Y_MFD,
    alpha: bool = False,
    depth_offset: int = 0,
    draw_order: int = 22,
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
    if depth_offset:
        np_.set_depth_offset(depth_offset)
    np_.set_bin("fixed", draw_order)
    np_.set_depth_test(True)
    return np_


def _label3d(parent: NodePath, name: str, scale: float = 0.022) -> TextNode:
    tn = TextNode(name)
    tn.set_align(TextNode.ACenter)
    tn.set_text_color(0.12, 0.95, 0.3, 1.0)
    np_ = parent.attach_new_node(tn)
    np_.set_billboard_point_eye()
    np_.set_scale(scale)
    np_.set_light_off(1)
    np_.set_depth_offset(-2)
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


def _draw_pfd(tex: _RamTexture, roll_deg: float, pitch_deg: float, ias: float, alt_ft: float) -> None:
    _draw_mfd_bezel(tex)
    h, w = tex.height, tex.width
    cx, cy = w // 2, h // 2
    horizon = int(cy - pitch_deg * (h / 58.0))
    roll = math.radians(roll_deg)
    cos_r, sin_r = math.cos(roll), math.sin(roll)
    for dy in range(-cy + 8, h - cy - 8):
        y = cy + dy
        for dx in range(-cx + 8, w - cx - 8):
            x = cx + dx
            rx = int(dx * cos_r - dy * sin_r) + cx
            ry = int(dx * sin_r + dy * cos_r) + horizon
            if 8 <= rx < w - 8 and 8 <= ry < h - 8:
                tex.rgba[y, x, :3] = (28, 70, 130) if ry < horizon else (98, 74, 44)
                tex.rgba[y, x, 3] = 255
    _line(tex, 8, horizon, w - 8, horizon, GREEN)
    for step in range(-40, 50, 10):
        if step == 0:
            continue
        z = horizon - int(step * (h / 58.0))
        if 12 < z < h - 12:
            half = 18 if step % 20 == 0 else 10
            _line(tex, cx - half, z, cx + half, z, GREEN_DIM)
    # aircraft symbol
    _line(tex, cx - 16, cy, cx - 4, cy + 8, GREEN)
    _line(tex, cx - 4, cy + 8, cx + 4, cy + 8, GREEN)
    _line(tex, cx + 4, cy + 8, cx + 16, cy, GREEN)
    _line(tex, cx, cy + 8, cx, cy - 14, GREEN)
    # speed / altitude tapes
    _fill_rect(tex, 10, 10, 42, h - 10, (10, 12, 14))
    _fill_rect(tex, w - 42, 10, w - 10, h - 10, (10, 12, 14))
    for i, ch in enumerate(f"{ias:3.0f}"):
        _fill_rect(tex, 14 + i * 7, 14, 19 + i * 7, 26, GREEN)
    s_alt = f"{alt_ft:5.0f}"
    for i, _ in enumerate(s_alt):
        _fill_rect(tex, w - 40 + i * 6, 14, w - 35 + i * 6, 26, GREEN_DIM)


def _draw_radar(tex: _RamTexture, heading_deg: float) -> None:
    _draw_mfd_bezel(tex)
    h, w = tex.height, tex.width
    cx, cy = w // 2, h // 2 + 2
    radius = min(cx, cy) - 24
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
    w, h = tex.width, tex.height
    cx, cy = w // 2, h // 2 + 8
    # F-22 planform (wide fuselage, swept wings, twin canted tails)
    pts = [
        (cx, cy + 66), (cx + 10, cy + 48), (cx + 22, cy + 18), (cx + 62, cy - 4),
        (cx + 78, cy - 22), (cx + 48, cy - 40), (cx + 22, cy - 52), (cx, cy - 62),
        (cx - 22, cy - 52), (cx - 48, cy - 40), (cx - 78, cy - 22), (cx - 62, cy - 4),
        (cx - 22, cy + 18), (cx - 10, cy + 48),
    ]
    for i in range(len(pts)):
        _line(tex, pts[i][0], pts[i][1], pts[(i + 1) % len(pts)][0], pts[(i + 1) % len(pts)][1], GREEN_DIM)
    _line(tex, cx - 14, cy - 48, cx - 6, cy - 66, GREEN_DIM)
    _line(tex, cx + 14, cy - 48, cx + 6, cy - 66, GREEN_DIM)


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
        "bow_top", "bow_side_l", "bow_side_r", "rail_l", "rail_r",
        "hud_glass", "hud_frame", "glareshield", "ufc_keys", "ufc_display",
        "mfd_l", "mfd_c", "mfd_r", "panel_base", "minimap_overlay",
    )

    def __init__(self, base: Any, camera: NodePath) -> None:
        self.base = base
        self.parts: dict[str, NodePath] = {}
        self.root = camera.attach_new_node("cockpit_interior")
        self.root.set_bin("fixed", 40)
        self.root.set_color_scale_off(1)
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
        self._ufc_text = _label3d(self.root, "ufc_disp_text", scale=0.015)
        self._ufc_text_np = NodePath.any_path(self._ufc_text)
        self._pos_labels()
        self.root.hide()

    def _register(self, name: str, np_: NodePath) -> NodePath:
        self.parts[name] = np_
        return np_

    def _pos_labels(self) -> None:
        self._pfd_text_np.set_pos(-0.29, Y_LABEL, -0.02)
        self._stores_text_np.set_pos(0.20, Y_LABEL, -0.04)
        self._ufc_text_np.set_pos(-0.16, Y_LABEL, 0.028)

    def _build_overlay_minimap(self) -> None:
        cm = CardMaker("minimap_overlay")
        cm.set_frame(-0.5, 0.5, -0.5, 0.5)
        self._minimap_overlay = self.base.aspect2d.attach_new_node(cm.generate())
        self._minimap_overlay.set_texture(self._minimap.tex)
        self._minimap_overlay.set_pos(0.94, 0, 0.86)
        self._minimap_overlay.set_scale(0.11)
        self._minimap_caption = self.base.aspect2d.attach_new_node(TextNode("minimap_cap"))
        tn = self._minimap_caption.node()
        tn.set_align(TextNode.ACenter)
        tn.set_text_color(0.1, 0.85, 0.28, 1.0)
        tn.set_text("")
        self._minimap_caption.set_scale(0.03)
        self._minimap_caption.set_pos(0.94, 0, 0.74)
        self._register("minimap_overlay", self._minimap_overlay)
        self._minimap_overlay.hide()
        self._minimap_caption.hide()

    def _build_shell(self) -> None:
        self._register("bow_top", _face_card(
            self.root, "bow_top", 0.44, 0.010, FRAME, z=0.20, y=Y_STRUCTURE, draw_order=14,
        ))
        self._register("bow_side_l", _face_card(
            self.root, "bow_side_l", 0.028, 0.11, FRAME, x=-0.26, z=0.155, y=Y_STRUCTURE, draw_order=14,
        ))
        self._register("bow_side_r", _face_card(
            self.root, "bow_side_r", 0.028, 0.11, FRAME, x=0.26, z=0.155, y=Y_STRUCTURE, draw_order=14,
        ))
        self._register("rail_l", _face_card(
            self.root, "rail_l", 0.07, 0.32, RAIL, x=-0.39, z=-0.03, y=Y_MFD, draw_order=24,
        ))
        self._register("rail_r", _face_card(
            self.root, "rail_r", 0.07, 0.32, RAIL, x=0.39, z=-0.03, y=Y_MFD, draw_order=24,
        ))
        self._register("hud_glass", _face_card(
            self.root, "hud_glass", 0.28, 0.14, HUD_TINT, z=0.09, y=Y_HUD, alpha=True, draw_order=20,
        ))
        frame = self.root.attach_new_node("hud_frame")
        _face_card(frame, "hf_t", 0.30, 0.008, FRAME, z=0.16, y=Y_HUD, draw_order=20)
        _face_card(frame, "hf_b", 0.30, 0.008, FRAME, z=0.02, y=Y_HUD, draw_order=20)
        _face_card(frame, "hf_l", 0.008, 0.14, FRAME, x=-0.15, z=0.09, y=Y_HUD, draw_order=20)
        _face_card(frame, "hf_r", 0.008, 0.14, FRAME, x=0.15, z=0.09, y=Y_HUD, draw_order=20)
        self._register("hud_frame", frame)
        self._register("glareshield", _face_card(
            self.root, "glare", 0.36, 0.012, GLARE, z=0.028, y=Y_GLARE, draw_order=18,
        ))
        ufc = self.root.attach_new_node("ufc_keys")
        for row in range(3):
            for col in range(5):
                _face_card(
                    ufc, f"ufc_k{row}_{col}", 0.028, 0.022, KEY,
                    x=-0.30 + col * 0.031, z=0.026 - row * 0.025, y=Y_MFD,
                    depth_offset=-3, draw_order=30,
                )
        self._register("ufc_keys", ufc)
        self._register("ufc_display", _face_card(
            self.root, "ufc_disp", 0.20, 0.055, (0.03, 0.04, 0.03, 1.0),
            x=-0.16, z=0.028, y=Y_MFD, depth_offset=-3, draw_order=30,
        ))
        self._register("mfd_l", self._tex_face(
            "mfd_l", self._mfd_l.tex, 0.28, 0.30, x=-0.30, z=-0.038, y=Y_MFD,
            depth_offset=-4, draw_order=32,
        ))
        self._register("mfd_c", self._tex_face(
            "mfd_c", self._mfd_c.tex, 0.34, 0.32, x=0.0, z=-0.042, y=Y_MFD,
            depth_offset=-4, draw_order=32,
        ))
        self._register("mfd_r", self._tex_face(
            "mfd_r", self._mfd_r.tex, 0.28, 0.30, x=0.30, z=-0.038, y=Y_MFD,
            depth_offset=-4, draw_order=32,
        ))
        self._tex_face("aux_l", self._aux_l.tex, 0.11, 0.05, x=-0.33, z=0.05, y=Y_STRUCTURE, draw_order=18)
        self._tex_face("aux_r", self._aux_r.tex, 0.11, 0.05, x=0.33, z=0.05, y=Y_STRUCTURE, draw_order=18)
        panel = _face_card(
            self.root, "panel_base", 0.96, 0.14, PANEL, z=-0.19, y=Y_PANEL, draw_order=6,
            depth_offset=2,
        )
        panel.set_depth_write(False)
        panel.set_depth_test(False)
        self._register("panel_base", panel)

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
        _draw_pfd(self._mfd_l, state.roll_deg, state.pitch_deg, state.ias_kts, alt_ft)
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