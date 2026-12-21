"""Screen-space F-22 cockpit overlay (canopy frame, combiner, glareshield, UFC, three MFDs).

Everything is drawn in ``aspect2d`` (no 3D panels in ``render``), so there is no depth
fighting, no FOV clipping and no lighting/exposure washout. :func:`compute_layout` is a
pure function of the window aspect ratio; the overlay is built from it and rebuilt
whenever the window aspect changes. Coordinates are ``aspect2d`` units: x in
``[-aspect, aspect]``, z in ``[-1, 1]`` (z = -1 is the bottom of the window).

Layout (16:9): everything opaque lives below ``open_z`` (~61 % of the window stays open),
the HUD combiner is a near-transparent glass above the glareshield, the UFC sits under it,
and the three MFDs fill the bottom band.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from direct.showbase.DirectObject import DirectObject
from panda3d.core import (
    Geom, GeomNode, GeomTriangles, GeomVertexData, GeomVertexFormat, GeomVertexWriter,
    LineSegs, NodePath, TextNode, TransparencyAttrib,
)

from .hud import format_crash_reason
from .types import AircraftState

M_TO_FT = 3.280839895

# Palette
FRAME = (0.13, 0.14, 0.16, 1.0)
FRAME_EDGE = (0.30, 0.32, 0.36, 1.0)
PANEL = (0.05, 0.06, 0.08, 1.0)
BEZEL = (0.09, 0.10, 0.13, 1.0)
SCREEN = (0.01, 0.02, 0.04, 1.0)
SKY = (0.13, 0.38, 0.72, 1.0)
GROUND = (0.42, 0.27, 0.12, 1.0)
CYAN = (0.35, 0.85, 1.0, 1.0)
GREENT = (0.2, 1.0, 0.35, 1.0)
AMBER = (1.0, 0.75, 0.15, 1.0)
RED = (1.0, 0.25, 0.2, 1.0)
WHITE = (0.92, 0.95, 1.0, 1.0)
DIM = (0.45, 0.6, 0.7, 1.0)
GLASS_TINT = (0.35, 0.95, 0.55, 0.055)
GLASS_SHEEN = (0.55, 1.0, 0.7, 0.10)
GLASS_EDGE = (0.65, 1.0, 0.78, 0.65)
METAL_DARK = (0.04, 0.045, 0.055, 1.0)
METAL_MID = (0.10, 0.11, 0.13, 1.0)
METAL_LIGHT = (0.24, 0.26, 0.30, 1.0)
SEAM = (0.015, 0.018, 0.022, 1.0)

# Nominal (k = 1) layout, aspect2d units.
OPEN_Z = -0.22            # everything opaque is below this (top ~61 % stays open)
SILL_Z = (-0.36, OPEN_Z)
DASH_TOP_Z = -0.36
COMBINER_HALF_W = 0.46
COMBINER_Z = (OPEN_Z, 0.56)
UFC_HALF_W = 0.34
UFC_Z = (-0.58, -0.38)
MFD_SIDE = (-1.26, -0.60, -0.97, -0.44)      # left MFD l, r, b, t (right is mirrored)
MFD_CENTER = (-0.33, 0.33, -0.99, -0.60)
ANNUN_Z = (-0.425, -0.375)                   # caution / advisory strips on the dash top edge
ANNUN_X = (-1.26, -0.60)                     # left strip (right is mirrored)
AOA_X = (-COMBINER_HALF_W - 0.075, -COMBINER_HALF_W - 0.035)
AOA_Z = (-0.19, 0.03)
BEZEL_M = 0.03                               # bezel thickness around each MFD screen
HUD_SCALE = 0.46
BOW_THICKNESS = 0.07
RAIL_TOP_W = 0.05
RAIL_BOTTOM_W = 0.15
MIN_FULL_ASPECT = 1.35    # narrower windows shrink the whole dash uniformly

SIDE_W, SIDE_H = 0.54, 0.47               # side MFD screen area (inside the bezel)
CENTER_W, CENTER_H = 0.52, 0.36
SIDE_OUT = (MFD_SIDE[1] - MFD_SIDE[0], MFD_SIDE[3] - MFD_SIDE[2])   # bezel outer size
CENTER_OUT = (MFD_CENTER[1] - MFD_CENTER[0], MFD_CENTER[3] - MFD_CENTER[2])
UFC_W, UFC_H = 2 * UFC_HALF_W, UFC_Z[1] - UFC_Z[0]


@dataclass(frozen=True)
class Rect:
    l: float
    r: float
    b: float
    t: float

    @property
    def w(self) -> float:
        return self.r - self.l

    @property
    def h(self) -> float:
        return self.t - self.b

    @property
    def cx(self) -> float:
        return 0.5 * (self.l + self.r)

    @property
    def cz(self) -> float:
        return 0.5 * (self.b + self.t)

    def overlaps(self, o: "Rect", eps: float = 1e-9) -> bool:
        return self.l < o.r - eps and o.l < self.r - eps and self.b < o.t - eps and o.b < self.t - eps

    def inside(self, o: "Rect", eps: float = 1e-6) -> bool:
        return self.l >= o.l - eps and self.r <= o.r + eps and self.b >= o.b - eps and self.t <= o.t + eps


@dataclass(frozen=True)
class CockpitLayout:
    aspect: float
    k: float
    screen: Rect
    open_z: float
    combiner: Rect
    glareshield: Rect
    ufc: Rect
    mfd_left: Rect
    mfd_center: Rect
    mfd_right: Rect
    dash_panel: Rect
    top_bow: Rect
    rail_left: Rect         # bounding boxes of the side rails
    rail_right: Rect
    minimap: Rect           # reserved corner for a minimap / network overlay
    annun_left: Rect        # caution / advisory lamp strips above the side MFDs
    annun_right: Rect
    aoa_indexer: Rect       # small AoA indexer beside the combiner
    hud_scale: float
    hud_z: float

    def opaque_panels(self) -> dict[str, Rect]:
        return {"glareshield": self.glareshield, "ufc": self.ufc, "mfd_left": self.mfd_left,
                "mfd_center": self.mfd_center, "mfd_right": self.mfd_right}


def compute_layout(aspect: float) -> CockpitLayout:
    """Cockpit rectangles for a window of the given width/height ratio."""
    a = max(0.3, float(aspect))
    k = min(1.0, a / MIN_FULL_ASPECT)

    def tz(z: float) -> float:       # shrink toward the bottom edge
        return -1.0 + (z + 1.0) * k

    def rect(l: float, r: float, b: float, t: float) -> Rect:
        return Rect(l * k, r * k, tz(b), tz(t))

    sill_half = min(0.72, 0.72)
    screen = Rect(-a, a, -1.0, 1.0)
    l_, r_, b_, t_ = MFD_SIDE
    return CockpitLayout(
        aspect=a, k=k, screen=screen, open_z=tz(OPEN_Z),
        combiner=rect(-COMBINER_HALF_W, COMBINER_HALF_W, *COMBINER_Z),
        glareshield=rect(-sill_half, sill_half, *SILL_Z),
        ufc=rect(-UFC_HALF_W, UFC_HALF_W, *UFC_Z),
        mfd_left=rect(l_, r_, b_, t_),
        mfd_center=rect(*MFD_CENTER),
        mfd_right=rect(-r_, -l_, b_, t_),
        dash_panel=Rect(-a, a, -1.0, tz(DASH_TOP_Z)),
        top_bow=Rect(-a, a, 1.0 - BOW_THICKNESS, 1.0),
        rail_left=Rect(-a, -a + RAIL_BOTTOM_W, tz(OPEN_Z), 1.0),
        rail_right=Rect(a - RAIL_BOTTOM_W, a, tz(OPEN_Z), 1.0),
        minimap=Rect(a - 0.55, a - 0.15, 0.55, 0.88),
        annun_left=rect(ANNUN_X[0], ANNUN_X[1], *ANNUN_Z),
        annun_right=rect(-ANNUN_X[1], -ANNUN_X[0], *ANNUN_Z),
        aoa_indexer=rect(AOA_X[0], AOA_X[1], *AOA_Z),
        hud_scale=HUD_SCALE * k,
        hud_z=tz(0.0),
    )


# ------------------------------------------------------------------ geometry helpers
def clip_half_plane(poly: Sequence[tuple[float, float]], c: tuple[float, float],
                    n: tuple[float, float]) -> list[tuple[float, float]]:
    """Keep the part of convex ``poly`` where ``(p - c) . n >= 0`` (Sutherland-Hodgman)."""
    out: list[tuple[float, float]] = []
    for i, p in enumerate(poly):
        q = poly[(i + 1) % len(poly)]
        dp = (p[0] - c[0]) * n[0] + (p[1] - c[1]) * n[1]
        dq = (q[0] - c[0]) * n[0] + (q[1] - c[1]) * n[1]
        if dp >= 0:
            out.append(p)
        if (dp >= 0) != (dq >= 0):
            t = dp / (dp - dq)
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return out


def horizon_polygons(pitch_deg: float, roll_deg: float, half_w: float, half_h: float, ppd: float):
    """Sky and ground polygons of an attitude ball clipped to a box centred on the origin.

    Positive roll = right wing down, so the world rotates counter-clockwise on screen.
    """
    box = [(-half_w, -half_h), (half_w, -half_h), (half_w, half_h), (-half_w, half_h)]
    r = math.radians(roll_deg)
    sr, cr = math.sin(r), math.cos(r)
    off = -pitch_deg * ppd
    c = (-off * sr, off * cr)
    n = (-sr, cr)
    sky = clip_half_plane(box, c, n)
    ground = clip_half_plane(box, c, (-n[0], -n[1]))
    return sky, ground


def _poly(parent: NodePath, pts: Sequence[tuple[float, float]], color, name: str = "poly") -> NodePath | None:
    if len(pts) < 3:
        return None
    vdata = GeomVertexData(name, GeomVertexFormat.get_v3c4(), Geom.UH_static)
    vdata.set_num_rows(len(pts))
    vw = GeomVertexWriter(vdata, "vertex")
    cw = GeomVertexWriter(vdata, "color")
    for x, z in pts:
        vw.add_data3(x, 0.0, z)
        cw.add_data4(*color)
    tris = GeomTriangles(Geom.UH_static)
    for i in range(1, len(pts) - 1):
        tris.add_vertices(0, i, i + 1)
    geom = Geom(vdata)
    geom.add_primitive(tris)
    node = GeomNode(name)
    node.add_geom(geom)
    np_ = parent.attach_new_node(node)
    if color[3] < 1.0:
        np_.set_transparency(TransparencyAttrib.M_alpha)
    return np_


def _poly_c(parent: NodePath, pts: Sequence[tuple[float, float]], colors: Sequence[tuple], name: str = "gpoly"):
    """Convex polygon with a colour per vertex (cheap gradients)."""
    if len(pts) < 3:
        return None
    vdata = GeomVertexData(name, GeomVertexFormat.get_v3c4(), Geom.UH_static)
    vdata.set_num_rows(len(pts))
    vw = GeomVertexWriter(vdata, "vertex")
    cw = GeomVertexWriter(vdata, "color")
    for (x, z), col in zip(pts, colors):
        vw.add_data3(x, 0.0, z)
        cw.add_data4(*col)
    tris = GeomTriangles(Geom.UH_static)
    for i in range(1, len(pts) - 1):
        tris.add_vertices(0, i, i + 1)
    geom = Geom(vdata)
    geom.add_primitive(tris)
    node = GeomNode(name)
    node.add_geom(geom)
    np_ = parent.attach_new_node(node)
    if any(c[3] < 1.0 for c in colors):
        np_.set_transparency(TransparencyAttrib.M_alpha)
    return np_


def _vgrad(parent: NodePath, r: Rect, top, bottom, name: str = "vgrad"):
    return _poly_c(parent, [(r.l, r.b), (r.r, r.b), (r.r, r.t), (r.l, r.t)], [bottom, bottom, top, top], name)


def _fill(parent: NodePath, r: Rect, color, name: str = "fill") -> NodePath | None:
    return _poly(parent, [(r.l, r.b), (r.r, r.b), (r.r, r.t), (r.l, r.t)], color, name)


def _lines(parent: NodePath, polylines: Sequence[Sequence[tuple[float, float]]], color,
           thickness: float = 1.5, name: str = "lines") -> NodePath:
    segs = LineSegs(name)
    segs.set_thickness(thickness)
    segs.set_color(*color)
    for pl in polylines:
        if len(pl) < 2:
            continue
        segs.move_to(pl[0][0], 0, pl[0][1])
        for x, z in pl[1:]:
            segs.draw_to(x, 0, z)
    return parent.attach_new_node(segs.create())


def _rect_outline(r: Rect) -> list[tuple[float, float]]:
    return [(r.l, r.b), (r.r, r.b), (r.r, r.t), (r.l, r.t), (r.l, r.b)]


def _circle(cx: float, cz: float, rad: float, n: int = 48) -> list[tuple[float, float]]:
    return [(cx + rad * math.cos(2 * math.pi * i / n), cz + rad * math.sin(2 * math.pi * i / n))
            for i in range(n + 1)]


class _Text:
    """A cached TextNode (``set`` only touches the node when the string changes)."""

    def __init__(self, parent: NodePath, pos: tuple[float, float], scale: float, color=WHITE,
                 align=TextNode.ACenter, text: str = "") -> None:
        self.node = TextNode("cockpit_text")
        self.node.set_align(align)
        self.node.set_text_color(*color)
        self.node.set_text(text)
        self.path = parent.attach_new_node(self.node)
        self.path.set_scale(scale)
        self.path.set_pos(pos[0], 0, pos[1])
        self._text = text
        self._color = tuple(color)

    def set(self, text: str, color=None) -> None:
        if text != self._text:
            self._text = text
            self.node.set_text(text)
        if color is not None and tuple(color) != self._color:
            self._color = tuple(color)
            self.node.set_text_color(*color)

    def move(self, x: float, z: float) -> None:
        self.path.set_pos(x, 0, z)


class CockpitOverlay(DirectObject):
    """Screen-space cockpit; visible only while :meth:`set_active` is ``True``."""

    def __init__(self, base: Any, hud: Any = None) -> None:
        super().__init__()
        self.base = base
        self.hud = hud
        self.active = False
        self.root: NodePath = base.aspect2d.attach_new_node("cockpit_overlay", -10)
        self.root.hide()
        self.content: NodePath | None = None
        self.panels: dict[str, NodePath] = {}
        self.layout: CockpitLayout = compute_layout(1.0)
        self._last: tuple[AircraftState, Mapping[str, Any]] | None = None
        self.build(self._window_aspect())
        self.accept("aspectRatioChanged", self._on_aspect)

    # ---------------------------------------------------------------- lifecycle
    def _window_aspect(self) -> float:
        try:
            return float(self.base.get_aspect_ratio())
        except Exception:  # noqa: BLE001
            return 16.0 / 9.0

    def _on_aspect(self) -> None:
        self.build(self._window_aspect())

    def set_active(self, active: bool) -> None:
        """Show/hide the overlay and re-fit the HUD into (or out of) the combiner."""
        self.active = bool(active)
        if self.active:
            self.root.show()
        else:
            self.root.hide()
        self._fit_hud()
        if self.active and self._last is not None:
            self.update(*self._last)

    def _fit_hud(self) -> None:
        if self.hud is None:
            return
        if self.active:
            self.hud.set_cockpit_layout(self.layout.hud_scale, self.layout.hud_z)
        else:
            self.hud.set_cockpit_layout(None)

    def destroy(self) -> None:
        self.ignore_all()
        self.root.remove_node()

    # --------------------------------------------------------------------- build
    def build(self, aspect: float) -> None:
        """(Re)build all geometry for ``aspect``."""
        if self.content is not None:
            self.content.remove_node()
        L = self.layout = compute_layout(aspect)
        self.content = self.root.attach_new_node("content")
        self.panels = {}
        c = self.content

        self._build_frame(c, L)
        self._build_combiner(c, L)
        self._build_glareshield(c, L)
        self._build_ufc(c, L)
        self._build_pfd(c, L)
        self._build_tac(c, L)
        self._build_status(c, L)
        self._fit_hud()
        if self.active and self._last is not None:
            self.update(*self._last)

    def _bezel(self, p: NodePath, outer: Rect, screen: Rect) -> None:
        """Dark metallic beveled bezel with OSB keys on the perimeter."""
        _vgrad(p, outer, (0.17, 0.18, 0.21, 1.0), (0.05, 0.055, 0.07, 1.0), "bezel")
        _lines(p, [[(outer.l, outer.b), (outer.l, outer.t), (outer.r, outer.t)]], (0.50, 0.54, 0.60, 1.0), 1.4,
               "bevel_light")
        _lines(p, [[(outer.l, outer.b), (outer.r, outer.b), (outer.r, outer.t)]], SEAM, 1.6, "bevel_dark")
        rec = Rect(screen.l - 0.006, screen.r + 0.006, screen.b - 0.006, screen.t + 0.006)
        _fill(p, rec, METAL_DARK, "recess")
        _lines(p, [[(rec.l, rec.b), (rec.r, rec.b), (rec.r, rec.t)]], (0.3, 0.33, 0.38, 1.0), 1.0, "recess_light")
        _fill(p, screen, SCREEN, "screen")
        keys: list[Rect] = []
        n = 5
        mx_l, mx_r = screen.l - outer.l, outer.r - screen.r
        mz_b, mz_t = screen.b - outer.b, outer.t - screen.t
        for i in range(n):
            f = (i + 0.5) / n
            x = screen.l + f * screen.w
            z = screen.b + f * screen.h
            kw, kh = screen.w / n * 0.5, screen.h / n * 0.5
            for mz, top in ((mz_t, True), (mz_b, False)):
                th = mz * 0.55
                if th >= 0.006:
                    zc = outer.t - mz * 0.5 if top else outer.b + mz * 0.5
                    keys.append(Rect(x - kw / 2, x + kw / 2, zc - th / 2, zc + th / 2))
            for mx, left in ((mx_l, True), (mx_r, False)):
                tw = mx * 0.55
                if tw >= 0.006:
                    xc = outer.l + mx * 0.5 if left else outer.r - mx * 0.5
                    keys.append(Rect(xc - tw / 2, xc + tw / 2, z - kh / 2, z + kh / 2))
        for kr in keys:
            _vgrad(p, kr, (0.34, 0.36, 0.41, 1.0), (0.10, 0.11, 0.13, 1.0), "osb")
        _lines(p, [_rect_outline(kr) for kr in keys], (0.02, 0.02, 0.03, 1.0), 1.0, "osb_outline")

    def _panel_root(self, name: str, parent: NodePath, r: Rect) -> NodePath:
        np_ = parent.attach_new_node(name)
        np_.set_pos(r.cx, 0, r.cz)
        np_.set_scale(self.layout.k)
        self.panels[name] = np_
        return np_

    def _build_frame(self, c: NodePath, L: CockpitLayout) -> None:
        f = c.attach_new_node("canopy_frame")
        a, k = L.aspect, L.k
        dp = L.dash_panel
        # --- dashboard: layered vertical shading, coaming lip, panel seams
        _vgrad(f, dp, (0.085, 0.095, 0.115, 1.0), (0.025, 0.03, 0.04, 1.0), "dash_panel")
        lip = Rect(dp.l, dp.r, dp.t - 0.022 * k, dp.t)
        _vgrad(f, lip, (0.20, 0.22, 0.26, 1.0), (0.09, 0.10, 0.12, 1.0), "coaming_lip")
        _lines(f, [[(dp.l, dp.t), (dp.r, dp.t)]], (0.55, 0.60, 0.68, 1.0), 1.6, "coaming_highlight")
        zl = dp.t - 0.024 * k
        _lines(f, [[(dp.l, zl), (dp.r, zl)]], SEAM, 2.0, "coaming_shadow")
        g = 0.014 * k
        seams = [[(L.mfd_left.r + g, dp.b), (L.mfd_left.r + g, zl)],
                 [(L.mfd_center.l - g, dp.b), (L.mfd_center.l - g, zl)],
                 [(L.mfd_center.r + g, dp.b), (L.mfd_center.r + g, zl)],
                 [(L.mfd_right.l - g, dp.b), (L.mfd_right.l - g, zl)],
                 [(dp.l, L.mfd_left.b - g), (L.mfd_left.l - g, L.mfd_left.b - g), (L.mfd_left.l - g, zl)],
                 [(dp.r, L.mfd_right.b - g), (L.mfd_right.r + g, L.mfd_right.b - g), (L.mfd_right.r + g, zl)]]
        _lines(f, seams, SEAM, 1.2, "panel_seams")
        # --- canopy top bow: thin in the middle, swelling toward the corners
        n = 24
        xs = [-a + 2 * a * i / n for i in range(n + 1)]
        top = [(x, 1.0) for x in xs]
        bot = [(x, 1.0 - BOW_THICKNESS * (0.55 + 0.45 * (x / a) ** 2)) for x in xs]
        _poly_c(f, top + bot[::-1], [(0.20, 0.21, 0.24, 1.0)] * len(top) + [(0.09, 0.10, 0.12, 1.0)] * len(bot),
                "bow")
        _lines(f, [bot], FRAME_EDGE, 1.4, "bow_edge")
        # --- side rails: tapered with a slightly bowed (outward) inner edge
        z0, z1 = L.open_z, 1.0
        m = 14
        for s_ in (-1, 1):
            outer = s_ * a
            inner = []
            for i in range(m + 1):
                t = i / m
                w = RAIL_BOTTOM_W + (RAIL_TOP_W - RAIL_BOTTOM_W) * (t ** 0.8) - 0.012 * math.sin(math.pi * t)
                inner.append((s_ * (a - w), z0 + (z1 - z0) * t))
            rail = [(outer, z0)] + inner + [(outer, z1)]
            cols = [(0.05, 0.055, 0.065, 1.0)] + [(0.16, 0.17, 0.2, 1.0)] * (m + 1) + [(0.05, 0.055, 0.065, 1.0)]
            _poly_c(f, rail, cols, "rail")
            _lines(f, [inner], FRAME_EDGE, 1.4, "rail_edge")
            _lines(f, [[(x + s_ * 0.008, z) for x, z in inner]], (0.04, 0.045, 0.055, 1.0), 1.2, "rail_shadow")
            sill_x = s_ * L.glareshield.r
            _poly_c(f, [(outer, z0), (inner[0][0], z0), (sill_x, L.glareshield.b), (outer, L.glareshield.b)],
                    [(0.09, 0.10, 0.12, 1.0), (0.14, 0.15, 0.18, 1.0), (0.06, 0.065, 0.08, 1.0),
                     (0.04, 0.045, 0.055, 1.0)], "shoulder")
        self._build_annunciators(f, L)

    def _build_annunciators(self, f: NodePath, L: CockpitLayout) -> None:
        """Compact caution / advisory strips on the dash edge and an AoA indexer beside the combiner."""
        lamps = (("MSTR CAUT", AMBER), ("FUEL", AMBER), ("HYD", DIM), ("ENG", DIM), ("OXY", DIM), ("GEAR", GREENT))
        for r in (L.annun_left, L.annun_right):
            _vgrad(f, r, METAL_LIGHT, METAL_DARK, "annun_housing")
            _lines(f, [_rect_outline(r)], FRAME_EDGE, 1.0, "annun_outline")
            cw = r.w / len(lamps)
            for i, (label, col) in enumerate(lamps):
                lamp = Rect(r.l + i * cw + cw * 0.08, r.l + (i + 1) * cw - cw * 0.08,
                            r.b + r.h * 0.18, r.t - r.h * 0.18)
                _fill(f, lamp, (col[0] * 0.28, col[1] * 0.28, col[2] * 0.28, 1.0), "lamp")
                _Text(f, (lamp.cx, lamp.cz - 0.006 * L.k), 0.015 * L.k, (col[0], col[1], col[2], 0.8), text=label)
        r = L.aoa_indexer
        _vgrad(f, r, METAL_LIGHT, METAL_DARK, "aoa_housing")
        _lines(f, [_rect_outline(r)], FRAME_EDGE, 1.0, "aoa_outline")
        cx, h = r.cx, r.h
        w2 = r.w * 0.32
        up = [(cx - w2, r.t - 0.22 * h), (cx, r.t - 0.08 * h), (cx + w2, r.t - 0.22 * h)]
        dn = [(cx - w2, r.b + 0.22 * h), (cx, r.b + 0.08 * h), (cx + w2, r.b + 0.22 * h)]
        _lines(f, [up], (0.55, 0.38, 0.1, 1.0), 2.0, "aoa_fast")
        _lines(f, [dn], (0.55, 0.15, 0.12, 1.0), 2.0, "aoa_slow")
        _lines(f, [_circle(cx, r.cz, w2 * 0.8, 20)], GREENT, 2.0, "aoa_ok")

    def _build_combiner(self, c: NodePath, L: CockpitLayout) -> None:
        r = L.combiner
        k = L.k
        g = c.attach_new_node("combiner")
        _fill(g, r, GLASS_TINT, "glass")
        _vgrad(g, r, (0.4, 1.0, 0.6, 0.0), (0.4, 1.0, 0.6, 0.07), "glass_gradient")
        sw = r.w * 0.16
        x0 = r.l + r.w * 0.18
        sheen = [(x0, r.b), (x0 + sw, r.b), (x0 + sw + r.h * 0.25, r.t), (x0 + r.h * 0.25, r.t)]
        sheen = [(min(max(x, r.l), r.r), z) for x, z in sheen]
        _poly_c(g, sheen, [(*GLASS_SHEEN[:3], 0.0), (*GLASS_SHEEN[:3], 0.07), (*GLASS_SHEEN[:3], 0.0),
                           (*GLASS_SHEEN[:3], 0.0)], "glass_sheen")
        _lines(g, [_rect_outline(r)], GLASS_EDGE, 1.2, "combiner_edge")
        _lines(g, [[(r.l + 0.004, r.t - 0.004), (r.r - 0.004, r.t - 0.004)]], (0.8, 1.0, 0.9, 0.35), 1.0,
               "combiner_top_glint")
        # heavy angled mounting struts at the base (outside the glass)
        sh = 0.095 * k
        for s_ in (-1, 1):
            xo = r.l if s_ < 0 else r.r
            pts = [(xo - s_ * 0.085 * k, r.b), (xo + s_ * 0.012 * k, r.b),
                   (xo + s_ * 0.004 * k, r.b + sh), (xo - s_ * 0.004 * k, r.b + sh)]
            _poly_c(g, pts, [METAL_DARK, METAL_MID, METAL_LIGHT, METAL_MID], "strut")
            _lines(g, [pts + [pts[0]]], FRAME_EDGE, 1.2, "strut_edge")
        _fill(g, Rect(r.l - 0.02 * k, r.r + 0.02 * k, r.b, r.b + 0.014 * k), METAL_DARK, "combiner_base")
        _lines(g, [[(r.l - 0.02 * k, r.b + 0.014 * k), (r.r + 0.02 * k, r.b + 0.014 * k)]], FRAME_EDGE, 1.2,
               "combiner_base_edge")
        self.panels["combiner"] = g

    def _build_glareshield(self, c: NodePath, L: CockpitLayout) -> None:
        r = L.glareshield
        g = c.attach_new_node("glareshield")
        top_in = r.w * 0.34
        poly = [(-r.r, r.b), (r.r, r.b), (top_in, r.t), (-top_in, r.t)]
        dark, light = (0.05, 0.055, 0.07, 1.0), (0.17, 0.18, 0.21, 1.0)
        _poly_c(g, poly, [dark, dark, light, light], "glare")
        _lines(g, [[(-top_in, r.t), (top_in, r.t)]], (0.60, 0.65, 0.72, 1.0), 1.6, "glare_lip")
        _lines(g, [[(-r.r, r.b), (-top_in, r.t)], [(r.r, r.b), (top_in, r.t)]], FRAME_EDGE, 1.2, "glare_sides")
        zm = r.b + 0.55 * r.h
        xm = r.r - (r.r - top_in) * 0.55
        _lines(g, [[(-xm, zm), (xm, zm)]], SEAM, 1.0, "glare_seam")
        _lines(g, [[(-r.r, r.b), (r.r, r.b)]], SEAM, 2.0, "glare_shadow")
        self.panels["glareshield"] = g

    # ------------------------------------------------------------------------ UFC
    def _build_ufc(self, c: NodePath, L: CockpitLayout) -> None:
        p = self._panel_root("ufc", c, L.ufc)
        half = Rect(-UFC_W / 2, UFC_W / 2, -UFC_H / 2, UFC_H / 2)
        _fill(p, half, BEZEL, "ufc_bezel")
        _lines(p, [_rect_outline(half)], FRAME_EDGE, 1.2)
        # keypad: 3 columns x 4 rows on the left
        bw, bh, gx, gz = 0.045, 0.036, 0.008, 0.007
        x0 = -UFC_W / 2 + 0.02
        z_top = UFC_H / 2 - 0.016
        for i, label in enumerate("123456789*0#"):
            col, row = i % 3, i // 3
            kx = x0 + col * (bw + gx)
            kz = z_top - row * (bh + gz)
            key = Rect(kx, kx + bw, kz - bh, kz)
            _fill(p, key, (0.16, 0.18, 0.22, 1.0), "key")
            _lines(p, [_rect_outline(key)], (0.35, 0.4, 0.45, 1.0), 1.0)
            _Text(p, (key.cx, key.cz - 0.008), 0.022, WHITE, text=label)
        kp_right = x0 + 3 * bw + 2 * gx
        disp = Rect(kp_right + 0.025, UFC_W / 2 - 0.02, -UFC_H / 2 + 0.02, UFC_H / 2 - 0.02)
        _fill(p, disp, SCREEN, "ufc_display")
        _lines(p, [_rect_outline(disp)], (0.25, 0.3, 0.35, 1.0), 1.2)
        self._ufc_texts = [
            _Text(p, (disp.l + 0.015, disp.t - 0.04), 0.032, GREENT, TextNode.ALeft),
            _Text(p, (disp.l + 0.015, disp.t - 0.085), 0.032, GREENT, TextNode.ALeft),
            _Text(p, (disp.l + 0.015, disp.t - 0.13), 0.026, AMBER, TextNode.ALeft),
        ]

    # ------------------------------------------------------------------ left: PFD
    def _build_pfd(self, c: NodePath, L: CockpitLayout) -> None:
        p = self._panel_root("mfd_left", c, L.mfd_left)
        half = Rect(-SIDE_W / 2, SIDE_W / 2, -SIDE_H / 2, SIDE_H / 2)
        screen = Rect(half.l + 0.012, half.r - 0.012, half.b + 0.012, half.t - 0.012)
        self._bezel(p, Rect(-SIDE_OUT[0] / 2, SIDE_OUT[0] / 2, -SIDE_OUT[1] / 2, SIDE_OUT[1] / 2), screen)
        _Text(p, (screen.l + 0.015, screen.t - 0.035), 0.028, CYAN, TextNode.ALeft, "PFD")
        self._att_half = (0.16, 0.14)
        self._att_c = (0.0, 0.03)
        self._att_root = p.attach_new_node("attitude")
        self._att_root.set_pos(*(self._att_c[0], 0, self._att_c[1]))
        self._att_dyn: NodePath | None = None
        self._att_key: tuple | None = None
        ah = Rect(-self._att_half[0], self._att_half[0], -self._att_half[1], self._att_half[1])
        self._att_frame = _lines(p, [[(x + self._att_c[0], z + self._att_c[1]) for x, z in _rect_outline(ah)]],
                                 DIM, 1.2)
        # fixed aircraft symbol
        cx, cz = self._att_c
        _lines(p, [[(cx - 0.07, cz), (cx - 0.025, cz), (cx - 0.012, cz - 0.015)],
                   [(cx + 0.07, cz), (cx + 0.025, cz), (cx + 0.012, cz - 0.015)],
                   [(cx - 0.004, cz), (cx + 0.004, cz)]], AMBER, 2.0)
        self._pfd = {
            "ias_l": _Text(p, (-0.209, 0.13), 0.022, DIM, text="KIAS"),
            "ias": _Text(p, (-0.209, 0.075), 0.04, GREENT),
            "alt_l": _Text(p, (0.209, 0.13), 0.022, DIM, text="ALT FT"),
            "alt": _Text(p, (0.209, 0.075), 0.034, GREENT),
            "vs": _Text(p, (0.209, 0.015), 0.026, WHITE),
            "vs_l": _Text(p, (0.209, 0.045), 0.02, DIM, text="V/S FPM"),
            "mach": _Text(p, (-0.209, 0.015), 0.026, WHITE),
            "row1": _Text(p, (0.0, -0.165), 0.026, WHITE),
            "row2": _Text(p, (0.0, -0.205), 0.026, WHITE),
        }

    def _update_pfd(self, s: AircraftState) -> None:
        pitch = max(-90.0, min(90.0, s.pitch_deg))
        key = (round(pitch * 4), round(s.roll_deg * 4))
        if key != self._att_key:
            self._att_key = key
            if self._att_dyn is not None:
                self._att_dyn.remove_node()
            self._att_dyn = self._att_root.attach_new_node("att_dyn")
            hw, hh = self._att_half
            ppd = 0.006
            sky, gnd = horizon_polygons(pitch, s.roll_deg, hw, hh, ppd)
            _poly(self._att_dyn, sky, SKY, "sky")
            _poly(self._att_dyn, gnd, GROUND, "ground")
            r = math.radians(s.roll_deg)
            sr, cr = math.sin(r), math.cos(r)
            lines = []
            for n in range(-30, 31, 10):
                half_len = 0.12 if n == 0 else 0.035
                off = (n - pitch) * ppd
                cx, cz = -off * sr, off * cr
                a = (cx - half_len * cr, cz - half_len * sr)
                b = (cx + half_len * cr, cz + half_len * sr)
                if all(abs(q[0]) <= hw and abs(q[1]) <= hh for q in (a, b)):
                    lines.append([a, b])
            _lines(self._att_dyn, lines, WHITE, 1.4)
        t = self._pfd
        t["ias"].set(f"{s.ias_kts:3.0f}")
        t["alt"].set(f"{s.alt_msl_m * M_TO_FT:5.0f}")
        vs = s.vs_fpm if math.isfinite(s.vs_fpm) and s.vs_fpm else s.vs_mps * 196.850394
        t["vs"].set(f"{vs:+5.0f}")
        t["mach"].set(f"M {s.mach:4.2f}")
        t["row1"].set(f"HDG {int(round(s.heading_deg % 360.0)) % 360:03d}  PCH {s.pitch_deg:+5.1f}")
        t["row2"].set(f"G {s.g_load:3.1f}  AOA {s.aoa_deg:4.1f}  RLL {s.roll_deg:+4.0f}")

    # ---------------------------------------------------------- centre: tactical
    def _build_tac(self, c: NodePath, L: CockpitLayout) -> None:
        p = self._panel_root("mfd_center", c, L.mfd_center)
        half = Rect(-CENTER_W / 2, CENTER_W / 2, -CENTER_H / 2, CENTER_H / 2)
        screen = Rect(half.l + 0.012, half.r - 0.012, half.b + 0.012, half.t - 0.012)
        self._bezel(p, Rect(-CENTER_OUT[0] / 2, CENTER_OUT[0] / 2, -CENTER_OUT[1] / 2, CENTER_OUT[1] / 2), screen)
        _Text(p, (screen.l + 0.015, screen.t - 0.03), 0.026, CYAN, TextNode.ALeft, "TAC  RDR")
        self._tac_c = (0.0, -0.005)
        self._tac_r = 0.125
        cx, cz = self._tac_c
        _lines(p, [_circle(cx, cz, self._tac_r * 0.5, 36)], (0.1, 0.35, 0.2, 1.0), 1.0)
        _lines(p, [_circle(cx, cz, self._tac_r, 48)], (0.15, 0.55, 0.3, 1.0), 1.4)
        # radar scan sector (+/-60 deg) edges and ownship symbol
        sec = []
        for sign in (-1, 1):
            a = math.radians(60 * sign)
            sec.append([(cx, cz), (cx + self._tac_r * math.sin(a), cz + self._tac_r * math.cos(a))])
        _lines(p, sec, (0.1, 0.45, 0.25, 1.0), 1.0)
        _lines(p, [[(cx, cz + 0.02), (cx - 0.012, cz - 0.012), (cx + 0.012, cz - 0.012), (cx, cz + 0.02)]], WHITE, 1.6)
        self._tac_root = p
        self._tac_dyn: NodePath | None = None
        self._tac_key: tuple | None = None
        self._tac_cards = {n: _Text(p, (0, 0), 0.026, AMBER, text=n) for n in "NESW"}
        self._tac_hdg = _Text(p, (screen.r - 0.015, screen.t - 0.03), 0.026, GREENT, TextNode.ARight)
        self._tac_rng = _Text(p, (screen.l + 0.015, screen.b + 0.02), 0.022, DIM, TextNode.ALeft, "RNG 40NM")
        self._tac_spd = _Text(p, (screen.r - 0.015, screen.b + 0.02), 0.022, DIM, TextNode.ARight)

    def _update_tac(self, s: AircraftState) -> None:
        hdg = s.heading_deg % 360.0
        cx, cz = self._tac_c
        rad = self._tac_r
        sweep = 60.0 * math.sin(s.sim_time_s * 2.2)
        key = (round(hdg * 2), round(sweep))
        if key != self._tac_key:
            self._tac_key = key
            if self._tac_dyn is not None:
                self._tac_dyn.remove_node()
            self._tac_dyn = self._tac_root.attach_new_node("tac_dyn")
            ticks = []
            for b in range(0, 360, 10):
                ang = math.radians(b - hdg)         # bearing relative to nose, clockwise
                inner = rad * (0.88 if b % 30 == 0 else 0.94)
                ticks.append([(cx + inner * math.sin(ang), cz + inner * math.cos(ang)),
                              (cx + rad * math.sin(ang), cz + rad * math.cos(ang))])
            _lines(self._tac_dyn, ticks, (0.3, 0.9, 0.5, 1.0), 1.2)
            sa = math.radians(sweep)
            _lines(self._tac_dyn, [[(cx, cz), (cx + rad * math.sin(sa), cz + rad * math.cos(sa))]],
                   (0.3, 1.0, 0.5, 1.0), 2.0)
            # heading bug at the top of the ring
            _lines(self._tac_dyn, [[(cx, cz + rad + 0.002), (cx - 0.008, cz + rad + 0.016),
                                    (cx + 0.008, cz + rad + 0.016), (cx, cz + rad + 0.002)]], WHITE, 1.4)
            for name, bearing in (("N", 0), ("E", 90), ("S", 180), ("W", 270)):
                ang = math.radians(bearing - hdg)
                rr = rad * 0.76
                self._tac_cards[name].move(cx + rr * math.sin(ang), cz + rr * math.cos(ang) - 0.009)
        self._tac_hdg.set(f"HDG {int(round(hdg)) % 360:03d}")
        self._tac_spd.set(f"GS {s.tas_mps * 1.943844:4.0f}KT")

    # ---------------------------------------------------------- right: status
    def _build_status(self, c: NodePath, L: CockpitLayout) -> None:
        p = self._panel_root("mfd_right", c, L.mfd_right)
        half = Rect(-SIDE_W / 2, SIDE_W / 2, -SIDE_H / 2, SIDE_H / 2)
        screen = Rect(half.l + 0.012, half.r - 0.012, half.b + 0.012, half.t - 0.012)
        self._bezel(p, Rect(-SIDE_OUT[0] / 2, SIDE_OUT[0] / 2, -SIDE_OUT[1] / 2, SIDE_OUT[1] / 2), screen)
        _Text(p, (screen.l + 0.015, screen.t - 0.035), 0.028, CYAN, TextNode.ALeft, "STATUS / STORES")
        lx, rx = screen.l + 0.02, screen.r - 0.02
        rows = (("THR", 0.135), ("GEAR", 0.093), ("SPDBRK", 0.051), ("BRAKES", 0.009), ("TRIM", -0.033),
                ("AUTO", -0.075))
        self._st: dict[str, _Text] = {}
        for label, z in rows:
            _Text(p, (lx, z - 0.01), 0.028, DIM, TextNode.ALeft, label)
            self._st[label] = _Text(p, (rx, z - 0.01), 0.028, WHITE, TextNode.ARight)
        # throttle bar
        self._thr_bar = Rect(-0.03, 0.13, 0.135 - 0.012, 0.135 + 0.012)
        _lines(p, [_rect_outline(self._thr_bar)], DIM, 1.0)
        self._thr_root = p.attach_new_node("thr_fill")
        self._thr_key: tuple | None = None
        _lines(p, [[(lx, -0.093), (rx, -0.093)]], (0.3, 0.4, 0.5, 1.0), 1.0)
        _Text(p, (lx, -0.128), 0.026, CYAN, TextNode.ALeft, "STORES")
        for i, line in enumerate(("6x AIM-120D   2x AIM-9X", "M61A2  480 RDS", "BAY DOORS  CLOSED")):
            _Text(p, (lx, -0.16 - i * 0.027), 0.024, WHITE if i < 2 else DIM, TextNode.ALeft, line)

    def _update_status(self, s: AircraftState, info: Mapping[str, Any]) -> None:
        st = self._st
        ab = bool(info.get("afterburner", False)) or s.throttle_pos > 1.0
        thr = max(0.0, min(1.0, s.throttle_pos))
        key = (round(thr * 50), ab)
        if key != self._thr_key:
            self._thr_key = key
            parent = self._thr_root.get_parent()
            self._thr_root.remove_node()
            self._thr_root = parent.attach_new_node("thr_fill")
            b = self._thr_bar
            fill = Rect(b.l + 0.003, b.l + 0.003 + (b.w - 0.006) * thr, b.b + 0.003, b.t - 0.003)
            _fill(self._thr_root, fill, RED if ab else GREENT, "thr")
        st["THR"].set(f"{thr * 100:3.0f}%" + (" AB" if ab else ""), AMBER if ab else WHITE)
        gear = s.gear_pos
        if gear > 0.95:
            st["GEAR"].set("DOWN", GREENT)
        elif gear < 0.05:
            st["GEAR"].set("UP", WHITE)
        else:
            st["GEAR"].set("TRANSIT", AMBER)
        st["SPDBRK"].set(f"{s.speedbrake * 100:3.0f}%", AMBER if s.speedbrake > 0.05 else WHITE)
        brakes = float(info.get("brakes", 0.0) or 0.0)
        st["BRAKES"].set("ON" if brakes > 0.05 else "OFF", AMBER if brakes > 0.05 else WHITE)
        st["TRIM"].set(f"{float(info.get('pitch_trim', 0.0) or 0.0):+.2f}")
        auto = str(info.get("autotrim", "") or "OFF")
        rh = str(info.get("rollhold", "") or "OFF")
        lim_off = bool(info.get("aoa_limit_off", False))
        st["AUTO"].set(f"A/T {auto} R/H {rh}" + (" LIM OFF" if lim_off else ""), AMBER if lim_off else WHITE)

    # ---------------------------------------------------------------------- update
    def update(self, state: AircraftState, info: Mapping[str, Any] | None = None) -> None:
        """Refresh every readout from live sim state (no-op while hidden)."""
        info = info or {}
        self._last = (state, info)
        if not self.active:
            return
        self._update_pfd(state)
        self._update_tac(state)
        self._update_status(state, info)
        u = self._ufc_texts
        hdg = int(round(state.heading_deg % 360.0)) % 360
        u[0].set(f"HDG {hdg:03d}  M {state.mach:4.2f}")
        u[1].set(f"ALT {state.alt_msl_m * M_TO_FT:6.0f} FT")
        flags = []
        if state.crashed:
            reason = str(info.get("crash_reason") or getattr(state, "crash_reason", "") or "")
            flags.append(f"CRASH:{format_crash_reason(reason)}")
        if info.get("paused"):
            flags.append("PAUSED")
        u[2].set(" ".join(flags) or f"IAS {state.ias_kts:3.0f}  G {state.g_load:3.1f}")
