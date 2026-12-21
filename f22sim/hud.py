"""Classic green fighter HUD drawn in ``aspect2d`` (resolution independent).

``info`` dict keys (all optional): ``fps``, ``model_name``, ``camera`` (mode string),
``location`` (string), ``brakes`` (0..1), ``paused`` (bool), ``afterburner`` (bool).
"""
from __future__ import annotations

import math
from typing import Any, Mapping

from panda3d.core import LineSegs, NodePath, TextNode

from .types import AircraftState

GREEN = (0.1, 1.0, 0.2, 1.0)
DIM_GREEN = (0.1, 0.8, 0.2, 0.8)
WARN = (1.0, 0.8, 0.1, 1.0)

M_TO_FT = 3.280839895
MPS_TO_FPM = 196.850394

PPD = 0.028                 # ladder scale: aspect2d units per degree
LADDER_SPAN_DEG = 17.0
COCKPIT_LADDER_SPAN_DEG = 10.0   # keeps a rolled ladder inside the combiner glass
LADDER_STEP_DEG = 5
HEADING_SPAN_DEG = 30.0
HEADING_PPD = 0.012         # heading-tape units per degree
TAPE_Z = 0.82
TEXT_SCALE = 0.045
REBUILD_EPS_DEG = 0.05


def wrap_heading(deg: float) -> float:
    """Wrap an angle to ``[0, 360)``."""
    return deg % 360.0


def heading_label(deg: int) -> str:
    """Three-digit heading label for a tape tick in tens of degrees (e.g. 90 -> '09')."""
    return f"{int(round(wrap_heading(deg) / 10.0)) % 36:02d}"


def format_crash_reason(reason: str) -> str:
    """Turn a machine crash reason into a short HUD label."""
    text = (reason or "").strip().replace("_", " ")
    return text.upper() if text else "UNKNOWN"


def flight_path_angle_deg(vs_mps: float, tas_mps: float) -> float:
    """Flight-path angle in degrees from vertical speed and true airspeed."""
    if tas_mps < 1.0:
        return 0.0
    return math.degrees(math.asin(max(-1.0, min(1.0, vs_mps / tas_mps))))


class Hud:
    """Heads-up display. Call :meth:`update` every frame."""

    def __init__(self, base: Any) -> None:
        self.base = base
        self.root: NodePath = base.aspect2d.attachNewNode("hud")
        self._text_cache: dict[int, str] = {}
        self._visible = True
        self._cockpit = False
        self._ladder_span = LADDER_SPAN_DEG

        self._build_static()
        self.ladder_root = self.root.attachNewNode("ladder_root")
        self._ladder_geom = self.ladder_root.attachNewNode("ladder_geom")
        self._ladder_key: tuple[float, ...] | None = None
        self._ladder_labels = [
            self._text(self.ladder_root, "", TextNode.ARight if i % 2 == 0 else TextNode.ALeft)
            for i in range(12)
        ]
        self._build_fpm()
        self._tape_geom = self.root.attachNewNode("tape_geom")
        self._tape_key: float | None = None
        self._tape_labels = [self._text(self.root, "", TextNode.ACenter) for _ in range(8)]

        self.ias = self._text(self.root, "", TextNode.ARight, (-0.62, 0, 0.03))
        self.alt = self._text(self.root, "", TextNode.ALeft, (0.62, 0, 0.03))
        self.vsi = self._text(self.root, "", TextNode.ALeft, (0.62, 0, -0.07), DIM_GREEN)
        self.mach = self._text(self.root, "", TextNode.ARight, (-0.62, 0, -0.1), DIM_GREEN)
        self.gtxt = self._text(self.root, "", TextNode.ARight, (-0.62, 0, -0.17), DIM_GREEN)
        self.aoa = self._text(self.root, "", TextNode.ARight, (-0.62, 0, -0.24), DIM_GREEN)
        self.thr = self._text(self.root, "", TextNode.ALeft, (0.62, 0, -0.17), DIM_GREEN)
        self.trim = self._text(self.root, "", TextNode.ALeft, (0.62, 0, -0.24), DIM_GREEN)
        self.hdg = self._text(self.root, "", TextNode.ACenter, (0, 0, TAPE_Z + 0.09))
        self.annun = self._text(self.root, "", TextNode.ACenter, (0, 0, -0.62), WARN)
        self.crash_banner = self._text(self.root, "", TextNode.ACenter, (0, 0, -0.48), WARN, 0.055)
        self.crash_summary = self._text(self.root, "", TextNode.ACenter, (0, 0, -0.56), DIM_GREEN, 0.032)
        self.pause = self._text(self.root, "", TextNode.ACenter, (0, 0, 0.5), WARN, 0.09)
        self.infoline = self._text(self.root, "", TextNode.ALeft, (-1.25, 0, -0.93), DIM_GREEN, 0.035)

    # ----------------------------------------------------------------- helpers
    def _text(
        self,
        parent: NodePath,
        text: str,
        align: Any,
        pos: tuple[float, float, float] = (0, 0, 0),
        color: tuple[float, ...] = GREEN,
        scale: float = TEXT_SCALE,
    ) -> TextNode:
        node = TextNode("hud_text")
        node.setAlign(align)
        node.setTextColor(*color)
        node.setText(text)
        path = parent.attachNewNode(node)
        path.setScale(scale)
        path.setPos(*pos)
        return node

    def _set(self, node: TextNode, text: str) -> None:
        key = id(node)
        if self._text_cache.get(key) != text:
            self._text_cache[key] = text
            node.setText(text)

    def _lines(self, name: str, parent: NodePath, thickness: float = 2.0) -> LineSegs:
        segs = LineSegs(name)
        segs.setThickness(thickness)
        segs.setColor(*GREEN)
        return segs

    def _attach(self, segs: LineSegs, parent: NodePath) -> None:
        node = segs.create()
        parent.attachNewNode(node)

    def _build_static(self) -> None:
        static = self.root.attachNewNode("static")
        s = self._lines("static", static)
        # waterline "W"
        for (x0, z0, x1, z1) in (
            (-0.07, 0, -0.035, 0), (-0.035, 0, -0.0, -0.025), (0, -0.025, 0.035, 0),
            (0.035, 0, 0.07, 0),
        ):
            s.moveTo(x0, 0, z0)
            s.drawTo(x1, 0, z1)
        # data boxes
        for cx, side in ((-0.62, -1), (0.62, 1)):
            x0, x1 = (cx - 0.2, cx + 0.02) if side < 0 else (cx - 0.02, cx + 0.2)
            s.moveTo(x0, 0, -0.01)
            for x, z in ((x1, -0.01), (x1, 0.08), (x0, 0.08), (x0, -0.01)):
                s.drawTo(x, 0, z)
        # heading tape caret and baseline
        s.moveTo(0, 0, TAPE_Z - 0.04)
        s.drawTo(-0.015, 0, TAPE_Z - 0.065)
        s.drawTo(0.015, 0, TAPE_Z - 0.065)
        s.drawTo(0, 0, TAPE_Z - 0.04)
        self._attach(s, static)

    def _build_fpm(self) -> None:
        s = self._lines("fpm", self.ladder_root)
        steps = 16
        s.moveTo(0.02, 0, 0)
        for i in range(1, steps + 1):
            a = 2 * math.pi * i / steps
            s.drawTo(0.02 * math.cos(a), 0, 0.02 * math.sin(a))
        for seg in ((0.02, 0, 0.055, 0), (-0.02, 0, -0.055, 0), (0, 0, 0, 0.04)):
            s.moveTo(seg[0], 0, seg[1])
            s.drawTo(seg[2], 0, seg[3])
        self.fpm = self.ladder_root.attachNewNode("fpm")
        self._attach(s, self.fpm)

    # ----------------------------------------------------------------- ladder
    def _rebuild_ladder(self, pitch_deg: float) -> None:
        self._ladder_geom.removeNode()
        self._ladder_geom = self.ladder_root.attachNewNode("ladder_geom")
        s = self._lines("ladder", self._ladder_geom, 1.5)
        lo = int(math.floor((pitch_deg - self._ladder_span) / LADDER_STEP_DEG)) * LADDER_STEP_DEG
        hi = int(math.ceil((pitch_deg + self._ladder_span) / LADDER_STEP_DEG)) * LADDER_STEP_DEG
        label_i = 0
        for n in range(lo, hi + 1, LADDER_STEP_DEG):
            if n < -90 or n > 90:
                continue
            z = (n - pitch_deg) * PPD
            major = n % 10 == 0
            half = 0.28 if n == 0 else (0.16 if major else 0.09)
            gap = 0.06
            for sign in (-1, 1):
                x_in, x_out = sign * gap, sign * (gap + half) if n != 0 else sign * (gap + half)
                if n < 0:  # dashed below horizon
                    k = 4
                    for j in range(k):
                        if j % 2 == 0:
                            a = x_in + (x_out - x_in) * j / k
                            b = x_in + (x_out - x_in) * (j + 1) / k
                            s.moveTo(a, 0, z)
                            s.drawTo(b, 0, z)
                else:
                    s.moveTo(x_in, 0, z)
                    s.drawTo(x_out, 0, z)
                if n != 0 and major:
                    tick = -0.025 if n > 0 else 0.025
                    s.moveTo(x_out, 0, z)
                    s.drawTo(x_out, 0, z + tick)
            if major and n != 0 and label_i + 1 < len(self._ladder_labels):
                for off, sign in ((0, -1), (1, 1)):
                    node = self._ladder_labels[label_i + off]
                    self._set(node, str(abs(n)))
                    np_ = self._label_path(node)
                    np_.setPos(sign * (gap + half + 0.02), 0, z - 0.015)
                    np_.show()
                label_i += 2
        for node in self._ladder_labels[label_i:]:
            self._set(node, "")
            self._label_path(node).hide()
        self._attach(s, self._ladder_geom)

    def _label_path(self, node: TextNode) -> NodePath:
        return NodePath.any_path(node)

    # ----------------------------------------------------------- heading tape
    def _rebuild_tape(self, heading_deg: float) -> None:
        self._tape_geom.removeNode()
        self._tape_geom = self.root.attachNewNode("tape_geom")
        s = self._lines("tape", self._tape_geom, 1.5)
        s.moveTo(-HEADING_SPAN_DEG * HEADING_PPD, 0, TAPE_Z - 0.03)
        s.drawTo(HEADING_SPAN_DEG * HEADING_PPD, 0, TAPE_Z - 0.03)
        start = int(math.floor((heading_deg - HEADING_SPAN_DEG) / 5.0)) * 5
        end = int(math.ceil((heading_deg + HEADING_SPAN_DEG) / 5.0)) * 5
        label_i = 0
        for h in range(start, end + 1, 5):
            x = (h - heading_deg) * HEADING_PPD
            if abs(x) > HEADING_SPAN_DEG * HEADING_PPD:
                continue
            major = h % 10 == 0
            top = TAPE_Z + (0.03 if major else 0.015) - 0.03
            s.moveTo(x, 0, TAPE_Z - 0.03)
            s.drawTo(x, 0, top)
            if major and label_i < len(self._tape_labels):
                node = self._tape_labels[label_i]
                self._set(node, heading_label(h))
                path = self._label_path(node)
                path.setPos(x, 0, TAPE_Z + 0.015)
                path.setScale(0.035)
                path.show()
                label_i += 1
        for node in self._tape_labels[label_i:]:
            self._label_path(node).hide()
        self._attach(s, self._tape_geom)

    # ----------------------------------------------------------------- public
    def set_visible(self, visible: bool) -> None:
        """Show or hide the whole HUD."""
        self._visible = bool(visible)
        if self._visible:
            self.root.show()
        else:
            self.root.hide()

    def set_cockpit_layout(self, scale: float | None, z: float = 0.0) -> None:
        """Fit the symbology inside the cockpit combiner (``scale`` set) or restore full-screen layout.

        In cockpit mode the trim and info lines move to the MFDs and the annunciator
        row is pulled up inside the glass.
        """
        self._set_cockpit(scale is not None)
        if scale is None:
            self.root.set_scale(1.0)
            self.root.set_pos(0, 0, 0)
            self._path(self.annun).set_pos(0, 0, -0.62)
            self._path(self.crash_banner).set_pos(0, 0, -0.48)
            self._path(self.crash_summary).set_pos(0, 0, -0.56)
            self._path(self.crash_banner).setScale(0.055)
            self._path(self.crash_summary).setScale(0.032)
            self._path(self.trim).show()
            self._path(self.infoline).show()
            return
        self.root.set_scale(scale)
        self.root.set_pos(0, 0, z)
        self._path(self.annun).set_pos(0, 0, -0.3)
        self._path(self.crash_banner).set_pos(0, 0, -0.22)
        self._path(self.crash_summary).set_pos(0, 0, -0.28)
        self._path(self.crash_banner).setScale(0.04)
        self._path(self.crash_summary).setScale(0.028)
        self._path(self.trim).hide()
        self._path(self.infoline).hide()

    def _set_cockpit(self, on: bool) -> None:
        if on != self._cockpit:
            self._cockpit = on
            self._ladder_span = COCKPIT_LADDER_SPAN_DEG if on else LADDER_SPAN_DEG
            self._ladder_key = None      # force a ladder rebuild with the new span

    @staticmethod
    def _path(node: TextNode) -> NodePath:
        return NodePath.any_path(node)

    @property
    def visible(self) -> bool:
        """Whether the HUD is currently shown."""
        return self._visible

    def update(self, state: AircraftState, info: Mapping[str, Any] | None = None) -> None:
        """Refresh all HUD elements from ``state`` and ``info``."""
        info = info or {}
        if not self._visible:
            return
        pitch = max(-90.0, min(90.0, state.pitch_deg))
        roll = state.roll_deg

        key = (round(pitch / REBUILD_EPS_DEG),)
        if key != self._ladder_key:
            self._ladder_key = key
            self._rebuild_ladder(pitch)
        # Positive roll = right wing down: horizon rotates counter-clockwise on screen.
        self.ladder_root.setR(-roll)
        gamma = flight_path_angle_deg(state.vs_mps, state.tas_mps)
        lim = 0.38 if self._cockpit else 0.9     # stay inside the combiner glass
        self.fpm.setPos(0, 0, max(-lim, min(lim, (gamma - pitch) * PPD)))

        hdg = wrap_heading(state.heading_deg)
        hkey = round(hdg / 0.25)
        if hkey != self._tape_key:
            self._tape_key = hkey
            self._rebuild_tape(hdg)
        self._set(self.hdg, f"{int(round(hdg)) % 360:03d}")

        alt_ft = state.alt_msl_m * M_TO_FT
        self._set(self.ias, f"{state.ias_kts:4.0f}")
        self._set(self.alt, f"{alt_ft:6.0f}")
        vs_fpm = state.vs_fpm if math.isfinite(state.vs_fpm) else state.vs_mps * MPS_TO_FPM
        self._set(self.vsi, f"VS {vs_fpm:+5.0f}")
        self._set(self.mach, f"M {state.mach:4.2f}")
        self._set(self.gtxt, f"G {state.g_load:4.1f}")
        self._set(self.aoa, f"AOA {state.aoa_deg:4.1f}")
        ab = bool(info.get("afterburner", False)) or state.throttle_pos > 1.0
        pct = max(0.0, min(1.0, state.throttle_pos)) * 100.0
        self._set(self.thr, f"THR {pct:3.0f}%" + ("  AB" if ab and not self._cockpit else ""))
        pt = float(info.get("pitch_trim", 0.0) or 0.0)
        auto = str(info.get("autotrim", "") or "")
        rh = str(info.get("rollhold", "") or "")
        self._set(self.trim, "" if self._cockpit else
                  f"TRIM {pt:+.2f}" + (f"  A/T {auto}" if auto else "") + (f"  R/H {rh}" if rh else ""))

        reason = str(info.get("crash_reason") or getattr(state, "crash_reason", "") or "")
        if state.crashed:
            gear_lbl = "DN" if state.gear_pos > 0.5 else "UP"
            self._set(self.crash_banner, f"CRASHED: {format_crash_reason(reason)}")
            if self._cockpit:
                summary = (
                    f"AGL{state.alt_agl_m:.0f} VS{vs_fpm:+0f} IAS{state.ias_kts:.0f} "
                    f"P{state.pitch_deg:+.0f} R{state.roll_deg:+.0f} G{gear_lbl}  R=reset"
                )
            else:
                summary = (
                    f"AGL {state.alt_agl_m:.0f}m  VS {vs_fpm:+0f}  IAS {state.ias_kts:.0f}  "
                    f"P {state.pitch_deg:+.0f}  R {state.roll_deg:+.0f}  GEAR {gear_lbl}  |  Press R to reset"
                )
            self._set(self.crash_summary, summary)
        else:
            self._set(self.crash_banner, "")
            self._set(self.crash_summary, "")

        flags = []
        autoland = str(info.get("autoland", "") or "")
        if autoland and autoland != "OFF":
            flags.append(f"AUTOLAND {autoland}")
        if abs(state.nozzle_pitch) > 0.05:
            flags.append(f"TVC {state.nozzle_pitch * 20.0:+.0f}")
        if info.get("aoa_limit_off"):
            flags.append("AOA LIMIT OFF")
        if state.gear_pos > 0.5:
            flags.append("GEAR")
        if info.get("gear_locked"):
            flags.append("GEARS LOCKED")
        if float(info.get("brakes", 0.0) or 0.0) > 0.05:
            flags.append("BRAKE")
        if state.speedbrake > 0.05:
            flags.append("SPDBRK")
        self._set(self.annun, "  ".join(flags))
        self._set(self.pause, "PAUSED" if info.get("paused") else "")

        parts = []
        if "fps" in info:
            parts.append(f"{float(info['fps']):.0f} FPS")
        for k in ("model_name", "camera", "location"):
            if info.get(k):
                parts.append(str(info[k]))
        self._set(self.infoline, "" if self._cockpit else "  |  ".join(parts))
