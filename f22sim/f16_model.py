"""Procedural F-16 airframe for ``[flight] jsbsim_model = "f16"``.

The repository ships no licensed F-16 mesh, so the F-16 is drawn as a simplified
stand-in built from primitives: lofted fuselage, chined delta wings, stabilators,
fin, intake and canopy, with the landing gear placed at the JSBSim F-16 contact
points. The airframe follows the simulator convention (nose +Y, right +X, up +Z,
origin on the ground under the CG) and exposes ``Canopy`` so the cockpit camera
logic works unchanged.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from panda3d.core import Geom, GeomNode, GeomTriangles, GeomVertexData, GeomVertexFormat, GeomVertexWriter, NodePath

from f22sim.model import ProceduralGear

ROOT_NAME = "F16_Aircraft"
AIRFRAME_COLOR = (0.13, 0.14, 0.16, 1.0)
CANOPY_COLOR = (0.07, 0.11, 0.16, 1.0)
INTAKE_COLOR = (0.08, 0.08, 0.09, 1.0)
LOFT_SEGMENTS = 14
# Nose gear and main gear contacts (right, forward, up from CG) when JSBSim is unavailable.
F16_FALLBACK_CONTACTS = ((0.0, 2.71, -1.70), (-1.22, -0.87, -1.70), (1.22, -0.87, -1.70))

# (y forward, centre x, centre z, half width a, half height b) relative to the CG
FUSELAGE_RINGS = (
    (3.90, 0.0, 0.0, 0.02, 0.02),
    (3.50, 0.0, -0.05, 0.22, 0.24),
    (2.70, 0.0, -0.10, 0.40, 0.42),
    (1.20, 0.0, -0.05, 0.50, 0.55),
    (-1.00, 0.0, 0.00, 0.52, 0.58),
    (-4.00, 0.0, 0.00, 0.50, 0.56),
    (-7.00, 0.0, -0.05, 0.42, 0.48),
    (-9.50, 0.0, -0.10, 0.30, 0.36),
    (-10.90, 0.0, -0.10, 0.20, 0.25),
)
CANOPY_RINGS = (
    (2.00, 0.0, 0.45, 0.30, 0.22),
    (1.20, 0.0, 0.50, 0.38, 0.30),
    (0.40, 0.0, 0.50, 0.40, 0.31),
    (-0.40, 0.0, 0.46, 0.36, 0.26),
)
INTAKE_CENTER = (0.0, 1.5, -0.35)
INTAKE_HALF = (0.36, 1.0, 0.28)
WING_Z = -0.25
WING_OUTLINE = ((0.45, 1.8), (4.7, -2.0), (4.7, -3.9), (0.45, -4.6))
STAB_OUTLINE = ((0.25, -6.0), (2.2, -8.6), (2.2, -9.6), (0.25, -8.9))
FIN_OUTLINE = ((0.0, -6.4, 0.1), (0.0, -10.2, 0.1), (0.0, -10.6, 1.6), (0.0, -8.8, 3.4), (0.0, -6.6, 1.3))


Vec = tuple[float, float, float]


def _sub(a: Vec, b: Vec) -> Vec:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a: Vec, b: Vec) -> Vec:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _dot(a: Vec, b: Vec) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _unit(v: Vec) -> Vec:
    n = math.sqrt(_dot(v, v)) or 1.0
    return (v[0] / n, v[1] / n, v[2] / n)


class _MeshBuilder:
    """Flat-shaded triangle soup with per-triangle colour."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._tris: list[tuple[Vec, Vec, Vec, tuple[float, ...]]] = []

    def tri(self, a: Vec, b: Vec, c: Vec, color, outward: Vec | None = None) -> None:
        """Add a triangle, flipped so its normal points along ``outward`` when given."""
        n = _cross(_sub(b, a), _sub(c, a))
        if outward is not None and _dot(n, outward) < 0.0:
            b, c = c, b
        self._tris.append((a, b, c, color))

    def double_tri(self, a: Vec, b: Vec, c: Vec, color) -> None:
        self._tris.append((a, b, c, color))
        self._tris.append((a, c, b, color))

    def loft(self, rings, color) -> None:
        """Lofted solid along +Y through elliptical rings ``(y, cx, cz, a, b)``."""
        pts = []
        for y, cx, cz, a, b in rings:
            ring = []
            for k in range(LOFT_SEGMENTS):
                t = 2.0 * math.pi * k / LOFT_SEGMENTS
                ring.append((cx + a * math.cos(t), y, cz + b * math.sin(t)))
            pts.append(ring)
        for r in range(len(rings) - 1):
            y0, cx0, cz0 = rings[r][0], rings[r][1], rings[r][2]
            y1, cx1, cz1 = rings[r + 1][0], rings[r + 1][1], rings[r + 1][2]
            axis = ((cx0 + cx1) / 2, (y0 + y1) / 2, (cz0 + cz1) / 2)
            for k in range(LOFT_SEGMENTS):
                k1 = (k + 1) % LOFT_SEGMENTS
                a0, a1 = pts[r][k], pts[r][k1]
                b0, b1 = pts[r + 1][k], pts[r + 1][k1]
                for tri in ((a0, b0, a1), (a1, b0, b1)):
                    cen = tuple(sum(p[i] for p in tri) / 3.0 for i in range(3))
                    self.tri(*tri, color, outward=_sub(cen, axis))

    def box(self, center: Vec, half: Vec, color) -> None:
        cx, cy, cz = center
        hx, hy, hz = half
        corners = {
            (i, j, k): (cx + (hx if i else -hx), cy + (hy if j else -hy), cz + (hz if k else -hz))
            for i in (0, 1) for j in (0, 1) for k in (0, 1)
        }
        faces = (
            ((0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)),
            ((1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0)),
            ((0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 0, 0)),
            ((0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)),
            ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)),
            ((0, 0, 1), (0, 1, 1), (1, 1, 1), (1, 0, 1)),
        )
        for quad in faces:
            p = [corners[v] for v in quad]
            for tri in ((p[0], p[1], p[2]), (p[0], p[2], p[3])):
                self.tri(*tri, color, outward=_sub(tuple(sum(q[i] for q in tri) / 3.0 for i in range(3)), center))

    def fan(self, outline: Sequence[Vec], color) -> None:
        for k in range(1, len(outline) - 1):
            self.double_tri(outline[0], outline[k], outline[k + 1], color)

    def node(self) -> GeomNode:
        vdata = GeomVertexData(self.name, GeomVertexFormat.get_v3n3c4(), Geom.UH_static)
        vertex = GeomVertexWriter(vdata, "vertex")
        normal = GeomVertexWriter(vdata, "normal")
        color = GeomVertexWriter(vdata, "color")
        prim = GeomTriangles(Geom.UH_static)
        idx = 0
        for a, b, c, col in self._tris:
            n = _unit(_cross(_sub(b, a), _sub(c, a)))
            for p in (a, b, c):
                vertex.add_data3(*p)
                normal.add_data3(*n)
                color.add_data4(*col)
            prim.add_vertices(idx, idx + 1, idx + 2)
            idx += 3
        prim.close_primitive()
        geom = Geom(vdata)
        geom.add_primitive(prim)
        out = GeomNode(self.name)
        out.add_geom(geom)
        return out


def _airframe_builder() -> _MeshBuilder:
    body = _MeshBuilder("airframe")
    body.loft(FUSELAGE_RINGS, AIRFRAME_COLOR)
    body.box(INTAKE_CENTER, INTAKE_HALF, INTAKE_COLOR)
    for side in (1.0, -1.0):
        wing = tuple((side * x, y, WING_Z) for x, y in WING_OUTLINE)
        body.fan(wing, AIRFRAME_COLOR)
        stab = tuple((side * x, y, WING_Z + 0.35) for x, y in STAB_OUTLINE)
        body.fan(stab, AIRFRAME_COLOR)
    body.fan(FIN_OUTLINE, AIRFRAME_COLOR)
    return body


def _canopy_builder() -> _MeshBuilder:
    canopy = _MeshBuilder("Canopy")
    canopy.loft(CANOPY_RINGS, CANOPY_COLOR)
    return canopy


@dataclass(frozen=True)
class F16Report:
    """Metadata a loaded airframe exposes; mirrors the F-22 ``ModelReport`` fields used by the app."""
    glb_path: str
    cg_height_m: float
    length_m: float


def gear_units_from_contacts(contacts: Sequence[tuple[float, float, float]],
                             cg_height_m: float) -> tuple[tuple[float, float, float], ...]:
    """Map JSBSim contacts (right, forward, up from CG) to gear units in the airframe frame."""
    units = []
    for right, forward, _up in contacts:
        top = max(0.4, cg_height_m - 0.55)
        units.append((right, forward, top))
    return tuple(units)


class F16Proxy:
    """F-16 stand-in airframe with gear that follows the gear handle.

    ``apply`` mirrors :meth:`f22sim.animation.SurfaceAnimator.apply` so the app can
    drive either airframe the same way.
    """

    def __init__(self, base, contacts: Sequence[tuple[float, float, float]] | None = None) -> None:
        contacts = list(contacts or F16_FALLBACK_CONTACTS)
        cg_height = max(0.0, -min(c[2] for c in contacts))
        self.cg_height_m = cg_height
        self.root: NodePath = NodePath(ROOT_NAME)
        self.root.reparent_to(base.render)
        body = self.root.attach_new_node("F16_Body")
        body.set_z(cg_height)
        body.attach_new_node(_airframe_builder().node())
        body.attach_new_node(_canopy_builder().node())
        self.canopy = body.find("**/Canopy")
        self.gear = ProceduralGear(self.root, gear_units_from_contacts(contacts, cg_height))
        self.root.set_python_tag("report", F16Report(
            glb_path="", cg_height_m=cg_height, length_m=FUSELAGE_RINGS[0][0] - FUSELAGE_RINGS[-1][0],
        ))

    def apply(self, state, dt: float) -> None:
        self.gear.update(float(getattr(state, "gear_pos", 1.0)))

    def reset(self) -> None:
        pass


def build_f16_proxy(base, contacts: Sequence[tuple[float, float, float]] | None = None) -> F16Proxy:
    """Create the F-16 stand-in under ``base.render`` and return it."""
    return F16Proxy(base, contacts)
