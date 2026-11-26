"""glTF loading for the F-22 model.

The aircraft root returned by :func:`load_aircraft` obeys the simulator
convention: Z-up, nose along +Y, right wing along +X, 18.92 m long, origin
at the ground-contact plane.  The loader verifies this against the actual
node layout (nozzle -> canopy gives the nose direction, left -> right wing
gives the span axis) and inserts a fixed correction node when needed.
glTF node names are preserved untouched.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Sequence
from pathlib import Path

import numpy as np
from panda3d.core import Filename, Geom, GeomNode, GeomTriangles, GeomVertexData, GeomVertexFormat, GeomVertexWriter, LMatrix4f, NodePath

log = logging.getLogger("f22sim.model")

EXPECTED_LENGTH_M = 18.92
LENGTH_TOLERANCE = 0.02
ROOT_NAME = "F22_Aircraft"
CORRECTION_NAME = "F22_Correction"
MODEL_DIR = Path(__file__).resolve().parent.parent / "F-22 Model"
DEFAULT_GLB = "F22_Raptor_v3.glb"

WHEEL_RADIUS_M = 0.34
WHEEL_HALF_WIDTH_M = 0.09


@dataclass(frozen=True)
class ModelReport:
    """Result of verifying the loaded model against the sim convention."""

    length_m: float
    scale_factor: float
    rotation_applied: bool
    nose_axis_before: tuple[float, float, float]
    glb_path: str
    ground_offset_m: float = 0.0


def resolve_glb_path(glb_path: str | Path | None = None) -> Path:
    """Return an existing .glb path; fall back to the newest in the model dir."""
    if glb_path:
        p = Path(glb_path)
        if p.is_file():
            return p
        log.warning("Model %s not found; searching %s", p, MODEL_DIR)
    candidates = sorted(MODEL_DIR.glob("*.glb"), key=lambda f: f.stat().st_mtime)
    preferred = MODEL_DIR / DEFAULT_GLB
    if preferred.is_file():
        return preferred
    if not candidates:
        raise FileNotFoundError(f"No .glb model found at {glb_path} or in {MODEL_DIR}")
    return candidates[-1]


def _find_unique(model: NodePath, name: str) -> NodePath:
    found = model.find(f"**/{name}")
    if found.is_empty():
        raise ValueError(f"model is missing required node '{name}'")
    return found


def _basis_from_model(model: NodePath) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Measure (right, forward, up) unit vectors of the model in its own frame."""
    def pos(name: str) -> np.ndarray:
        p = _find_unique(model, name).get_pos(model)
        return np.array([p.x, p.y, p.z], dtype=float)

    right = pos("Wing_R") - pos("Wing_L")
    forward = pos("Canopy") - pos("Nozzle_Pitch")
    right /= np.linalg.norm(right)
    forward -= right * np.dot(forward, right)
    forward /= np.linalg.norm(forward)
    up = np.cross(right, forward)
    return right, forward, up


def _snap(vec: np.ndarray) -> np.ndarray:
    """Snap a unit vector to the nearest axis if it is within ~8 degrees."""
    idx = int(np.argmax(np.abs(vec)))
    if abs(vec[idx]) > 0.99:
        out = np.zeros(3)
        out[idx] = np.sign(vec[idx])
        return out
    return vec


def compute_correction(model: NodePath) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Return (3x3 column-convention rotation C, nose axis in model frame).

    ``C @ v_model`` expresses a model-frame vector in the sim frame.
    """
    right, forward, up = (_snap(v) for v in _basis_from_model(model))
    basis = np.column_stack([right, forward, up])
    return basis.T, tuple(float(x) for x in forward)


def _to_panda_matrix(c: np.ndarray) -> LMatrix4f:
    # Panda uses row vectors (v' = v * M), so M is the transpose of C.
    m = c.T
    return LMatrix4f(
        m[0, 0], m[0, 1], m[0, 2], 0,
        m[1, 0], m[1, 1], m[1, 2], 0,
        m[2, 0], m[2, 1], m[2, 2], 0,
        0, 0, 0, 1,
    )


def _cylinder_mesh(radius: float, length: float, segments: int = 12) -> GeomNode:
    """Z-up cylinder centred on origin, spanning z in [0, length]."""
    vdata = GeomVertexData("cyl", GeomVertexFormat.get_v3n3(), Geom.UH_static)
    vertex = GeomVertexWriter(vdata, "vertex")
    normal = GeomVertexWriter(vdata, "normal")
    idx = 0
    rings: list[list[int]] = []
    for ri, z in enumerate((0.0, length)):
        rings.append([])
        for seg in range(segments):
            ang = seg / segments * math.tau
            x, y = math.cos(ang) * radius, math.sin(ang) * radius
            vertex.add_data3(x, y, z)
            normal.add_data3(x / radius, y / radius, 0.0)
            rings[ri].append(idx)
            idx += 1
    tris = GeomTriangles(Geom.UH_static)
    for seg in range(segments):
        a0, a1 = rings[0][seg], rings[0][(seg + 1) % segments]
        b0, b1 = rings[1][seg], rings[1][(seg + 1) % segments]
        tris.add_vertices(a0, b0, a1)
        tris.add_vertices(a1, b0, b1)
    tris.close_primitive()
    geom = Geom(vdata)
    geom.add_primitive(tris)
    node = GeomNode("cyl")
    node.add_geom(geom)
    return node


def _wheel_mesh(radius: float, half_width: float, segments: int = 18) -> GeomNode:
    """Closed tyre with its axle along X; origin at the axle, tread bottom at z = -radius."""
    vdata = GeomVertexData("wheel", GeomVertexFormat.get_v3n3(), Geom.UH_static)
    vertex = GeomVertexWriter(vdata, "vertex")
    normal = GeomVertexWriter(vdata, "normal")
    tris = GeomTriangles(Geom.UH_static)
    idx = 0
    rings: list[list[int]] = []
    for x in (-half_width, half_width):
        rings.append([])
        for seg in range(segments):
            ang = seg / segments * math.tau
            c, s_ = math.cos(ang), math.sin(ang)
            vertex.add_data3(x, c * radius, s_ * radius)
            normal.add_data3(0.0, c, s_)
            rings[-1].append(idx)
            idx += 1
    for seg in range(segments):
        a0, a1 = rings[0][seg], rings[0][(seg + 1) % segments]
        b0, b1 = rings[1][seg], rings[1][(seg + 1) % segments]
        tris.add_vertices(a0, b0, a1)
        tris.add_vertices(a1, b0, b1)
    for x, ring in ((-half_width, rings[0]), (half_width, rings[1])):
        centre = idx
        vertex.add_data3(x, 0.0, 0.0)
        normal.add_data3(math.copysign(1.0, x), 0.0, 0.0)
        idx += 1
        for seg in range(segments):
            tris.add_vertices(centre, ring[(seg + 1) % segments], ring[seg])
    tris.close_primitive()
    geom = Geom(vdata)
    geom.add_primitive(tris)
    node = GeomNode("wheel")
    node.add_geom(geom)
    return node


GEAR_RETRACT_M = 0.6          # how far a unit rises into the airframe when retracted
GEAR_HIDDEN_BELOW = 0.02      # gear extension at or below which the unit is hidden
DEFAULT_GEAR_UNITS = (        # (right, forward, strut top) in metres, wheels on z = 0
    (0.0, 5.05, 1.2),
    (-0.92, -1.85, 1.2),
    (0.92, -1.85, 1.2),
)


class ProceduralGear:
    """Struts and tyres parented to the aircraft, one unit per gear contact.

    Each unit sits on the ground plane (z = 0) when the gear is down, rises into the
    airframe as the gear retracts, and is hidden once fully up.
    """

    def __init__(self, aircraft_root: NodePath,
                 units: "tuple[tuple[float, float, float], ...]" = DEFAULT_GEAR_UNITS,
                 wheel_radius: float = WHEEL_RADIUS_M) -> None:
        self.root = aircraft_root.attach_new_node("ProceduralGear")
        self._units: list[NodePath] = []
        strut_color = (0.16, 0.17, 0.18, 1.0)
        tire_color = (0.03, 0.03, 0.035, 1.0)
        for x, y, top in units:
            unit = self.root.attach_new_node("gear_unit")
            unit.set_pos(x, y, 0.0)
            strut = unit.attach_new_node(_cylinder_mesh(0.06, max(top, 0.1)))
            strut.set_color(*strut_color)
            axle = unit.attach_new_node("axle")
            axle.set_z(wheel_radius)
            tyre = axle.attach_new_node(_wheel_mesh(wheel_radius, WHEEL_HALF_WIDTH_M))
            tyre.set_color(*tire_color)
            self._units.append(unit)
        self.update(1.0)

    def update(self, gear_extension: float) -> None:
        """``gear_extension`` 1 = down and locked, 0 = up."""
        ext = max(0.0, min(1.0, float(gear_extension)))
        for unit in self._units:
            if ext <= GEAR_HIDDEN_BELOW:
                unit.hide()
                continue
            unit.show()
            unit.set_z((1.0 - ext) * GEAR_RETRACT_M)


def attach_procedural_gear(aircraft_root: NodePath,
                           units: "tuple[tuple[float, float, float], ...]" = DEFAULT_GEAR_UNITS) -> ProceduralGear:
    """Build procedural landing gear on the aircraft root."""
    return ProceduralGear(aircraft_root, units)


GEAR_NODE_NAMES = ("Gear_Nose", "Gear_L", "Gear_R")
# Gear contacts (right, forward, up) relative to the CG in metres, from the JSBSim F-16
# gear table. Used only when the flight model does not report its own contacts.
FDM_GEAR_FALLBACK_M = ((0.0, 2.71, -1.70), (-1.22, -0.87, -1.70), (1.22, -0.87, -1.70))
FDM_CG_FALLBACK_M = 1.70
STRUT_TOP_MIN_M = 0.4
STRUT_TOP_BELOW_CG_M = 0.55


def gear_units_from_contacts(contacts: "Sequence[tuple[float, float, float]]",
                             cg_height_m: float) -> "tuple[tuple[float, float, float], ...]":
    """(right, forward, strut top) per contact, from FDM contacts given relative to the CG.

    The contacts sit on the ground plane (z = 0 in aircraft space) and the strut tops
    end inside the airframe, ``STRUT_TOP_BELOW_CG_M`` under the CG and at least
    ``STRUT_TOP_MIN_M`` above the ground.
    """
    top = max(STRUT_TOP_MIN_M, float(cg_height_m) - STRUT_TOP_BELOW_CG_M)
    return tuple((float(x), float(y), top) for x, y, _ in contacts)


def attach_contact_gear(aircraft_root: NodePath,
                        contacts: "Sequence[tuple[float, float, float]] | None" = None,
                        cg_height_m: float | None = None) -> "ProceduralGear":
    """Procedural gear at the flight model's contact points on the aircraft root.

    Falls back to the JSBSim F-16 contact table when no contacts are supplied.
    """
    if not contacts:
        contacts = FDM_GEAR_FALLBACK_M
    cg = FDM_CG_FALLBACK_M if cg_height_m is None else float(cg_height_m)
    return ProceduralGear(aircraft_root, gear_units_from_contacts(contacts, cg))


def _gear_bottom_z(model: NodePath) -> float | None:
    """Lowest point of the GLB gear wheels in ``model`` space, or None if there is no gear."""
    lows = []
    for name in GEAR_NODE_NAMES:
        node = model.find(f"**/{name}")
        if not node.is_empty():
            lo, _ = node.get_tight_bounds(model)
            lows.append(lo.z)
    return min(lows) if lows else None


def load_aircraft(base, glb_path: str | Path | None = None) -> NodePath:
    """Load the aircraft glTF and return its root NodePath (under ``base.render``).

    The root carries a :class:`ModelReport` in ``root.get_python_tag('report')``.
    The model is raised or lowered so its lowest gear wheel touches the root's z = 0
    ground-contact plane; the applied shift is reported as ``ground_offset_m``.
    """
    path = resolve_glb_path(glb_path)
    model = base.loader.load_model(Filename.from_os_specific(str(path)))
    if model is None or model.is_empty():
        raise RuntimeError(f"Failed to load model {path}")

    root = NodePath(ROOT_NAME)
    correction = root.attach_new_node(CORRECTION_NAME)
    model.reparent_to(correction)

    c, nose_before = compute_correction(model)
    rotated = not np.allclose(c, np.eye(3), atol=1e-6)
    if rotated:
        correction.set_mat(_to_panda_matrix(c))
        log.info("Applied orientation correction to model (nose was %s)", nose_before)

    lo, hi = root.get_tight_bounds()
    length = float(hi.y - lo.y)
    scale = 1.0
    if abs(length - EXPECTED_LENGTH_M) / EXPECTED_LENGTH_M > LENGTH_TOLERANCE:
        scale = EXPECTED_LENGTH_M / length
        correction.set_scale(correction.get_scale() * scale)
        log.warning("Model length %.2f m rescaled by %.4f to %.2f m", length, scale, EXPECTED_LENGTH_M)
        length = EXPECTED_LENGTH_M

    ground_offset = 0.0
    wheel_bottom = _gear_bottom_z(root)
    if wheel_bottom is not None and abs(wheel_bottom) > 1e-4:
        ground_offset = -wheel_bottom
        correction.set_z(correction.get_z() + ground_offset)
        log.info("Model lowered %.3f m so its gear wheels sit on the contact plane", -ground_offset)

    root.set_python_tag(
        "report",
        ModelReport(length, scale, rotated, nose_before, str(path), ground_offset),
    )
    root.reparent_to(base.render)
    log.info("Loaded %s: length %.2f m", path.name, length)
    return root