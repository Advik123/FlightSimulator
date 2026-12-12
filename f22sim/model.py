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
from pathlib import Path
from typing import Callable

import numpy as np
from panda3d.core import Filename, Geom, GeomNode, GeomTriangles, GeomVertexData, GeomVertexFormat, GeomVertexWriter, LMatrix4f, NodePath, Vec3

log = logging.getLogger("f22sim.model")

EXPECTED_LENGTH_M = 18.92
LENGTH_TOLERANCE = 0.02
ROOT_NAME = "F22_Aircraft"
CORRECTION_NAME = "F22_Correction"
MODEL_DIR = Path(__file__).resolve().parent.parent / "F-22 Model"
DEFAULT_GLB = "F22_Raptor_v3.glb"

# Attach points in aircraft frame (nose +Y, wheels touch z=0 at full extension)
PROC_GEAR_NOSE = (0.0, 5.05, 0.0)
PROC_GEAR_MAIN_L = (-0.92, -1.85, 0.0)
PROC_GEAR_MAIN_R = (0.92, -1.85, 0.0)
WHEEL_RADIUS_M = 0.34
STRUT_LENGTH_M = 1.18

_GEAR_CONTACTS = (PROC_GEAR_NOSE, PROC_GEAR_MAIN_L, PROC_GEAR_MAIN_R)
TerrainFn = Callable[[float, float], float]


def wheel_clearance_deficit_m(
    cg_x: float,
    cg_y: float,
    cg_z_msl: float,
    cg_height_m: float,
    heading_deg: float,
    pitch_deg: float,
    roll_deg: float,
    terrain_height_fn: TerrainFn,
    gear_extension: float = 1.0,
) -> float:
    """Metres to raise the CG (MSL) so all wheel contacts rest on the terrain.

    Uses the F-22 visual gear layout; only applied with gear extended and a
  valid ``cg_height_m`` from the on-ground settle.
    """
    if gear_extension < 0.95 or cg_height_m <= 1e-6:
        return 0.0
    from f22sim.attitude import jsbsim_to_pose_quat

    quat = jsbsim_to_pose_quat(heading_deg, pitch_deg, roll_deg)
    min_clear = float("inf")
    for wx, wy, _ in _GEAR_CONTACTS:
        delta = quat.xform(Vec3(wx, wy, -cg_height_m))
        wx_w = cg_x + delta.x
        wy_w = cg_y + delta.y
        wz_w = cg_z_msl + delta.z
        try:
            ground = float(terrain_height_fn(wx_w, wy_w))
        except Exception:  # noqa: BLE001
            ground = float(terrain_height_fn(cg_x, cg_y))
        min_clear = min(min_clear, wz_w - ground)
    if not math.isfinite(min_clear) or min_clear >= 0.0:
        return 0.0
    return -min_clear


@dataclass(frozen=True)
class ModelReport:
    """Result of verifying the loaded model against the sim convention."""

    length_m: float
    scale_factor: float
    rotation_applied: bool
    nose_axis_before: tuple[float, float, float]
    glb_path: str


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


def _torus_wheel(radius: float, tube: float, segments: int = 16) -> GeomNode:
    """Simple tire: short cylinder with its bottom face on z=0."""
    vdata = GeomVertexData("wheel", GeomVertexFormat.get_v3n3(), Geom.UH_static)
    vertex = GeomVertexWriter(vdata, "vertex")
    normal = GeomVertexWriter(vdata, "normal")
    z0, z1 = 0.0, max(tube, 0.12)
    idx = 0
    rings: list[list[int]] = []
    for z in (z0, z1):
        rings.append([])
        for seg in range(segments):
            ang = seg / segments * math.tau
            x, y = math.cos(ang) * radius, math.sin(ang) * radius
            vertex.add_data3(x, y, z)
            nx, ny = math.cos(ang), math.sin(ang)
            normal.add_data3(nx, ny, 0.15)
            rings[-1].append(idx)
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
    node = GeomNode("wheel")
    node.add_geom(geom)
    return node


class ProceduralGear:
    """High-contrast struts and wheels parented to the aircraft for chase views.

    GLB gear is animated separately; these meshes track the same extension
    fraction so wheels sit on z=0 when gear is down.
    """

    def __init__(self, aircraft_root: NodePath) -> None:
        self.root = aircraft_root.attach_new_node("ProceduralGear")
        self._units: list[tuple[NodePath, NodePath]] = []
        strut_color = (0.42, 0.44, 0.46, 1.0)
        tire_color = (0.08, 0.08, 0.09, 1.0)
        for attach in (PROC_GEAR_NOSE, PROC_GEAR_MAIN_L, PROC_GEAR_MAIN_R):
            unit = self.root.attach_new_node("gear_unit")
            unit.set_pos(*attach)
            strut_np = unit.attach_new_node(_cylinder_mesh(0.06, STRUT_LENGTH_M))
            strut_np.set_color(*strut_color)
            wheel_np = unit.attach_new_node(_torus_wheel(WHEEL_RADIUS_M, 0.18))
            wheel_np.set_color(*tire_color)
            wheel_np.set_z(STRUT_LENGTH_M - 0.04)
            self._units.append((unit, strut_np))
        self.update(1.0)

    def update(self, gear_extension: float) -> None:
        """``gear_extension`` 1 = down, 0 = up."""
        ext = max(0.0, min(1.0, float(gear_extension)))
        tuck = 1.15
        for unit, strut in self._units:
            if ext <= 0.02:
                unit.hide()
                continue
            unit.show()
            scale_z = ext
            unit.set_scale(1.0, 1.0, scale_z)
            unit.set_z(tuck * (1.0 - ext))
            strut.set_scale(1.0, 1.0, 1.0 / max(scale_z, 1e-3))


def attach_procedural_gear(aircraft_root: NodePath) -> ProceduralGear:
    """Build procedural landing gear on the aircraft root."""
    return ProceduralGear(aircraft_root)


def load_aircraft(base, glb_path: str | Path | None = None) -> NodePath:
    """Load the aircraft glTF and return its root NodePath (under ``base.render``).

    The root carries a :class:`ModelReport` in ``root.get_python_tag('report')``.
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

    root.set_python_tag(
        "report",
        ModelReport(length, scale, rotated, nose_before, str(path)),
    )
    root.reparent_to(base.render)
    log.info("Loaded %s: length %.2f m", path.name, length)
    return root