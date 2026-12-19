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
from typing import Optional, Sequence

import numpy as np
from panda3d.core import (
    Filename,
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexReader,
    GeomVertexWriter,
    LMatrix4f,
    Material,
    MaterialAttrib,
    NodePath,
    TextureAttrib,
    Vec3,
)

from f22sim.types import AircraftState, GearGeometry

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

STRUT_STROKE_M = 1.0    # compression travel from the static-rest pose (gear top stays inside the hull)
NOSE_DOOR_CLEARANCE_M = 0.75   # nose gear door bottom above the nose wheel's ground contact, gear down
STRUT_DROOP_M = 0.10    # extension of an unloaded strut beyond the static-rest pose
LOADED_EXTENSION_M = 0.30   # extension a loaded strut may take so its wheel follows the ground under nose-down pitch
GEAR_DOWN_POS = 0.95    # drawn struts compress only with the gear down and locked

GLTF_GEAR_NODES = ("Gear_Nose", "Gear_L", "Gear_R")   # glTF gear units, same order as the physics gear
GEAR_CONTACT_BAND_M = 0.02   # wheel points this close to the lowest vertex count as the contact patch

# Drawn wheel contact per gear unit (nose, left main, right main) as (right, forward, bottom z) in the aircraft frame.
PROC_GEAR_CONTACTS = tuple((p[0], p[1], p[2]) for p in (PROC_GEAR_NOSE, PROC_GEAR_MAIN_L, PROC_GEAR_MAIN_R))
GearContacts = tuple[tuple[float, float, float], ...]


def drawn_strut_compression_m(
    state: AircraftState,
    geometry: Optional[GearGeometry],
    contacts: Optional[GearContacts] = None,
) -> tuple[float, float, float]:
    """Compression (m) of the drawn nose, left and right gear struts; positive = strut shorter.

    The physics strut compression (JSBSim bogey units, relative to static rest) is
    transferred to the drawn wheel positions: a wheel that stays on the ground while
    the body pitches or rolls about the rest pose must telescope by the vertical
    motion its attach point would otherwise have, and the drawn wheelbase and track
    differ from the physics gear spacing. A strut that is not carrying weight hangs
    at full droop. The last two terms seat the drawn wheels on the ground at the
    (slightly nose-low) static-rest attitude, where the model root is placed with the
    CG straight above the wheel plane. ``bottom_z`` lowers each unit by how far its
    authored wheel bottom sits above the root plane, so a model whose gear is authored
    higher still touches down. ``contacts`` defaults to the procedural overlay positions.
    Airborne or with the gear not down the drawn gear keeps its extended rest pose.
    """
    if geometry is None or state.gear_pos < GEAR_DOWN_POS or not state.on_ground:
        return (0.0, 0.0, 0.0)
    contacts = contacts or PROC_GEAR_CONTACTS
    d_pitch = math.radians(state.pitch_deg - geometry.rest_pitch_deg)
    d_roll = math.radians(state.roll_deg - geometry.rest_roll_deg)
    rest_pitch = math.radians(geometry.rest_pitch_deg)
    rest_roll = math.radians(geometry.rest_roll_deg)
    out = []
    for i, (drawn_right, drawn_fwd, bottom_z) in enumerate(contacts):
        phys_fwd, phys_right = geometry.contacts_m[i]
        if state.gear_loaded[i]:
            c = (
                state.gear_compression_m[i]
                - (drawn_fwd - phys_fwd) * d_pitch
                + (drawn_right - phys_right) * d_roll
                - drawn_fwd * rest_pitch
                + drawn_right * rest_roll
            )
        else:
            c = -STRUT_DROOP_M
        out.append(max(-LOADED_EXTENSION_M, min(STRUT_STROKE_M, c)) - bottom_z)
    return (out[0], out[1], out[2])


@dataclass(frozen=True)
class ModelReport:
    """Result of verifying the loaded model against the sim convention."""

    length_m: float
    scale_factor: float
    rotation_applied: bool
    nose_axis_before: tuple[float, float, float]
    glb_path: str
    gear_contacts: Optional[GearContacts] = None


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

    def update(self, gear_extension: float, compression_m: Sequence[float] = (0.0, 0.0, 0.0)) -> None:
        """``gear_extension`` 1 = down, 0 = up; ``compression_m`` per unit (nose, left, right), + = shorter."""
        ext = max(0.0, min(1.0, float(gear_extension)))
        tuck = 1.15
        for idx, ((unit, strut), comp) in enumerate(zip(self._units, compression_m)):
            if ext <= 0.02:
                unit.hide()
                continue
            unit.show()
            scale_z = ext
            unit.set_scale(1.0, 1.0, scale_z)
            unit.set_z(tuck * (1.0 - ext) + comp * ext)
            strut.set_scale(1.0, 1.0, 1.0 / max(scale_z, 1e-3))


def attach_procedural_gear(aircraft_root: NodePath) -> ProceduralGear:
    """Build procedural landing gear on the aircraft root."""
    return ProceduralGear(aircraft_root)


def neutralise_textured_materials(model: NodePath) -> int:
    """Make textured glTF materials show their texture under the sim's fixed-function lights.

    Panda3D's glTF loader gives PBR materials black diffuse, white ambient and white
    specular (metallic = 1). The fixed-function pipeline then lights the texture with
    ambient + specular only, so every texel saturates to white. Setting diffuse and
    ambient to white and dropping specular and emission lets the albedo texture show.
    Only geometry with a bound texture is changed; flat-colour models are untouched.

    Returns the number of geom states changed.
    """
    changed = 0
    for gn in model.find_all_matches("**/+GeomNode"):
        node = gn.node()
        for i in range(node.get_num_geoms()):
            state = node.get_geom_state(i)
            tex = state.get_attrib(TextureAttrib)
            mat_attr = state.get_attrib(MaterialAttrib)
            if not tex or tex.get_num_on_stages() == 0 or not mat_attr or not mat_attr.get_material():
                continue
            mat = Material(mat_attr.get_material())
            mat.set_diffuse((1.0, 1.0, 1.0, 1.0))
            mat.set_ambient((1.0, 1.0, 1.0, 1.0))
            mat.set_specular((0.0, 0.0, 0.0, 1.0))
            mat.set_emission((0.0, 0.0, 0.0, 1.0))
            node.set_geom_state(i, state.set_attrib(MaterialAttrib.make(mat)))
            changed += 1
    return changed


def _vertices_in(frame: NodePath, node: NodePath) -> np.ndarray:
    """All vertices under ``node`` (inclusive) as an (N, 3) array in the ``frame`` coordinates."""
    rows: list[tuple[float, float, float]] = []
    geom_nodes = list(node.find_all_matches("**/+GeomNode"))
    if node.node().is_geom_node():
        geom_nodes.insert(0, node)
    for gnp in geom_nodes:
        mat = gnp.get_mat(frame)
        gn = gnp.node()
        for i in range(gn.get_num_geoms()):
            reader = GeomVertexReader(gn.get_geom(i).get_vertex_data(), "vertex")
            while not reader.is_at_end():
                p = mat.xform_point(reader.get_data3())
                rows.append((p.x, p.y, p.z))
    return np.asarray(rows, dtype=float).reshape(-1, 3)


def measure_gear_contacts(root: NodePath) -> Optional[GearContacts]:
    """Contact point of each glTF gear unit as (right, forward, bottom z) in the aircraft frame.

    The contact is the centre of the lowest wheel points; ``bottom_z`` is how far the
    authored wheel bottom sits above the root plane. Returns None if a gear unit is missing.
    """
    contacts = []
    for name in GLTF_GEAR_NODES:
        node = root.find("**/" + name)
        if node.is_empty():
            return None
        pts = _vertices_in(root, node)
        if pts.size == 0:
            return None
        z_min = float(pts[:, 2].min())
        low = pts[pts[:, 2] <= z_min + GEAR_CONTACT_BAND_M]
        contacts.append((float(low[:, 0].mean()), float(low[:, 1].mean()), z_min))
    return tuple(contacts)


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
    neutralise_textured_materials(model)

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

    gear_contacts = measure_gear_contacts(root)
    if gear_contacts is None:
        log.warning("Model %s has no Gear_Nose/Gear_L/Gear_R units; drawn gear uses the procedural reference", path.name)
    root.set_python_tag(
        "report",
        ModelReport(length, scale, rotated, nose_before, str(path), gear_contacts),
    )
    root.reparent_to(base.render)
    log.info("Loaded %s: length %.2f m", path.name, length)
    return root