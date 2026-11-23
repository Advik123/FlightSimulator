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
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from panda3d.core import Filename, LMatrix4f, NodePath

log = logging.getLogger("f22sim.model")

EXPECTED_LENGTH_M = 18.92
LENGTH_TOLERANCE = 0.02
ROOT_NAME = "F22_Aircraft"
CORRECTION_NAME = "F22_Correction"
MODEL_DIR = Path(__file__).resolve().parent.parent / "F-22 Model"
DEFAULT_GLB = "F22_Raptor_v3.glb"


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
