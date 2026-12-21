"""Control-surface and landing-gear animation driven by AircraftState.

The .glb is parsed with the standard library to learn every node's name,
glTF parent chain and extras (``hinge_axis`` / ``hinge_dir``).  Each moving
part is then located in the Panda3D scene graph by its glTF parent path and
rotated about its own LOCAL hinge axis relative to its rest rotation, so any
correction node wrapped around the model is irrelevant.

``hinge_dir`` in the model is a free-text sentence that says which sign of
local rotation produces a given motion (e.g. ``Gear_L`` retracts with a
negative angle, ``Gear_R`` with a positive one).  The sign for each motion is
parsed out of that text; mirroring is never assumed.
"""
from __future__ import annotations

import json
import logging
import math
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from panda3d.core import LQuaternionf, LVector3f, NodePath, Vec3

from f22sim.model import NOSE_DOOR_CLEARANCE_M, ProceduralGear, attach_procedural_gear
from f22sim.nozzles import GAME_MODEL_NAME, VectoringNozzles
from f22sim.types import AircraftState

log = logging.getLogger(__name__)

SURFACE_RATE_DPS = 60.0
GEAR_CYCLE_S = 5.0
DOOR_PHASE = 0.1  # fraction of the gear cycle spent opening/closing doors
STRUT_RATE_MPS = 3.0  # how fast a drawn strut may telescope
STRUT_FULL_EXT = 0.9  # strut compression fades out as the gear leaves this extension

MAX_STABILATOR_DEG = 25.0
MAX_AILERON_DEG = 20.0
MAX_FLAPERON_DEG = 20.0
MAX_RUDDER_DEG = 30.0
MAX_LEF_DEG = 25.0
MAX_NOZZLE_DEG = 20.0
NOZZLE_AB_OPENING_DEG = 5.0      # each flap swings out this far in afterburner
NOZZLE_AREA_RATE_DPS = 15.0
DEFAULT_GEAR_DEG = 90.0
DEFAULT_DOOR_DEG = 90.0
STAB_ROLL_MIX_DEG = 8.0
SPEEDBRAKE_RUDDER_DEG = 25.0


@dataclass(frozen=True)
class GltfNode:
    """A glTF node: name, parent path (root first) and extras."""

    index: int
    name: str
    parents: Tuple[str, ...]
    extras: Dict[str, Any]
    rotation: Optional[Tuple[float, float, float, float]]

    @property
    def path(self) -> str:
        return "/".join(self.parents + (self.name,))


def parse_glb_nodes(glb_path: str) -> List[GltfNode]:
    """Read the JSON chunk of a .glb and return all nodes with parent paths."""
    with open(glb_path, "rb") as fh:
        header = fh.read(12)
        if len(header) < 12 or header[:4] != b"glTF":
            raise ValueError(f"{glb_path!r} is not a binary glTF file")
        chunk_len, chunk_type = struct.unpack("<II", fh.read(8))
        if chunk_type != 0x4E4F534A:
            raise ValueError("first glb chunk is not JSON")
        doc = json.loads(fh.read(chunk_len).decode("utf-8"))
    raw = doc.get("nodes", [])
    parent_of: Dict[int, int] = {}
    for i, node in enumerate(raw):
        for child in node.get("children", []):
            parent_of[child] = i
    out: List[GltfNode] = []
    for i, node in enumerate(raw):
        chain: List[str] = []
        k = i
        while k in parent_of:
            k = parent_of[k]
            chain.append(raw[k].get("name", f"node{k}"))
        rot = node.get("rotation")
        out.append(GltfNode(
            index=i,
            name=node.get("name", f"node{i}"),
            parents=tuple(reversed(chain)),
            extras=dict(node.get("extras") or {}),
            rotation=tuple(rot) if rot else None,  # type: ignore[arg-type]
        ))
    return out


_CLAUSE = re.compile(
    r"(positive|negative)\s*=\s*(.*?)(?=(?:positive|negative)\s*=|;|$)",
    re.IGNORECASE | re.DOTALL,
)


def sense_sign(hinge_dir: str, keywords: Sequence[str]) -> float:
    """Return the local-X rotation sign (+1/-1) that produces a motion.

    Looks for the ``positive = ...`` / ``negative = ...`` clause of the
    ``hinge_dir`` text that mentions any of ``keywords``.  Raises ValueError
    if no clause matches.
    """
    for sign_word, body in _CLAUSE.findall(hinge_dir):
        text = body.lower()
        if any(k in text for k in keywords):
            return 1.0 if sign_word.lower() == "positive" else -1.0
    raise ValueError(f"cannot find {keywords} in hinge_dir {hinge_dir!r}")


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _step(current: float, target: float, max_delta: float) -> float:
    return current + _clamp(target - current, -max_delta, max_delta)


@dataclass
class _Part:
    """One animated node and its bookkeeping."""

    name: str
    path: str
    node: NodePath
    rest_quat: LQuaternionf
    axis: LVector3f
    extras: Dict[str, Any]
    sign: Dict[str, float]
    angle: float = 0.0
    rest_pos: Optional[LVector3f] = None
    history: List[float] = field(default_factory=list)


# part-name -> (kind, motion keywords used to read the hinge_dir sign)
_STRUT_INDEX = {"Gear_Nose": 0, "Gear_L": 1, "Gear_R": 2}   # order of AircraftState.gear_compression_m
_NOSE_DOORS = ("GearDoor_Nose_L", "GearDoor_Nose_R")   # hang off the airframe; ride up once the squat exceeds their clearance

_KINDS: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    "Stabilator_L": ("stab", ("down",)),
    "Stabilator_R": ("stab", ("down",)),
    "Aileron_L": ("aileron", ("down",)),
    "Aileron_R": ("aileron", ("down",)),
    "Flaperon_L": ("flaperon", ("down",)),
    "Flaperon_R": ("flaperon", ("down",)),
    "Rudder_L": ("rudder", ("right",)),
    "Rudder_R": ("rudder", ("right",)),
    "LEF_L": ("lef", ("down",)),
    "LEF_R": ("lef", ("down",)),
    "Nozzle_Pitch": ("nozzle", ("down",)),
    "Gear_Nose": ("gear", ("retract",)),
    "Gear_L": ("gear", ("retract",)),
    "Gear_R": ("gear", ("retract",)),
    "GearDoor_L": ("door", ("clos",)),
    "GearDoor_R": ("door", ("clos",)),
    "GearDoor_Nose_L": ("door", ("clos",)),
    "GearDoor_Nose_R": ("door", ("clos",)),
}


class SurfaceAnimator:
    """Animate control surfaces and gear of the F-22 model.

    Args:
        aircraft_root: Panda3D node containing the loaded glTF model.
        glb_path: path of the same .glb, used to read node extras.
        procedural_gear: draw the built-in struts/wheels overlay (tuned to the v3 gear
            positions). Set False for a model whose own gear is not at those positions.
    """

    def __init__(self, aircraft_root: NodePath, glb_path: str, procedural_gear: bool = True) -> None:
        self.root = aircraft_root
        self.nodes = parse_glb_nodes(glb_path)
        self.parts: Dict[str, _Part] = {}
        self.missing: List[str] = []
        self._gear_extension = 1.0  # 1 = down & locked, 0 = up & doors closed
        self._strut_comp = [0.0, 0.0, 0.0]   # drawn strut compression (m), rate limited
        self._gear_initialised = False
        self._proc_gear = attach_procedural_gear(aircraft_root) if procedural_gear else None
        for gn in self.nodes:
            if gn.name in _KINDS:
                self._register(gn)
        self.nozzles: Optional[VectoringNozzles] = None
        self._vector_deg = 0.0      # drawn flap vectoring, + = trailing edges down
        self._opening_deg = 0.0
        if Path(glb_path).name == GAME_MODEL_NAME:
            try:
                self.nozzles = VectoringNozzles(aircraft_root)
            except ValueError as exc:
                log.warning("animation: nozzles will not tilt: %s", exc)

    def reset(self) -> None:
        """Forget all motion history: the next ``apply`` snaps surfaces and gear to the state."""
        self._gear_initialised = False
        self._gear_extension = 1.0
        self._strut_comp = [0.0, 0.0, 0.0]
        self._opening_deg = 0.0

    def _find(self, gn: GltfNode) -> Optional[NodePath]:
        """Resolve a glTF node in the Panda tree using its parent chain."""
        segs = list(gn.parents) + [gn.name]
        for depth in range(2, len(segs) + 1):
            found = self.root.find("**/" + "/".join(segs[-depth:]))
            if not found.isEmpty():
                return found
        found = self.root.find("**/" + gn.name)
        return None if found.isEmpty() else found

    def _register(self, gn: GltfNode) -> None:
        kind, keywords = _KINDS[gn.name]
        np = self._find(gn)
        if np is None:
            log.warning("animation: node %s not found in scene", gn.path)
            self.missing.append(gn.path)
            return
        hinge_dir = str(gn.extras.get("hinge_dir", ""))
        try:
            sign = sense_sign(hinge_dir, keywords)
        except ValueError:
            log.warning("animation: %s has no usable hinge_dir; assuming +1", gn.name)
            sign = 1.0
        # Rotation is about the node's LOCAL X axis (the model is built that
        # way); x is unchanged by the Y-up -> Z-up conversion.
        axis = LVector3f(1, 0, 0)
        part = _Part(
            name=gn.name, path=gn.path, node=np,
            rest_quat=LQuaternionf(np.getQuat()), axis=axis,
            extras=gn.extras, sign={kind: sign},
            rest_pos=LVector3f(np.getPos()) if gn.name in _STRUT_INDEX or gn.name in _NOSE_DOORS else None,
        )
        self.parts[gn.name] = part

    @property
    def extras_table(self) -> List[Tuple[str, str, Dict[str, Any]]]:
        """(name, parent path, extras) for each glTF node that has extras."""
        return [(n.name, "/".join(n.parents), n.extras) for n in self.nodes if n.extras]

    def current_angle(self, name: str) -> float:
        """Current signed local-X rotation (degrees) of a part, 0 if absent."""
        part = self.parts.get(name)
        return part.angle if part else 0.0

    def _gear_deg(self, part: _Part) -> float:
        for key in ("retract_deg", "max_angle", "retract_angle"):
            if key in part.extras:
                return abs(float(part.extras[key]))
        return DEFAULT_GEAR_DEG

    def _targets(self, state: AircraftState, gear_ext: float) -> Dict[str, float]:
        retract = 1.0 - gear_ext
        gear_frac = _clamp(retract / (1.0 - DOOR_PHASE), 0.0, 1.0)
        door_frac = _clamp((retract - (1.0 - DOOR_PHASE)) / DOOR_PHASE, 0.0, 1.0)
        sb = _clamp(state.speedbrake, 0.0, 1.0)
        out: Dict[str, float] = {}

        def sgn(name: str) -> float:
            part = self.parts[name]
            return next(iter(part.sign.values()))

        for name, part in self.parts.items():
            kind = _KINDS[name][0]
            s = sgn(name)
            if kind == "stab":
                roll_cmd = state.aileron_left if name.endswith("_L") else state.aileron_right
                te_up = (_clamp(state.elevator, -1, 1) * MAX_STABILATOR_DEG
                         + _clamp(roll_cmd, -1, 1) * STAB_ROLL_MIX_DEG)
                te_up = _clamp(te_up, -MAX_STABILATOR_DEG, MAX_STABILATOR_DEG)
                out[name] = s * -te_up
            elif kind == "aileron":
                cmd = state.aileron_left if name.endswith("_L") else state.aileron_right
                out[name] = s * -_clamp(cmd, -1, 1) * MAX_AILERON_DEG
            elif kind == "flaperon":
                cmd = state.flaperon_left if name.endswith("_L") else state.flaperon_right
                out[name] = s * -_clamp(cmd, -1, 1) * MAX_FLAPERON_DEG
            elif kind == "rudder":
                toe = -SPEEDBRAKE_RUDDER_DEG * sb if name.endswith("_L") else SPEEDBRAKE_RUDDER_DEG * sb
                right = -_clamp(state.rudder, -1, 1) * MAX_RUDDER_DEG + toe
                out[name] = s * _clamp(right, -MAX_RUDDER_DEG, MAX_RUDDER_DEG)
            elif kind == "lef":
                out[name] = s * _clamp(state.lef, 0.0, 1.0) * MAX_LEF_DEG
            elif kind == "nozzle" and self.nozzles is not None:
                out[name] = 0.0   # game model: this node is fixed tail structure, the flaps vector
            elif kind == "nozzle":
                # +1 = nose-up: exhaust and trailing edge go UP. The model's hinge_dir says down,
                # which would push the tail the opposite way to the flight model's force.
                out[name] = s * -_clamp(state.nozzle_pitch, -1, 1) * MAX_NOZZLE_DEG
            elif kind == "gear":
                out[name] = s * gear_frac * self._gear_deg(part)
            elif kind == "door":
                out[name] = s * door_frac * DEFAULT_DOOR_DEG
        return out

    def _rotated(self, part: _Part, angle: float) -> LQuaternionf:
        q = LQuaternionf()
        q.setFromAxisAngle(angle, part.axis)
        return q * part.rest_quat

    def apply(
        self,
        state: AircraftState,
        dt: float,
        gear_compression_m: Optional[Sequence[float]] = None,
        afterburner: bool = False,
    ) -> None:
        """Move all parts toward the targets implied by ``state``.

        Surfaces are rate limited to ``SURFACE_RATE_DPS``; the gear sequence
        takes ``GEAR_CYCLE_S`` seconds (doors open, gear swings, doors close).
        ``gear_compression_m`` (nose, left, right; + = strut shorter) slides each
        gear unit up its strut; omitted means the rest pose.
        """
        dt = max(0.0, float(dt))
        gear_target = _clamp(state.gear_pos, 0.0, 1.0)
        if not self._gear_initialised:
            self._gear_extension = gear_target
            self._gear_initialised = True
            first = True
        else:
            first = False
            self._gear_extension = _step(self._gear_extension, gear_target,
                                         dt / GEAR_CYCLE_S)
        targets = self._targets(state, self._gear_extension)
        for name, part in self.parts.items():
            tgt = targets[name]
            if first or _KINDS[name][0] in ("gear", "door"):
                part.angle = tgt  # gear timing is already rate limited
            else:
                part.angle = _step(part.angle, tgt, SURFACE_RATE_DPS * dt)
            part.node.setQuat(self._rotated(part, part.angle))
        if self.nozzles is not None:
            # +1 = nose-up: exhaust and trailing edges go UP.
            vector = -_clamp(state.nozzle_pitch, -1, 1) * MAX_NOZZLE_DEG
            opening = NOZZLE_AB_OPENING_DEG if afterburner else 0.0
            if first:
                self._vector_deg, self._opening_deg = vector, opening
            else:
                self._vector_deg = _step(self._vector_deg, vector, SURFACE_RATE_DPS * dt)
                self._opening_deg = _step(self._opening_deg, opening, NOZZLE_AREA_RATE_DPS * dt)
            self.nozzles.pose(self._vector_deg, self._opening_deg)
        comp_target = tuple(gear_compression_m) if gear_compression_m is not None else (0.0, 0.0, 0.0)
        for i in range(3):
            if first:
                self._strut_comp[i] = comp_target[i]
            else:
                self._strut_comp[i] = _step(self._strut_comp[i], comp_target[i], STRUT_RATE_MPS * dt)
        fade = _clamp((self._gear_extension - STRUT_FULL_EXT) / (1.0 - STRUT_FULL_EXT), 0.0, 1.0)
        comp = [c * fade for c in self._strut_comp]
        self._slide_gear_units(comp)
        if self._proc_gear is not None:
            self._proc_gear.update(self._gear_extension, comp)

    def _slide_gear_units(self, comp: Sequence[float]) -> None:
        """Translate each glTF gear unit along the aircraft's up axis by its strut compression."""
        for name, idx in _STRUT_INDEX.items():
            part = self.parts.get(name)
            if part is None or part.rest_pos is None:
                continue
            offset = part.node.get_parent().get_relative_vector(self.root, Vec3(0.0, 0.0, comp[idx]))
            part.node.set_pos(part.rest_pos + offset)
        lift = max(0.0, comp[0] - NOSE_DOOR_CLEARANCE_M)
        for name in _NOSE_DOORS:
            part = self.parts.get(name)
            if part is None or part.rest_pos is None:
                continue
            offset = part.node.get_parent().get_relative_vector(self.root, Vec3(0.0, 0.0, lift))
            part.node.set_pos(part.rest_pos + offset)

    @property
    def strut_compression_m(self) -> Tuple[float, float, float]:
        """Current drawn compression (nose, left, right) before the retraction fade."""
        return tuple(self._strut_comp)  # type: ignore[return-value]
