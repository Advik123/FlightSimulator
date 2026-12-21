"""Headless tests for f22sim.animation (offscreen Panda3D + panda3d-gltf)."""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("PANDA_PRC_DIR", "")
from panda3d.core import Filename, GeomVertexReader, LQuaternionf, LVector3f, loadPrcFileData  # noqa: E402

loadPrcFileData("", "window-type offscreen\naudio-library-name null\nload-display pandagl")

from f22sim import animation  # noqa: E402
from f22sim.animation import SurfaceAnimator, sense_sign  # noqa: E402
from f22sim.types import AircraftState  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GLB = ROOT / "F-22 Model" / "F22_Raptor_v3.glb"


@pytest.fixture(scope="module")
def base():
    from direct.showbase.ShowBase import ShowBase
    import gltf

    app = ShowBase(windowType="offscreen")
    if hasattr(gltf, "patch_loader"):  # panda3d-gltf <1.0 only; 1.x uses a plugin
        gltf.patch_loader(app.loader)
    yield app
    app.destroy()


@pytest.fixture()
def rig(base):
    from panda3d.core import NodePath

    wrapper = NodePath("correction")
    wrapper.setHpr(37, 11, 5)  # arbitrary wrapper must not matter
    model = base.loader.loadModel(Filename.fromOsSpecific(str(GLB)))
    model.reparentTo(wrapper)
    return wrapper, SurfaceAnimator(wrapper, str(GLB))


def local_rotation(part) -> tuple[float, float]:
    """Signed angle (deg) about local X, and the max off-axis component."""
    q = LQuaternionf(part.node.getQuat()) * LQuaternionf(part.rest_quat).conjugate()
    vec = LVector3f(q.getI(), q.getJ(), q.getK())
    norm = vec.length()
    if norm < 1e-6:
        return 0.0, 0.0
    w = q.getR()
    angle = math.degrees(2.0 * math.atan2(norm, abs(w)))
    ax = vec / norm * (1.0 if w >= 0 else -1.0)
    if angle > 180.0:
        angle -= 360.0
    return (1.0 if ax.x >= 0 else -1.0) * angle, max(abs(ax.y), abs(ax.z))


def run(anim, state, seconds=8.0, dt=0.05):
    for _ in range(int(seconds / dt)):
        anim.apply(state, dt)


ALL = ["Stabilator_L", "Stabilator_R", "Aileron_L", "Aileron_R", "Flaperon_L",
       "Flaperon_R", "Rudder_L", "Rudder_R", "LEF_L", "LEF_R", "Nozzle_Pitch",
       "Gear_Nose", "Gear_L", "Gear_R", "GearDoor_L", "GearDoor_R",
       "GearDoor_Nose_L", "GearDoor_Nose_R"]


def test_sense_sign_parser():
    assert sense_sign("x: NEGATIVE = retract INBOARD", ("retract",)) == -1
    assert sense_sign("positive = TE DOWN; negative = up", ("down",)) == 1
    assert sense_sign("negative = leading edge DOWN (droop), positive = LE up", ("down",)) == -1
    with pytest.raises(ValueError):
        sense_sign("nothing", ("down",))


def test_parse_glb_extras():
    nodes = {n.name: n for n in animation.parse_glb_nodes(str(GLB))}
    assert nodes["Aileron_L"].parents[-1] == "Wing_L"
    assert nodes["Aileron_R"].parents[-1] == "Wing_R"
    assert "hinge_axis" in nodes["Gear_L"].extras and "hinge_dir" in nodes["Gear_L"].extras


def test_all_parts_found(rig):
    _, anim = rig
    assert anim.missing == []
    assert sorted(anim.parts) == sorted(ALL)


def test_rest_pose_is_identity(rig):
    _, anim = rig
    anim.apply(AircraftState(gear_pos=1.0), 0.016)
    for name in ALL:
        ang, _ = local_rotation(anim.parts[name])
        assert abs(ang) < 0.1, name  # float32 acos noise near identity


def test_full_deflections_signed_about_local_x(rig):
    _, anim = rig
    s = AircraftState(elevator=1.0, aileron_left=1.0, aileron_right=-1.0,
                      flaperon_left=1.0, flaperon_right=-1.0, rudder=-1.0,
                      lef=1.0, nozzle_pitch=1.0, gear_pos=1.0)
    run(anim, s, 3.0)
    expected = {
        # +1 elevator = TE up; hinge positive = TE down -> negative angle
        "Stabilator_L": -25.0 + -8.0, "Stabilator_R": -25.0 + 8.0,
        "Aileron_L": -20.0, "Aileron_R": 20.0,
        "Flaperon_L": -20.0, "Flaperon_R": 20.0,
        "Rudder_L": 30.0, "Rudder_R": 30.0,   # rudder -1 = TE right = positive
        "LEF_L": -25.0, "LEF_R": -25.0,       # negative = LE down
        "Nozzle_Pitch": -20.0,
    }
    expected["Stabilator_L"] = -25.0
    expected["Stabilator_R"] = -17.0
    for name, want in expected.items():
        ang, off = local_rotation(anim.parts[name])
        assert ang == pytest.approx(want, abs=0.05), name
        assert off < 1e-3, name


def test_rudder_left_and_speedbrake_toe_out(rig):
    _, anim = rig
    run(anim, AircraftState(rudder=1.0), 3.0)
    for n in ("Rudder_L", "Rudder_R"):
        assert local_rotation(anim.parts[n])[0] == pytest.approx(-30.0, abs=0.05)
    run(anim, AircraftState(speedbrake=1.0), 3.0)
    left = local_rotation(anim.parts["Rudder_L"])[0]
    right = local_rotation(anim.parts["Rudder_R"])[0]
    assert left < 0 < right


def test_gear_up_follows_hinge_dir_signs(rig):
    _, anim = rig
    run(anim, AircraftState(gear_pos=0.0), 8.0)
    angles = {n: local_rotation(anim.parts[n])[0] for n in ALL if "Gear" in n}
    assert angles["Gear_L"] == pytest.approx(-90.0, abs=0.1)   # L retracts negative
    assert angles["Gear_R"] == pytest.approx(90.0, abs=0.1)    # R retracts positive
    assert angles["Gear_Nose"] == pytest.approx(90.0, abs=0.1)
    assert angles["GearDoor_L"] == pytest.approx(-90.0, abs=0.1)
    assert angles["GearDoor_R"] == pytest.approx(90.0, abs=0.1)
    assert angles["GearDoor_Nose_L"] == pytest.approx(-90.0, abs=0.1)
    assert angles["GearDoor_Nose_R"] == pytest.approx(90.0, abs=0.1)
    run(anim, AircraftState(gear_pos=1.0), 8.0)
    for n in ALL:
        if "Gear" in n:
            assert abs(local_rotation(anim.parts[n])[0]) < 0.1, n


def test_gear_sequence_doors_open_gear_moves_doors_close(rig):
    _, anim = rig
    anim.apply(AircraftState(gear_pos=1.0), 0.0)
    state = AircraftState(gear_pos=0.0)
    door_first = gear_first = None
    t = 0.0
    while t < 6.0:
        anim.apply(state, 0.05)
        t += 0.05
        g = abs(anim.current_angle("Gear_L"))
        d = abs(anim.current_angle("GearDoor_L"))
        if g > 1 and gear_first is None:
            gear_first = (t, d)
        if d > 1 and door_first is None:
            door_first = t
    assert gear_first is not None and door_first is not None
    assert gear_first[1] == 0.0          # doors stay open while gear starts moving
    assert door_first > gear_first[0]    # doors close only after gear travels
    assert t >= animation.GEAR_CYCLE_S


def test_rate_limit(rig):
    _, anim = rig
    anim.apply(AircraftState(), 0.0)
    anim.apply(AircraftState(aileron_left=1.0), 0.1)
    assert abs(anim.current_angle("Aileron_L")) == pytest.approx(6.0, abs=1e-6)


def test_wrapper_transform_irrelevant(rig):
    wrapper, anim = rig
    run(anim, AircraftState(aileron_left=1.0), 2.0)
    a1 = local_rotation(anim.parts["Aileron_L"])[0]
    wrapper.setHpr(0, 0, 0)
    wrapper.setScale(2.0)
    assert local_rotation(anim.parts["Aileron_L"])[0] == pytest.approx(a1)


GAME_GLB = ROOT / "F-22 Model" / "F22Raptor_game.glb"
# The game model has no separate GearDoor_Nose_L/R geometry, so those two parts are not registered.
GAME_PARTS = sorted(set(ALL) - {"GearDoor_Nose_L", "GearDoor_Nose_R"})


def test_game_model_registers_16_parts_and_gear_cycles(base):
    from panda3d.core import NodePath

    wrapper = NodePath("correction_game")
    model = base.loader.loadModel(Filename.fromOsSpecific(str(GAME_GLB)))
    model.reparentTo(wrapper)
    anim = SurfaceAnimator(wrapper, str(GAME_GLB), procedural_gear=False)
    assert anim.missing == []
    assert sorted(anim.parts) == GAME_PARTS
    assert anim._proc_gear is None
    run(anim, AircraftState(gear_pos=0.0), 8.0)
    run(anim, AircraftState(gear_pos=1.0), 8.0)
    for n in GAME_PARTS:
        if "Gear" in n:
            assert local_rotation(anim.parts[n])[0] == pytest.approx(0.0, abs=0.1), n
    wrapper.removeNode()


def test_drawn_nozzle_follows_real_nozzle_through_sustained_input(rig):
    """The drawn hinge tracks AircraftState.nozzle_pitch (= the real nozzle), not just a spike."""
    _, anim = rig
    anim.apply(AircraftState(gear_pos=1.0), 0.016)
    for target in (1.0, 0.6, -0.5, 0.0):
        state = AircraftState(nozzle_pitch=target, gear_pos=1.0)
        for _ in range(120):   # 2 s sustained at 60 Hz
            anim.apply(state, 1 / 60)
        ang, _ = local_rotation(anim.parts["Nozzle_Pitch"])
        assert ang == pytest.approx(-target * animation.MAX_NOZZLE_DEG, abs=0.1)


GAME_GLB = ROOT / "F-22 Model" / "F22Raptor_game.glb"


@pytest.fixture()
def game_rig(base):
    from panda3d.core import NodePath

    wrapper = NodePath("correction")
    base.loader.loadModel(Filename.fromOsSpecific(str(GAME_GLB))).reparentTo(wrapper)
    return wrapper, SurfaceAnimator(wrapper, str(GAME_GLB))


def _bounds(node):
    lo, hi = node.getTightBounds()
    return (lo.y, lo.z), (hi.y, hi.z)


FLAPS = ["Nozzle_Lower_L", "Nozzle_Lower_R", "Nozzle_Upper_L", "Nozzle_Upper_R"]


def _settle(anim, seconds=2.0, **kwargs):
    afterburner = kwargs.pop("afterburner", False)
    for _ in range(int(seconds * 60)):
        anim.apply(AircraftState(gear_pos=1.0, **kwargs), 1 / 60, afterburner=afterburner)
    return {name: _vertices(node) for name, node in anim.nozzles.nodes.items()}


@pytest.mark.parametrize("command", [1.0, -1.0, 0.5])
def test_game_model_nozzle_flaps_vector_with_the_command(game_rig, command):
    """+1 (nose up) lifts the aft lips of all four flaps; their roots stay on the fuselage."""
    _, anim = game_rig
    rest = _settle(anim)
    moved = _settle(anim, nozzle_pitch=command)
    assert sorted(rest) == FLAPS
    for name in FLAPS:
        aft_lip = rest[name][:, 1] < -7.2
        lift = (moved[name][aft_lip, 2] - rest[name][aft_lip, 2]).mean()
        assert lift * command > 0.0 and abs(lift) > 0.2 * abs(command), (name, lift)
        root = rest[name][:, 1] >= -6.52
        assert root.any() and np.allclose(moved[name][root], rest[name][root])
    back = _settle(anim)
    for name in FLAPS:
        assert np.allclose(back[name], rest[name], atol=1e-4)


def test_nozzle_flaps_spread_in_afterburner(game_rig):
    _, anim = game_rig
    rest = _settle(anim)
    opened = _settle(anim, afterburner=True)
    for name in FLAPS:
        aft_lip = rest[name][:, 1] < -7.2
        lift = (opened[name][aft_lip, 2] - rest[name][aft_lip, 2]).mean()
        assert lift > 0.05 if "Upper" in name else lift < -0.05, (name, lift)


def test_tail_structure_beside_the_nozzles_stays_still(game_rig):
    _, anim = game_rig
    _settle(anim, nozzle_pitch=1.0)
    ang, _ = local_rotation(anim.parts["Nozzle_Pitch"])
    assert abs(ang) < 0.1


def test_nozzle_cut_keeps_every_fuselage_triangle(game_rig, base):
    wrapper, anim = game_rig
    original = base.loader.loadModel(Filename.fromOsSpecific(str(GAME_GLB)), noCache=True)

    def triangles(node):
        return node.node().getGeom(0).getPrimitive(0).decompose().getNumPrimitives()

    whole = triangles(original.find("**/Fuselage/Fuselage_mesh"))
    mesh = wrapper.find("**/Fuselage/Fuselage_mesh")
    parts = [triangles(n) for n in anim.nozzles.nodes.values()]
    assert all(p > 100 for p in parts)
    assert triangles(mesh) + sum(parts) == whole


def _vertices(node):
    reader = GeomVertexReader(node.node().getGeom(0).getVertexData(), "vertex")
    out = []
    while not reader.isAtEnd():
        v = reader.getData3()
        out.append((v.x, v.y, v.z))
    return np.array(out)
