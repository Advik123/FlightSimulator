"""Rudder on the ground steers the nose wheel without rolling or tipping the jet."""
from __future__ import annotations

import math

import pytest

from f22sim.flight import FlightModel
from f22sim.types import ControlInputs

RUNWAY_04R = (34.894565, -117.905000)   # config.toml [start] threshold
RUNWAY_ELEV_M = 702.0
BAND_LO_KTS = 15.0
BAND_HI_KTS = 60.0
MAX_TAXI_BANK_DEG = 5.0
MAX_TAXI_PITCH_DEG = 3.0
STANDSTILL_NOSE_CAP_DEG = 30.0


class _Frame:
    def __init__(self, lat0: float, lon0: float) -> None:
        self.lat0, self.lon0 = lat0, lon0

    def to_local(self, lat: float, lon: float) -> tuple[float, float]:
        y = (lat - self.lat0) * 111_320.0
        x = (lon - self.lon0) * 111_320.0 * math.cos(math.radians(self.lat0))
        return x, y


def _runway_model() -> FlightModel:
    cfg = {
        "flight": {"rate_hz": 120},
        "location": {"runway": True, "runway_heading_deg": 58.0,
                     "runway_length_m": 5119.0, "runway_width_m": 91.44},
    }
    return FlightModel(cfg, _Frame(*RUNWAY_04R), lambda x, y: RUNWAY_ELEV_M)


def _start_on_runway() -> FlightModel:
    model = _runway_model()
    model.reset(*RUNWAY_04R, RUNWAY_ELEV_M + 6.0, 58.0, 0.0, True)
    model.step(1 / 60, ControlInputs(throttle=0.0, gear_down=True))
    return model


def _wrap_deg(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def _accelerate_to(model: FlightModel, kts: float, dt: float = 1 / 60) -> None:
    for _ in range(int(120.0 / dt)):
        if model._groundspeed_kts() >= kts:
            return
        model.step(dt, ControlInputs(throttle=0.5, gear_down=True))
    raise AssertionError(f"never reached {kts} kt on the ground")


@pytest.mark.parametrize("yaw", [0.5, 1.0, -0.5, -1.0], ids=["half-right", "full-right", "half-left", "full-left"])
def test_taxi_rudder_between_15_and_60_kt_keeps_jet_upright(yaw):
    model = _start_on_runway()
    _accelerate_to(model, BAND_LO_KTS)
    worst_bank = worst_pitch = turned = 0.0
    prev_heading = model._last_state.heading_deg
    dt = 1 / 60
    for _ in range(int(40.0 / dt)):
        if model._groundspeed_kts() >= BAND_HI_KTS:
            break
        state = model.step(dt, ControlInputs(throttle=0.5, yaw=yaw, gear_down=True))
        assert not state.crashed, state.crash_details
        assert state.on_ground
        turned += _wrap_deg(state.heading_deg - prev_heading)
        prev_heading = state.heading_deg
        worst_bank = max(worst_bank, abs(state.roll_deg))
        worst_pitch = max(worst_pitch, abs(state.pitch_deg))
    assert worst_bank < MAX_TAXI_BANK_DEG, worst_bank
    assert worst_pitch < MAX_TAXI_PITCH_DEG, worst_pitch
    assert math.copysign(1.0, turned) == math.copysign(1.0, yaw) and abs(turned) > 3.0, turned


@pytest.mark.parametrize("throttle", [0.35, 0.5])
def test_full_rudder_from_standstill_moves_and_turns(throttle):
    model = _start_on_runway()
    x0, y0 = model._frame.to_local(*RUNWAY_04R)
    worst_bank = turned = 0.0
    prev_heading = model._last_state.heading_deg
    dt = 1 / 60
    for _ in range(int(20.0 / dt)):
        state = model.step(dt, ControlInputs(throttle=throttle, yaw=1.0, gear_down=True))
        turned += _wrap_deg(state.heading_deg - prev_heading)
        prev_heading = state.heading_deg
        worst_bank = max(worst_bank, abs(state.roll_deg))
        assert not state.crashed, state.crash_details
    travelled = math.hypot(state.x_m - x0, state.y_m - y0)
    assert state.on_ground
    assert travelled > 20.0, travelled
    assert turned > 10.0, turned
    assert worst_bank < MAX_TAXI_BANK_DEG, worst_bank


def test_steer_angle_is_capped_on_the_ground_and_not_in_the_air():
    model = _start_on_runway()
    model.step(1 / 60, ControlInputs(throttle=0.0, yaw=1.0, gear_down=True))
    assert model._fdm["fcs/steer-pos-deg"] <= STANDSTILL_NOSE_CAP_DEG + 1e-6

    air = FlightModel({"flight": {"rate_hz": 120}}, _Frame(*RUNWAY_04R), lambda x, y: RUNWAY_ELEV_M)
    air.reset(*RUNWAY_04R, RUNWAY_ELEV_M + 2000.0, 58.0, 250.0, False)
    air.step(1 / 60, ControlInputs(throttle=0.5, yaw=1.0, gear_down=False))
    assert air._fdm["fcs/steer-cmd-norm"] == pytest.approx(1.0)
