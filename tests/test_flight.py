"""Headless tests for f22sim.flight (JSBSim integration)."""
from __future__ import annotations

import logging
import math

import pytest

from f22sim.flight import FT_TO_M, FlightModel
from f22sim.types import AircraftState, ControlInputs

ORIGIN = (36.2364, -115.0343)


class _StubFrame:
    """Flat-earth stand-in for geo.LocalFrame (test only)."""

    def __init__(self, lat0: float, lon0: float) -> None:
        self.lat0, self.lon0 = lat0, lon0

    def to_local(self, lat: float, lon: float) -> tuple[float, float]:
        y = (lat - self.lat0) * 111_320.0
        x = (lon - self.lon0) * 111_320.0 * math.cos(math.radians(self.lat0))
        return x, y

    def to_latlon(self, x: float, y: float) -> tuple[float, float]:
        return (
            self.lat0 + y / 111_320.0,
            self.lon0 + x / (111_320.0 * math.cos(math.radians(self.lat0))),
        )


def _make(terrain=lambda x, y: 600.0, cfg=None) -> FlightModel:
    return FlightModel(cfg if cfg is not None else {"flight": {"rate_hz": 120}},
                       _StubFrame(*ORIGIN), terrain)


def _run(model: FlightModel, seconds: float, controls: ControlInputs, dt: float = 1 / 60):
    state = None
    for _ in range(int(seconds / dt)):
        state = model.step(dt, controls)
    return state


def _finite_state(s: AircraftState) -> bool:
    return all(math.isfinite(v) for v in vars(s).values() if isinstance(v, float))


@pytest.fixture(scope="module")
def airborne():
    model = _make()
    start = model.reset(*ORIGIN, 3000.0, 90.0, 250.0, False)
    ctl = ControlInputs(throttle=model.trim_throttle, gear_down=False)
    samples = [start]
    for _ in range(60):
        samples.append(_run(model, 1.0, ctl))
    return model, start, samples


def test_loads_f16_by_default_from_jsbsim_data():
    model = _make()
    assert model.model_name_used == "f16"
    assert model.model_source == "jsbsim-default"


def test_config_switch_loads_bundled_f22():
    model = _make(cfg={"flight": {"jsbsim_model": "f22", "rate_hz": 120}})
    assert model.model_name_used == "f22"
    assert model.model_source == "bundled"
    s0 = model.reset(*ORIGIN, 3000.0, 90.0, 250.0, False)
    assert _finite_state(s0)
    s1 = _run(model, 5.0, ControlInputs(throttle=model.trim_throttle, gear_down=False))
    assert _finite_state(s1) and not s1.on_ground


def test_unknown_model_falls_back_to_f16():
    model = _make(cfg={"flight": {"jsbsim_model": "does-not-exist"}})
    assert model.model_name_used == "f16"
    assert model.model_source == "jsbsim-default"
    state = model.reset(*ORIGIN, 3000.0, 0.0, 250.0, False)
    assert _finite_state(state)


def test_step_before_reset_raises():
    with pytest.raises(RuntimeError):
        _make().step(0.016, ControlInputs())


def test_airborne_reset_state(airborne):
    model, start, _ = airborne
    assert not start.on_ground
    assert start.gear_pos == 0.0
    assert start.ias_kts == pytest.approx(250.0, abs=3.0)
    assert start.alt_msl_m == pytest.approx(3000.0, abs=5.0)
    assert start.heading_deg == pytest.approx(90.0, abs=1.0)
    assert start.lat_deg == pytest.approx(ORIGIN[0], abs=1e-3)
    assert abs(start.x_m) < 50.0 and abs(start.y_m) < 50.0
    assert model.trim_info.get("method") in ("jsbsim-full", "jsbsim-longitudinal")
    assert 0.1 < model.trim_throttle < 0.9


def test_airborne_60s_neutral_level_flight(airborne):
    _, start, samples = airborne
    assert all(_finite_state(s) for s in samples)
    mid = samples[30]
    last = samples[-1]
    assert mid.sim_time_s == pytest.approx(30.0, abs=0.1)
    assert last.sim_time_s == pytest.approx(60.0, abs=0.1)
    assert not last.on_ground
    assert abs(last.alt_msl_m - start.alt_msl_m) < 100.0
    assert 220.0 < last.ias_kts < 280.0
    assert abs(last.roll_deg) < 5.0
    assert abs(last.pitch_deg) < 15.0
    assert abs(last.heading_deg - 90.0) < 5.0
    assert 0.7 < min(s.g_load for s in samples) and max(s.g_load for s in samples) < 1.5
    assert last.x_m > 7000.0  # flying east at ~250 kts for 60 s


def test_airborne_surfaces_in_range(airborne):
    _, _, samples = airborne
    for s in samples:
        for name in ("elevator", "aileron_left", "aileron_right", "flaperon_left",
                     "flaperon_right", "rudder", "nozzle_pitch"):
            assert -1.0 <= getattr(s, name) <= 1.0
        assert 0.0 <= s.lef <= 1.0 and 0.0 <= s.speedbrake <= 1.0
        assert 0.0 <= s.throttle_pos <= 1.0


def test_ground_reset_on_terrain():
    model = _make(terrain=lambda x, y: 650.0)
    s = model.reset(*ORIGIN, 650.0, 180.0, 0.0, True)
    assert s.on_ground and s.gear_pos == 1.0
    assert s.alt_agl_m < 1.0
    assert s.alt_msl_m == pytest.approx(650.0 + model.cg_height_m, abs=1.0)
    assert 1.0 < model.cg_height_m < 4.0
    assert s.ias_kts < 5.0
    s = _run(model, 5.0, ControlInputs(throttle=0.0, brakes=1.0))
    assert s.on_ground and s.alt_agl_m < 1.0
    assert s.tas_mps < 3.0
    assert abs(s.pitch_deg) < 8.0 and abs(s.roll_deg) < 3.0
    assert s.g_load == pytest.approx(1.0, abs=0.5)


def test_ground_engines_running_and_takeoff_roll_accelerates():
    model = _make()
    model.reset(*ORIGIN, 600.0, 90.0, 0.0, True)
    assert model._fdm["propulsion/engine/n1"] >= 35.0
    s_mil = _run(model, 5.0, ControlInputs(throttle=1.0, afterburner=False))
    mil_thrust = model._fdm["propulsion/engine/thrust-lbs"]
    assert s_mil.throttle_pos == pytest.approx(1.0, abs=0.01)
    assert mil_thrust > 10_000.0
    model.reset(*ORIGIN, 600.0, 90.0, 0.0, True)
    s = _run(model, 8.0, ControlInputs(throttle=1.0, afterburner=True))
    ab_thrust = model._fdm["propulsion/engine/thrust-lbs"]
    assert ab_thrust > mil_thrust * 1.3
    assert s.tas_mps > 30.0
    assert s.throttle_pos == pytest.approx(1.0, abs=0.01)
    assert s.x_m > 50.0


def test_terrain_elevation_fed_to_jsbsim_each_step():
    heights = {"v": 600.0}
    model = _make(terrain=lambda x, y: heights["v"])
    model.reset(*ORIGIN, 600.0, 0.0, 0.0, True)
    heights["v"] = 650.0
    model.step(1 / 60, ControlInputs())
    assert model._fdm["position/terrain-elevation-asl-ft"] == pytest.approx(650.0 / 0.3048, rel=1e-4)


@pytest.mark.parametrize("field,value,attr,sign", [
    ("roll", 0.5, "roll_deg", 1.0),
    ("pitch", 0.5, "pitch_deg", 1.0),
])
def test_control_directions(field, value, attr, sign):
    model = _make()
    model.reset(*ORIGIN, 3000.0, 90.0, 300.0, False)
    base = ControlInputs(throttle=model.trim_throttle, gear_down=False)
    ref = _run(model, 1.0, base)
    model.reset(*ORIGIN, 3000.0, 90.0, 300.0, False)
    ctl = ControlInputs(throttle=model.trim_throttle, gear_down=False, **{field: value})
    out = _run(model, 1.0, ctl)
    assert sign * (getattr(out, attr) - getattr(ref, attr)) > 3.0
    if field == "roll":
        assert out.aileron_right > out.aileron_left   # right TE up, left TE down
    if field == "pitch":
        assert out.elevator > ref.elevator


def test_yaw_right_turns_right_in_air():
    model = _make()
    model.reset(*ORIGIN, 3000.0, 90.0, 300.0, False)
    ctl = ControlInputs(throttle=model.trim_throttle, gear_down=False, yaw=0.5)
    s = _run(model, 2.0, ctl)
    assert s.heading_deg > 92.0
    assert s.rudder > 0.45
    assert abs(s.roll_deg) < 4.0


def test_yaw_release_settles_sideslip_in_air():
    model = _make()
    model.reset(*ORIGIN, 3000.0, 90.0, 430.0, False)
    hold = ControlInputs(throttle=model.trim_throttle, gear_down=False, yaw=0.6)
    _run(model, 3.0, hold)
    beta_after_hold = abs(model._get("aero/beta-deg"))
    assert beta_after_hold > 1.0
    coast = ControlInputs(throttle=model.trim_throttle, gear_down=False)
    _run(model, 6.0, coast)
    assert abs(model._get("aero/beta-deg")) < beta_after_hold * 0.6


def test_speedbrake_and_gear_commands():
    model = _make()
    model.reset(*ORIGIN, 3000.0, 90.0, 200.0, False)
    s = _run(model, 4.0, ControlInputs(throttle=model.trim_throttle, gear_down=False, speedbrake=1.0))
    assert s.speedbrake > 0.9
    # F-16 speedbrake FCS switch uses exact equality to 1; verify >=0.5 maps cleanly
    s_half = _run(model, 2.0, ControlInputs(throttle=model.trim_throttle, gear_down=False, speedbrake=0.6))
    assert s_half.speedbrake > 0.9
    s = _run(model, 12.0, ControlInputs(throttle=model.trim_throttle, gear_down=True))
    assert s.gear_pos > 0.9
    # Below 250 kt the F-16 FCS deploys trailing-edge flaps (negative = TE down)
    assert s.flaperon_left < -0.5 and s.flaperon_right < -0.5


def test_paused_does_not_advance():
    model = _make()
    s0 = model.reset(*ORIGIN, 3000.0, 90.0, 250.0, False)
    s1 = model.step(0.05, ControlInputs(paused=True))
    assert s1.sim_time_s == s0.sim_time_s == 0.0


def test_large_dt_is_clamped_and_substepped():
    model = _make()
    model.reset(*ORIGIN, 3000.0, 90.0, 250.0, False)
    s = model.step(5.0, ControlInputs(throttle=model.trim_throttle, gear_down=False))
    assert 0.05 <= s.sim_time_s <= 0.12
    s2 = model.step(float("nan"), ControlInputs())
    assert s2.sim_time_s == s.sim_time_s


def test_high_speed_pull_pitch_and_g_bounded():
    model = _make()
    model.reset(*ORIGIN, 3000.0, 90.0, 300.0, False)
    ctl = ControlInputs(throttle=1.0, afterburner=True, pitch=0.5, gear_down=False)
    max_pitch, max_g = -90.0, 0.0
    for _ in range(12 * 60):
        s = model.step(1 / 60, ctl)
        max_pitch = max(max_pitch, s.pitch_deg)
        max_g = max(max_g, abs(s.g_load))
    assert max_pitch < 84.0
    assert max_g < 9.0


def test_takeoff_rotation_and_climb():
    model = _make()
    model.reset(*ORIGIN, 600.0, 90.0, 0.0, True)
    peak_ias = 0.0
    for frame in range(22 * 60):
        gear = frame < 14 * 60
        pitch = 0.85 if frame >= 9 * 60 else 0.0
        s = model.step(
            1 / 60,
            ControlInputs(throttle=1.0, afterburner=True, pitch=pitch, gear_down=gear),
        )
        peak_ias = max(peak_ias, s.ias_kts)
    assert peak_ias > 120.0
    assert s.alt_agl_m > 150.0
    assert not s.on_ground


def test_full_roll_rate_sensible_at_cruise():
    model = _make()
    s0 = model.reset(*ORIGIN, 3000.0, 90.0, 300.0, False)
    ctl = ControlInputs(throttle=model.trim_throttle, roll=1.0, gear_down=False)
    total_roll = 0.0
    prev_phi = s0.roll_deg
    for _ in range(3 * 60):
        s = model.step(1 / 60, ctl)
        dphi = ((s.roll_deg - prev_phi + 180.0) % 360.0) - 180.0
        total_roll += dphi
        prev_phi = s.roll_deg
    rate = abs(total_roll) / 3.0
    assert 10.0 <= rate <= 220.0


def test_stationary_brake_throttle_ias_near_zero():
    model = _make()
    model.reset(*ORIGIN, 600.0, 90.0, 0.0, True)
    ctl = ControlInputs(throttle=0.95, brakes=1.0)
    for _ in range(180):
        s = model.step(1 / 60, ctl)
    assert s.ias_kts < 2.0
    assert s.mach < 0.02
    assert abs(s.vs_fpm) < 500


def test_vertical_speed_from_h_dot_fps():
    model = _make()
    s = model.reset(*ORIGIN, 3000.0, 90.0, 250.0, False)
    assert s.vs_fpm == pytest.approx(model._fdm["velocities/h-dot-fps"] * 60.0, rel=1e-3)


def test_takeoff_accel_not_spurious():
    model = _make()
    model.reset(*ORIGIN, 600.0, 90.0, 0.0, True)
    ctl = ControlInputs(throttle=1.0, afterburner=True)
    samples = []
    for _ in range(12 * 60):
        samples.append(model.step(1 / 60, ctl))
    t3 = samples[int(3 * 60) - 1].ias_kts
    t10 = samples[int(10 * 60) - 1].ias_kts
    assert 20.0 < t3 < 95.0
    assert 150.0 < t10 < 260.0


def test_hard_landing_triggers_crash():
    model = _make()
    model.reset(*ORIGIN, 3000.0, 90.0, 300.0, False)
    model._was_airborne = True
    f = model._fdm
    f["position/h-sl-ft"] = 620.0
    f["gear/wow"] = 1.0
    f["velocities/h-dot-fps"] = -40.0
    f["attitude/theta-deg"] = -18.0
    s = model._read_state()
    assert s.crashed


def test_landing_check_crash_logs_telemetry_once(caplog):
    model = _make()
    model.reset(*ORIGIN, 3000.0, 90.0, 250.0, False)
    model._was_airborne = True
    state = AircraftState(
        alt_agl_m=1.0,
        vs_fpm=-2000.0,
        gear_pos=1.0,
        ias_kts=150.0,
        pitch_deg=0.0,
        roll_deg=0.0,
        on_ground=True,
    )
    with caplog.at_level(logging.WARNING, logger="f22sim.flight"):
        model._evaluate_landing_crash(state)
        s = model._read_state()
    assert model.crash_reason == "excessive_sink_rate"
    assert s.crash_reason == model.crash_reason
    assert s.crash_details == model.crash_details
    assert "landing_check" in s.crash_details
    assert len([r for r in caplog.records if "CRASH" in r.getMessage()]) == 1
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="f22sim.flight"):
        model._read_state()
    assert not [r for r in caplog.records if "CRASH" in r.getMessage()]
    model.reset(*ORIGIN, 3000.0, 90.0, 250.0, False)
    assert model.crash_reason == ""
    assert model.crash_details == ""


def test_below_ground_crash_exposes_reason_and_logs_once(caplog):
    terrain_m = 600.0
    model = _make(terrain=lambda x, y: terrain_m)
    model.reset(*ORIGIN, 3000.0, 90.0, 250.0, False)
    model._fdm["position/h-sl-ft"] = (terrain_m - 0.5) / FT_TO_M
    with caplog.at_level(logging.WARNING, logger="f22sim.flight"):
        model._check_below_ground()
        s = model._read_state()
    assert model.crashed and s.crashed
    assert model.crash_reason == "terrain_strike"
    assert "below_ground" in model.crash_details
    assert len([r for r in caplog.records if "CRASH" in r.getMessage()]) == 1


def test_off_runway_roll_slower_than_runway():
    rw_cfg = {
        "flight": {"jsbsim_model": "f16", "rate_hz": 120},
        "location": {
            "runway": True,
            "runway_heading_deg": 90.0,
            "runway_length_m": 2000.0,
            "runway_width_m": 40.0,
        },
    }
    model_runway = _make(cfg=rw_cfg)
    model_runway.reset(*ORIGIN, 600.0, 90.0, 0.0, True)
    model_dirt = _make(cfg=rw_cfg)
    model_dirt.reset(*ORIGIN, 600.0, 0.0, 0.0, True)
    ctl = ControlInputs(throttle=1.0, afterburner=True)
    s_rw = _run(model_runway, 10.0, ctl)
    s_dirt = _run(model_dirt, 10.0, ctl)
    assert s_dirt.ias_kts < s_rw.ias_kts - 5.0


def test_crash_into_terrain_is_clamped():
    ground = {"v": 100.0}
    model = _make(terrain=lambda x, y: ground["v"])
    model.reset(*ORIGIN, 3000.0, 90.0, 300.0, False)
    ground["v"] = 3100.0
    s = _run(model, 2.0, ControlInputs(throttle=0.8, gear_down=False))
    assert s.crashed or s.alt_msl_m >= 3100.0 - 1.0
    assert _finite_state(s)


FLAT_ELEVATION_M = 702.0


def test_gear_stays_down_while_on_the_ground():
    model = _make(terrain=lambda x, y: FLAT_ELEVATION_M)
    model.reset(*ORIGIN, FLAT_ELEVATION_M, 58.0, 0.0, True)
    s = _run(model, 6.0, ControlInputs(throttle=0.0, gear_down=False))
    assert s.on_ground and s.gear_pos > 0.95


def test_ground_spawn_on_flat_ground_rests_on_gear_with_zero_rates():
    model = _make(terrain=lambda x, y: FLAT_ELEVATION_M)
    s = model.reset(*ORIGIN, FLAT_ELEVATION_M, 58.0, 0.0, True)
    assert s.on_ground and s.gear_pos == 1.0
    assert 1.0 < model.cg_height_m < 2.5
    assert s.alt_msl_m - model.cg_height_m == pytest.approx(FLAT_ELEVATION_M, abs=0.01)
    assert abs(s.roll_deg) < 0.1
    assert abs(s.pitch_deg) < 0.5
    assert s.ias_kts < 0.1
    f = model._fdm
    for name in ("velocities/p-rad_sec", "velocities/q-rad_sec", "velocities/r-rad_sec"):
        assert abs(f[name]) < 1e-4, name
    assert abs(f["velocities/vt-fps"]) < 1e-2
    assert abs(f["velocities/h-dot-fps"]) < 1e-2


def test_airborne_over_flat_ground_never_crashes():
    model = _make(terrain=lambda x, y: FLAT_ELEVATION_M)
    start = model.reset(*ORIGIN, 1500.0, 58.0, 250.0, False)
    ctl = ControlInputs(throttle=model.trim_throttle, gear_down=False)
    s = start
    for _ in range(120 * 60):
        s = model.step(1 / 60, ctl)
        assert not s.crashed
    assert not model.crashed
    assert s.alt_agl_m > 500.0
    assert abs(s.alt_msl_m - 1500.0) < 300.0


def test_hard_turn_near_600_kt_reaches_about_9g():
    """f16 JSBSim model, F-22 sim tuning: full stick back in a banked turn at ~600 kt IAS."""
    model = _make(terrain=lambda x, y: 0.0)
    model.reset(*ORIGIN, 3000.0, 90.0, 600.0, False)
    ctl = ControlInputs(throttle=1.0, afterburner=True, gear_down=False)
    _run(model, 3.0, ctl)
    peak = 0.0
    for i in range(60 * 8):
        s = model.step(1 / 60, ctl)
        ctl.roll = 1.0 if s.roll_deg < 62.0 else max(-1.0, min(1.0, (70.0 - s.roll_deg) * 0.05))
        ctl.pitch = 1.0 if s.roll_deg >= 62.0 else 0.0
        peak = max(peak, model._get("accelerations/Nz"))
    assert 8.5 <= peak <= 9.8, peak


def _pull_at_speed(cfg, kts=650.0, secs=10.0):
    model = _make(terrain=lambda x, y: 0.0, cfg=cfg)
    model.reset(*ORIGIN, 1500.0, 90.0, kts, False)
    ctl = ControlInputs(throttle=1.0, afterburner=True, gear_down=False, pitch=1.0)
    peak = 0.0
    s = None
    for _ in range(int(secs * 60)):
        s = model.step(1 / 60, ctl)
        peak = max(peak, s.g_load)
        if s.crashed:
            break
    return model, s, peak


def test_g_limiter_holds_full_stick_pull_near_9g_without_crash():
    model, s, peak = _pull_at_speed({"flight": {"rate_hz": 120}})
    assert not s.crashed
    assert peak < 9.5, peak


def test_sustained_over_9_5_g_crashes_as_over_g():
    cfg = {"flight": {"rate_hz": 120, "g_limit_soft_g": 40.0, "max_commanded_g": 45.0,
                      "high_speed_pitch_ref_kts": 5000.0}}
    model, s, peak = _pull_at_speed(cfg, 700.0)
    assert peak > 9.5
    assert s.crashed and model.crash_reason == "over_g"


def test_g_limiter_full_pull_banked_turn_has_no_pitch_buzz():
    model = _make(terrain=lambda x, y: 0.0)
    model.reset(*ORIGIN, 300.0, 90.0, 750.0, False)
    ctl = ControlInputs(throttle=1.0, afterburner=True, gear_down=False)
    _run(model, 3.0, ctl)
    cmds, gs = [], []
    for i in range(60 * 14):
        s = model.step(1 / 60, ctl)
        ctl.roll = 1.0 if s.roll_deg < 62.0 else max(-1.0, min(1.0, (70.0 - s.roll_deg) * 0.05))
        ctl.pitch = 1.0 if s.roll_deg >= 62.0 else 0.0
        if i >= 60 * 10:
            cmds.append(model._get("fcs/elevator-cmd-norm"))
            gs.append(model._get("accelerations/Nz"))
    assert not s.crashed
    assert max(cmds) - min(cmds) < 0.5, (min(cmds), max(cmds))
    assert max(gs) - min(gs) < 0.8, (min(gs), max(gs))
    assert 8.5 <= max(gs) < 9.5, max(gs)


def test_g_limiter_roll_taps_during_high_g_pull_do_not_buzz_stabilators():
    model = _make(terrain=lambda x, y: 0.0)
    model.reset(*ORIGIN, 2200.0, 90.0, 750.0, False)
    ctl = ControlInputs(throttle=1.0, afterburner=True, gear_down=False)
    _run(model, 2.0, ctl)
    stabs, gs, roll = [], [], 0.0
    t = 0.0
    for i in range(60 * 14):
        s = model.step(1 / 60, ctl)
        t += 1 / 60
        if t < 2.5:
            ctl.roll = max(-1.0, min(1.0, (65.0 - s.roll_deg) * 0.05))
            ctl.pitch = 1.0 if (s.roll_deg > 55.0 and t > 1.5) else 0.0
            continue
        ctl.pitch = 1.0
        want = (1.0 if (t - 2.5) % 2.0 < 0.3 else 0.0) * (1.0 if int((t - 2.5) / 2) % 2 == 0 else -1.0)
        roll += max(-0.05, min(0.05, want - roll))
        ctl.roll = roll
        if t > 4.0:
            stabs.append(model._get("fcs/elevator-pos-deg"))
            gs.append(model._get("accelerations/Nz"))
    assert not s.crashed
    assert max(stabs) - min(stabs) < 8.0, (min(stabs), max(stabs))
    assert max(gs) < 10.0, max(gs)


@pytest.mark.parametrize("kts,ab,min_decel", [
    (300.0, False, 15.0),
    (400.0, False, 30.0),
    (585.0, True, 45.0),
])
def test_speedbrake_slows_without_dropping_nose(kts, ab, min_decel):
    def run_profile(use_sb: bool):
        m = _make()
        m.reset(*ORIGIN, 3000.0, 90.0, kts, False)
        ctl = ControlInputs(throttle=1.0 if ab else m.trim_throttle, afterburner=ab, gear_down=False)
        if ab:
            ctl.pitch = 0.45
            _run(m, 2.0, ctl)
            ctl.pitch = 0.0
        pre = _run(m, 4.0, ctl)
        ctl.speedbrake = 1.0 if use_sb else 0.0
        ext1 = _run(m, 1.0, ctl)
        ext8 = _run(m, 7.0, ctl)
        ctl.speedbrake = 0.0
        ret2 = _run(m, 2.0, ctl)
        return pre, ext1, ext8, ret2, m

    pre, ext1, ext8, ret2, m = run_profile(True)
    _, _, ref8, _, _ = run_profile(False)
    assert m.model_source == "jsbsim-default"
    assert m._get("fcs/speedbrake-cmd-norm") == 0.0
    assert abs(ext1.pitch_deg - pre.pitch_deg) < 1.0
    assert abs(ext8.pitch_deg - pre.pitch_deg) < 1.0
    assert abs(ext1.aoa_deg - pre.aoa_deg) < 1.0
    assert abs(ret2.pitch_deg - ext8.pitch_deg) < 1.0
    assert ref8.ias_kts - ext8.ias_kts > min_decel


def test_speedbrake_gear_down_caps_at_43_deg():
    m = _make()
    m.reset(*ORIGIN, 3000.0, 90.0, 220.0, False)
    s = _run(m, 3.0, ControlInputs(throttle=m.trim_throttle, gear_down=True, speedbrake=1.0))
    assert s.speedbrake == pytest.approx(43.0 / 60.0, abs=0.02)



def _pull_peak_aoa(limit_off: bool, seconds: float = 4.0) -> tuple[float, float]:
    """JSBSim f16, 350 kt at 15,000 ft, full aft stick: (peak AoA deg, peak G)."""
    model = _make(terrain=lambda x, y: 0.0)
    model.reset(*ORIGIN, 4572.0, 90.0, 350.0, False)
    ctl = ControlInputs(throttle=model.trim_throttle, gear_down=False, pitch=1.0,
                        aoa_limit_off=limit_off)
    peak_aoa = peak_g = 0.0
    for _ in range(int(seconds * 60)):
        s = model.step(1 / 60, ctl)
        peak_aoa = max(peak_aoa, s.aoa_deg)
        peak_g = max(peak_g, s.g_load)
    return peak_aoa, peak_g


def test_aoa_limit_default_on_holds_alpha_below_25():
    aoa, _ = _pull_peak_aoa(False)
    assert aoa < 25.0


def test_aoa_limit_off_exceeds_25_and_reports_true_aoa():
    aoa, _ = _pull_peak_aoa(True)
    assert aoa > 25.0


def test_aoa_override_sets_fbw_flag_and_survives_reset():
    model = _make(terrain=lambda x, y: 0.0)
    model.reset(*ORIGIN, 4572.0, 90.0, 350.0, False)
    ctl = ControlInputs(throttle=model.trim_throttle, gear_down=False, aoa_limit_off=True)
    model.step(1 / 60, ctl)
    assert model.aoa_limit_off
    assert model._get("fcs/fbw-override") == 1.0
    model.reset(*ORIGIN, 4572.0, 90.0, 350.0, False)
    assert model._get("fcs/fbw-override") == 1.0
    model.step(1 / 60, ControlInputs(throttle=model.trim_throttle, gear_down=False))
    assert not model.aoa_limit_off
    assert model._get("fcs/fbw-override") == 0.0


def test_hud_aoa_not_clamped():
    model = _make(terrain=lambda x, y: 0.0)
    assert model._display_aoa_deg(95.0) == pytest.approx(95.0)
    assert model._display_aoa_deg(-120.0) == pytest.approx(-120.0)
