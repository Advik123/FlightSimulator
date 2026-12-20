"""Rudder bench for airborne holds (after fix)."""
from tests.test_flight import _make, _run, ORIGIN
from f22sim.types import ControlInputs


def bench(speed_kts: float, yaw: float, seconds: float = 4.0) -> None:
    model = _make()
    model.reset(*ORIGIN, 3000.0, 90.0, speed_kts, False)
    _run(model, 5.0, ControlInputs(throttle=model.trim_throttle, gear_down=False))
    h0 = model._last_state.heading_deg
    g = model._get
    ctl = ControlInputs(throttle=model.trim_throttle, gear_down=False, yaw=yaw)
    _run(model, seconds, ctl)
    s = model._last_state
    print(
        f"speed={speed_kts} yaw={yaw} dh={s.heading_deg - h0:.2f} "
        f"beta={g('aero/beta-deg'):.2f} bank={s.roll_deg:.2f} rudder={s.rudder:.3f}"
    )
    print(
        f"  rudder_cmd={g('fcs/rudder-cmd-norm'):.3f} "
        f"scheduler={g('fcs/yaw-scheduler'):.3f} "
        f"fcs_pos={g('fcs/rudder-pos-norm'):.3f}"
    )


if __name__ == "__main__":
    for sp, y in ((430, 0.6), (430, 1.0), (250, 0.6)):
        bench(sp, y)