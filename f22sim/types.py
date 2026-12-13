"""Shared data types for the F-22 flight simulator."""
from dataclasses import dataclass


@dataclass
class ControlInputs:
    pitch: float = 0.0      # -1..1, +1 = stick back (nose up)
    roll: float = 0.0       # -1..1, +1 = roll right
    yaw: float = 0.0        # -1..1, +1 = yaw right
    throttle: float = 0.0   # 0..1
    afterburner: bool = False
    gear_down: bool = True
    brakes: float = 0.0     # 0..1
    speedbrake: float = 0.0 # 0..1
    pitch_trim: float = 0.0   # -1..1, added to pitch stick (nose-up positive)
    autotrim: bool | None = None   # 1-G autotrim on/off; None = use the flight model default
    roll_hold: bool | None = None  # bank-attitude hold on/off; None = use the flight model default
    autoland: bool | None = None   # virtual-runway auto-land; None = off
    paused: bool = False
    reset: bool = False     # one-shot


@dataclass
class AircraftState:
    lat_deg: float = 0.0
    lon_deg: float = 0.0
    alt_msl_m: float = 0.0
    alt_agl_m: float = 0.0
    x_m: float = 0.0        # local east
    y_m: float = 0.0        # local north
    z_m: float = 0.0        # up, MSL meters
    heading_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    tas_mps: float = 0.0
    ias_kts: float = 0.0
    mach: float = 0.0
    vs_mps: float = 0.0
    g_load: float = 1.0
    aoa_deg: float = 0.0
    throttle_pos: float = 0.0
    on_ground: bool = True
    elevator: float = 0.0        # stabilators symmetric, +1 = trailing edge up
    aileron_left: float = 0.0    # +1 = trailing edge up
    aileron_right: float = 0.0
    flaperon_left: float = 0.0
    flaperon_right: float = 0.0
    rudder: float = 0.0          # +1 = trailing edge left (yaw right)
    lef: float = 0.0             # 0..1, 1 = fully down
    nozzle_pitch: float = 0.0    # -1..1
    speedbrake: float = 0.0      # 0..1
    gear_pos: float = 1.0        # 0 = up, 1 = down
    sim_time_s: float = 0.0
    vs_fpm: float = 0.0          # vertical speed, ft/min (+ climb)
    crashed: bool = False
    crash_reason: str = ""
    crash_details: str = ""
