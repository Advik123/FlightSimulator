# Flight and input tuning

This document describes keyboard/joystick shaping and JSBSim command limiting added for a less arcade-like F-22 feel. All keys are optional; defaults are applied when omitted from `config.toml`.

## Problem (before)

| Scenario | Before |
|----------|--------|
| Full AB, stick back `0.5` for 12 s at 300 kt | Peak pitch **~90°**, peak \|G\| **~5.9** |
| Keyboard | Fast 2.5 unit/s ramps, full ±1 deflection immediately |
| High IAS | Same stick authority as on takeoff roll |

## After (default tuning)

| Scenario | After |
|----------|-------|
| Full AB, stick back `0.5` for 12 s at 300 kt | Peak pitch **~78°**, peak \|G\| **~4.5** |
| Keyboard (short tap) | Max deflection **~0.6** with expo; ramps to full after **2.5 s** hold |
| Low IAS (<120 kt) | Up to **12%** more pitch/roll authority for rotation |

## Keyboard controls

| Key | Action |
|-----|--------|
| W/S, Up/Down | Pitch (unchanged semantics) |
| A/D, Left/Right | Roll |
| Q/E | Yaw |
| `[` / `]` or Home / End | Pitch trim down / up (held, ramps) |
| Other keys | Unchanged (see `f22sim/input.py` docstring) |

Joystick/gamepad: unchanged — linear axis with deadzone + `expo` (not `keyboard_expo`).

## `config.toml` — `[input]`

| Key | Default | Description |
|-----|---------|-------------|
| `pitch_attack_rate` | 2.5 | Keyboard pitch ramp toward held deflection (units/s) |
| `pitch_return_rate` | 2.0 | Pitch return to centre when keys released |
| `roll_attack_rate` | 3.0 | Roll attack rate |
| `roll_return_rate` | 2.2 | Roll return rate |
| `yaw_attack_rate` | 1.8 | Yaw attack rate |
| `yaw_return_rate` | 2.4 | Yaw return rate |
| `keyboard_expo` | 0.25 | Expo on keyboard axis output |
| `keyboard_max_deflection` | 0.9 | Initial cap on keyboard axis magnitude |
| `keyboard_full_deflection_hold_s` | 1.0 | Hold time to reach full ±1 cap |
| `trim_rate` | 0.35 | Trim axis slew rate |
| `deadzone` | 0.08 | Joystick deadzone |
| `expo` | 0.35 | Joystick expo |
| `pitch_rate` / `roll_rate` / `yaw_rate` / `return_rate` | — | Legacy aliases for attack / all-axis return |

## `config.toml` — `[flight]`

Speed-dependent scaling runs in `FlightModel._apply_controls` before elevator/aileron commands reach the JSBSim FCS (JSBSim's built-in F-16 FBW FCS by default, or the legacy bundled F-22 FCS when `jsbsim_model = "f22"`).

| Key | Default | Description |
|-----|---------|-------------|
| `ias_authority_ref_kts` | 250 | Reference IAS for unity authority |
| `ias_authority_floor_kts` | 60 | Minimum IAS used in scaling |
| `ias_authority_exponent` | 0.65 | `(ref/ias)^exponent` curve |
| `pitch_authority_min` | 1.0 | Minimum pitch command scale at high IAS |
| `pitch_authority_max` | 1.35 | Maximum pitch scale (slow flight) |
| `roll_authority_min` | 0.65 | Minimum roll scale at high IAS |
| `roll_authority_max` | 1.15 | Maximum roll scale |
| `slow_ias_boost_kts` | 120 | Below this IAS, apply boost factor |
| `slow_ias_boost_factor` | 1.12 | Extra authority for takeoff / slow flight |
| `max_commanded_g` | 9.0 | Hard G reference for pitch-up limiting |
| `g_limit_soft_g` | 8.85 | Target (filtered) G of the G regulator that caps the nose-up command |
| `g_filter_tau_s` | 0.08 | Time constant (s) of the low-pass filter on G used by the limiter |
| `g_reg_ki` / `g_reg_kp` | 0.5 / 0.4 | Integral (per G per s) and proportional (per G) gains of the cap on nose-up command, as a fraction of full-stick authority |
| `g_backstop_offset_g` / `g_backstop_span_g` | 0.2 / 0.6 | Fast transient backstop: starts at `max_commanded_g` + offset and fades the command to zero over span |
| `max_pitch_up_aoa_deg` | 22 | AoA where nose-up command fades to zero |
| `aoa_limit_soft_deg` | 16 | Start AoA limiting |
| `high_pitch_attitude_soft_deg` | 55 | Start pitch-attitude limiting |
| `high_pitch_attitude_hard_deg` | 78 | Pitch attitude where nose-up fades out |
| `tvc` | true | Pitch thrust vectoring on the `f16` model (see below) |
| `tvc_max_deg` | 20 | Nozzle deflection limit |
| `tvc_rate_dps` | 60 | Nozzle slew rate |
| `tvc_stick_deadband` | 0.5 | Shaped stick fraction below which the nozzle stays centered; above it the nozzle ramps to full deflection |
| `tvc_full_authority_below_kts` / `tvc_zero_authority_above_kts` | 250 / 500 | IAS band where TVC authority fades from full to zero |

## Implementation notes

- **Types:** `ControlInputs.pitch_trim` reports trim position for HUD/diagnostics; trim is already merged into `pitch` in `InputManager.poll`.
- **FCS:** Shaping only scales pilot commands; JSBSim surface and pitch-rate loops are unchanged.
- **Joystick:** When keyboard axes are active, joystick axes for that channel are ignored (unchanged).

## Suggested `config.toml` snippet (optional)

```toml
[input]
pitch_attack_rate = 1.35
pitch_return_rate = 2.0
keyboard_max_deflection = 0.6
keyboard_full_deflection_hold_s = 2.5
keyboard_expo = 0.45
trim_rate = 0.35

[flight]
ias_authority_ref_kts = 160
pitch_authority_min = 0.38
high_pitch_attitude_hard_deg = 78
max_commanded_g = 9.0
```

## `app.py` / HUD (not changed in this pass)

- Optional: show pitch trim on HUD from `controls.pitch_trim`.
- Optional: add trim hints to on-screen help (`[` `]` / Home / End).

## F-22 1-G pitch autotrim

With the pitch stick centred the flight control law holds **1 G of path-normal load factor**, so the
jet keeps its flight path as speed, altitude and Mach change (no fixed-trim nose drift) without the
pilot trimming. Code: `f22sim/autotrim.py` (controller) and `FlightModel` in `f22sim/flight.py` (wiring).

Control law (runs once per `step()`):

```
n_meas  = Nz*cos(alpha) + Nx*sin(alpha) - bias        # path-normal G; bias tracks cos(gamma)+V*gamma_dot/g
e       = n_cmd - n_meas,  n_cmd = 1 + g_per_trim * manual_trim
I      += Ki * (ref_kts / TAS) * authority(IAS) * e * dt     # gated, clamped
trim_up = I + lowpass(Kp*e*authority - Kq*q)                 # Kq: pitch-rate damping
fcs/pitch-trim-cmd-norm = -trim_up                           # JSBSim elevator cmd is negative = nose up
```

The pilot stick still goes through the normal command path (`fcs/elevator-cmd-norm`) on top of the trim,
so authority is unchanged. The integrator **holds** while the stick is deflected (> `autotrim_stick_deadband`),
when AoA is above `aoa_limit_soft_deg` (limiter active), above 80 deg bank/pitch, and below `autotrim_min_ias_kts`
(fades in to full rate at `autotrim_full_ias_kts`). On the ground it bleeds to zero. It is seeded from
JSBSim's solved trim on every Reset (`FlightModel.reset`; `InputManager.reset_controls` restores the toggle).
Anti-windup: output clamped to `autotrim_trim_min/max` and the integrator stops integrating into a limit.

**Manual trim** (`[` `]`): with autotrim on it is no longer a stick offset; it biases the held load factor by
`autotrim_manual_g_per_trim` G per unit (full trim = 2 G / 0 G hold), so it still works and the integrator does not
fight it. With autotrim off it is the original stick offset and the solved JSBSim trim is restored.

Toggle: `[flight] autotrim = true|false` in `config.toml` (default on) and the `T` key in flight. The HUD trim
line shows `A/T ON|HOLD|STICK|AOA|LOW|GND|ATT|OFF`.

| Key (`[flight]`) | Default | Description |
|---|---|---|
| `autotrim` | true | Enable the autotrim |
| `autotrim_ki` | 1.5 | Integrator gain (trim per G*s at 300 kt TAS; scaled by 300/TAS) |
| `autotrim_kp` | 0.40 | Proportional gain (smoothed, tau 0.3 s) |
| `autotrim_kq` | 0.30 | Pitch-rate damping |
| `autotrim_stick_deadband` / `autotrim_stick_release` | 0.05 / 0.03 | Stick Schmitt trigger: holds above the first, resumes below the second |
| `autotrim_release_delay_s` / `autotrim_release_fade_s` | 0.8 / 2.0 | After release: loop off for the delay, then fades in |
| `autotrim_err_clip_g` | 0.5 | Load-factor error seen by the loop is limited to this |
| `autotrim_min_ias_kts` / `autotrim_full_ias_kts` | 90 / 130 | Low-speed freeze / full authority |
| `autotrim_trim_min` / `autotrim_trim_max` | -0.6 / 0.6 | Anti-windup limits |
| `autotrim_manual_g_per_trim` | 1.0 | G bias per unit manual trim |

### Bank-aware load command and freezes
The held load factor is `1/cos(bank)` G (capped at `autotrim_bank_max_g` = 2 G) below 90 deg of bank, and fades to 0 G
between 90 and 120 deg so an inverted jet is unloaded instead of being pulled toward the ground. When the AoA limiter
or near-vertical attitude freezes the integrator it can still **remove** nose-up trim (never add), so a frozen trim
cannot over-pull as dynamic pressure rises. The accelerometer-vs-kinematic bias filter only runs below 20 deg of bank
and is limited to +/-0.05 G (in a bank the kinematic value only sees the vertical-plane load).

## Roll (bank) hold

`f22sim/rollhold.py`. The JSBSim F-16 roll law is a pure roll-rate command; nothing holds bank, and the airframe has a
divergent spiral mode (about 10 s e-fold at Mach 1.1, where aileron authority is scheduled down to 15 %). JSBSim's
solved trim leaves about -0.18 deg of bank, and that seed grew into a steady right roll of 3-4 deg/s within a minute.
With the roll stick centred the hold levels the wings (bank below 6 deg at release) or holds the captured bank
(release bank plus 0.35 s of roll-rate lead), via a roll-rate demand `1.2 * bank_error` capped at 30 deg/s added to the
stick command; the stock rate loop provides the roll-rate damping. Stick deflection is a pure rate command as before.
Inactive on the ground, below 100 kt IAS and above 80 deg pitch.

Toggle: `[flight] roll_hold = true|false` (default on) and the `Y` key. HUD: `R/H LVL|HOLD|STICK|STBY|OFF`.
Keys: `rollhold_gain`, `rollhold_max_rate_deg`, `rollhold_level_deg`, `rollhold_stick_deadband`,
`rollhold_min_ias_kts`, `rollhold_max_pitch_deg`, `rollhold_lead_s`.

## Ground collision

`FlightModel._check_below_ground` crashes (`terrain_strike`) whenever the CG is below the terrain surface, computed from
MSL height and the terrain function directly rather than JSBSim's `position/h-agl-ft`. A failing terrain query now
returns the last good height instead of making the ground follow the jet (which kept AGL constant and hid the impact).

### Pull-and-release behaviour
After the stick returns to centre the airframe's own pitch rate and G are still decaying, and that error is not a trim
error. The loop therefore stays off for `autotrim_release_delay_s`, fades in over `autotrim_release_fade_s` (HUD
`A/T STICK -> HOLD -> ON`, one transition each, with a stick Schmitt trigger), and sees at most +/-0.5 G of error.
Ki was lowered 3.0 -> 1.5 and Kq raised 0.10 -> 0.30. `tests/test_pull_release.py` covers 160 kt to Mach 1.5.

## Airborne rudder (F-16 yaw FBW)

JSBSim's built-in F-16 yaw channel sums pilot command, yaw-trim, and ``fcs/yaw-load-pid`` into
``fcs/yaw-scheduler``, but both the PID and the rudder kinematic write ``fcs/rudder-pos-norm``.
In practice the surface stays near neutral (a few degrees) while ``fcs/yaw-scheduler`` tracks the
pedal, so heading/yaw response in the air is far weaker than the pedal command suggests.

For the default ``f16`` model, ``FlightModel`` rate-limits a pilot rudder command
(``_rudder_cmd_norm``, matching the stock 0.4 s rudder kinematic), reports that deflection on
:class:`AircraftState` for animation, and — while airborne with the hook reaction not used for the
speedbrake drag workaround — applies the missing rudder side-force/yaw-moment through
``external_reactions/hook`` using the stock F-16 ``CYdr`` / ``Cndr`` trim slopes. Ground steering,
pitch/roll command shaping, autotrim, roll-hold, and speedbrake behaviour are unchanged. With speed
brake deployed the hook carries drag only (rudder assist pauses until the brake retracts).

## Ground steering (rudder on the ground)

On the ground the rudder pedals drive the nose wheel: `_apply_controls` writes the yaw command to
`fcs/steer-cmd-norm`, and JSBSim multiplies it by the ground-speed schedule `fcs/scheduled-steer-pos-deg`
(80 deg at 10 fps, 15 deg at 50 fps, 2 deg at 150 fps). The rudder surface has almost no aerodynamic effect
at taxi speed, so steering is the only source of yaw there.

Before this fix, full or half rudder between about 15 and 60 kt held a steered turn with more than about 0.4 to
0.5 g of lateral acceleration (`v * yaw_rate`). The outer main gear unloaded, the jet rolled onto a wing
(about -35 deg bank) and the nose pitched down about 15 deg. The sideslip keeps building once the wheels start to
slide, so a limit that only reacts to measured lateral G comes too late; it has to bound the nose angle before the
slide starts. The same schedule is shared by the bundled F-16 and F-22 models, so both were affected.

`FlightModel._ground_steer_limit_deg` limits the nose angle while `on_ground` is true, and
`FlightModel._ground_steer_command` applies it to the pilot's yaw. The air path (`yaw` with `on_ground` false) and the
autoland path are not changed.

- The bicycle bound `atan(GROUND_STEER_MAX_LAT_G * g * wheelbase / v^2)` with `GROUND_STEER_MAX_LAT_G = 0.3` limits
  the nose angle. The wheelbase comes from the gear at rest (nose to main axle, about 3.6 m).
- Above 60 kt that bound is tighter than the jet's real yaw response, so the angle is held at
  `GROUND_STEER_FLOOR_DEG` (1 deg from 60 to 80 kt, 2 deg from 90 kt up). The floor keeps 90 kt and above at the
  schedule's own 2 deg.
- The nose angle is also capped at `GROUND_STEER_MAX_DEG = 30`. Without that cap the 80 deg nose angle at rest pins
  the jet at standstill: full rudder with 35 to 50% throttle pivoted it in place instead of letting it move.

Trade-off: at 40 to 80 kt the nose angle is now much smaller than before, so ground yaw rate is lower. Measured yaw
rate with full rudder went from 19.4 deg/s at 40 kt to 4.0 deg/s, and from 14.4 deg/s at 60 kt to 3.5 deg/s. At
100 and 120 kt the yaw rate is unchanged (4.3 and 3.6 deg/s).

Results, from `tests/test_ground_steer.py` and sustained 20 s holds:

| Case | Before | After |
|---|---|---|
| Half or full rudder, 15 to 60 kt on the ground, max bank | 34.6 to 35.5 deg | at most 2.5 deg |
| Same, max nose pitch | 14.5 to 14.9 deg | at most 0.7 deg |
| Full rudder from standstill, 35% / 50% throttle, 20 s | about 1 m, 406 / 748 deg of spin | 86 m / 247 m, 351 / 253 deg of turn |

Sustained holds of 20 s at 15 to 120 kt kept bank at or below 2.5 deg and pitch at or below 0.7 deg, with half and
full rudder. The jet stayed on the ground in every run.

## Quick-response tuning (JSBSim `f16` model)

Pitch authority no longer falls with speed (`pitch_authority_min = 1.0`), the G limiter is described below, and keyboard ramps/expo/caps were loosened. A full-stick banked turn near 600 kt IAS peaks at about 8.8 G; lower speeds are limited by lift (about 8 G at 450 kt, about 5 G at 300 kt). `tools/handling_bench.py` measures roll/pitch response and turn G headlessly (`--cfg flight.key=val` / `--cfg input.key=val` override defaults).

### 9 G limit and over-G crash

The nose-up limiter is a low-gain PI regulator on low-pass filtered G (`g_filter_tau_s`): a cap on the nose-up command (a fraction of full-stick authority) is integrated down while G is above `g_limit_soft_g` (8.85) and back up while below it, with a small proportional term. A narrow proportional taper would have loop gain around 30 against the F-16 pitch response and rings whenever roll inputs disturb G, so only a fast backstop (from `max_commanded_g` + 0.2 = 9.2 G, fading over 0.6 G) acts on transients such as the initial pull. Roll inputs at high G still move G physically (roughly 7.5 to 9.8 G for fast stick reversals; this also happens with the pitch command held constant) but the limiter no longer amplifies it into stabilator buzz. and above `high_speed_pitch_ref_kts` (640 kt IAS) pitch authority falls as `(ref/IAS)^3` so full stick does not saturate the F-16 FCS at very high dynamic pressure (that was the uncontrolled shake near 10 G). Load factor above 9.5 G accumulates "over-G" time (it drains at half rate below 9.5 G); 1.5 s of it ends the flight with crash reason `over_g` (HUD: `OVER G`).

## AoA limiter override (`O`)

`O` toggles the AoA limiter override. The default is limiter on. It is a cockpit-style switch, so Reset does not change it.

With the override off (`AOA LIMIT OFF` on the HUD, `LIM OFF` on the cockpit status MFD):

- `fcs/fbw-override` is set to 1 on the JSBSim `f16` model. This bypasses the F-16 FCS alpha limiter, the alpha elevator taper and the G-load PID.
- `FlightModel._shape_pitch_command(limit_aoa_g=False)` skips the sim's G regulator, the 16 deg / 22 deg AoA caps and the 45 deg nose-up cut. The IAS authority scaling still applies.
- The pitch-attitude fade (55 deg to 78 deg) still applies. Phase 2 later relaxes it for post-stall maneuvers.
- G is not capped, so the jet can pull well past 9 G.
- The HUD AoA is the true `aero/alpha-deg` wrapped to +/-180 deg, not clamped to 60 deg.
- The override only acts airborne. On the ground the limiter stays on.

## Pitch thrust vectoring

The stock JSBSim F-16 has no nozzle, so the sim drives one (`FlightModel._update_tvc`, `[flight] tvc`). It tilts the engine thrust vector through the JSBSim property `propulsion/engine/pitch-angle-rad`. The engine sits about 4.9 m aft of the CG, so the tilt gives a real pitch moment of thrust x arm x sin(deflection), and a small thrust component along the lift axis.

- The nozzle command is the shaped pitch command (after the speed, G, AoA and attitude limits) beyond `tvc_stick_deadband`, so ordinary pulls are unchanged and only hard pulls use the nozzle. A centered stick returns the nozzle to zero. With the AoA limiter on, the nozzle fades out as the limiter closes, and with the override off (`O`) it can pull the nose through the stall.
- Deflection is limited to `tvc_max_deg` and slewed at `tvc_rate_dps`.
- Authority is full below `tvc_full_authority_below_kts` and fades to zero by `tvc_zero_authority_above_kts`.
- The nozzle is locked at zero on the ground and while the gear is down or commanded down.
- `AircraftState.nozzle_pitch` (+1 = nose-up deflection) now carries the real nozzle, which drives the model's nozzle animation and the HUD `TVC` flag. With `tvc = false` the animation falls back to a fraction of the elevator.
- The legacy `jsbsim_model = "f22"` keeps its own native TVC and is not touched.
