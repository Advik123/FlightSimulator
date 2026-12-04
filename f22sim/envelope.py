"""F-22A speed envelope: published figures plus computed reference speeds.

Sourced (public Lockheed Martin / USAF data):
  - Max speed Mach 2.25, supercruise Mach 1.76, service ceiling 65,000 ft,
    g limits +9.0 / -3.0, empty 43,340 lb, MTOW 83,500 lb, wing area 840 ft^2,
    F119 thrust 35,000 lbf class each.

Estimated (NOT published; labelled as such in code and docs):
  - Clean-wing CLmax, approach and rotation speeds at a typical weight.
  - Stall speed is computed from the sourced wing area and weight with the
    estimated CLmax, using ISA density.
"""
from __future__ import annotations

import math

FT_PER_M = 1.0 / 0.3048
FPS_TO_KTS = 1.0 / 1.68781

# --- sourced ---------------------------------------------------------------
F22_MAX_MACH = 2.25
F22_SUPERCRUISE_MACH = 1.76
F22_SERVICE_CEILING_FT = 65000.0
F22_G_LIMIT_POS = 9.0
F22_G_LIMIT_NEG = -3.0
F22_EMPTY_WEIGHT_LB = 43340.0
F22_MTOW_LB = 83500.0
F22_WING_AREA_FT2 = 840.0

# --- estimated (ballpark, tunable) -----------------------------------------
F22_CLMAX_CLEAN_EST = 1.3        # estimate; not published
F22_TYPICAL_GROSS_LB_EST = 64840.0   # published "gross weight" figure, used as typical
F22_APPROACH_MARGIN_EST = 1.3    # approach speed ~ 1.3 x Vs (common fighter rule)
F22_ROTATE_MARGIN_EST = 1.2      # rotation ~ 1.2 x Vs

# Mach cap above the high-altitude thrust-limited band is a model assumption:
# full Mach 2.25 below this altitude, linearly down to supercruise Mach at ceiling.
MACH_CAP_FULL_ALT_FT = 36000.0


def isa_density_slug_ft3(alt_ft: float) -> float:
    """ISA air density in slug/ft^3 (troposphere + lower stratosphere)."""
    alt = max(0.0, min(alt_ft, 82000.0))
    if alt <= 36089.0:
        t_ratio = 1.0 - 6.8756e-6 * alt
        return 0.0023769 * t_ratio ** 4.2559
    return 0.0023769 * 0.2971 * math.exp(-(alt - 36089.0) / 20806.0)


def stall_speed_kts(alt_ft: float, weight_lb: float = F22_TYPICAL_GROSS_LB_EST,
                    cl_max: float = F22_CLMAX_CLEAN_EST) -> float:
    """1-g stall speed (KTAS), from L = W = 0.5 rho V^2 S CLmax."""
    rho = isa_density_slug_ft3(alt_ft)
    v_fps = math.sqrt(2.0 * weight_lb / (rho * F22_WING_AREA_FT2 * cl_max))
    return v_fps * FPS_TO_KTS


def approach_speed_kts(weight_lb: float = F22_TYPICAL_GROSS_LB_EST) -> float:
    """Estimated approach IAS at sea level (estimate, not published)."""
    return F22_APPROACH_MARGIN_EST * stall_speed_kts(0.0, weight_lb)


def rotation_speed_kts(weight_lb: float = F22_MTOW_LB) -> float:
    """Estimated rotation IAS at sea level (estimate, not published)."""
    return F22_ROTATE_MARGIN_EST * stall_speed_kts(0.0, weight_lb)


def max_mach_at_altitude(alt_ft: float) -> float:
    """Mach ceiling for the throttle cap at a given altitude (model assumption)."""
    if alt_ft <= MACH_CAP_FULL_ALT_FT:
        return F22_MAX_MACH
    span = F22_SERVICE_CEILING_FT - MACH_CAP_FULL_ALT_FT
    frac = min(1.0, (alt_ft - MACH_CAP_FULL_ALT_FT) / span)
    return F22_MAX_MACH + frac * (F22_SUPERCRUISE_MACH - F22_MAX_MACH)


def afterburner_allowed(mach: float, alt_ft: float, margin: float = 0.01) -> bool:
    """False once Mach is at or above the altitude cap, so AB is cut."""
    return mach < max_mach_at_altitude(alt_ft) - margin


def summary(alt_ft: float = 0.0, weight_lb: float = F22_TYPICAL_GROSS_LB_EST) -> dict:
    return {
        "max_mach": F22_MAX_MACH,
        "supercruise_mach": F22_SUPERCRUISE_MACH,
        "max_mach_at_alt": max_mach_at_altitude(alt_ft),
        "service_ceiling_ft": F22_SERVICE_CEILING_FT,
        "stall_kts_at_alt": stall_speed_kts(alt_ft, weight_lb),
        "approach_kts_est": approach_speed_kts(weight_lb),
        "rotation_kts_est": rotation_speed_kts(),
    }
