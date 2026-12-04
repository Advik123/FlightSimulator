from f22sim import envelope as env


def test_max_mach_sourced_below_36k():
    assert env.max_mach_at_altitude(0.0) == env.F22_MAX_MACH
    assert env.max_mach_at_altitude(36000.0) == env.F22_MAX_MACH


def test_max_mach_tapers_to_supercruise_at_ceiling():
    assert abs(env.max_mach_at_altitude(env.F22_SERVICE_CEILING_FT)
               - env.F22_SUPERCRUISE_MACH) < 1e-9


def test_afterburner_cut_at_cap():
    assert env.afterburner_allowed(1.0, 0.0)
    assert not env.afterburner_allowed(2.25, 0.0)


def test_stall_speed_sea_level_reasonable():
    vs = env.stall_speed_kts(0.0)
    assert 100.0 < vs < 180.0


def test_stall_speed_rises_with_altitude():
    assert env.stall_speed_kts(30000.0) > env.stall_speed_kts(0.0)
