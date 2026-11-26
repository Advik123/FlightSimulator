import numpy as np

from f22sim.shaders.material import _runway_array, runway_card_array


def test_runway_card_texture_is_grey_pavement_across_width():
    rgb = runway_card_array(_runway_array())
    assert rgb.shape[:2] == (2048, 256)  # V (rows) along length, U (columns) across width
    lum = rgb.mean(axis=2) / 255.0
    interior = lum[:, 12:-12]
    assert (interior > 0.9).mean() < 0.10, "white fraction across the strip must stay small"
    assert 0.4 < np.median(interior) < 0.7
    # Only the thin threshold bars may be full-width white; never ~800 m bands.
    assert (lum.mean(axis=1) > 0.8).mean() < 0.03


def test_no_long_white_run_along_any_column():
    """A touchdown-zone stripe once ran ~560 m (225 rows) as a solid white band."""
    lum = runway_card_array(_runway_array()).mean(axis=2) / 255.0
    white = lum > 0.9
    for col in range(8, white.shape[1] - 8):  # skip the continuous edge lines
        run = best = 0
        for v in white[:, col]:
            run = run + 1 if v else 0
            best = max(best, run)
        assert best < 40, f"column {col} has a {best}-row white run (~{best * 2.5:.0f} m)"
