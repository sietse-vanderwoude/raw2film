"""Tests for the neutral (no film look) conversion and the settings migration."""

import numpy as np
import pytest
from spectral_film_lut.core.color_processing import CCT_to_XYZ
from spectral_film_lut.core.utils import multi_channel_interp
from spectral_film_lut.core.xy_lut import apply_2d_lut

from raw2film import neutral
from raw2film.ui.settings import SettingsMixin
from raw2film.utils import apply_lut_tetrahedral


def _grey(kelvin, tint):
    return np.asarray(CCT_to_XYZ(kelvin, neutral.MID_GREY, tint), np.float32).reshape(1, 1, 3)


@pytest.mark.component
@pytest.mark.parametrize(("kelvin", "tint"), [(6000, 0.0), (3200, 0.0), (7500, 0.3), (2800, -0.5)])
def test_white_balanced_grey_is_neutral_mid_grey(kelvin, tint):
    """Grey lit at the chosen Kelvin/Tint comes out neutral at 0.18, like on film."""
    rgb = apply_2d_lut(_grey(kelvin, tint), neutral.input_lut(kelvin, tint, 0.0)).ravel()
    assert rgb == pytest.approx([0.18, 0.18, 0.18], abs=1e-3)


@pytest.mark.component
def test_exposure_compensation_doubles_per_stop():
    """+1 stop doubles the linear values."""
    rgb = apply_2d_lut(_grey(6000, 0), neutral.input_lut(6000, 0, 1.0)).ravel()
    assert rgb == pytest.approx([0.36, 0.36, 0.36], abs=2e-3)


@pytest.mark.component
def test_in_gamut_colours_follow_the_matrix():
    """Ordinary colours are untouched by the gamut compression."""
    xyz = np.array([[[0.30, 0.27, 0.20]]], np.float32)
    lut_rgb = apply_2d_lut(xyz, neutral.input_lut(6000, 0, 0)).ravel()
    matrix_rgb = neutral.input_matrix(6000, 0, 0) @ xyz.ravel()
    assert lut_rgb == pytest.approx(matrix_rgb, rel=1e-3)


@pytest.mark.component
def test_gamut_compression_keeps_values_non_negative():
    """Colours far outside Rec. 709 never produce negative channels."""
    rgb = neutral.gamut_compress(np.array([[1.0, -0.4, 0.2], [0.5, 0.5, 0.5], [-1, -1, -1]]))
    assert (rgb >= 0).all()
    assert rgb[1] == pytest.approx([0.5, 0.5, 0.5])
    assert rgb[0][0] == pytest.approx(1.0)


@pytest.mark.component
def test_tone_curve_keeps_mid_grey_and_rolls_off():
    """Mid grey is unchanged; highlights approach white smoothly without clipping."""
    values = neutral.tone_curve(np.array([0.0, 0.18, 0.45, 1.0, 4.0, 100.0]))
    assert values[:3] == pytest.approx([0.0, 0.18, 0.45])
    assert np.all(np.diff(values) >= 0)
    assert values[3] < 1.0
    assert values[-1] == pytest.approx(1.0)


@pytest.mark.component
def test_full_chain_mid_grey_lands_on_srgb_mid_grey():
    """Shaper plus output LUT put 0.18 at the standard sRGB encoding of 0.18."""
    log_value = np.log10(np.full((1, 1, 3), 0.18, np.float32))
    shaped = multi_channel_interp(log_value, neutral.density_curve()).astype(np.float32)
    display = apply_lut_tetrahedral(shaped, neutral.output_lut("sRGB"), 0.25).ravel()
    assert display == pytest.approx([0.4614] * 3, abs=3e-3)


@pytest.mark.component
def test_density_curve_covers_the_lut_range():
    """The shaper spans exactly the 0..4 range the output stage reads."""
    curve = neutral.density_curve()
    assert curve.shape[0] == 4
    assert curve[1, 0] == pytest.approx(0.0)
    assert curve[1, -1] == pytest.approx(neutral.DENSITY_MAX)


@pytest.mark.component
def test_migration_keeps_film_look_for_old_settings():
    """Settings saved before the option keep the film look; newer values are kept."""
    params = {"old.raf": {"exp_comp": 1}, "new.raf": {"film_look": False}}
    SettingsMixin.migrate_image_params(params)
    assert params["old.raf"]["film_look"] is True
    assert params["new.raf"]["film_look"] is False
