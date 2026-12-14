"""Tests for the neutral (no film look) conversion and the settings migration."""

import itertools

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
def test_camera_like_curve_shape():
    """Deep toe, mid grey a little brighter, highlights approach white smoothly."""
    values = neutral.tone_curve(np.array([0.0, 0.18 / 16, 0.18, 0.18 * 16, 100.0]))
    assert values[0] == pytest.approx(0.0, abs=1e-9)
    assert values[1] < 0.18 / 16 / 2  # toe: shadows darker than a straight line
    assert 0.2 < values[2] < 0.24
    assert 0.95 < values[3] < 1.0
    assert values[-1] == pytest.approx(1.0, abs=1e-3)
    assert np.all(np.diff(values) > 0)


@pytest.mark.component
def test_per_photo_curve_is_interpolated_in_stops():
    """A per-photo curve given at CURVE_LOG2 is used between and beyond its points."""
    curve = tuple(np.linspace(0.0, 1.0, len(neutral.CURVE_LOG2)))
    mid = 2.0 ** ((neutral.CURVE_LOG2[10] + neutral.CURVE_LOG2[11]) / 2)
    values = neutral.tone_curve(np.array([mid, 1e-9, 1e9]), curve)
    assert values[0] == pytest.approx((curve[10] + curve[11]) / 2)
    assert values[1:] == pytest.approx([0.0, 1.0])


@pytest.mark.component
def test_full_chain_matches_the_tone_curve():
    """Curve stage plus output LUT put mid grey where the tone curve says (sRGB)."""
    log_value = np.log10(np.full((1, 1, 3), 0.18, np.float32))
    shaped = multi_channel_interp(log_value, neutral.density_curve()).astype(np.float32)
    display = apply_lut_tetrahedral(shaped, neutral.output_lut(), 0.25).ravel()
    linear = float(neutral.tone_curve(0.18))
    expected = 1.055 * linear ** (1 / 2.4) - 0.055
    assert display == pytest.approx([expected] * 3, abs=3e-3)


def _srgb_decode(v):
    v = np.asarray(v, dtype=np.float64)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def test_colour_preserving_curve_matches_per_channel_on_greys():
    """On neutral pixels the colour-preserving curve gives the per-channel curve's result."""
    greys = np.log10(np.geomspace(0.002, 2.0, 50, dtype=np.float32))
    log_image = np.repeat(greys[None, :, None], 3, axis=2)
    tone, encoded = neutral.ratio_curves()
    ours = neutral.apply_ratio_curves(log_image, tone, encoded)
    per_channel = multi_channel_interp(log_image, neutral.density_curve())
    np.testing.assert_allclose(ours, per_channel, atol=4e-3 * neutral.DENSITY_MAX)


def test_colour_preserving_curve_keeps_colour_ratios():
    """Below the fade to white, display-linear channel ratios are the scene's ratios."""
    scene = np.array([[[0.15, 0.06, 0.015], [0.05, 0.08, 0.11], [0.02, 0.012, 0.004]]], np.float32)
    assert neutral.tone_curve(scene.max()) < neutral.WHITE_FADE[0]
    tone, encoded = neutral.ratio_curves()
    display = neutral.apply_ratio_curves(np.log10(scene), tone, encoded) / neutral.DENSITY_MAX
    linear = _srgb_decode(display)
    np.testing.assert_allclose(
        linear / linear.max(-1, keepdims=True), scene / scene.max(-1, keepdims=True), rtol=0.02
    )
    # and the brightest channel follows the tone curve
    np.testing.assert_allclose(linear.max(-1), neutral.tone_curve(scene.max(-1)), rtol=0.02)


def test_bright_colours_fade_towards_white():
    """Bright saturated colours end up as the per-channel curve has them: paler."""
    tone, encoded = neutral.ratio_curves()
    levels = [0.18, 0.5, 1.0, 2.0, 4.0]
    saturations = []
    for level in levels:
        scene = np.array([[[level, 0.6 * level, 0.2 * level]]], np.float32)
        linear = _srgb_decode(
            neutral.apply_ratio_curves(np.log10(scene), tone, encoded) / neutral.DENSITY_MAX
        ).ravel()
        saturations.append(1 - linear.min() / linear.max())
    assert saturations[0] == pytest.approx(0.8, abs=0.02)  # ratio kept in the mid-tones
    assert all(a >= b - 0.03 for a, b in itertools.pairwise(saturations))
    assert saturations[-1] < saturations[0] - 0.5
    per_channel = _srgb_decode(
        multi_channel_interp(
            np.log10(np.array([[[4.0, 2.4, 0.8]]], np.float32)), neutral.density_curve()
        )
        / neutral.DENSITY_MAX
    ).ravel()
    assert saturations[-1] == pytest.approx(1 - per_channel.min() / per_channel.max(), abs=0.03)


@pytest.mark.component
def test_density_curve_covers_the_lut_range():
    """The curve stage spans the 0..4 range the output stage reads."""
    curve = neutral.density_curve()
    assert curve.shape[0] == 4
    assert curve[1, 0] == pytest.approx(0.0, abs=1e-3)
    assert curve[1, -1] == pytest.approx(neutral.DENSITY_MAX, rel=2e-3)


@pytest.mark.component
def test_16_bit_intermediate_does_not_comb_the_histogram():
    """Through a 16-bit float step between stages (as on the GPU), levels stay even.

    With a log encoding in that step, levels alternated between more and fewer
    pixels than their neighbours.
    """
    scene = 2.0 ** np.linspace(np.log2(0.18) - 3, np.log2(0.18) + 1.5, 200_000)
    log_value = np.log10(np.repeat(scene[None, :, None], 3, axis=2)).astype(np.float32)
    stage = multi_channel_interp(log_value, neutral.density_curve()).astype(np.float16)
    display = apply_lut_tetrahedral(stage.astype(np.float32), neutral.output_lut(), 0.25)
    levels = np.round(display[0, :, 1] * 255).astype(int)
    counts = np.bincount(levels)[levels.min() + 2 : levels.max() - 2]
    smooth = np.convolve(counts, np.ones(5) / 5, "same")[2:-2]
    assert np.all(counts > 0)
    # Old log encoding: 0.14 on average; display values: 0.007.
    assert np.abs(counts[2:-2] / smooth - 1).mean() < 0.05


@pytest.mark.component
def test_migration_keeps_film_look_for_old_settings():
    """Settings saved before the option keep the film look; newer values are kept."""
    params = {
        "old.raf": {"exp_comp": 1},
        "new.raf": {"film_look": True, "camera_exposure": True},
        "neutral.raf": {"film_look": False},
    }
    SettingsMixin.migrate_image_params(params)
    assert params["old.raf"]["film_look"] is True
    assert params["new.raf"]["film_look"] is True
    # Older film photos keep auto exposure, older neutral ones the camera's.
    assert params["old.raf"]["camera_exposure"] is False
    assert params["neutral.raf"]["camera_exposure"] is True
    assert params["new.raf"]["camera_exposure"] is True
