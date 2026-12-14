"""Tests for reconstructing blown highlights from the unclipped channels."""

import numpy as np
import pytest

from raw2film import highlights

CEILINGS = np.array([0.6, 0.5, 1.0], dtype=np.float32)


def _blob(colour, size=120, radius=25, peak=4.0, centre=(60, 60)):
    """Make a light of one colour whose centre is far brighter than the clipping level."""
    y, x = np.mgrid[:size, :size]
    distance = np.hypot(y - centre[0], x - centre[1])
    brightness = 0.05 + peak * np.exp(-((distance / radius) ** 2))
    return brightness[..., None] * np.asarray(colour, dtype=np.float32)


def test_unclipped_image_is_unchanged():
    """Photos without blown highlights are left alone."""
    rgb = np.random.default_rng(0).uniform(0, 0.4, (50, 60, 3)).astype(np.float32)
    before = rgb.copy()
    highlights.reconstruct(rgb, CEILINGS)
    np.testing.assert_array_equal(rgb, before)


def test_values_above_a_ceiling_are_clamped_first():
    """The raw data cannot hold more than the clipping level; values beyond it are noise."""
    rgb = np.full((40, 40, 3), 0.1, dtype=np.float32)
    rgb[10:12, 10:12] = [5.0, 5.0, 5.0]
    highlights.reconstruct(rgb, CEILINGS)
    assert rgb.max() <= 1.0 + 1e-6


def test_blown_light_keeps_the_colour_of_its_border():
    """An orange lamp whose red clipped comes out orange, not the colour of green and blue."""
    orange = np.array([0.30, 0.15, 0.05], dtype=np.float32)
    rgb = _blob(orange)
    highlights.reconstruct(rgb, CEILINGS)
    centre = rgb[60, 60]
    assert centre[0] > CEILINGS[0]  # red rebuilt above its clipping level
    assert centre[0] > centre[1] > centre[2]  # still orange


def test_each_blown_area_gets_its_own_colour():
    """A white window and a red lamp in one photo do not take each other's colour."""
    white = np.array([0.2, 0.2, 0.2], dtype=np.float32)
    red = np.array([0.3, 0.08, 0.05], dtype=np.float32)
    rgb = np.concatenate((_blob(white, peak=6.0), _blob(red)), axis=1)
    highlights.reconstruct(rgb, CEILINGS)
    window, lamp = rgb[60, 60], rgb[60, 180]
    assert window.max() / window.min() < 1.5  # roughly neutral
    assert lamp[0] / lamp[1] > 2.0  # clearly red


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_reconstruction_only_raises_clipped_channels(dtype):
    """Only clipped channels change, and never downwards."""
    rgb = _blob(np.array([0.30, 0.15, 0.05]), peak=3.0).astype(dtype)
    clamped = np.minimum(rgb, CEILINGS.astype(dtype))
    highlights.reconstruct(rgb, CEILINGS)
    assert (rgb >= clamped - 1e-6).all()
    unclipped = (clamped < highlights.CLIPPED * CEILINGS).all(axis=-1)
    np.testing.assert_array_equal(rgb[unclipped], clamped[unclipped])
