"""Tests for luminance and colour noise reduction on linear XYZ."""

import numpy as np
import pytest

from raw2film import denoise


def _scene(height=256, width=256):
    """Make a grey step edge next to a red patch, with sensor-like noise."""
    y = np.full((height, width), 0.05, np.float32)
    y[:, width // 2 :] = 0.2
    xyz = np.stack([y * denoise.WHITE_X, y, y * denoise.WHITE_Z], axis=-1)
    xyz[: height // 4, : width // 4] = (0.12, 0.08, 0.02)  # a reddish patch
    rng = np.random.default_rng(3)
    sigma = np.sqrt(0.0004 * xyz + 0.00002)  # shot + read noise
    noisy = xyz + rng.normal(0, 1, xyz.shape).astype(np.float32) * sigma
    return xyz, noisy.astype(np.float32)


def test_noise_model_recovers_signal_dependent_noise():
    """sigma^2 = a * level + b is measured from the photo itself."""
    rng = np.random.default_rng(0)
    level = rng.uniform(0.01, 0.5, 400_000).astype(np.float32)
    detail = rng.normal(0, 1, level.size) * np.sqrt(0.001 * level + 0.0001)
    a, b = denoise.fit_noise_model(detail, level)
    assert a == pytest.approx(0.001, rel=0.15)
    assert b == pytest.approx(0.0001, rel=0.3)


def test_luminance_noise_is_reduced_and_edges_kept():
    """Flat areas get much calmer; the step edge stays sharp and means stay."""
    clean, noisy = _scene()
    out = denoise.denoise(noisy, luma=5)
    flat = (slice(80, 250), slice(10, 110))
    assert out[flat][..., 1].std() < 0.5 * noisy[flat][..., 1].std()
    assert out[flat][..., 1].mean() == pytest.approx(clean[flat][..., 1].mean(), rel=0.03)
    edge = out[100:200, 126:130, 1].mean(axis=0)
    # Still a step, not a ramp.
    assert edge[0] < 0.08
    assert edge[-1] > 0.17


def test_colour_noise_is_reduced_without_bleeding():
    """Colour differences smooth out but the red patch keeps its colour edge."""
    clean, noisy = _scene()
    out = denoise.denoise(noisy, chroma=6)

    def colour(img):
        return img[..., 0] / denoise.WHITE_X - img[..., 1]

    grey = (slice(80, 250), slice(140, 250))
    assert colour(out)[grey].std() < 0.5 * colour(noisy)[grey].std()
    assert colour(out)[10:50, 10:50].mean() == pytest.approx(
        colour(clean)[10:50, 10:50].mean(), rel=0.1
    )
    # Just outside the red patch the grey stays grey.
    assert abs(colour(out)[10:50, 70:80].mean()) < 0.01


def test_zero_strength_returns_the_image_unchanged():
    """Off means off: no work and no change."""
    _, noisy = _scene()
    assert denoise.denoise(noisy) is noisy
