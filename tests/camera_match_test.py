"""Tests for matching the neutral conversion to the camera's rendering."""

import numpy as np
import pytest
from PIL import Image

from raw2film import camera_match, neutral


def _scene(height=600, width=900, seed=1):
    """Smooth synthetic scene luminance spanning about ten stops."""
    rng = np.random.default_rng(seed)
    coarse = rng.normal(0, 1.6, (12, 18))
    log2 = np.asarray(
        Image.fromarray(coarse.astype(np.float32)).resize((width, height), Image.BICUBIC)
    )
    return (0.18 * 2.0**log2).astype(np.float32)


def _encode(linear):
    linear = np.clip(linear, 0, 1)
    encoded = np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)
    return np.round(np.repeat(encoded[..., None], 3, axis=-1) * 255).astype(np.uint8)


@pytest.mark.parametrize("camera_stops", [-3.0, 0.0, 1.5])
def test_fit_recovers_the_camera_exposure_and_curve(camera_stops):
    """A camera rendering darker or brighter than auto exposure is followed."""
    scene = _scene()
    rendering = _encode(neutral.camera_like_curve(scene * 2.0**camera_stops))
    pairs = camera_match.measure(scene, rendering)
    assert pairs is not None
    curve, shift = camera_match.fit_curve(*pairs)
    assert shift == pytest.approx(camera_stops, abs=0.1)
    x = np.array([0.18 / 4, 0.18, 0.18 * 2])
    expected = neutral.camera_like_curve(x * 2.0**camera_stops)
    assert neutral.tone_curve(x, curve) == pytest.approx(expected, rel=0.06)


def test_fit_follows_a_different_curve_shape():
    """Where the photo has tones, the fitted shape follows the camera's own curve."""
    scene = _scene()
    camera_curve = lambda x: np.clip(x * 1.3, 0, 1) ** 1.15  # noqa: E731
    pairs = camera_match.measure(scene, _encode(camera_curve(scene)))
    curve, _ = camera_match.fit_curve(*pairs)
    x = np.array([0.18 / 2, 0.18, 0.3])
    assert neutral.tone_curve(x, curve) == pytest.approx(camera_curve(x), rel=0.06)
    assert np.all(np.diff(curve) >= 0)


def test_rotated_and_border_cropped_rendering_lines_up():
    """Embedded JPEGs are stored unrotated and leave out a few border pixels."""
    scene = _scene(900, 600)  # portrait, as the raw decode delivers it
    landscape = np.rot90(scene, -1)
    cropped = landscape[6:-6, 8:-8]  # camera leaves out the borders
    rendering = _encode(neutral.camera_like_curve(cropped))
    pairs = camera_match.measure(scene, rendering, full_size=(600, 900))
    assert pairs is not None
    _, shift = camera_match.fit_curve(*pairs)
    assert shift == pytest.approx(0.0, abs=0.1)


def test_unrelated_rendering_is_rejected():
    """A rendering of another picture (edited, other crop...) is not used."""
    rendering = _encode(neutral.camera_like_curve(_scene(seed=7)))
    assert camera_match.measure(_scene(seed=1), rendering) is None


def test_unreadable_file_gives_no_curve(tmp_path):
    """Without a readable raw file the fixed camera-like curve is used."""
    path = tmp_path / "broken.NEF"
    path.write_bytes(b"not a raw file")
    assert camera_match.camera_curve(str(path)) is None


def test_letterboxed_thumbnail_off_centre_lines_up():
    """A tiny 4:3 thumbnail with uneven black bars around a 3:2 photo is used."""
    scene = _scene(600, 900)
    small = np.asarray(Image.fromarray(scene).resize((160, 107), Image.BOX))
    rendering = np.zeros((120, 160, 3), np.uint8)
    rendering[8:115] = _encode(neutral.camera_like_curve(small * 2.0**-2))
    pairs = camera_match.measure(scene, rendering)
    assert pairs is not None
    _, shift = camera_match.fit_curve(*pairs)
    assert shift == pytest.approx(-2.0, abs=0.15)
