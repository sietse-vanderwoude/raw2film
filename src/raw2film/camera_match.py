"""Match the neutral conversion to the camera's own rendering of a photo.

Raw files carry the camera's JPEG rendering of the photo, but not the tone
curve or exposure the camera used for it. This module measures them from that
JPEG: it compares raw2film's scene luminance (after its auto exposure) with
the JPEG's luminance, pixel by pixel, on small aligned copies of both, and
turns that into a tone curve for the neutral conversion's output stage.

The fit has two parts:

1. Exposure: how many stops the fixed camera-like curve has to be shifted to
   follow the JPEG. This brings back the camera's exposure (so a dark shot
   stays dark) in place of raw2film's auto exposure.
2. Shape: a smooth correction on top of the shifted curve where the photo has
   enough pixels to measure it; elsewhere (tones the photo does not contain,
   clipped highlights) the shifted camera-like curve is kept.
3. Monotone: in log-odds, where camera curves are close to straight lines
   (slope 1.5-2), the curve is made to rise at least MIN_SLOPE everywhere by
   weighted isotonic regression, then smoothed. Measurements disturbed by noise
   or JPEG quantization (zig-zags near black in small thumbnails) are averaged
   with their neighbours instead of flattening a range of tones into one value.

Everything runs once per photo, on a half-size decode (about 0.3 s).
"""

import io
import logging
import os
from functools import lru_cache

import numpy as np
import rawpy
from PIL import Image

from raw2film import neutral

logger = logging.getLogger(__name__)

FIT_WIDTH = 512
"""Width of the aligned copies the curve is fitted on."""
MIN_CORRELATION = 0.65
"""Alignment quality below which the rendering is not trusted (other crop, edited...).

A photo's own rendering scores 0.95 on full-size JPEGs and 0.74-0.95 on tiny,
dark thumbnails (160x120 on Leica DNGs); unrelated pictures mostly score below
0.4 (a neighbouring frame of the same scene can score up to 0.83).
"""
MIN_PIXELS = 2000
"""Pixels needed (unclipped, measurable) for a fit at all."""
CONFIDENT_PIXELS = 0.004
"""Share of the pixels at which a quarter-stop bin's measurement is half trusted."""
SMOOTHING = 2.0
"""Smoothing of the shape correction, in quarter stops."""
MIN_SLOPE = 0.6
"""Least rise of the curve, in log2-odds of output per stop of input."""
DARKEST_MEASURED = 0.002
"""JPEG luminance (display-linear) below which 8-bit steps make the data unreliable."""

_LUMINANCE = np.array([0.2126, 0.7152, 0.0722])


def _srgb_decode(encoded: np.ndarray) -> np.ndarray:
    return np.where(encoded <= 0.04045, encoded / 12.92, ((encoded + 0.055) / 1.055) ** 2.4)


def _resize(channel: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    image = Image.fromarray(np.ascontiguousarray(channel, dtype=np.float32))
    return np.asarray(image.resize(size, Image.BOX), dtype=np.float64)


def _embedded_rendering(raw) -> np.ndarray | None:
    """Return the camera's rendering as 8-bit RGB, at about 2-4x FIT_WIDTH."""
    try:
        thumb = raw.extract_thumb()
    except Exception:  # no or unsupported embedded image
        return None
    if thumb.format == rawpy.ThumbFormat.JPEG:
        image = Image.open(io.BytesIO(thumb.data))
        image.draft("RGB", (FIT_WIDTH * 2, FIT_WIDTH * 2))
        return np.asarray(image.convert("RGB"))
    if thumb.format == rawpy.ThumbFormat.BITMAP:
        return np.asarray(thumb.data)[..., :3]
    return None


def _crop_like(scene: np.ndarray, full_width: int, rendering_width: int) -> np.ndarray:
    """Crop the scene to the rendering's area, for a rendering a few pixels smaller.

    Cameras leave a few border pixels out of their JPEG (4256 of 4288 on a
    D700). When the JPEG is the full image at a power-of-two scale, crop the
    same border (centred) so the two line up.
    """
    ratio = full_width / rendering_width
    scale = 2.0 ** round(np.log2(ratio))
    if not 1.0 <= ratio / scale < 1.03:
        return scene
    keep = rendering_width * scale / full_width
    height, width = scene.shape
    crop_y = round(height * (1 - keep) / 2)
    crop_x = round(width * (1 - keep) / 2)
    return scene[crop_y : height - crop_y or None, crop_x : width - crop_x or None]


def _photo_windows(rendering: np.ndarray, aspect: float):
    """Candidate crops of a rendering to a photo of ``aspect`` (width / height).

    Small thumbnails often have a fixed shape (160x120 on Leica DNGs) with the
    photo letterboxed or pillarboxed in it, not always centred. Every position
    of a window of the photo's shape is a candidate; the caller keeps the one
    that lines up best.
    """
    height, width = rendering.shape[:2]
    if abs(np.log((width / height) / aspect)) < 0.02:
        yield rendering
        return
    if width / height < aspect:  # too tall: bars above and below
        content = round(width / aspect)
        if content < 0.5 * height:
            return
        for first in range(height - content + 1):
            yield rendering[first : first + content]
    else:  # too wide: bars left and right
        content = round(height * aspect)
        if content < 0.5 * width:
            return
        for first in range(width - content + 1):
            yield rendering[:, first : first + content]


def measure(scene_luminance: np.ndarray, rendering: np.ndarray, full_size=None):
    """Pair up scene and camera luminance on aligned small copies.

    Args:
        scene_luminance: raw2film's scene luminance (Y), any orientation.
        rendering: The camera's 8-bit RGB rendering.
        full_size: (width, height) of the full raw image in the scene's
            orientation, if known, to crop the borders the camera left out.

    Returns:
        (scene, camera) display-linear luminance of the pixels that are not
        clipped in the rendering, or None when the two do not line up.

    """
    best = align(scene_luminance, rendering, full_size)
    if best is None or not best[0] >= MIN_CORRELATION:
        return None
    _, scene, camera, clipped = best
    usable = (clipped < 0.01) & (scene > 0) & (camera > DARKEST_MEASURED)
    if usable.sum() < MIN_PIXELS:
        return None
    return scene[usable], camera[usable]


def align(scene_luminance: np.ndarray, rendering: np.ndarray, full_size=None):
    """Find the orientation and crop where the rendering lines up with the scene.

    Returns:
        (correlation, scene, camera, clipped) on small aligned copies, or None.

    """
    best = None
    for turns in (0, 1, 3, 2):
        turned = np.rot90(scene_luminance, turns)
        small_scene = None  # windows of one orientation share their shape
        for content in _photo_windows(rendering, turned.shape[1] / turned.shape[0]):
            camera = _srgb_decode(content.astype(np.float64) / 255.0) @ _LUMINANCE
            width = min(FIT_WIDTH, camera.shape[1])
            size = (width, round(width * camera.shape[0] / camera.shape[1]))
            if small_scene is None:
                scene = turned
                if full_size is not None:
                    full_width = full_size[1] if turns % 2 else full_size[0]
                    scene = _crop_like(scene, full_width, camera.shape[1])
                small_scene = _resize(scene, size)
            small_camera = _resize(camera, size)
            # Judge the alignment on pixels the 8-bit rendering resolves.
            measurable = (small_camera > DARKEST_MEASURED) & (small_scene > 0)
            if measurable.sum() < MIN_PIXELS:
                continue
            correlation = np.corrcoef(
                np.log(small_scene[measurable]), np.log(small_camera[measurable])
            )[0, 1]
            if best is None or correlation > best[0]:
                clipped = (content.max(axis=-1) >= 250).astype(np.float64)
                best = (correlation, small_scene, small_camera, _resize(clipped, size))
    return best


def _smooth(values: np.ndarray, sigma: float) -> np.ndarray:
    radius = int(np.ceil(3 * sigma))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    return np.convolve(np.pad(values, radius, mode="edge"), kernel / kernel.sum(), "valid")


def _log_odds(y):
    y = np.clip(np.asarray(y, dtype=np.float64), 1e-7, 1 - 1e-7)
    return np.log2(y / (1 - y))


def _isotonic(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted least-squares non-decreasing fit (pool adjacent violators)."""
    blocks = []  # [mean, weight, length]
    for value, weight in zip(values, weights, strict=True):
        blocks.append([value, weight, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            mean_b, weight_b, length_b = blocks.pop()
            mean_a, weight_a, length_a = blocks.pop()
            total = weight_a + weight_b
            blocks.append(
                [(mean_a * weight_a + mean_b * weight_b) / total, total, length_a + length_b]
            )
    return np.concatenate([np.full(length, mean) for mean, _, length in blocks])


def fit_curve(scene: np.ndarray, camera: np.ndarray) -> tuple[tuple[float, ...], float]:
    """Fit a tone curve (display-linear at neutral.CURVE_LOG2) to measured pairs.

    Returns:
        The curve, and the exposure shift (stops) of the camera-like curve in it.

    """
    grid = neutral.CURVE_LOG2
    step = grid[1] - grid[0]
    edges = np.append(grid - step / 2, grid[-1] + step / 2)
    bins = np.digitize(np.log2(scene), edges) - 1
    inside = (bins >= 0) & (bins < len(grid))
    bins, values = bins[inside], camera[inside]
    counts = np.bincount(bins, minlength=len(grid)).astype(np.float64)
    medians = np.full(len(grid), np.nan)
    for index in np.flatnonzero(counts >= 20):
        medians[index] = np.median(values[bins == index])
    measured = np.isfinite(medians)
    weights = np.sqrt(counts[measured])

    # 1. Exposure: shift of the camera-like curve that follows the JPEG best.
    def misfit(shift):
        model = neutral.camera_like_curve(2.0 ** (grid[measured] + shift))
        return np.sum(weights * (np.log2(model) - np.log2(medians[measured])) ** 2)

    shifts = np.arange(-8.0, 8.0, 0.05)
    shift = shifts[np.argmin([misfit(s) for s in shifts])]
    base = neutral.camera_like_curve(2.0 ** (grid + shift))

    # 2. Shape: smoothed correction where the measurement is trusted.
    confidence = counts / (counts + CONFIDENT_PIXELS * len(scene))
    confidence[~measured] = 0.0
    residual = np.zeros(len(grid))
    residual[measured] = np.log2(medians[measured]) - np.log2(base[measured])
    trust = _smooth(confidence, SMOOTHING)
    correction = _smooth(confidence * residual, SMOOTHING) / np.maximum(trust, 1e-9)
    correction *= np.clip(trust / 0.5, 0.0, 1.0)
    log_odds = _log_odds(base * 2.0**correction)

    # 3. Monotone with a least slope: isotonic on what is left after the least
    # rise. Where that had to pool points, smooth the kinks it leaves; then
    # isotonic once more, which keeps the result rising everywhere.
    excess = log_odds - MIN_SLOPE * grid
    monotone = _isotonic(excess, 0.05 + confidence)
    pooled = _smooth((np.abs(monotone - excess) > 1e-9).astype(np.float64), SMOOTHING)
    pooled = np.clip(pooled * 3.0, 0.0, 1.0)
    monotone += pooled * (_smooth(monotone, SMOOTHING) - monotone)
    excess = _isotonic(monotone, 0.05 + confidence)
    log_odds = excess + MIN_SLOPE * grid

    curve = 1.0 / (1.0 + 2.0**-log_odds)
    return tuple(float(v) for v in curve), float(shift)


@lru_cache(maxsize=256)
def _camera_curve_cached(path: str, _mtime: float):
    # Imported here: raw_conversion and effects import each other, which only
    # works when effects is imported first.
    from raw2film.raw_conversion import raw_to_linear

    with rawpy.imread(path) as raw:
        rendering = _embedded_rendering(raw)
        sizes = raw.sizes
    if rendering is None:
        return None
    scene = raw_to_linear(path, half_size=True)[..., 1]  # XYZ: Y is luminance
    full_size = (sizes.width, sizes.height)
    if (scene.shape[1] > scene.shape[0]) != (full_size[0] > full_size[1]):
        full_size = full_size[::-1]
    pairs = measure(scene, rendering, full_size)
    if pairs is None:
        return None
    return fit_curve(*pairs)


def camera_match(path: str):
    """(curve, exposure shift in stops) matching the camera's rendering, or None.

    None when the file has no usable embedded rendering: then the fixed
    camera-like curve on auto exposure is used.
    """
    try:
        return _camera_curve_cached(path, os.path.getmtime(path))
    except Exception:
        logger.warning("Could not match the camera rendering of %s", path, exc_info=True)
        return None


def shift_curve(curve, stops: float) -> tuple[float, ...]:
    """Return the same curve for a scene ``stops`` brighter (values at CURVE_LOG2)."""
    moved = neutral.tone_curve(2.0 ** (neutral.CURVE_LOG2 + stops), curve)
    return tuple(float(v) for v in moved)


def camera_curve(path: str):
    """Tone curve matching the camera's rendering of a raw file, or None."""
    match = camera_match(path)
    return None if match is None else match[0]


def camera_exposure(path: str) -> float:
    """Return the stops from raw2film's auto exposure to the camera's (0 if unknown)."""
    match = camera_match(path)
    return 0.0 if match is None else match[1]
