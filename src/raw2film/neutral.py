"""Neutral ("no film look") conversion, built from the same three LUT stages as film.

The film pipeline runs: 2D input LUT (scene XYZ -> layer exposure, white balance
and exposure included), 1D density curve (on log10 exposure), effects, and a 3D
output LUT (density scaled by 1/4 -> display RGB). This module fills those same
three stages for a plain conversion, so both processors and every output path
(preview, export, CPU fallback) can use it without new shaders:

1. Input: white balance with a Bradford chromatic adaptation, a fixed matrix to
   linear Rec. 709, and a gentle gamut compression. White balance uses the same
   definition as the film path: grey lit at ``exp_kelvin``/``tint`` comes out
   neutral, so a setting judged here also stays neutral on film.
2. Density: the tone curve and the output gamma, so this stage already writes
   the final display values (scaled to 0..4, the range the output stage reads).
   The tone curve is fitted per photo to the camera's own JPEG rendering
   (camera_match), which also brings back the camera's exposure; without one, a
   fixed camera-like curve (CAMERA_LIKE) on raw2film's auto exposure.
3. Output: an identity, plus the display ICC transform when there is one.

Why the tone curve sits in stage 2: the GPU keeps the image between stages in
16-bit floats. Display values fit that well (steps of ~0.1 of an 8-bit level);
a log encoding of 17 stops did not (steps of ~0.5 level at mid grey), which
combed the histogram.
"""

import numpy as np
from PIL import Image, ImageCms
from scipy.interpolate import PchipInterpolator
from spectral_film_lut.core.color_processing import CCT_to_XYZ
from spectral_film_lut.core.color_space import GAMMA_FUNCTION_PEAK, GAMMA_FUNCTIONS

from raw2film.data import XYZ_TO_REC709

MID_GREY = 0.18
LOG2_MIN = np.log2(MID_GREY) - 11.0
"""Darkest level the shaper keeps apart (11 stops under mid grey)."""
LOG2_MAX = np.log2(MID_GREY) + 6.0
"""Brightest level the shaper keeps apart (6 stops over mid grey)."""
DENSITY_MAX = 4.0
"""Top of the value range the 3D LUT stage reads (its shader scales by 1/4)."""

CURVE_LOG2 = np.linspace(LOG2_MIN, LOG2_MAX, 69)
"""Scene levels (log2, quarter stops) a per-photo tone curve is given at."""

CAMERA_LIKE = {"pivot": 0.63, "shadow_slope": 1.51, "highlight_slope": 2.0, "softness": 2.56}
"""Fixed camera-like tone curve, fitted to a Nikon "Standard" rendering.

Log-odds of the output are linear in log2 input with ``shadow_slope`` in the
shadows and ``highlight_slope`` in the highlights, blending over ``softness``
stops around ``pivot`` (where the output is 1/2). Mid grey comes out at about
0.22 display-linear, the toe is deeper than a straight line and highlights
approach white about four stops over mid grey.
"""

# ACES-style gamut compression: distance from neutral at which compression starts,
# the distance that ends up on the gamut edge, and the curve's steepness.
GAMUT_THRESHOLD = np.array([0.815, 0.803, 0.880])
GAMUT_LIMIT = np.array([1.147, 1.264, 1.312])
GAMUT_POWER = 1.2

_BRADFORD = np.array(
    [
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ]
)


def _rec709_white_xyz() -> np.ndarray:
    """XYZ of Rec. 709 white (D65) with Y = 1."""
    white = np.linalg.solve(XYZ_TO_REC709.astype(np.float64), np.ones(3))
    return white / white[1]


def input_matrix(exp_kelvin: float, tint: float, exp_comp: float) -> np.ndarray:
    """Matrix from scene XYZ to white-balanced, exposed linear Rec. 709."""
    # Same grey as the film path's (Y = 0.18): tint is added in Oklab, so the
    # white point's chromaticity depends on the level it is computed at.
    grey = np.asarray(CCT_to_XYZ(exp_kelvin, MID_GREY, tint), dtype=np.float64).reshape(3)
    source_white = grey / grey[1]
    target_white = _rec709_white_xyz()
    source_cone = _BRADFORD @ source_white
    target_cone = _BRADFORD @ target_white
    adaptation = np.linalg.inv(_BRADFORD) @ np.diag(target_cone / source_cone) @ _BRADFORD
    matrix = XYZ_TO_REC709.astype(np.float64) @ adaptation
    # Grey at the white balance (Y = 0.18) lands on 0.18 * 2^exp_comp in every channel.
    grey_rgb = matrix @ grey
    return matrix * (MID_GREY * 2.0**exp_comp / grey_rgb.mean())


def gamut_compress(rgb: np.ndarray) -> np.ndarray:
    """Pull colours outside Rec. 709 gently back inside, keeping their hue.

    Works on ratios to the largest channel, so it scales with brightness (as
    the 2D LUT stage requires). Colours far outside are clipped afterwards.
    """
    rgb = np.asarray(rgb, dtype=np.float64)
    achromatic = rgb.max(axis=-1, keepdims=True)
    safe = np.where(achromatic > 0, achromatic, 1.0)
    distance = np.where(achromatic > 0, (achromatic - rgb) / safe, 0.0)

    t, limit, p = GAMUT_THRESHOLD, GAMUT_LIMIT, GAMUT_POWER
    scale = (limit - t) / (((1 - t) / (limit - t)) ** -p - 1) ** (1 / p)
    over = np.maximum(distance - t, 0.0)
    compressed = np.where(distance > t, t + over / (1 + (over / scale) ** p) ** (1 / p), distance)
    result = achromatic - compressed * achromatic
    return np.where(achromatic > 0, np.maximum(result, 0.0), 0.0)


def input_lut(exp_kelvin: float, tint: float, exp_comp: float, size: int = 129) -> np.ndarray:
    """2D chromaticity LUT for the input stage (see ``shaders/lut_2d.wgsl``).

    Entry [i, j] is the output for the chromaticity x = i/(size-1),
    y = j/(size-1) at X + Y + Z = 1; the stage multiplies by X + Y + Z.
    """
    matrix = input_matrix(exp_kelvin, tint, exp_comp)
    coords = np.linspace(0.0, 1.0, size)
    x, y = np.meshgrid(coords, coords, indexing="ij")
    xyz = np.stack((x, y, 1.0 - x - y), axis=-1)
    rgb = xyz @ matrix.T
    return gamut_compress(rgb).astype(np.float32)


def density_curve(curve=None, gamma_func: str = "sRGB", size: int = 1024) -> np.ndarray:
    """1D curve for the density stage: log10 scene value -> display value x DENSITY_MAX.

    Applies the tone curve (per photo, or the fixed camera-like one) and the
    output gamma. Shape (4, size): row 0 holds the log10 positions, rows 1-3 the
    outputs.
    """
    log2_values = np.linspace(LOG2_MIN, LOG2_MAX, size)
    peak = GAMMA_FUNCTION_PEAK.get(gamma_func, 1.0)
    encode = GAMMA_FUNCTIONS.get(gamma_func, GAMMA_FUNCTIONS["sRGB"])
    display = np.clip(encode(tone_curve(2.0**log2_values, curve) * peak), 0.0, 1.0)
    output = display * DENSITY_MAX
    return np.vstack((log2_values * np.log10(2.0), output, output, output)).astype(np.float32)


ENCODE_LOG10_MIN = -7.0
"""Darkest display-linear level the gamma-encoding curve resolves (10^-7)."""

PRESERVE_COLOUR = True
"""Apply the tone curve to each pixel's brightest channel and keep its colour
ratios (see ``ratio_curves``), instead of to each channel on its own."""

WHITE_FADE = (0.35, 1.0)
"""Display-linear levels (of the brightest channel) between which bright
colours fade from colour-preserving to the per-channel curve, which takes
them to white as a camera does. 0.35 is about level 160 of 255."""


def ratio_curves(curve=None, gamma_func: str = "sRGB", size: int = 1024):
    """Build the two 1D curves of the colour-preserving density stage.

    A tone curve applied to each channel on its own steepens the differences
    between channels wherever the curve is steeper than linear in log terms
    (the shadows and mid-tones of a dark scene): colours, warm light most of
    all, come out far more saturated than the camera renders them. Instead the
    stage looks up the curve for the brightest channel only, scales all three
    channels by the same factor, and then applies the output gamma. Towards the
    top (WHITE_FADE) the result blends into the per-channel curve's, so bright
    lights and skies fade to white instead of staying fully saturated:

    1. ``tone``: log10 scene value -> display-linear value (shape (4, size), as
       density_curve; only the brightest channel is looked up in it).
    2. ``encode``: log10 display-linear value -> display value x DENSITY_MAX.
    """
    log2_values = np.linspace(LOG2_MIN, LOG2_MAX, size)
    peak = GAMMA_FUNCTION_PEAK.get(gamma_func, 1.0)
    linear = np.clip(tone_curve(2.0**log2_values, curve) * peak, 0.0, peak)
    tone = np.vstack((log2_values * np.log10(2.0), linear, linear, linear))

    encode_size = 4096
    log10_values = np.linspace(ENCODE_LOG10_MIN, np.log10(max(peak, 1.0)), encode_size)
    encode = GAMMA_FUNCTIONS.get(gamma_func, GAMMA_FUNCTIONS["sRGB"])
    display = np.clip(encode(10.0**log10_values), 0.0, 1.0) * DENSITY_MAX
    encoded = np.vstack((log10_values, display, display, display))
    return tone.astype(np.float32), encoded.astype(np.float32)


def white_fade_weight(level):
    """Share of the per-channel curve at a display-linear level (smoothstep over WHITE_FADE)."""
    start, end = WHITE_FADE
    t = np.clip((level - start) / (end - start), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def apply_ratio_curves(log_image: np.ndarray, tone: np.ndarray, encoded: np.ndarray) -> np.ndarray:
    """Apply ``ratio_curves`` to an image of log10 values (..., 3): the CPU path.

    The GPU does the same in shaders/lut_1d.wgsl.
    """
    brightest = log_image.max(axis=-1, keepdims=True)
    level = np.interp(brightest, tone[0], tone[1]).astype(log_image.dtype)
    # Display-linear result: the brightest channel's level, the others below
    # it by as much as they were in the scene...
    keep_ratio = level * np.power(10.0, log_image - brightest, dtype=log_image.dtype)
    # ...fading into the per-channel curve (towards white) at the top.
    per_channel = np.interp(log_image, tone[0], tone[1]).astype(log_image.dtype)
    weight = white_fade_weight(level)
    linear = keep_ratio + weight * (per_channel - keep_ratio)
    out_log = np.log10(np.maximum(linear, 1e-30))
    flat = out_log.reshape(-1)
    result = np.interp(flat, encoded[0], encoded[1]).astype(log_image.dtype)
    return result.reshape(log_image.shape)


def camera_like_curve(linear: np.ndarray) -> np.ndarray:
    """Apply the fixed camera-like tone curve: scene-linear -> display-linear (0..1)."""
    linear = np.maximum(np.asarray(linear, dtype=np.float64), 1e-12)
    p = CAMERA_LIKE
    stops = np.log2(linear) - np.log2(p["pivot"])
    w = p["softness"]
    log_odds = p["highlight_slope"] * stops - (
        p["shadow_slope"] - p["highlight_slope"]
    ) * w * np.logaddexp2(0.0, -stops / w)
    return 1.0 / (1.0 + 2.0**-log_odds)


def tone_curve(linear: np.ndarray, curve=None) -> np.ndarray:
    """Tone curve: scene-linear -> display-linear (0..1).

    Args:
        linear: Scene-linear values.
        curve: Per-photo curve as display-linear values at CURVE_LOG2, or None
            for the fixed camera-like curve.

    """
    if curve is None:
        return camera_like_curve(linear)
    log2 = np.log2(np.maximum(np.asarray(linear, dtype=np.float64), 1e-12))
    # Monotone cubic between the points: no overshoot, no kinks in the slope.
    spline = PchipInterpolator(CURVE_LOG2, np.asarray(curve, dtype=np.float64), extrapolate=False)
    inside = np.clip(log2, CURVE_LOG2[0], CURVE_LOG2[-1])
    values = spline(inside)
    return np.where(log2 < CURVE_LOG2[0], curve[0] * 2.0 ** (log2 - CURVE_LOG2[0]), values)


def apply_icc_to_lut(lut: np.ndarray, icc_transform) -> np.ndarray:
    """Apply a display ICC transform to a 3D LUT, as the film output LUT does."""
    if icc_transform is None:
        return lut
    lut_u8 = (np.clip(lut, 0, 1) * 255).astype(np.uint8)
    shape = lut_u8.shape
    image = Image.fromarray(lut_u8.reshape(shape[0], -1, shape[-1]))
    ImageCms.applyTransform(image, icc_transform, inPlace=True)
    return (np.array(image, np.uint8).reshape(shape) / 255.0).astype(np.float32)


def output_lut(icc_transform=None, size: int = 65) -> np.ndarray:
    """3D LUT for the output stage: display values in, display ICC applied if any."""
    channel = np.linspace(0.0, 1.0, size)
    r, g, b = np.meshgrid(channel, channel, channel, indexing="ij")
    lut = np.stack((r, g, b), axis=-1).astype(np.float32)
    return apply_icc_to_lut(lut, icc_transform)
