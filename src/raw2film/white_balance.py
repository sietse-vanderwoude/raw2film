"""The camera's "as shot" white balance, expressed in raw2film's Kelvin and Tint.

Raw files store the camera's white balance as channel multipliers. A surface the
camera rendered white therefore has raw values proportional to 1 / multipliers.
Taking that through raw2film's own decoding (rawpy with the daylight
multipliers, then the camera matrix to XYZ) gives the colour that should come
out neutral; the Kelvin/Tint pair raw2film maps to that colour is the as-shot
white balance. It uses the same definition of white balance as the neutral and
film conversions (grey lit at Kelvin/Tint at Y = 0.18 comes out neutral).

DNGs with two colour matrices follow the DNG standard instead (see dng_color):
the camera's white is converted with the matrices blended for the white
balance being found, which takes a few rounds.
"""

import logging
import os
from functools import lru_cache

import numpy as np
import rawpy
from scipy.optimize import minimize
from spectral_film_lut.core.color_processing import CCT_to_XYZ

from raw2film import dng_color

logger = logging.getLogger(__name__)

FALLBACK = (6000.0, 0.0)
"""Kelvin and Tint when a raw file has no usable white balance data."""
KELVIN_RANGE = (2700.0, 16000.0)
"""Range of the Kelvin slider."""
TINT_RANGE = (-1.0, 1.0)
"""Range of the Tint slider."""

_SRGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ]
)


def neutral_xyz(cam_xyz, daylight_multipliers, camera_multipliers) -> np.ndarray:
    """XYZ, in raw2film's decoding, of a surface the camera rendered white.

    Args:
        cam_xyz: Camera-from-XYZ matrix (rawpy ``rgb_xyz_matrix``, first 3 rows).
        daylight_multipliers: rawpy ``daylight_whitebalance`` (R, G, B, ...),
            which raw2film decodes with.
        camera_multipliers: rawpy ``camera_whitebalance`` (R, G, B, ...), as shot.

    """
    cam_rgb = np.asarray(cam_xyz, dtype=np.float64)[:3] @ _SRGB_TO_XYZ
    cam_rgb /= cam_rgb.sum(axis=1, keepdims=True)  # normalised like libraw does
    cam_to_xyz = _SRGB_TO_XYZ @ np.linalg.pinv(cam_rgb)
    daylight = np.asarray(daylight_multipliers[:3], dtype=np.float64)
    camera = np.asarray(camera_multipliers[:3], dtype=np.float64)
    return cam_to_xyz @ ((daylight / daylight[1]) / (camera / camera[1]))


def _xy(xyz) -> np.ndarray:
    xyz = np.asarray(xyz, dtype=np.float64).ravel()
    return xyz[:2] / xyz.sum()


def kelvin_tint_for_xyz(xyz) -> tuple[float, float]:
    """Find the Kelvin/Tint whose grey has the chromaticity of ``xyz``."""
    target = _xy(xyz)

    def error(params):
        kelvin, tint = params[0] * 1000.0, params[1]
        return float(np.sum((_xy(CCT_to_XYZ(kelvin, 0.18, tint)) - target) ** 2)) * 1e6

    best = None
    for start_kelvin in (3.0, 5.5, 9.0):
        result = minimize(
            error,
            [start_kelvin, 0.0],
            method="Nelder-Mead",
            options={"xatol": 1e-4, "fatol": 1e-9},
        )
        if best is None or result.fun < best.fun:
            best = result
    kelvin = float(np.clip(best.x[0] * 1000.0, *KELVIN_RANGE))
    tint = float(np.clip(best.x[1], *TINT_RANGE))
    return round(kelvin), round(tint, 3)


def matches(a, b) -> bool:
    """Whether two (Kelvin, Tint) pairs are the same up to the sliders' steps."""
    return abs(a[0] - b[0]) <= 0.008 * b[0] and abs(a[1] - b[1]) < 0.006


@lru_cache(maxsize=512)
def _as_shot_cached(path: str, _mtime: float) -> tuple[float, float]:
    with rawpy.imread(path) as raw:
        camera = np.asarray(raw.camera_whitebalance, dtype=np.float64)
        daylight = np.asarray(raw.daylight_whitebalance, dtype=np.float64)
        cam_xyz = np.asarray(raw.rgb_xyz_matrix, dtype=np.float64)
    profile = dng_color.load_profile(path)
    if profile is not None:
        # The DNG standard: the matrix depends on the white balance it finds.
        neutral = profile.as_shot_neutral
        if neutral is None and camera[:3].min() > 0:
            neutral = 1.0 / camera[:3]
        if neutral is not None:
            return dng_color.as_shot_white_balance(profile, neutral, kelvin_tint_for_xyz)
    if (
        camera[:3].min() <= 0
        or daylight[:3].min() <= 0
        or not np.isfinite(cam_xyz[:3]).all()
        or not cam_xyz[:3].any()
    ):
        return FALLBACK
    return kelvin_tint_for_xyz(neutral_xyz(cam_xyz, daylight, camera))


def as_shot_white_balance(path: str) -> tuple[float, float]:
    """Return the camera's as-shot white balance of a raw file as (Kelvin, Tint).

    Falls back to FALLBACK when the file has no usable white balance data.
    """
    try:
        return _as_shot_cached(path, os.path.getmtime(path))
    except Exception:  # unreadable file, unsupported camera, ...
        logger.warning("No as-shot white balance for %s", path, exc_info=True)
        return FALLBACK
