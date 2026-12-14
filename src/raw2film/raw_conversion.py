"""The main processing pipeline for RAW images."""

from functools import cache
from typing import Literal

import numpy as np
import rawpy
from spectral_film_lut.config import DEFAULT_DTYPE
from spectral_film_lut.core.utils import (
    create_lut,
)

from raw2film import dng_color, effects, highlights
from raw2film.color_processing import calc_exposure
from raw2film.utils import (
    load_metadata,
)

CANVAS_MODES = Literal[
    "No",
    "Proportional white",
    "Proportional black",
    "Uniform white",
    "Uniform black",
    "Fixed white",
    "Fixed black",
]
"""Available canvas modes."""


def _usable(values) -> bool:
    values = np.asarray(values, dtype=np.float64)
    return bool(values.size and np.isfinite(values).all() and values.any())


def raw_to_linear(src, half_size=True):
    """Load linear raw data (XYZ) using rawpy.

    The raw values are white balanced with the camera's as-shot multipliers,
    and blown highlights are reconstructed from the channels that did not
    clip (see highlights). Then the white balance is divided out again and
    the camera values are converted to XYZ: the result is LibRaw's daylight
    XYZ, apart from the highlights.
    (Clipping after daylight multipliers instead blows out the red channel
    early in warm light, which the white balance then turns cyan.)

    A DNG with two colour matrices is converted with its own matrices (see
    dng_color), so that the input stage can blend them.
    """
    profile = dng_color.load_profile(src)
    with rawpy.imread(src) as raw:
        camera = np.asarray(raw.camera_whitebalance[:3], dtype=np.float64)
        daylight = np.asarray(raw.daylight_whitebalance[:3], dtype=np.float64)
        if profile is not None:
            xyz_to_camera = profile.xyz_to_camera(dng_color.REFERENCE_KELVIN)
        else:
            xyz_to_camera = np.asarray(raw.rgb_xyz_matrix, dtype=np.float64)[:3]
        as_shot = _usable(xyz_to_camera) and (camera > 0).all() and np.isfinite(camera).all()
        convert = as_shot or (profile is not None)
        # noinspection PyUnresolvedReferences
        rgb = raw.postprocess(
            output_color=rawpy.ColorSpace(0 if convert else 5),
            gamma=(1, 1),
            output_bps=16,
            no_auto_bright=True,
            use_camera_wb=as_shot,
            use_auto_wb=False,
            # With the as-shot white balance: no clipping, each channel keeps its
            # own ceiling (scaled from the file's white level, not from the
            # brightest pixel), and highlights.reconstruct fills in the rest.
            highlight_mode=rawpy.HighlightMode.Ignore if as_shot else rawpy.HighlightMode.Clip,
            adjust_maximum_thr=0.0 if as_shot else 0.75,
            half_size=half_size,
            demosaic_algorithm=rawpy.DemosaicAlgorithm(2),
            four_color_rgb=False,
        )
    rgb = rgb.astype(DEFAULT_DTYPE) / 65535.0
    metadata = load_metadata(src)
    if not convert:
        rgb *= 2 ** calc_exposure(rgb, metadata=metadata)
        return rgb

    multipliers = camera if as_shot else daylight
    to_xyz = dng_color.raw_output_to_xyz(xyz_to_camera, multipliers).T.astype(rgb.dtype)
    if as_shot:
        # LibRaw scales the channel with the largest multiplier to full range.
        ceilings = camera / camera.max()
        np.minimum(rgb, ceilings.astype(rgb.dtype), out=rgb)
        # Exposure as measured on the clipped image: reconstructed highlights
        # must not darken the rest of the photo.
        exposure = calc_exposure(np.maximum(rgb @ to_xyz, 0), metadata=metadata)
        highlights.reconstruct(rgb, ceilings)
        rgb = rgb @ to_xyz
    else:
        rgb = rgb @ to_xyz
        exposure = None
    np.maximum(rgb, 0, out=rgb)  # as LibRaw's own (unsigned) XYZ output
    if exposure is None:
        exposure = calc_exposure(rgb, metadata=metadata)
    rgb *= 2**exposure

    return rgb


def crop_rotate_zoom(
    image: np.ndarray,
    frame_width: int | float = 36,
    frame_height: int | float = 24,
    rotation: float = 0.0,
    zoom: float = 1.0,
    rotate_times: int = 0,
    flip: bool = False,
):
    """Apply cropping, rotation, and a zoom to an image."""
    image = effects.crop_image(image, 1, aspect=frame_width / frame_height, flip=flip)
    if rotation:
        image = effects.rotate(image, rotation)
    image = effects.crop_image(image, zoom, aspect=frame_width / frame_height)
    image = np.rot90(image, k=rotate_times)

    return image


@cache
def create_lut_cached(*args, **kwargs):
    """Cache LUTs for specific settings."""
    return create_lut(*args, **kwargs)
