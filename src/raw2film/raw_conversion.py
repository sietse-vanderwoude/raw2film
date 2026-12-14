"""The main processing pipeline for RAW images."""

from functools import cache
from typing import Literal

import numpy as np
import rawpy
from spectral_film_lut.config import DEFAULT_DTYPE
from spectral_film_lut.core.utils import (
    create_lut,
)

from raw2film import dng_color, effects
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


def raw_to_linear(src, half_size=True):
    """Load linear raw data (XYZ) using rawpy.

    A DNG with two colour matrices is decoded to camera values and converted
    here (see dng_color), so that the input stage can blend its matrices.
    """
    profile = dng_color.load_profile(src)
    # convert raw file to linear data
    with rawpy.imread(src) as raw:
        multipliers = np.asarray(raw.daylight_whitebalance[:3], dtype=np.float64)
        # noinspection PyUnresolvedReferences
        rgb = raw.postprocess(
            output_color=rawpy.ColorSpace(5 if profile is None else 0),
            gamma=(1, 1),
            output_bps=16,
            no_auto_bright=True,
            use_camera_wb=False,
            use_auto_wb=False,
            half_size=half_size,
            demosaic_algorithm=rawpy.DemosaicAlgorithm(2),
            four_color_rgb=False,
        )
    rgb = rgb.astype(DEFAULT_DTYPE) / 65535.0
    if profile is not None:
        rgb = rgb @ profile.raw_output_to_xyz(multipliers).T.astype(rgb.dtype)
        np.maximum(rgb, 0, out=rgb)  # as LibRaw's own (unsigned) XYZ output

    rgb *= 2 ** calc_exposure(rgb, metadata=load_metadata(src))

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
