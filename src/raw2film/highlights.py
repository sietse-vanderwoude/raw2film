"""Reconstruct blown highlights from the channels that did not clip.

Works on white-balanced camera values (the as-shot white balance), where each
channel has its own clipping level. A clipped channel only says "at least this
bright"; on its own that gives the blown area the colour of the channels that
did not clip (cyan for a tungsten lamp, where red clips first).

The method follows darktable's "inpaint opposed": next to a blown area the
pixels still have their real colour. For each channel the average difference
between it and the mean of the two other ("opposed") channels is measured
there, and a clipped channel is raised to at least the opposed mean plus that
difference. Each blown area gets the colour of its own border (a window stays
white, a red lamp stays red); areas too small to have a border of their own use
the average over the whole photo.
"""

import numpy as np
from scipy import ndimage

CLIPPED = 0.98
"""Fraction of a channel's clipping level from which it counts as clipped."""

BORDER_MIN = 0.25
"""Border pixels darker than this fraction of the clipping level are not used."""

MIN_SAMPLES = 16
"""Border pixels an area needs for its own colour estimate."""

ANALYSIS_SIZE = 1000
"""Shorter side (in pixels) of the copy that the colour is estimated on."""


def _opposed_mean(rgb: np.ndarray) -> np.ndarray:
    """Mean of the two other channels, for each channel: shape (..., 3)."""
    total = rgb.sum(axis=-1, keepdims=True)
    return (total - rgb) / 2.0


def reconstruct(rgb: np.ndarray, ceilings) -> np.ndarray:
    """Reconstruct the clipped channels of ``rgb`` (..., 3) in place.

    ``ceilings`` are the clipping levels of the three channels in ``rgb``'s
    units. Values are first clamped to them, so every clipped pixel starts at
    its channel's ceiling.
    """
    ceilings = np.asarray(ceilings, dtype=rgb.dtype)
    np.minimum(rgb, ceilings, out=rgb)
    clipped = rgb >= CLIPPED * ceilings
    blown = clipped.any(axis=-1)
    if not blown.any():
        return rgb

    # Estimate on a smaller copy: the border colour does not need full resolution.
    step = max(1, min(rgb.shape[:2]) // ANALYSIS_SIZE)
    small = rgb[::step, ::step]
    small_blown = blown[::step, ::step]
    labels, count = ndimage.label(small_blown)
    # Give each border pixel the label of the blown area next to it.
    grown = ndimage.grey_dilation(labels, size=(5, 5))
    border = (grown > 0) & ~small_blown & (small.max(axis=-1) > BORDER_MIN * ceilings.max())

    differences = (small - _opposed_mean(small))[border].astype(np.float64)
    enough = len(differences) >= MIN_SAMPLES
    overall = differences.mean(axis=0) if enough else np.zeros(3)  # zeros: blown to white
    region_of = grown[border]
    counts = np.bincount(region_of, minlength=count + 1)
    sums = np.stack(
        [np.bincount(region_of, weights=differences[:, c], minlength=count + 1) for c in range(3)],
        axis=-1,
    )
    chroma = np.where(
        counts[:, None] >= MIN_SAMPLES, sums / np.maximum(counts, 1)[:, None], overall
    )
    chroma[0] = overall  # blown pixels the smaller copy did not see

    ys, xs = np.nonzero(blown)
    region = labels[
        np.minimum(ys // step, labels.shape[0] - 1), np.minimum(xs // step, labels.shape[1] - 1)
    ]
    pixels = rgb[ys, xs]
    pixel_chroma = chroma[region].astype(rgb.dtype)
    pixel_clipped = clipped[ys, xs]
    # Two rounds: where two channels clipped, the second estimates each from
    # the other's reconstructed value instead of its clipped one.
    reconstructed = pixels
    for _ in range(2):
        estimate = _opposed_mean(reconstructed) + pixel_chroma
        reconstructed = np.where(pixel_clipped, np.maximum(pixels, estimate), pixels)
    rgb[ys, xs] = reconstructed
    return rgb
