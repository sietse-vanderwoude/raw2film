"""Noise reduction on linear scene data (XYZ), before any conversion.

Luminance: an "à trous" wavelet split of Y into detail layers (fine to coarse).
In each layer, coefficients small compared with the noise there are shrunk
(non-negative garrote). The noise level is measured from the photo itself, per
layer and as a function of brightness (sensor noise grows with signal:
sigma^2 = a * Y + b), so one strength setting behaves alike at any ISO.

Colour: the image is split into luminance and two linear colour differences
(X/Xw - Y and Z/Zw - Y, zero for neutral greys). The colour differences are
smoothed with an edge-avoiding à trous filter guided by the (denoised)
luminance, so colour noise is averaged away without colours bleeding across
edges.

Both work at the image's own resolution; ``scale`` (1 for a half-size decode, 2
for full size) keeps the reach in the photo the same at either.
"""

import numpy as np
from numba import njit, prange

from raw2film.parallel import one_at_a_time

B3 = np.array([1 / 16, 1 / 4, 3 / 8, 1 / 4, 1 / 16], dtype=np.float32)
"""B3-spline smoothing kernel of the à trous transform."""

WHITE_X = 0.9505
WHITE_Z = 1.089
"""D65 white (Y = 1): colour differences are zero for neutral greys."""

LUMA_LEVELS = 4
"""Detail layers denoised at half size (one more at full size)."""
LUMA_LEVEL_WEIGHTS = np.array([1.0, 0.85, 0.6, 0.4, 0.25])
"""Relative strength per layer: coarse layers less, to avoid blotches."""
LUMA_MAX_K = 2.4
"""Threshold, in noise sigmas, at strength 10."""
CHROMA_MAX_LEVELS = 4.0
"""Smoothing levels of the colour differences at strength 10 (half size)."""
EDGE_SIGMAS = 3.0
"""Luminance step, in noise sigmas, that stops colour smoothing."""
NOISE_FLOOR_SIGMAS = 1.5
"""Below this many noise sigmas of signal, colour fades to neutral (at strength 10)."""


@njit(parallel=True, cache=True)
def _atrous_axis(src, step, axis):
    """Smooth a 2D array with the B3 kernel along one axis, holes of ``step``."""
    h, w = src.shape
    out = np.empty_like(src)
    k0, k1, k2 = np.float32(1 / 16), np.float32(1 / 4), np.float32(3 / 8)
    for y in prange(h):
        for x in range(w):
            acc = k2 * src[y, x]
            for t, k in ((1, k1), (2, k0)):
                o = t * step
                if axis == 0:
                    a = y - o
                    b = y + o
                    a = -a if a < 0 else a
                    b = 2 * (h - 1) - b if b >= h else b
                    a = min(max(a, 0), h - 1)
                    b = min(max(b, 0), h - 1)
                    acc += k * (src[a, x] + src[b, x])
                else:
                    a = x - o
                    b = x + o
                    a = -a if a < 0 else a
                    b = 2 * (w - 1) - b if b >= w else b
                    a = min(max(a, 0), w - 1)
                    b = min(max(b, 0), w - 1)
                    acc += k * (src[y, a] + src[y, b])
            out[y, x] = acc
    return out


def atrous_smooth(channel: np.ndarray, step: int) -> np.ndarray:
    """One à trous smoothing step (separable B3 kernel with holes of ``step``)."""
    return _atrous_axis(_atrous_axis(channel, step, 0), step, 1)


def _robust_sigma(values: np.ndarray) -> float:
    """Noise sigma from the 25th percentile of |values| (texture inflates less)."""
    return float(np.percentile(np.abs(values), 25) / 0.3186)


def fit_noise_model(detail: np.ndarray, level: np.ndarray, min_count: int = 100):
    """Fit sigma^2 = a * level + b to a detail layer, binned by local brightness.

    Returns:
        (a, b), both >= 0.

    """
    detail = detail.ravel()
    level = level.ravel()
    stride = max(1, detail.size // 250_000)  # a sample is plenty for two parameters
    detail, level = detail[::stride], level[::stride]
    log_level = np.log2(np.maximum(level, 1e-6))
    edges = np.arange(np.floor(log_level.min()), np.ceil(log_level.max()) + 0.5, 0.5)
    rows, values, weights = [], [], []
    bins = np.digitize(log_level, edges)
    for index in np.unique(bins):
        members = bins == index
        count = int(members.sum())
        if count < min_count:
            continue
        mean_level = max(float(np.median(level[members])), 0.0)
        rows.append((mean_level, 1.0))
        values.append(_robust_sigma(detail[members]) ** 2)
        weights.append(np.sqrt(count))
    if not rows:
        sigma = _robust_sigma(detail) if detail.size else 0.0
        return 0.0, sigma**2
    rows, values, weights = np.array(rows), np.array(values), np.array(weights)
    # Fit the lower part: bins on textured areas sit above the noise line.
    from scipy.optimize import nnls

    params, _ = nnls(rows * weights[:, None], values * weights)
    for _ in range(2):
        predicted = rows @ params
        keep = values <= 1.5 * np.maximum(predicted, 1e-20)
        if keep.sum() < 2:
            break
        params, _ = nnls(rows[keep] * weights[keep, None], values[keep] * weights[keep])
    return float(params[0]), float(params[1])


@njit(parallel=True, cache=True)
def _garrote(detail, level, a, b, k):
    """Non-negative garrote shrinkage with a brightness-dependent threshold."""
    h, w = detail.shape
    out = np.empty_like(detail)
    for y in prange(h):
        for x in range(w):
            sigma2 = a * max(level[y, x], 0.0) + b
            t2 = k * k * sigma2
            d = detail[y, x]
            d2 = d * d
            if d2 <= t2:
                out[y, x] = 0.0
            else:
                out[y, x] = d - t2 / d
    return out


def denoise_luminance(y: np.ndarray, strength: float, scale: int = 1) -> np.ndarray:
    """Denoise a luminance channel; ``strength`` 0..10."""
    if strength <= 0:
        return y
    k = LUMA_MAX_K * min(strength, 10.0) / 10.0
    levels = LUMA_LEVELS + (1 if scale > 1 else 0)
    current = np.ascontiguousarray(y, dtype=np.float32)
    result = np.zeros_like(current)
    for j in range(levels):
        smooth = atrous_smooth(current, 2**j)
        detail = current - smooth
        brightness = atrous_smooth(smooth, 2 ** (j + 1))
        a, b = fit_noise_model(detail, brightness)
        weight = LUMA_LEVEL_WEIGHTS[min(j, len(LUMA_LEVEL_WEIGHTS) - 1)]
        result += _garrote(detail, brightness, np.float32(a), np.float32(b), np.float32(k * weight))
        current = smooth
    return result + current


@njit(parallel=True, cache=True)
def _edge_avoiding_step(c1, c2, guide, step, a, b, edge):
    """One edge-avoiding à trous step on two colour channels, guided by luminance."""
    h, w = c1.shape
    out1 = np.empty_like(c1)
    out2 = np.empty_like(c2)
    kernel = (np.float32(1 / 16), np.float32(1 / 4), np.float32(3 / 8))
    for y in prange(h):
        for x in range(w):
            g = guide[y, x]
            sigma2 = a * max(g, 0.0) + b
            scale = 1.0 / (2.0 * edge * edge * sigma2 + 1e-20)
            acc1 = 0.0
            acc2 = 0.0
            total = 0.0
            for dy in range(-2, 3):
                yy = y + dy * step
                yy = -yy if yy < 0 else yy
                yy = 2 * (h - 1) - yy if yy >= h else yy
                yy = min(max(yy, 0), h - 1)
                ky = kernel[2 - abs(dy)]
                for dx in range(-2, 3):
                    xx = x + dx * step
                    xx = -xx if xx < 0 else xx
                    xx = 2 * (w - 1) - xx if xx >= w else xx
                    xx = min(max(xx, 0), w - 1)
                    diff = guide[yy, xx] - g
                    weight = ky * kernel[2 - abs(dx)] * np.exp(-diff * diff * scale)
                    acc1 += weight * c1[yy, xx]
                    acc2 += weight * c2[yy, xx]
                    total += weight
            out1[y, x] = acc1 / total
            out2[y, x] = acc2 / total
    return out1, out2


def denoise_chroma(c1, c2, guide, noise, strength: float, scale: int = 1):
    """Smooth two colour-difference channels without crossing luminance edges."""
    if strength <= 0:
        return c1, c2
    levels = CHROMA_MAX_LEVELS * min(strength, 10.0) / 10.0 + (1 if scale > 1 else 0)
    a, b = noise
    whole = int(np.floor(levels))
    previous = (c1, c2)
    for j in range(int(np.ceil(levels))):
        current = _edge_avoiding_step(
            previous[0], previous[1], guide, 2**j, np.float32(a), np.float32(b), EDGE_SIGMAS
        )
        if j == whole:  # partial last level: blend
            f = np.float32(levels - whole)
            current = tuple(p + f * (c - p) for p, c in zip(previous, current, strict=True))
        previous = current
    return previous


def _noise_floor_fade(y, a, b, strength):
    """1 for signal well above the noise, towards 0 within it."""
    sigma2 = a * np.maximum(y, 0) + b
    floor2 = (NOISE_FLOOR_SIGMAS * min(strength, 10.0) / 10.0) ** 2 * sigma2
    y2 = np.maximum(y, 0) ** 2
    return (y2 / (y2 + floor2 + 1e-20)).astype(np.float32)


@one_at_a_time
def denoise(image: np.ndarray, luma: float = 0.0, chroma: float = 0.0, scale: int = 1):
    """Reduce luminance and colour noise of a linear XYZ image (strengths 0..10).

    Runs one call at a time across threads (see raw2film.parallel).
    """
    if luma <= 0 and chroma <= 0:
        return image
    image = np.asarray(image, dtype=np.float32)
    y = np.ascontiguousarray(image[..., 1])
    c1 = np.ascontiguousarray(image[..., 0] / np.float32(WHITE_X) - y)
    c2 = np.ascontiguousarray(image[..., 2] / np.float32(WHITE_Z) - y)
    y_out = denoise_luminance(y, luma, scale) if luma > 0 else y
    if chroma > 0:
        # Luminance noise sets how big a step counts as an edge.
        finest = y - atrous_smooth(y, 1)
        noise = fit_noise_model(finest, atrous_smooth(y, 2))
        guide = y_out if luma > 0 else atrous_smooth(y, 1)
        c1, c2 = denoise_chroma(c1, c2, guide, noise, chroma, scale)
        # In the noise floor the colour is mostly the decoder's clipping of noise
        # at zero (strongest in the most amplified channel), not the scene's.
        fade = _noise_floor_fade(guide, *noise, chroma)
        c1, c2 = c1 * fade, c2 * fade
    out = np.empty_like(image)
    out[..., 0] = (c1 + y_out) * np.float32(WHITE_X)
    out[..., 1] = y_out
    out[..., 2] = (c2 + y_out) * np.float32(WHITE_Z)
    return out
