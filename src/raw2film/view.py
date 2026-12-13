"""Geometry for zooming and panning the preview without changing the image.

The view only decides where the finished preview is drawn in the window.
Processing, the histogram and exports never see it.

Coordinates: ``zoom`` is relative to "fit" (1.0 shows the whole image), and
``center_x``/``center_y`` are the point of the content, as fractions of its
width and height, that sits in the middle of the window. ``margin`` keeps that
many window pixels free around the content at "fit" (0 for exports).
"""

import math
from dataclasses import dataclass, replace

MAX_ZOOM_PERCENT = 400.0
"""Highest zoom offered, as a percentage of the image's actual pixels."""


@dataclass(frozen=True)
class View:
    """How the preview is zoomed and panned."""

    zoom: float = 1.0
    center_x: float = 0.5
    center_y: float = 0.5
    margin: float = 0.0

    @property
    def is_fit(self) -> bool:
        """Whether the whole image is shown, as without any zoom."""
        return self.zoom <= 1.0 + 1e-6


FIT = View()


def content_size(canvas_resolution, output_resolution, pipeline_resolution):
    """Return the (width, height) of what is shown: the canvas if any, else the image."""
    for size in (canvas_resolution, output_resolution, pipeline_resolution):
        if size is not None and size[0] > 0 and size[1] > 0:
            return size
    raise ValueError("no content size available")


def fit_size(content_w, content_h, dst_w, dst_h, margin=0.0) -> tuple[float, float]:
    """Size of the content when it is fitted, letterboxed, into the window.

    ``margin`` window pixels stay free on every side.
    """
    dst_w = max(1.0, dst_w - 2 * margin)
    dst_h = max(1.0, dst_h - 2 * margin)
    content_aspect = content_w / content_h
    if content_aspect > dst_w / dst_h:
        return float(dst_w), dst_w / content_aspect
    return dst_h * content_aspect, float(dst_h)


def view_rect(view: View, content_w, content_h, dst_w, dst_h):
    """Return (x, y, width, height) of the content in window pixels for a view."""
    fit_w, fit_h = fit_size(content_w, content_h, dst_w, dst_h, view.margin)
    width, height = fit_w * view.zoom, fit_h * view.zoom
    return dst_w / 2 - view.center_x * width, dst_h / 2 - view.center_y * height, width, height


def _clamp_axis(center: float, content_px: float, dst_px: float) -> float:
    if content_px <= dst_px:
        return 0.5
    half_visible = dst_px / (2 * content_px)
    return min(max(center, half_visible), 1 - half_visible)


def clamp_view(view: View, content_w, content_h, dst_w, dst_h, max_zoom=None) -> View:
    """Keep the zoom in range and stop panning past the content's edges."""
    zoom = max(1.0, view.zoom)
    if max_zoom is not None:
        zoom = min(zoom, max(1.0, max_zoom))
    fit_w, fit_h = fit_size(content_w, content_h, dst_w, dst_h, view.margin)
    return View(
        zoom,
        _clamp_axis(view.center_x, fit_w * zoom, dst_w),
        _clamp_axis(view.center_y, fit_h * zoom, dst_h),
        view.margin,
    )


def zoom_at(
    view: View, new_zoom, anchor_x, anchor_y, content_w, content_h, dst_w, dst_h, max_zoom=None
) -> View:
    """Zoom to ``new_zoom`` while keeping the content under the anchor point in place."""
    x, y, width, height = view_rect(view, content_w, content_h, dst_w, dst_h)
    u = (anchor_x - x) / width
    v = (anchor_y - y) / height
    new_zoom = max(1.0, new_zoom)
    if max_zoom is not None:
        new_zoom = min(new_zoom, max(1.0, max_zoom))
    fit_w, fit_h = fit_size(content_w, content_h, dst_w, dst_h, view.margin)
    new_w, new_h = fit_w * new_zoom, fit_h * new_zoom
    new_x, new_y = anchor_x - u * new_w, anchor_y - v * new_h
    moved = View(new_zoom, (dst_w / 2 - new_x) / new_w, (dst_h / 2 - new_y) / new_h, view.margin)
    return clamp_view(moved, content_w, content_h, dst_w, dst_h, max_zoom)


def pan(view: View, dx, dy, content_w, content_h, dst_w, dst_h) -> View:
    """Move the content by (dx, dy) window pixels."""
    _x, _y, width, height = view_rect(view, content_w, content_h, dst_w, dst_h)
    moved = replace(view, center_x=view.center_x - dx / width, center_y=view.center_y - dy / height)
    return clamp_view(moved, content_w, content_h, dst_w, dst_h)


def processing_zoom(zoom: float, max_zoom: float | None = None) -> float:
    """How much larger than "fit" to render the preview for a view zoom.

    Steps in powers of two, so zooming in a little does not re-render the image
    every time, and never asks for more pixels than the photo has.
    """
    step = 2.0 ** math.ceil(math.log2(max(1.0, zoom) - 1e-9)) if zoom > 1.0 + 1e-6 else 1.0
    if max_zoom is not None:
        step = min(step, max(1.0, max_zoom))
    return step
