"""Tests for the preview zoom and pan geometry."""

from dataclasses import replace

import pytest

from raw2film.view import (
    FIT,
    View,
    clamp_view,
    content_size,
    fit_size,
    pan,
    processing_zoom,
    view_rect,
    zoom_at,
)

# A 3:2 photo in a 1000 x 800 window: fitted it is 1000 x 666.7, letterboxed.
CONTENT = (3000, 2000)
DST = (1000, 800)


@pytest.mark.component
def test_fit_matches_plain_letterbox():
    """Without zoom the content is fitted and centered, as before the feature."""
    x, y, width, height = view_rect(FIT, *CONTENT, *DST)
    assert (x, width) == (0, 1000)
    assert height == pytest.approx(2000 / 3)
    assert y == pytest.approx((800 - 2000 / 3) / 2)


@pytest.mark.component
def test_fit_size_tall_content():
    """Content taller than the window fills its height."""
    assert fit_size(1000, 2000, 1000, 800) == (400, 800)


@pytest.mark.component
def test_zoom_keeps_anchor_point_in_place():
    """The content under the cursor stays under the cursor while zooming."""
    anchor = (700, 300)
    x, y, w, h = view_rect(FIT, *CONTENT, *DST)
    u, v = (anchor[0] - x) / w, (anchor[1] - y) / h

    zoomed = zoom_at(FIT, 3.0, *anchor, *CONTENT, *DST)
    x2, y2, w2, h2 = view_rect(zoomed, *CONTENT, *DST)
    assert zoomed.zoom == 3.0
    assert x2 + u * w2 == pytest.approx(anchor[0])
    assert y2 + v * h2 == pytest.approx(anchor[1])


@pytest.mark.component
def test_zoom_is_limited():
    """Zoom never goes below fit or above the maximum."""
    assert zoom_at(FIT, 0.2, 500, 400, *CONTENT, *DST).zoom == 1.0
    assert zoom_at(FIT, 50, 500, 400, *CONTENT, *DST, max_zoom=8).zoom == 8


@pytest.mark.component
def test_pan_stops_at_edges():
    """Panning cannot move the content's edge into the window."""
    view = View(2.0)
    far_right = pan(view, -10_000, 0, *CONTENT, *DST)
    x, _y, width, _h = view_rect(far_right, *CONTENT, *DST)
    assert x + width == pytest.approx(DST[0])

    far_left = pan(view, 10_000, 0, *CONTENT, *DST)
    assert view_rect(far_left, *CONTENT, *DST)[0] == pytest.approx(0)


@pytest.mark.component
def test_axis_that_still_fits_stays_centered():
    """At 1.1x the photo's height still fits in the window, so it cannot move vertically."""
    view = pan(View(1.1), 0, 300, *CONTENT, *DST)
    assert view.center_y == 0.5


@pytest.mark.component
def test_clamp_recenters_after_zooming_out():
    """Back at fit, any leftover pan is removed."""
    assert clamp_view(View(1.0, 0.9, 0.1), *CONTENT, *DST) == FIT


@pytest.mark.component
@pytest.mark.parametrize(
    ("zoom", "limit", "expected"),
    [(1.0, None, 1.0), (1.01, None, 2.0), (2.0, None, 2.0), (2.5, None, 4.0), (5.0, 3.2, 3.2)],
)
def test_processing_zoom_steps(zoom, limit, expected):
    """Renders step in powers of two, capped at the photo's own resolution."""
    assert processing_zoom(zoom, limit) == expected


@pytest.mark.component
def test_content_size_prefers_canvas():
    """The canvas, when present, is what gets fitted into the window."""
    assert content_size((400, 300), (200, 100), (50, 25)) == (400, 300)
    assert content_size(None, (200, 100), (50, 25)) == (200, 100)
    assert content_size(None, None, (50, 25)) == (50, 25)


def test_margin_keeps_space_around_the_fitted_content():
    """At fit, the content stays ``margin`` pixels away from the window edges."""
    x, y, width, height = view_rect(View(margin=20), 3000, 2000, 1000, 600)
    assert y == pytest.approx(20)
    assert height == pytest.approx(560)
    assert x > 20
    assert width == pytest.approx(840)


def test_margin_survives_zoom_and_pan():
    """Zooming and panning keep the view's margin, so fit stays inset."""
    view = zoom_at(View(margin=20), 3.0, 500, 300, 3000, 2000, 1000, 600)
    assert view.margin == 20
    view = pan(view, 50, 0, 3000, 2000, 1000, 600)
    assert view.margin == 20
    back = clamp_view(replace(view, zoom=1.0), 3000, 2000, 1000, 600)
    assert view_rect(back, 3000, 2000, 1000, 600)[1] == pytest.approx(20)
