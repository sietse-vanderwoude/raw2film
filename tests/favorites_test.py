"""Tests for favorites in the image bar."""

import pytest
from PySide6.QtWidgets import QApplication

from raw2film.image_bar import ImageBar


@pytest.fixture(scope="module")
def qapp():
    """Provide a QApplication for widget tests, shut down afterwards."""
    existing = QApplication.instance()
    app = existing or QApplication([])
    yield app
    if existing is None:
        app.shutdown()
        del app


def _bar(names, favorites=()):
    bar = ImageBar()
    bar.set_favorites({f"/photos/{name}" for name in favorites})
    # Thumbnails load their pictures only when visible; keep them unloaded.
    bar.check_visible = lambda: None
    bar.load_images([f"/photos/{name}" for name in names])
    return bar


@pytest.mark.component
def test_star_click_toggles_and_reports(qapp):
    """Clicking a star flips the favorite and announces the change."""
    bar = _bar(["a.nef", "b.nef"])
    changes = []
    bar.favorites_changed.connect(lambda: changes.append(set(bar.favorites)))
    bar.image_labels[1].star.on_click()
    assert bar.favorites == {"/photos/b.nef"}
    assert bar.image_labels[1].favorite
    assert not bar.image_labels[0].favorite
    bar.image_labels[1].star.on_click()
    assert changes == [{"/photos/b.nef"}, set()]


@pytest.mark.component
def test_favorites_show_on_their_photos(qapp):
    """Favorites known for these paths show on the photos when they are opened."""
    bar = _bar(["a.nef", "b.nef", "c.nef"], favorites={"c.nef", "elsewhere.dng"})
    assert [label.favorite for label in bar.image_labels] == [False, False, True]


@pytest.mark.component
def test_close_non_favorites_keeps_favorites_and_selects_one(qapp):
    """Only favorites stay open; a closed selection moves to the first favorite."""
    bar = _bar(["a.nef", "b.nef", "c.nef", "d.nef"], favorites={"b.nef", "d.nef"})
    assert bar.current_image() == "/photos/a.nef"
    assert bar.close_non_favorites() == 2
    assert bar.get_all() == ["/photos/b.nef", "/photos/d.nef"]
    assert bar.current_image() == "/photos/b.nef"
    assert bar.close_non_favorites() == 0


@pytest.mark.component
def test_close_non_favorites_keeps_a_favorite_selection(qapp):
    """When the selected photo is a favorite, it stays selected."""
    bar = _bar(["a.nef", "b.nef", "c.nef"], favorites={"c.nef"})
    bar.select_image(bar.image_labels[2])
    bar.close_non_favorites()
    assert bar.current_image() == "/photos/c.nef"


@pytest.mark.component
def test_toggle_highlighted_marks_all_then_unmarks(qapp):
    """The shortcut marks all highlighted photos, or unmarks them if all are favorites."""
    bar = _bar(["a.nef", "b.nef", "c.nef"], favorites={"a.nef"})
    bar.highlight_shift(bar.image_labels[1])
    bar.toggle_highlighted_favorites()
    assert bar.favorites == {"/photos/a.nef", "/photos/b.nef"}
    bar.toggle_highlighted_favorites()
    assert bar.favorites == set()
