"""Tests for copying and pasting image settings between images."""

import json
from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QApplication, QDialog

from raw2film.ui import copy_paste
from raw2film.ui.copy_paste import (
    SETTING_GROUPS,
    CopyPasteMixin,
    CopySettingsDialog,
    apply_settings,
    default_group_names,
    extract_settings,
)
from raw2film.ui.image_management import ImageManagementMixin

DEFAULTS = {
    "exp_comp": 0,
    "tint": 0,
    "exp_kelvin": 6000,
    "profile": "Default",
    "zoom": 1,
    "film_look": False,
    "camera_exposure": True,
}


@pytest.fixture(scope="module")
def qapp():
    """Provide a QApplication for widget tests, shut down afterwards.

    The smoke test creates its own QApplication, which fails while another exists.
    """
    existing = QApplication.instance()
    app = existing or QApplication([])
    yield app
    if existing is None:
        app.shutdown()
        del app


@pytest.mark.component
def test_group_keys_are_unique():
    """Each image parameter belongs to at most one checkbox."""
    keys = [key for group in SETTING_GROUPS for key in group.keys]
    assert len(keys) == len(set(keys))


@pytest.mark.component
def test_camera_and_lens_not_copied_by_default():
    """Camera and lens model stay unchecked unless the user opts in."""
    assert "camera_lens" not in default_group_names()
    assert "exposure" in default_group_names()


@pytest.mark.component
def test_extract_only_chosen_groups():
    """Only the keys of the checked groups are copied."""
    source = {"exp_comp": 1.5, "tint": 3, "exp_kelvin": 5200, "zoom": 1.4, "cam": "X"}
    source["camera_exposure"] = False
    settings = extract_settings(source, DEFAULTS, ["exposure", "white_balance"])
    assert settings == {
        "exp_comp": 1.5,
        "camera_exposure": False,
        "exp_kelvin": 5200,
        "tint": 3,
    }


@pytest.mark.component
def test_extract_falls_back_to_defaults():
    """An untouched setting on the source copies its default value."""
    settings = extract_settings({}, DEFAULTS, ["exposure"])
    assert settings == {"exp_comp": 0, "camera_exposure": True}


@pytest.mark.component
def test_extract_skips_unknown_groups_and_missing_keys():
    """Unknown group names and keys with no value are ignored."""
    assert extract_settings({}, DEFAULTS, ["no_such_group", "camera_lens"]) == {}


@pytest.mark.component
def test_apply_keeps_other_settings():
    """Pasting overwrites only the copied keys."""
    target = {"exp_comp": -1, "zoom": 2, "lens": "Mine"}
    apply_settings(target, {"exp_comp": 0.7})
    assert target == {"exp_comp": 0.7, "zoom": 2, "lens": "Mine"}


@pytest.mark.component
def test_apply_does_not_share_mutable_values():
    """Mutable values are copied so images do not share one object."""
    value = [1, 2]
    first, second = {}, {}
    apply_settings(first, {"x": value})
    apply_settings(second, {"x": value})
    first["x"].append(3)
    assert second["x"] == [1, 2]


@pytest.mark.component
def test_dialog_check_all_none_and_copy_button(qapp):
    """The dialog reflects the stored choices and disables Copy when empty."""
    dialog = CopySettingsDialog(["exposure", "zoom"])
    assert dialog.selected_names() == ["exposure", "zoom"]

    dialog._set_all(False)
    assert dialog.selected_names() == []
    assert not dialog.copy_button.isEnabled()

    dialog._set_all(True)
    assert dialog.selected_names() == [group.name for group in SETTING_GROUPS]
    assert dialog.copy_button.isEnabled()


class _FakeSettings(dict):
    def value(self, key, default=None):
        return self.get(key, default)

    def setValue(self, key, value):
        self[key] = value


AS_SHOT = {"a.raf": (5100, 0.12), "b.raf": (5300, -0.04), "c.raf": (4800, 0.2)}


class _FakeWindow(CopyPasteMixin):
    """Minimal stand-in for the main window state the mixin uses."""

    ensure_white_balance = ImageManagementMixin.ensure_white_balance
    new_photo_defaults = ImageManagementMixin.new_photo_defaults

    def as_shot_white_balance(self, src):
        return AS_SHOT[src.split("/")[-1]]

    def __init__(self, current, highlighted, image_params):
        self.image_bar = SimpleNamespace(
            current_image=lambda: current, get_highlighted=lambda: highlighted
        )
        self.image_params = image_params
        self.dflt_img_params = dict(DEFAULTS)
        self.settings = _FakeSettings()
        self.profile_selector = SimpleNamespace(currentText=lambda: "Portra")
        self.exp_wb = SimpleNamespace(getValue=lambda: 5500)
        self.auto_lens_correct = SimpleNamespace(isChecked=lambda: True)
        self.paste_settings_button = SimpleNamespace(setEnabled=lambda _: None)
        self.loaded = []
        self.saved = 0
        self.own_settings = set()

    def mark_edited(self, photos):
        self.own_settings.update(photos)

    def update_profile_status(self):
        pass

    def sync_thumbnail_settings(self):
        pass

    def quick_save(self):
        self.saved += 1

    def load_image(self, src):
        self.loaded.append(src)


def _accepting_dialog(names):
    class _Dialog:
        def __init__(self, *_args):
            pass

        def exec(self):
            return QDialog.DialogCode.Accepted

        def selected_names(self):
            return names

    return _Dialog


@pytest.mark.component
def test_copy_then_paste_to_highlighted(monkeypatch):
    """Copied settings land on every highlighted image, leaving the rest alone."""
    monkeypatch.setattr(
        copy_paste, "CopySettingsDialog", _accepting_dialog(["exposure", "profile"])
    )
    window = _FakeWindow(
        "/photos/a.raf",
        ["/photos/a.raf", "/photos/b.raf", "/photos/c.raf"],
        {
            "/photos/a.raf": {"exp_comp": 1.2, "profile": "Ektar", "lens": "A-lens"},
            "/photos/b.raf": {"exp_comp": -0.5, "lens": "B-lens", "zoom": 1.3},
        },
    )

    window.copy_settings_dialog()
    assert window.settings_clipboard == {
        "exp_comp": 1.2,
        "camera_exposure": True,
        "profile": "Ektar",
        "profile_overrides": {},
    }
    assert json.loads(window.settings["copy_settings_groups"]) == ["exposure", "profile"]

    window.paste_settings()
    assert window.image_params["/photos/b.raf"] == {
        "exp_comp": 1.2,
        "profile": "Ektar",
        "lens": "B-lens",
        "zoom": 1.3,
        "exp_kelvin": 5300,
        "tint": -0.04,
        "film_look": False,
        "camera_exposure": True,
    }
    # An image without settings gets the usual first-edit defaults plus the paste,
    # including its own as-shot white balance.
    assert window.image_params["/photos/c.raf"] == {
        "exp_comp": 1.2,
        "profile": "Ektar",
        "exp_kelvin": 4800,
        "tint": 0.2,
        "film_look": False,
        "camera_exposure": True,
    }
    assert window.loaded == ["/photos/a.raf"]
    assert window.saved == 1


@pytest.mark.component
def test_cancelled_copy_keeps_clipboard(monkeypatch):
    """Cancelling the dialog leaves the previous clipboard untouched."""

    class _Cancel:
        def __init__(self, *_args):
            pass

        def exec(self):
            return QDialog.DialogCode.Rejected

    monkeypatch.setattr(copy_paste, "CopySettingsDialog", _Cancel)
    window = _FakeWindow("/photos/a.raf", ["/photos/a.raf"], {})
    window.settings_clipboard = {"zoom": 2}
    window.copy_settings_dialog()
    assert window.settings_clipboard == {"zoom": 2}


@pytest.mark.component
def test_stored_choices_are_reused():
    """The checkbox choices from the last copy are offered again."""
    window = _FakeWindow(None, [], {})
    assert window._copy_group_names() == default_group_names()
    window.settings.setValue("copy_settings_groups", json.dumps(["zoom", "gone"]))
    assert window._copy_group_names() == ["zoom"]


@pytest.mark.component
def test_pasting_a_profile_carries_its_unsaved_changes(monkeypatch):
    """The source's unsaved profile changes replace the target's."""
    monkeypatch.setattr(copy_paste, "CopySettingsDialog", _accepting_dialog(["profile"]))
    window = _FakeWindow(
        "/photos/a.raf",
        ["/photos/b.raf", "/photos/c.raf"],
        {
            "/photos/a.raf": {"profile": "Ektar", "profile_overrides": {"sat_adjust": 0.8}},
            "/photos/b.raf": {"profile": "Portra", "profile_overrides": {"grain_size": 9}},
            "/photos/c.raf": {"profile": "Portra"},
        },
    )
    window.copy_settings_dialog()

    unedited = _FakeWindow("/photos/c.raf", ["/photos/b.raf"], window.image_params)
    unedited.settings_clipboard = {"profile": "Ektar", "profile_overrides": {}}
    unedited.paste_settings()
    assert "profile_overrides" not in window.image_params["/photos/b.raf"]

    window.image_bar = SimpleNamespace(
        current_image=lambda: "/photos/a.raf",
        get_highlighted=lambda: ["/photos/b.raf", "/photos/c.raf"],
    )
    window.paste_settings()
    for name in ("/photos/b.raf", "/photos/c.raf"):
        assert window.image_params[name]["profile"] == "Ektar"
        assert window.image_params[name]["profile_overrides"] == {"sat_adjust": 0.8}
    window.image_params["/photos/b.raf"]["profile_overrides"]["sat_adjust"] = 0.5
    assert window.image_params["/photos/c.raf"]["profile_overrides"] == {"sat_adjust": 0.8}


@pytest.mark.component
def test_copying_an_unedited_white_balance_copies_as_shot(monkeypatch):
    """A photo without a stored white balance copies its as-shot one."""
    monkeypatch.setattr(copy_paste, "CopySettingsDialog", _accepting_dialog(["white_balance"]))
    window = _FakeWindow("/photos/a.raf", ["/photos/b.raf"], {"/photos/a.raf": {"exp_comp": 1}})
    window.copy_settings_dialog()
    assert window.settings_clipboard == {"exp_kelvin": 5100, "tint": 0.12}
    window.paste_settings()
    assert window.image_params["/photos/b.raf"]["exp_kelvin"] == 5100
    assert window.image_params["/photos/b.raf"]["tint"] == 0.12
