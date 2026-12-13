"""Tests for per-photo settings files beside the raw files."""

import json
import os
import shutil
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QSettings

from raw2film import sidecar
from raw2film.ui.settings import SettingsMixin


class _Window(SettingsMixin):
    """The settings part of the main window, on a scratch QSettings file."""

    def __init__(self, ini):
        self.settings = QSettings(str(ini), QSettings.Format.IniFormat)
        self.profile_selector = SimpleNamespace(findText=lambda _: 0, addItem=lambda _: None)
        self.image_bar = SimpleNamespace(favorites=set(), get_all=lambda: [])
        self.load_settings_system()

    def sync_thumbnail_settings(self):
        pass

    def open(self, *photos):
        self.read_photo_settings(list(photos))

    def edit(self, photo, **values):
        self.image_params.setdefault(photo, {}).update(values)
        self.mark_edited([photo])


def _photo(folder, name="L1008318.DNG"):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name)
    with open(path, "wb") as f:
        f.write(b"raw")
    return path


@pytest.mark.component
def test_write_read_and_remove(tmp_path):
    """A sidecar holds settings and favorite; empty contents remove it."""
    photo = _photo(tmp_path)
    assert sidecar.read(photo) is None
    assert sidecar.write(photo, sidecar.payload(photo, {"exp_comp": 1.0}, True))
    assert sidecar.path_for(photo).endswith("L1008318.DNG.raw2film.json")
    contents = sidecar.read(photo)
    assert contents["settings"] == {"exp_comp": 1.0}
    assert contents["favorite"] is True
    assert sorted(os.listdir(tmp_path)) == ["L1008318.DNG", "L1008318.DNG.raw2film.json"]
    assert sidecar.write(photo, sidecar.payload(photo, {}, False))
    assert os.listdir(tmp_path) == ["L1008318.DNG"]


@pytest.mark.component
def test_unreadable_sidecar_is_ignored(tmp_path):
    """A damaged file reads as no settings instead of failing."""
    photo = _photo(tmp_path)
    with open(sidecar.path_for(photo), "w") as f:
        f.write("{not json")
    assert sidecar.read(photo) is None


@pytest.mark.component
def test_same_name_in_two_folders_keeps_separate_settings(tmp_path):
    """Two photos with the same file name never share settings or favorites."""
    first = _photo(tmp_path / "2026")
    second = _photo(tmp_path / "2029")
    window = _Window(tmp_path / "a.ini")
    window.open(first, second)
    window.edit(first, exp_comp=1.5)
    window.image_bar.favorites.add(first)
    window.save_settings_system()

    again = _Window(tmp_path / "a.ini")
    again.open(second, first)
    assert again.image_params[first]["exp_comp"] == 1.5
    assert second not in again.image_params
    assert again.image_bar.favorites == {first}
    assert not os.path.exists(sidecar.path_for(second))


@pytest.mark.component
def test_settings_follow_a_moved_photo(tmp_path):
    """Moving a photo together with its sidecar keeps its settings."""
    photo = _photo(tmp_path / "old")
    window = _Window(tmp_path / "a.ini")
    window.open(photo)
    window.edit(photo, exp_comp=-0.7)
    window.save_settings_system()
    new_folder = tmp_path / "new"
    shutil.move(str(tmp_path / "old"), str(new_folder))
    moved = str(new_folder / "L1008318.DNG")

    again = _Window(tmp_path / "a.ini")
    again.open(moved)
    assert again.image_params[moved]["exp_comp"] == -0.7


@pytest.mark.component
def test_opening_without_editing_writes_nothing(tmp_path):
    """Browsing photos leaves the photo folders untouched."""
    photo = _photo(tmp_path / "photos")
    window = _Window(tmp_path / "a.ini")
    window.open(photo)
    window.image_params[photo] = {"cam": "Leica", "exp_kelvin": 5200}  # filled in on opening
    window.save_settings_system()
    assert os.listdir(tmp_path / "photos") == ["L1008318.DNG"]


@pytest.mark.component
def test_favorite_only(tmp_path):
    """A favorite without edits stores just the favorite."""
    photo = _photo(tmp_path)
    window = _Window(tmp_path / "a.ini")
    window.open(photo)
    window.image_params[photo] = {"cam": "Leica"}
    window.image_bar.favorites.add(photo)
    window.save_favorites()
    contents = sidecar.read(photo)
    assert contents["favorite"] is True
    assert contents["settings"] == {}


@pytest.mark.component
def test_old_settings_move_to_the_first_photo_with_that_name(tmp_path):
    """Settings stored by file name move into a sidecar once, then are gone."""
    ini = tmp_path / "a.ini"
    old = QSettings(str(ini), QSettings.Format.IniFormat)
    old.setValue("image_params", json.dumps({"L1008318.DNG": {"exp_comp": 2.0}}))
    old.setValue("favorites", json.dumps(["L1008318.DNG"]))
    old.sync()
    first = _photo(tmp_path / "2026")
    later = _photo(tmp_path / "2029")

    window = _Window(ini)
    window.open(first)
    contents = sidecar.read(first)
    assert contents["settings"]["exp_comp"] == 2.0
    assert contents["favorite"] is True
    # Migrated like all old settings: saved with the film look, auto exposure.
    assert contents["settings"]["film_look"] is True
    window.open(later)
    assert later not in window.image_params
    assert window.image_bar.favorites == {first}

    after = QSettings(str(ini), QSettings.Format.IniFormat)
    assert after.value("image_params") is None
    assert after.value("favorites") is None


@pytest.mark.component
def test_folder_settings_file_applies_to_its_own_folder(tmp_path):
    """A folder's raw2film_settings.json applies to photos there without a sidecar."""
    photo = _photo(tmp_path / "trip")
    elsewhere = _photo(tmp_path / "other")
    with open(tmp_path / "trip" / "raw2film_settings.json", "w") as f:
        json.dump({"image_params": {"L1008318.DNG": {"exp_comp": 0.4}}, "profile_params": {}}, f)
    window = _Window(tmp_path / "a.ini")
    window.load_settings_directory(str(tmp_path / "trip"))
    window.open(elsewhere, photo)
    assert window.image_params[photo]["exp_comp"] == 0.4
    assert elsewhere not in window.image_params


@pytest.mark.component
def test_read_only_folder_falls_back_to_application_settings(tmp_path):
    """When the sidecar cannot be written, the settings are kept by full path."""
    photo = _photo(tmp_path / "locked")
    os.chmod(tmp_path / "locked", 0o555)
    try:
        window = _Window(tmp_path / "a.ini")
        window.open(photo)
        window.edit(photo, exp_comp=0.3)
        window.save_settings_system()
        assert not os.path.exists(sidecar.path_for(photo))

        again = _Window(tmp_path / "a.ini")
        again.open(photo)
        assert again.image_params[photo]["exp_comp"] == 0.3
    finally:
        os.chmod(tmp_path / "locked", 0o755)

    # Once writable again, the next save moves it into the sidecar.
    again.save_settings_system()
    assert sidecar.read(photo)["settings"]["exp_comp"] == 0.3
    assert again.sidecar_fallback == {}


@pytest.mark.component
def test_save_settings_file_names_photos_by_file_name(tmp_path):
    """The Save settings file keeps naming photos by file name, for use on its folder."""
    photo = _photo(tmp_path / "trip")
    unedited = _photo(tmp_path / "trip", "L1008319.DNG")
    window = _Window(tmp_path / "a.ini")
    window.open(photo, unedited)
    window.edit(photo, exp_comp=0.9, _metadata_checked=True)
    window.image_params[unedited] = {"cam": "Leica"}
    window.save_settings(str(tmp_path / "trip" / "raw2film_settings.json"))
    with open(tmp_path / "trip" / "raw2film_settings.json") as f:
        saved = json.load(f)
    assert saved["image_params"] == {"L1008318.DNG": {"exp_comp": 0.9}}


@pytest.mark.component
def test_deleting_a_photo_removes_its_sidecar(tmp_path):
    """A deleted photo leaves no settings file behind, and none is written later."""
    photo = _photo(tmp_path / "trip")
    window = _Window(tmp_path / "a.ini")
    window.open(photo)
    window.edit(photo, exp_comp=0.9)
    window.image_bar.favorites.add(photo)
    window.save_settings_system()
    os.remove(photo)
    window.forget_photos([photo])
    window.save_settings_system()
    assert os.listdir(tmp_path / "trip") == []
