"""Copy and paste selected image settings between images (Lightroom style)."""

import json
from dataclasses import dataclass

from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
)
from spectral_film_lut.ui.widgets.controls import AnimatedButton


@dataclass(frozen=True)
class SettingGroup:
    """A set of image parameters that is copied together under one checkbox."""

    name: str
    label: str
    keys: tuple[str, ...]
    checked_by_default: bool = True
    tool_tip: str = ""


SETTING_GROUPS: tuple[SettingGroup, ...] = (
    SettingGroup(
        "profile",
        "Film profile",
        ("profile", "profile_overrides"),
        tool_tip=(
            "Use the same film profile (film stock, print, grain, halation,\n"
            "sharpness, format, …), including this photo's unsaved changes to it."
        ),
    ),
    SettingGroup(
        "film_look",
        "Film look on/off",
        ("film_look",),
        tool_tip="Whether the film look is applied or the photo is a neutral conversion.",
    ),
    SettingGroup(
        "exposure",
        "Exposure",
        ("exp_comp", "camera_exposure"),
        tool_tip="Exposure compensation, and whether it starts from the camera's\n"
        "exposure or raw2film's auto exposure.",
    ),
    SettingGroup("white_balance", "White balance", ("exp_kelvin", "tint")),
    SettingGroup("highlight_burn", "Highlight burn", ("highlight_burn", "burn_scale")),
    SettingGroup("rotate_flip", "Rotate 90° and flip", ("rotate_times", "flip")),
    SettingGroup("rotation", "Rotation angle", ("rotation",)),
    SettingGroup("zoom", "Crop zoom", ("zoom",)),
    SettingGroup("lens_correction", "Lens correction on/off", ("lens_correction",)),
    SettingGroup(
        "camera_lens",
        "Camera and lens model",
        ("cam", "lens"),
        checked_by_default=False,
        tool_tip="Usually leave this off: photos taken with another lens need their own model.",
    ),
    SettingGroup("chroma_nr", "Noise reduction", ("luma_nr", "chroma_nr")),
    SettingGroup("canvas", "Canvas", ("canvas_mode", "canvas_scale", "canvas_ratio")),
)
"""Copyable groups, in the order the checkboxes are shown."""

_GROUPS_BY_NAME = {group.name: group for group in SETTING_GROUPS}


def default_group_names() -> list[str]:
    """Return the names of the groups that are checked by default."""
    return [group.name for group in SETTING_GROUPS if group.checked_by_default]


def extract_settings(source_params: dict, defaults: dict, group_names) -> dict:
    """Collect the values of the chosen groups from one image.

    Values the image has not set fall back to ``defaults``, so copying an
    untouched setting also resets it on the images it is pasted to. A key
    without a value in either is skipped.
    """
    resolved = {**defaults, **source_params}
    settings = {}
    for name in group_names:
        group = _GROUPS_BY_NAME.get(name)
        if group is None:
            continue
        for key in group.keys:
            if key in resolved:
                settings[key] = resolved[key]
    return settings


def apply_settings(target_params: dict, settings: dict) -> dict:
    """Write copied settings into an image's parameters and return them."""
    for key, value in settings.items():
        target_params[key] = value.copy() if isinstance(value, (list, dict)) else value
    return target_params


class CopySettingsDialog(QDialog):
    """Let the user pick which groups of settings to copy."""

    def __init__(self, checked_names, parent=None):  # noqa: D107
        super().__init__(parent)
        self.setWindowTitle("Copy Settings")
        self.setMinimumWidth(280)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Choose the settings to copy:"))

        self.checkboxes: dict[str, QCheckBox] = {}
        checked_names = set(checked_names)
        for group in SETTING_GROUPS:
            checkbox = QCheckBox(group.label)
            checkbox.setChecked(group.name in checked_names)
            if group.tool_tip:
                checkbox.setToolTip(group.tool_tip)
            checkbox.toggled.connect(self._update_copy_button)
            layout.addWidget(checkbox)
            self.checkboxes[group.name] = checkbox

        layout.addSpacing(8)
        toggle_row = QHBoxLayout()
        check_all = AnimatedButton("Check All", parent=self)
        check_all.clicked.connect(lambda: self._set_all(True))
        check_none = AnimatedButton("Check None", parent=self)
        check_none.clicked.connect(lambda: self._set_all(False))
        toggle_row.addWidget(check_all)
        toggle_row.addWidget(check_none)
        layout.addLayout(toggle_row)

        layout.addSpacing(8)
        button_row = QHBoxLayout()
        cancel = AnimatedButton("Cancel", parent=self)
        cancel.clicked.connect(self.reject)
        self.copy_button = AnimatedButton("Copy", parent=self)
        self.copy_button.setDefault(True)
        self.copy_button.clicked.connect(self.accept)
        button_row.addWidget(cancel)
        button_row.addWidget(self.copy_button)
        layout.addLayout(button_row)

        self._update_copy_button()

    def _set_all(self, checked: bool):
        for checkbox in self.checkboxes.values():
            checkbox.setChecked(checked)

    def _update_copy_button(self, *_args):
        self.copy_button.setEnabled(any(cb.isChecked() for cb in self.checkboxes.values()))

    def selected_names(self) -> list[str]:
        """Return the names of the checked groups, in display order."""
        return [name for name, checkbox in self.checkboxes.items() if checkbox.isChecked()]


class CopyPasteMixin:
    """Main-window methods for copying and pasting image settings."""

    settings_clipboard: dict | None = None
    """Settings copied with Copy Settings, waiting to be pasted."""

    def _copy_group_names(self) -> list[str]:
        """Return the checkbox choices from the last copy, or the defaults."""
        stored = self.settings.value("copy_settings_groups", None)
        if stored:
            try:
                names = json.loads(stored)
                return [name for name in names if name in _GROUPS_BY_NAME]
            except (TypeError, ValueError):
                pass
        return default_group_names()

    def copy_settings_dialog(self):
        """Ask which settings to copy from the current image and copy them."""
        current = self.image_bar.current_image()
        if current is None:
            return
        dialog = CopySettingsDialog(self._copy_group_names(), self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        names = dialog.selected_names()
        self.settings.setValue("copy_settings_groups", json.dumps(names))

        src_short = current.split("/")[-1]
        as_shot_kelvin, as_shot_tint = self.as_shot_white_balance(current)
        defaults = {
            **self.dflt_img_params,
            "profile": self.dflt_img_params["profile"],
            "exp_kelvin": as_shot_kelvin,
            "tint": as_shot_tint,
            "lens_correction": self.auto_lens_correct.isChecked(),
            "profile_overrides": {},
        }
        self.settings_clipboard = extract_settings(
            self.image_params.get(src_short, {}), defaults, names
        )
        self.paste_settings_button.setEnabled(bool(self.settings_clipboard))

    def paste_settings(self):
        """Paste the copied settings onto every highlighted image."""
        if not self.settings_clipboard:
            return
        targets = self.image_bar.get_highlighted()
        if not targets:
            return
        for src in targets:
            image_params = self.image_params.setdefault(src.split("/")[-1], {})
            # Same defaults setting_changed fills in for an image's first edit.
            image_params.setdefault("profile", self.dflt_img_params["profile"])
            self.ensure_white_balance(image_params, src)
            self.new_photo_defaults(image_params)
            apply_settings(image_params, self.settings_clipboard)
            if image_params.get("profile_overrides") == {}:
                image_params.pop("profile_overrides")

        self.sync_thumbnail_settings()
        self.quick_save()
        self.update_profile_status()
        current = self.image_bar.current_image()
        if current is not None:
            self.load_image(current)
