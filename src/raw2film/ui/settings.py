"""Main-window methods for settings."""

import contextlib
import json
import logging
import os
from pathlib import Path

import PIL.ImageCms
from PIL import ImageCms
from PySide6.QtCore import (
    QTimer,
)
from PySide6.QtWidgets import (
    QFileDialog,
    QMessageBox,
)

from raw2film import sidecar, utils
from raw2film.utils import load_metadata

logger = logging.getLogger(__name__)


class SettingsMixin:
    """Application, image, profile, and display settings for the main window."""

    def save_settings_dialogue(self):
        """Prompt for a settings file name and save it."""
        filename, ok = QFileDialog.getSaveFileName(
            self, "Select file name", "raw2film_settings.json", "*.json"
        )
        if ok:
            self.save_settings(filename)

    def save_settings_directory(self, root="", src=None, **kwargs):
        """Save settings into the requested directory."""
        filename = root + "/raw2film_settings.json" if root else "raw2film_settings.json"
        self.save_settings(filename, src)

    def save_settings(self, filename, src=None):
        """Write complete or image-specific settings to JSON (photos keyed by file name)."""
        if src is None:
            photos = {
                os.path.basename(photo): params
                for photo, params in self._strip_internal_image_params(self.image_params).items()
                if photo in self.own_settings
            }
            complete_dict = {"image_params": photos, "profile_params": self.profile_params}
        else:
            params = self._strip_internal_image_params({src: self.image_params[src]})[src]
            profile = params.get("profile")
            complete_dict = {
                "image_params": {os.path.basename(src): params},
                "profile_params": (
                    {profile: self.profile_params[profile]}
                    if profile in self.profile_params
                    else {}
                ),
            }
        if Path(filename).is_file():
            with open(filename) as f:
                old_dict = json.load(f)
            complete_dict["image_params"] = {
                **old_dict["image_params"],
                **complete_dict["image_params"],
            }
            complete_dict["profile_params"] = {
                **old_dict["profile_params"],
                **complete_dict["profile_params"],
            }
        with open(filename, "w") as f:
            json.dump(complete_dict, f)

    def save_settings_system(self):
        """Persist profiles in QSettings and each edited photo's settings beside it."""
        self.settings.setValue("profile_params", json.dumps(self.profile_params))
        self.save_photo_settings()
        self._save_legacy_settings()

    def load_settings_system(self):
        """Restore profiles, and photo settings saved by older versions (by file name).

        Photo settings themselves are read from the sidecar files when photos
        are opened (see read_photo_settings).
        """
        self.profile_params = json.loads(self.settings.value("profile_params", "{}"))
        self.image_params = {}
        self.own_settings = set()
        """Photos with settings of their own (written to their sidecar)."""
        self._sidecar_saved = {}
        """Per photo: the sidecar contents as last read or written (JSON), or None."""
        self.imported_settings = {}
        """Settings from raw2film_settings.json files: (folder or None, name) -> params."""

        # Before sidecars, photo settings and favorites were stored here by file
        # name. Each moves to the first photo opened with that name.
        legacy = json.loads(self.settings.value("image_params", "{}"))
        self.legacy_image_params = self._strip_internal_image_params(
            self.migrate_image_params(legacy)
        )
        self.legacy_favorites = set(json.loads(self.settings.value("favorites", "[]")))
        self.sidecar_fallback = json.loads(self.settings.value("sidecar_fallback", "{}"))
        """Sidecars that could not be written (e.g. a read-only drive): path -> contents."""

        for profile in self.profile_params:
            if self.profile_selector.findText(profile) == -1:
                self.profile_selector.addItem(profile)
        self.sync_thumbnail_settings()

    def _save_legacy_settings(self):
        """Store what is left of the old by-name settings, and the fallback sidecars."""
        for key, value in (
            ("image_params", self.legacy_image_params),
            ("favorites", sorted(self.legacy_favorites)),
            ("sidecar_fallback", self.sidecar_fallback),
        ):
            if value:
                self.settings.setValue(key, json.dumps(value))
            else:
                self.settings.remove(key)

    def forget_photos(self, photos):
        """Drop deleted photos' settings, favorite status and sidecar files."""
        for photo in photos:
            self.image_params.pop(photo, None)
            self.own_settings.discard(photo)
            self._sidecar_saved.pop(photo, None)
            self.sidecar_fallback.pop(photo, None)
            if hasattr(self, "image_bar"):
                self.image_bar.favorites.discard(photo)
            sidecar.write(photo, None)
        self._save_legacy_settings()

    def mark_edited(self, photos):
        """Note that photos now have settings of their own, to save beside them."""
        self.own_settings.update(photos)

    def read_photo_settings(self, photos):
        """Load settings and favorite status for photos being opened.

        From each photo's sidecar; without one, from a raw2film_settings.json in
        its folder or the old by-name settings, which then move into a new
        sidecar.
        """
        moved = []
        favorites = set()
        for photo in photos:
            if photo in self._sidecar_saved:
                continue  # known this session; memory is newer than the file
            contents = sidecar.read(photo)
            self._sidecar_saved[photo] = self._sidecar_json(contents)
            if contents is None and photo in self.sidecar_fallback:
                contents = self.sidecar_fallback[photo]
            if contents is not None:
                if contents.get("settings"):
                    self.image_params[photo] = self.migrate_image_params(
                        {photo: dict(contents["settings"])}
                    )[photo]
                    self.own_settings.add(photo)
                if contents.get("favorite"):
                    favorites.add(photo)
                continue
            if self._adopt_named_settings(photo):
                moved.append(photo)
            name = os.path.basename(photo)
            if name in self.legacy_favorites:
                self.legacy_favorites.discard(name)
                favorites.add(photo)
                moved.append(photo)
        if favorites and hasattr(self, "image_bar"):
            self.image_bar.favorites |= favorites
        if moved:
            self.save_photo_settings(moved)
            self._save_legacy_settings()
        self.sync_thumbnail_settings()

    def _adopt_named_settings(self, photo) -> bool:
        """Give a photo without sidecar the settings saved under its file name, if any."""
        folder, name = os.path.split(photo)
        for key in ((folder, name), (None, name)):
            if key in self.imported_settings:
                params = self.imported_settings.pop(key)
                break
        else:
            if name not in self.legacy_image_params:
                return False
            params = self.legacy_image_params.pop(name)
        self.image_params[photo] = dict(params)
        self.own_settings.add(photo)
        return True

    @staticmethod
    def _sidecar_json(contents):
        return None if contents is None else json.dumps(contents, sort_keys=True)

    def save_photo_settings(self, photos=None):
        """Write the sidecar of every photo (or the given ones) whose settings changed."""
        if not hasattr(self, "_sidecar_saved"):
            return
        favorites = self.image_bar.favorites if hasattr(self, "image_bar") else set()
        if photos is None:
            photos = set(self._sidecar_saved) | self.own_settings | favorites
        fallback_before = dict(self.sidecar_fallback)
        for photo in photos:
            settings = {}
            if photo in self.own_settings and photo in self.image_params:
                settings = self._strip_internal_image_params({photo: self.image_params[photo]})[
                    photo
                ]
            contents = sidecar.payload(photo, settings, photo in favorites)
            text = self._sidecar_json(contents)
            if text == self._sidecar_saved.get(photo) and photo not in self.sidecar_fallback:
                continue
            if sidecar.write(photo, contents):
                self.sidecar_fallback.pop(photo, None)
            elif contents is not None:
                self.sidecar_fallback[photo] = contents
            self._sidecar_saved[photo] = text
        if self.sidecar_fallback != fallback_before:
            self._save_legacy_settings()

    def save_favorites(self):
        """Store favorites right away, so they survive closing the program."""
        self.save_photo_settings()
        self.settings.sync()

    def load_settings_dialogue(self):
        """Prompt for a settings file and load it."""
        filename, ok = QFileDialog.getOpenFileName(self)
        if ok:
            self.load_settings(filename)

    def load_settings_directory(self, root=""):
        """Load settings from raw2film_settings.json in a directory."""
        filename = root + "/raw2film_settings.json" if root else "raw2film_settings.json"
        if Path(filename).is_file():
            self.load_settings(filename, folder=root or None)

    def load_settings(self, filename, folder=None):
        """Merge saved settings from a JSON file into the current session.

        Photos in the file are named by file name only. They apply to photos
        without settings of their own: from ``folder`` if given (a folder's own
        raw2film_settings.json), else from any folder.
        """
        with open(filename) as f:
            complete_dict = json.load(f)
        named = self._strip_internal_image_params(
            self.migrate_image_params(complete_dict.get("image_params", {}))
        )
        for name, params in named.items():
            self.imported_settings.setdefault((folder, os.path.basename(name)), params)
        self.profile_params = {**complete_dict.get("profile_params", {}), **self.profile_params}
        if hasattr(self, "image_bar"):
            adopted = [
                photo
                for photo in self.image_bar.get_all()
                if photo not in self.own_settings and self._adopt_named_settings(photo)
            ]
            self.save_photo_settings(adopted)
        for profile in self.profile_params:
            if self.profile_selector.findText(profile) == -1:
                self.profile_selector.addItem(profile)
        self.sync_thumbnail_settings()

    @staticmethod
    def migrate_image_params(image_params: dict) -> dict:
        """Bring image settings saved by older versions up to date, in place.

        Settings from before the "film_look" option always had the film look, so
        they keep it. Before "camera_exposure", the film look used raw2film's auto
        exposure and the neutral conversion the camera's, so each keeps its own.
        Newer settings always store both explicitly.
        """
        for params in image_params.values():
            params.setdefault("film_look", True)
            params.setdefault("camera_exposure", not params["film_look"])
        return image_params

    def _strip_internal_image_params(self, image_params):
        """Remove runtime-only image metadata before saving settings."""
        return {
            key: {k: v for k, v in params.items() if k != "_metadata_checked"}
            for key, params in image_params.items()
        }

    def light_changed(self, value, light_name):
        """Apply a changed print-light value to linked or individual lights."""
        if self.loading:
            return
        if self.link_lights.isChecked():
            self.loading = True
            self.red_light.setValue(value)
            self.green_light.setValue(value)
            self.blue_light.setValue(value)
            self.loading = False
            self.active = False
            self.profile_changed(value, "red_light")
            self.profile_changed(value, "green_light")
            self.profile_changed(value, "blue_light")
            self.active = True
            self.parameter_changed()
        else:
            self.profile_changed(value, light_name)

    def rotate_image(self, direction=1):
        """Rotate the image clockwise or counterclockwise."""
        self.rotate_times = (self.rotate_times - direction) % 4
        self.setting_changed(self.rotate_times, "rotate_times")

    def flip_image(self):
        """Toggle horizontal image flipping."""
        self.flip = not self.flip
        self.setting_changed(self.flip, "flip")

    def load_view_settings(self):
        """Restore persisted preview, ICC, and lens settings."""
        display_icc_path = self.settings.value("display_icc", None)
        softproof_icc_path = self.settings.value("softproof_icc", None)
        display_intent = self.settings.value("display_rendering_intent", "relative")
        softproof_intent = self.settings.value("softproof_rendering_intent", "absolute")
        info_val = self.settings.value("image_info_visible", None)

        self.set_display_intent(display_intent, False)
        self.set_softproof_intent(softproof_intent, False)
        if display_icc_path is not None:
            self.load_display_icc(display_icc_path)
        if softproof_icc_path is not None:
            self.load_softproof_icc(softproof_icc_path)

        def _to_bool(v):
            if v is None:
                return False
            return str(v).lower() in ("1", "true", "yes")

        gpu_val = self.settings.value("gpu_processing", None)
        half_val = self.settings.value("half_res_preview", None)
        full_val = self.settings.value("full_preview", None)

        if info_val is not None:
            is_visible = _to_bool(info_val)
            self.image_info_action.setChecked(is_visible)
            self.info_container.setVisible(is_visible)
        else:
            self.image_info_action.setChecked(False)
            self.info_container.hide()

        if gpu_val is not None:
            self.gpu_processing.setChecked(_to_bool(gpu_val))
        if half_val is not None:
            self.half_res_preview.setChecked(_to_bool(half_val))
        if full_val is not None:
            self.full_preview.setChecked(_to_bool(full_val))
        auto_lens_val = self.settings.value("auto_lens_correct", None)
        if auto_lens_val is not None:
            self.auto_lens_correct.setChecked(_to_bool(auto_lens_val))

        QTimer.singleShot(0, self._update_splitter_sizes)

        with contextlib.suppress(Exception):
            self.create_context()

    def load_display_icc_dialog(self):
        """Prompt for and load a display ICC profile."""
        icc_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select display ICC profile",
            "",
            "ICC Profile (*.icc *.icm)",
        )
        if icc_path:
            self.load_display_icc(icc_path)
            self.parameter_changed()
        else:
            self.load_display_icc_button.setChecked(not self.load_display_icc_button.isChecked())

    def load_display_icc(self, icc_path):
        """Configure a display ICC profile and rebuild the transform."""
        self.display_icc_path = icc_path

        self.load_display_icc_button.setToolTip(icc_path)
        self.reset_display_icc_button.setVisible(True)
        self.load_display_icc_button.setChecked(True)
        self.settings.setValue("display_icc", self.display_icc_path)

        self.build_icc_transform()

    def reset_display_icc(self):
        """Clear the display ICC profile and rebuild the transform."""
        self.display_icc_path = None

        self.reset_display_icc_button.setVisible(False)
        self.load_display_icc_button.setChecked(False)
        self.load_display_icc_button.setToolTip("")
        self.settings.remove("display_icc")

        self.build_icc_transform()

        self.parameter_changed()

    def load_softproof_icc_dialog(self):
        """Prompt for and load a soft-proof ICC profile."""
        icc_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select ICC profile for soft proofing",
            "",
            "ICC Profile (*.icc *.icm)",
        )
        if icc_path:
            self.load_softproof_icc(icc_path)
            self.parameter_changed()
        else:
            self.load_softproof_icc_button.setChecked(
                not self.load_softproof_icc_button.isChecked()
            )

    def load_softproof_icc(self, icc_path):
        """Configure a soft-proof ICC profile and rebuild the transform."""
        self.softproof_icc_path = icc_path

        self.load_softproof_icc_button.setToolTip(icc_path)
        self.load_softproof_icc_button.setChecked(True)
        self.reset_softproof_icc_button.setVisible(True)
        self.settings.setValue("softproof_icc", self.display_icc_path)

        self.build_icc_transform()

    def reset_softproof_icc(self):
        """Clear the soft-proof ICC profile and rebuild the transform."""
        self.softproof_icc_path = None

        self.load_softproof_icc_button.setChecked(False)
        self.reset_softproof_icc_button.setVisible(False)
        self.load_softproof_icc_button.setToolTip("")
        self.settings.remove("softproof_icc")

        self.build_icc_transform()

        self.parameter_changed()

    def build_icc_transform(self):
        """Build or clear the display and soft-proof ICC transform."""
        flags = ImageCms.Flags.BLACKPOINTCOMPENSATION if self.icc_bpc else 0
        try:
            if self.display_icc_path:
                if self.softproof_icc_path:
                    flags |= ImageCms.Flags.SOFTPROOFING
                    self.icc_transform = ImageCms.buildProofTransform(
                        self.srgb_profile,
                        self.display_icc_path,
                        self.softproof_icc_path,
                        "RGB",
                        "RGB",
                        renderingIntent=self.display_intent,
                        proofRenderingIntent=self.softproof_intent,
                        flags=flags,
                    )
                else:
                    self.icc_transform = ImageCms.buildTransform(
                        self.srgb_profile,
                        self.display_icc_path,
                        "RGB",
                        "RGB",
                        renderingIntent=self.display_intent,
                        flags=flags,
                    )
            elif self.softproof_icc_path:
                flags |= ImageCms.Flags.SOFTPROOFING
                self.icc_transform = ImageCms.buildProofTransform(
                    self.srgb_profile,
                    self.srgb_profile,
                    self.softproof_icc_path,
                    "RGB",
                    "RGB",
                    renderingIntent=self.display_intent,
                    proofRenderingIntent=self.softproof_intent,
                    flags=flags,
                )
            else:
                self.icc_transform = None
        except PIL.ImageCms.PyCMSError:
            self.reset_display_icc()
            self.reset_softproof_icc()
            QTimer.singleShot(0, self.icc_loading_warning)

    def set_display_intent(self, intent, build_transform=True):
        """Apply a display rendering intent."""
        self.display_absolute_intent.setChecked(intent == "absolute")
        self.display_relative_intent.setChecked(intent == "relative")
        self.display_relative_bpc_intent.setChecked(intent == "relative_bpc")
        self.display_perceptual_intent.setChecked(intent == "perceptual")
        self.display_saturation_intent.setChecked(intent == "saturation")

        self.display_intent = {
            "absolute": ImageCms.Intent.ABSOLUTE_COLORIMETRIC,
            "relative": ImageCms.Intent.RELATIVE_COLORIMETRIC,
            "relative_bpc": ImageCms.Intent.RELATIVE_COLORIMETRIC,
            "perceptual": ImageCms.Intent.PERCEPTUAL,
            "saturation": ImageCms.Intent.SATURATION,
        }[intent]

        self.icc_bpc = intent == "relative_bpc"

        self.settings.setValue("display_rendering_intent", intent)

        if build_transform:
            self.build_icc_transform()

            self.parameter_changed()

    def set_softproof_intent(self, intent, build_transform=True):
        """Apply a soft-proof rendering intent."""
        self.softproof_absolute_intent.setChecked(intent == "absolute")
        self.softproof_relative_intent.setChecked(intent == "relative")
        self.softproof_perceptual_intent.setChecked(intent == "perceptual")
        self.softproof_saturation_intent.setChecked(intent == "saturation")

        self.softproof_intent = {
            "absolute": ImageCms.Intent.ABSOLUTE_COLORIMETRIC,
            "relative": ImageCms.Intent.RELATIVE_COLORIMETRIC,
            "perceptual": ImageCms.Intent.PERCEPTUAL,
            "saturation": ImageCms.Intent.SATURATION,
        }[intent]

        self.settings.setValue("softproof_rendering_intent", intent)

        if build_transform:
            self.build_icc_transform()

            self.parameter_changed()

    def toggle_gpu_processing(self, checked):
        """Persist GPU processing and recreate the rendering context.

        Recreate the context so the GPU setting takes effect immediately.
        """
        self.settings.setValue("gpu_processing", "1" if checked else "0")
        with contextlib.suppress(Exception):
            self.create_context()
        self.parameter_changed()

    def toggle_half_res_preview(self, checked):
        """Persist half-resolution preview choice and update the preview."""
        self.settings.setValue("half_res_preview", "1" if checked else "0")
        self.parameter_changed()

    def toggle_full_preview(self, checked):
        """Persist full-preview choice and update the preview.

        The full preview action previously only triggered a parameter update
        but did not persist the user choice across sessions. Store the
        state in QSettings so it can be restored on startup.
        """
        self.settings.setValue("full_preview", "1" if checked else "0")
        self.parameter_changed()

    def toggle_auto_lens_correction(self, checked):
        """Persist whether to auto-toggle lens correction for newly loaded images."""
        with contextlib.suppress(Exception):
            self.settings.setValue("auto_lens_correct", "1" if checked else "0")

    def reload_lens_cam_data(self):
        """Enable lens correction and reload camera and lens metadata.

        Update image parameters and trigger a re-render.
        """
        current = self.image_bar.current_image()
        if current is None:
            return
        src = current
        photo = src

        # Ensure an entry exists for this image
        if photo not in self.image_params:
            self.image_params[photo] = self.new_photo_defaults({})

        # Load metadata and try to find camera/lens
        metadata = load_metadata(src)
        cam, lens = utils.find_data(metadata, self.lensfunpy_db)

        if cam is not None:
            self.image_params[photo]["cam"] = cam.maker + " " + cam.model
        else:
            self.image_params[photo]["cam"] = "None"

        if lens is not None:
            self.image_params[photo]["lens"] = lens.model
        else:
            self.image_params[photo]["lens"] = "None"

        # Activate lens correction for this image and update UI
        self.image_params[photo]["lens_correction"] = True
        self.lens_correction.setChecked(True)

        # Clear any cached raw load that might depend on previous lens/cam
        self._raw_image_cache.clear()

        # Refresh UI and reprocess
        self.load_image_params(photo, src)
        self.parameter_changed(src)

    def icc_loading_warning(self):
        """Warn that saved ICC profiles could not be restored."""
        QMessageBox.information(
            self,
            "ICC loading failed",
            "The ICC profiles could not be restored from last session. They have been reset.",
        )
