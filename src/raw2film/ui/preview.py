"""Main-window methods for preview."""

import logging

from PySide6.QtCore import (
    QTimer,
)
from spectral_film_lut.ui.widgets.controls import (
    Worker,
)

from raw2film import camera_match, utils
from raw2film.utils import generate_histogram, load_metadata
from raw2film.view import content_size

logger = logging.getLogger(__name__)


class PreviewMixin:
    """Preview rendering and worker coordination for the main window."""

    def lights_changed(self, value):
        """Update linked or independent color-light controls."""
        if self.link_lights.isChecked():
            if (
                value
                == self.red_light.getPosition()
                == self.green_light.getPosition()
                == self.blue_light.getPosition()
            ):
                self.parameter_changed()
            else:
                self.red_light.setPosition(value)
                self.green_light.setPosition(value)
                self.blue_light.setPosition(value)
        else:
            self.parameter_changed()

    def print_output(self, s):
        """Handle an output status callback."""
        return

    def update_finished(self):
        """Restart queued preview work after a worker finishes."""
        self.running = False
        if self.waiting:
            self.waiting = False
            self._view_redraw_pending = False  # the full render draws the current view
            self.create_context()
            self.start_worker(self.update_preview)
        elif self._view_redraw_pending:
            self._view_redraw_pending = False
            self.start_worker(self._redraw_view_worker)

    def progress_fn(self, n):
        """Accept a worker progress update."""
        return

    def parameter_changed(self, src=None):
        """Schedule preview reprocessing after a parameter change."""
        if self.active:
            self.create_context()
            self.start_worker(self.update_preview, src=src)

    def start_worker(self, function, semaphore=True, *args, **kwargs):
        """Start a QRunnable while preventing duplicate processing."""
        if semaphore:
            if self.running:
                self.waiting = True
                return
            else:
                self.running = True
        worker = Worker(function, *args, **kwargs)
        if semaphore:
            worker.signals.finished.connect(self.update_finished)
        self.threadpool.start(worker)

    def update_preview(self, src=None, *args, **kwargs):
        """Process and draw the selected or explicitly supplied image."""
        if src is None:
            if self.image_bar.current_image() is None:
                return
            else:
                src = self.image_bar.current_image()
        photo = src
        if photo not in self.image_params:
            self.load_image_process(src)
            return
        self._ensure_image_metadata(photo, src)

        full_width, full_height = self.image_context.physical_size

        image_args = self.setup_image_params(photo, src)
        profile_args = self.setup_profile_params(image_args["profile"], src)
        processing_args = {**self.dflt_prf_params, **image_args, **profile_args}

        processing_args["negative_film"] = self.filmstocks[processing_args["negative_film"]]
        if "print_film" in processing_args and processing_args["print_film"] is not None:
            if processing_args["print_film"].startswith("Inversion"):
                processing_args["inversion"] = True
            processing_args["print_film"] = self.filmstocks[processing_args["print_film"]]

        # Zoomed in, render larger than the window so the detail stays sharp. The
        # full-size raw is only decoded when half size would not have enough pixels.
        self.add_camera_curve(processing_args, src)
        processing_zoom = self.preview_processing_zoom(full_width, full_height)
        processing_args["resolution"] = (
            round(full_height * processing_zoom),
            round(full_width * processing_zoom),
        )
        fit_scale = self.view_fit_scale()
        processing_args["half_size"] = not (fit_scale and fit_scale * processing_zoom > 0.5)

        if self.half_res_preview.isChecked():
            processing_args["resolution"] = tuple(x // 2 for x in processing_args["resolution"])
        if not self.full_preview.isChecked():
            processing_args["sharpness"] = False
            processing_args["grain"] = False
            processing_args["halation"] = False
        try:
            if self.context_mode == "wgpu":
                self.gpu_processor.preview_view = self.view
                self.gpu_processor.process(
                    src,
                    icc_transform=self.icc_transform,
                    dst_texture=self.image_context.get_current_texture(),
                    histogram_texture=self.histogram_context.get_current_texture(),
                    **processing_args,
                )
                gpu = self.gpu_processor
                content = content_size(
                    gpu.canvas_resolution, gpu.output_resolution, gpu.pipeline_resolution
                )
                image_fraction = (
                    gpu.output_resolution[0] / content[0]
                    if gpu.canvas_resolution is not None and gpu.output_resolution is not None
                    else 1.0
                )
                self.store_view_geometry(
                    content, image_fraction, gpu.source_resolution, processing_zoom
                )
            else:
                image = self.cpu_processor.process(
                    src,
                    icc_transform=self.icc_transform,
                    **processing_args,
                )
                histogram = generate_histogram(image, height=80)
                self.histogram_context.set_bitmap(histogram)
                img_height, img_width, _ = image.shape
                self.store_view_geometry(
                    (img_width, img_height),
                    1.0,
                    self.cpu_processor.source_resolution,
                    processing_zoom,
                )
                self.draw_bitmap_preview(image, full_height, full_width)
        except AttributeError:
            QTimer.singleShot(100, lambda: self.update_preview(src))

        self.histogram.request_draw()
        self.image.request_draw()
        self.image.setToolTip(src)

    def add_camera_curve(self, processing_args, src):
        """Apply the camera's exposure, and its tone curve for a neutral conversion.

        Both conversions start from raw2film's auto exposure. With
        "camera_exposure", the film look gets the camera's exposure added; the
        neutral conversion's fitted curve already contains it, and without the
        option that curve is moved back to auto exposure.
        """
        use_camera = processing_args.get("camera_exposure", False)
        if processing_args.get("film_look", True):
            if use_camera:
                shift = camera_match.camera_exposure(src)
                processing_args["exp_comp"] = processing_args.get("exp_comp", 0.0) + shift
            return
        match = camera_match.camera_match(src)
        if match is None:
            processing_args["camera_curve"] = None
            return
        curve, shift = match
        if not use_camera:
            curve = camera_match.shift_curve(curve, -shift)
        processing_args["camera_curve"] = curve

    def setup_image_params(self, src, full_src=None):
        """Merge default and saved parameters for an image."""
        photo = src
        image_params = {**self.dflt_img_params, **self.image_params.get(photo, {})}
        if full_src is not None and "exp_kelvin" not in self.image_params.get(photo, {}):
            image_params["exp_kelvin"], image_params["tint"] = self.as_shot_white_balance(full_src)

        return image_params

    def _build_processing_params(
        self, src: str, auto_lens_correct: bool, resolution: int | None
    ) -> tuple[dict, dict]:
        """Centralized parameter setup and validation logic."""
        photo = src

        # Parameter extraction
        # Photos never opened still get their as-shot white balance.
        image_args = self.setup_image_params(photo, src)
        profile_args = self.setup_profile_params(image_args["profile"], src)
        processing_args = {**self.dflt_prf_params, **image_args, **profile_args}

        # 2. Film stock resolution mappings
        processing_args["negative_film"] = self.filmstocks[processing_args["negative_film"]]
        if processing_args.get("print_film") is not None:
            if processing_args["print_film"].startswith("Inversion"):
                processing_args["inversion"] = True
            processing_args["print_film"] = self.filmstocks[processing_args["print_film"]]

        if resolution is not None:
            processing_args["resolution"] = (resolution, resolution)
        self.add_camera_curve(processing_args, src)

        metadata = load_metadata(src)

        # 3. Lensfun DB Correction mapping
        if (
            processing_args.get("lens_correction")
            or ("lens_correction" not in processing_args and auto_lens_correct)
        ) and ("cam" not in processing_args or "lens" not in processing_args):
            cam, lens = utils.find_data(metadata, self.lensfunpy_db)
            if cam or lens:
                # Same "None" as stored for a photo whose camera or lens is unknown.
                processing_args["cam"] = f"{cam.maker} {cam.model}" if cam else "None"
                processing_args["lens"] = lens.model if lens else "None"

        return processing_args, metadata
