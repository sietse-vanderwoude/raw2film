"""Zooming and panning the preview (view only: no effect on histogram or export)."""

import contextlib
import math
from dataclasses import replace

import cv2 as cv
import numpy as np
from PySide6.QtCore import QEvent, QPointF, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QInputDevice
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMenu, QSizePolicy, QWidget
from spectral_film_lut.ui.widgets.controls import AnimatedButton, CoreGradientSlider

from raw2film.view import (
    MAX_ZOOM_PERCENT,
    View,
    clamp_view,
    fit_size,
    pan,
    processing_zoom,
    view_rect,
    zoom_at,
)

WHEEL_STEP = 1.25
"""Zoom factor for one notch of a mouse wheel."""

SLIDER_STEPS = 1000

SETTLE_MS = 250
"""Wait this long after the last zoom change before rendering sharper detail."""

PREVIEW_MARGIN = 20
"""Space (logical pixels) kept free around the photo at "fit"."""

PREVIEW_BACKGROUNDS = {
    "White": (255, 255, 255),
    "Light grey": (176, 176, 176),
    "Dark grey": (39, 39, 39),
    "Black": (0, 0, 0),
}
"""Colours offered around the photo; "Dark grey" is the window's own colour."""
DEFAULT_BACKGROUND = "Dark grey"


class ViewZoomMixin:
    """Main-window methods for zooming and panning the preview."""

    # --- setup -------------------------------------------------------------

    def _create_zoom_bar(self) -> QWidget:
        """Build the bar under the preview and set up the view state."""
        self.view = self._fit_view()
        self._view_geometry = None
        self._rendered_processing_zoom = 1.0
        self._view_redraw_pending = False
        self._drag_position = None
        self._last_preview_image = None

        self._view_settle_timer = QTimer(self)
        self._view_settle_timer.setSingleShot(True)
        self._view_settle_timer.setInterval(SETTLE_MS)
        self._view_settle_timer.timeout.connect(self._view_settled)

        bar = QWidget()
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(0, 6, 0, 2)

        self.zoom_fit_button = AnimatedButton("Fit", parent=bar)
        self.zoom_fit_button.setToolTip("Show the whole image (Ctrl+0)")
        self.zoom_fit_button.clicked.connect(self.zoom_to_fit)

        # The app's own slider: slim, and drawn the same on every system (the native
        # macOS knob is taller than this bar). Not continuous, so setting it from code
        # only animates the knob and never feeds a value back into the zoom.
        self.zoom_slider = CoreGradientSlider(Qt.Orientation.Horizontal, bar, continuous=False)
        self.zoom_slider.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.zoom_slider.setRange(0, SLIDER_STEPS)
        self.zoom_slider.setToolTip(
            "Zoom the preview. Pinch on a trackpad or use the mouse wheel over the image;\n"
            "drag or scroll with two fingers to move around. Double-click toggles\n"
            "Fit and 100%. This does not change the photo or its export."
        )
        self.zoom_slider.valueChanged.connect(self._zoom_slider_moved)

        self.zoom_label = QLabel("Fit")
        self.zoom_label.setMinimumWidth(48)
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.zoom_100_button = AnimatedButton("100%", parent=bar)
        self.zoom_100_button.setToolTip("Show the image's actual pixels (Ctrl+1)")
        self.zoom_100_button.clicked.connect(lambda: self.zoom_to_actual_pixels())

        layout.addWidget(self.zoom_fit_button)
        layout.addWidget(self.zoom_slider, 1)
        layout.addWidget(self.zoom_label)
        layout.addWidget(self.zoom_100_button)
        self.view_changed.connect(self._update_zoom_bar)
        self._update_zoom_bar()
        return bar

    # --- geometry ----------------------------------------------------------

    def _dst_size(self) -> tuple[float, float]:
        """Size of the preview area in physical pixels."""
        ratio = self.image.devicePixelRatioF()
        return max(1.0, self.image.width() * ratio), max(1.0, self.image.height() * ratio)

    def _to_physical(self, point: QPointF) -> tuple[float, float]:
        ratio = self.image.devicePixelRatioF()
        return point.x() * ratio, point.y() * ratio

    def _fit_view(self) -> View:
        """Return the "fit" view of the preview, with its margin in physical pixels."""
        return View(margin=PREVIEW_MARGIN * self.image.devicePixelRatioF())

    def _content(self):
        if self._view_geometry is None:
            return None
        return self._view_geometry["content"]

    def view_fit_scale(self) -> float | None:
        """At "fit", how many window pixels each of the photo's pixels takes up."""
        geometry = self._view_geometry
        if geometry is None or not geometry.get("source"):
            return None
        dst_w, dst_h = self._dst_size()
        fit_w, _ = fit_size(*geometry["content"], dst_w, dst_h, self._fit_view().margin)
        return fit_w * geometry["image_fraction"] / geometry["source"][0]

    def max_view_zoom(self) -> float:
        """Largest view zoom: MAX_ZOOM_PERCENT of the photo's actual pixels."""
        fit_scale = self.view_fit_scale()
        if not fit_scale:
            return 1.0
        return max(1.0, MAX_ZOOM_PERCENT / 100 / fit_scale)

    def preview_processing_zoom(self, full_width, full_height) -> float:
        """How much larger than the window to render the preview for the current view."""
        fit_scale = self.view_fit_scale()
        if not fit_scale:
            return 1.0
        limit = 1.0 / fit_scale  # never more pixels than the photo has
        max_texture = 8192
        with contextlib.suppress(AttributeError, KeyError, TypeError):
            max_texture = self.gpu_processor.device.limits["max-texture-dimension-2d"]
        limit = min(limit, max_texture / max(full_width, full_height, 1))
        return processing_zoom(self.view.zoom, limit)

    def zoom_percent(self) -> float | None:
        """Return the current zoom as a percentage of the photo's actual pixels."""
        fit_scale = self.view_fit_scale()
        return None if fit_scale is None else fit_scale * self.view.zoom * 100

    # --- changing the view -------------------------------------------------

    def set_view(self, view: View):
        """Apply a new view: clamp it, redraw the preview and update the bar."""
        content = self._content()
        view = replace(view, margin=self._fit_view().margin)
        if content is None:
            view = self._fit_view()
        else:
            view = clamp_view(view, *content, *self._dst_size(), self.max_view_zoom())
        if view == self.view:
            return
        self.view = view
        self._update_cursor()
        self.view_changed.emit()
        self.request_view_redraw()
        self._view_settle_timer.start()

    def zoom_view_to(self, zoom: float, anchor=None):
        """Zoom the preview, keeping the point under ``anchor`` (physical px) in place."""
        content = self._content()
        if content is None:
            return
        dst_w, dst_h = self._dst_size()
        if anchor is None:
            anchor = (dst_w / 2, dst_h / 2)
        self.set_view(
            zoom_at(self.view, zoom, *anchor, *content, dst_w, dst_h, self.max_view_zoom())
        )

    def zoom_to_fit(self):
        """Show the whole image."""
        self.set_view(self._fit_view())

    def zoom_to_actual_pixels(self, anchor=None):
        """Show the photo at 100%: one photo pixel per screen pixel."""
        fit_scale = self.view_fit_scale()
        if fit_scale:
            self.zoom_view_to(1.0 / fit_scale, anchor)

    def reset_view(self, *_args):
        """Go back to "fit" without redrawing (a new image is about to be drawn)."""
        self.view = self._fit_view()
        self._update_cursor()
        self.view_changed.emit()

    # --- events --------------------------------------------------------------

    def handle_view_event(self, event) -> bool:
        """Handle zoom and pan input on the preview. Returns True when consumed."""
        kind = event.type()
        if kind == QEvent.Type.ContextMenu:
            self.show_background_menu(event.globalPos())
            return True
        if kind == QEvent.Type.NativeGesture:
            return self._native_gesture(event)
        if kind == QEvent.Type.Wheel:
            return self._wheel(event)
        if kind == QEvent.Type.MouseButtonDblClick:
            if event.button() == Qt.MouseButton.LeftButton:
                if self.view.is_fit:
                    self.zoom_to_actual_pixels(self._to_physical(event.position()))
                else:
                    self.zoom_to_fit()
                return True
        elif kind == QEvent.Type.MouseButtonPress:
            if event.button() == Qt.MouseButton.LeftButton and not self.view.is_fit:
                self._drag_position = self._to_physical(event.position())
                self.image.setCursor(Qt.CursorShape.ClosedHandCursor)
                return True
        elif kind == QEvent.Type.MouseMove:
            if self._drag_position is not None:
                x, y = self._to_physical(event.position())
                dx, dy = x - self._drag_position[0], y - self._drag_position[1]
                self._drag_position = (x, y)
                self._pan_by(dx, dy)
                return True
        elif (
            kind == QEvent.Type.MouseButtonRelease
            and self._drag_position is not None
            and event.button() == Qt.MouseButton.LeftButton
        ):
            self._drag_position = None
            self._update_cursor()
            return True
        return False

    def _native_gesture(self, event) -> bool:
        gesture = event.gestureType()
        if gesture == Qt.NativeGestureType.ZoomNativeGesture:
            self.zoom_view_to(
                self.view.zoom * (1 + event.value()), self._to_physical(event.position())
            )
            return True
        if gesture == Qt.NativeGestureType.SmartZoomNativeGesture:
            if self.view.is_fit:
                self.zoom_to_actual_pixels(self._to_physical(event.position()))
            else:
                self.zoom_to_fit()
            return True
        return False

    def _wheel(self, event) -> bool:
        device = event.device()
        from_trackpad = event.phase() != Qt.ScrollPhase.NoScrollPhase or (
            device is not None and device.type() == QInputDevice.DeviceType.TouchPad
        )
        zoom_modifier = event.modifiers() & Qt.KeyboardModifier.ControlModifier
        anchor = self._to_physical(event.position())

        if from_trackpad and not zoom_modifier:
            # Two-finger scroll moves around a zoomed-in image.
            if self.view.is_fit:
                return False
            ratio = self.image.devicePixelRatioF()
            delta = event.pixelDelta()
            if delta.isNull():
                delta = event.angleDelta() / 8
            self._pan_by(delta.x() * ratio, delta.y() * ratio)
            return True

        if from_trackpad:
            factor = math.exp(event.pixelDelta().y() * 0.01)
        else:
            steps = event.angleDelta().y() / 120
            if steps == 0:
                return False
            factor = WHEEL_STEP**steps
        self.zoom_view_to(self.view.zoom * factor, anchor)
        return True

    def _pan_by(self, dx, dy):
        content = self._content()
        if content is None or self.view.is_fit:
            return
        self.set_view(pan(self.view, dx, dy, *content, *self._dst_size()))

    def _update_cursor(self):
        if self.view.is_fit:
            self.image.unsetCursor()
        elif self._drag_position is None:
            self.image.setCursor(Qt.CursorShape.OpenHandCursor)

    # --- zoom bar ------------------------------------------------------------

    def _zoom_slider_moved(self, value):
        max_zoom = self.max_view_zoom()
        if max_zoom <= 1.0:
            return
        self.zoom_view_to(math.exp(value / SLIDER_STEPS * math.log(max_zoom)))

    def _update_zoom_bar(self):
        max_zoom = self.max_view_zoom()
        percent = self.zoom_percent()
        can_zoom = max_zoom > 1.0
        self.zoom_slider.setEnabled(can_zoom)
        self.zoom_100_button.setEnabled(can_zoom)
        self.zoom_fit_button.setEnabled(not self.view.is_fit)
        self.zoom_slider.blockSignals(True)
        position = math.log(self.view.zoom) / math.log(max_zoom) if can_zoom else 0.0
        self.zoom_slider.setValue(round(min(1.0, max(0.0, position)) * SLIDER_STEPS))
        self.zoom_slider.blockSignals(False)
        if percent is None:
            self.zoom_label.setText("Fit")
        else:
            self.zoom_label.setText(f"{percent:.0f}%")

    # --- background ----------------------------------------------------------

    def _create_background_actions(self) -> QActionGroup:
        """One checkable action per background colour, shared by both menus."""
        group = QActionGroup(self)
        group.setExclusive(True)
        current = self.preview_background_name()
        for name in PREVIEW_BACKGROUNDS:
            action = QAction(name, self, checkable=True)
            action.setChecked(name == current)
            action.triggered.connect(lambda _checked, n=name: self.set_preview_background(n))
            group.addAction(action)
        self.background_actions = group
        return group

    def preview_background_name(self) -> str:
        """Return the chosen background colour's name (saved between sessions)."""
        name = self.settings.value("preview_background", DEFAULT_BACKGROUND)
        return name if name in PREVIEW_BACKGROUNDS else DEFAULT_BACKGROUND

    def preview_background_rgb(self) -> tuple[int, int, int]:
        """Return the chosen background colour as 0..255 RGB."""
        return PREVIEW_BACKGROUNDS[self.preview_background_name()]

    def apply_preview_background(self):
        """Hand the background colour to the renderers."""
        rgb = self.preview_background_rgb()
        if hasattr(self, "gpu_processor"):
            self.gpu_processor.preview_background = (*(c / 255 for c in rgb), 1.0)

    def set_preview_background(self, name: str):
        """Change the colour around the photo and redraw."""
        self.settings.setValue("preview_background", name)
        for action in self.background_actions.actions():
            action.setChecked(action.text() == name)
        self.apply_preview_background()
        self.request_view_redraw()

    def show_background_menu(self, global_pos):
        """Secondary click on the preview: pick the background colour."""
        menu = QMenu(self)
        menu.addSection("Background")
        for action in self.background_actions.actions():
            menu.addAction(action)
        menu.exec(global_pos)

    # --- drawing -------------------------------------------------------------

    def request_view_redraw(self):
        """Redraw the preview with the current view, after any running render."""
        if self.running:
            self._view_redraw_pending = True
        else:
            self.start_worker(self._redraw_view_worker)

    def _redraw_view_worker(self, *args, **kwargs):
        """Worker: redraw the last rendered preview with the current view."""
        if self.context_mode == "wgpu":
            texture = self.image_context.get_current_texture()
            if not self.gpu_processor.redraw_preview(texture, self.view):
                self.update_preview()
                return
        elif self._last_preview_image is not None:
            full_width, full_height = self.image_context.physical_size
            self.draw_bitmap_preview(self._last_preview_image, full_height, full_width)
        else:
            self.update_preview()
            return
        self.image.request_draw()

    def _view_settled(self):
        """Render sharper (or lighter) once zooming stops, if the view needs it."""
        full_width, full_height = self._dst_size()
        if self.preview_processing_zoom(full_width, full_height) != self._rendered_processing_zoom:
            self.parameter_changed()

    def store_view_geometry(self, content, image_fraction, source, processing_zoom_used):
        """Remember the geometry of the preview that was just rendered (worker thread)."""
        self._view_geometry = {
            "content": content,
            "image_fraction": image_fraction,
            "source": source,
        }
        self._rendered_processing_zoom = processing_zoom_used
        self.view_changed.emit()

    def draw_bitmap_preview(self, image: np.ndarray, full_height: int, full_width: int):
        """Draw an RGB preview into the bitmap context with the current view."""
        image = image.astype(np.uint8, copy=False)
        self._last_preview_image = image
        image_h, image_w = image.shape[:2]
        x, y, width, height = view_rect(self.view, image_w, image_h, full_width, full_height)
        rgba = np.dstack((image, np.full((image_h, image_w), 255, dtype=np.uint8)))
        matrix = np.array([[width / image_w, 0, x], [0, height / image_h, y]], dtype=np.float64)
        canvas = cv.warpAffine(
            rgba,
            matrix,
            (int(full_width), int(full_height)),
            flags=cv.INTER_LINEAR,
            borderMode=cv.BORDER_CONSTANT,
            borderValue=(*self.preview_background_rgb(), 255),
        )
        self.image_context.set_bitmap(np.ascontiguousarray(canvas))
