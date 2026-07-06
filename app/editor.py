import vtk
import numpy as np
import pyvista as pv

from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import QApplication

from .volume import volume_to_mesh


class Editor3D:

    def __init__(self, viewer, brush):

        self.viewer = viewer
        self.brush = brush
        self.enabled = False
        self._modified = False
        self._was_down = False
        self._cursor = None
        self._cursor_actor = None
        self._saved_style = None
        self._last_center = None
        self._pick_age = 0

        self._poll_timer = QTimer()
        self._poll_timer.timeout.connect(self._poll_mouse)

        self._debounce = QTimer()
        self._debounce.setSingleShot(True)
        self._debounce.timeout.connect(self._apply_and_update)

    def enable(self):

        if self.enabled:
            return
        self.enabled = True
        self._was_down = False

        self._saved_style = self.viewer.plotter.iren.style
        self.viewer.plotter.iren.style = vtk.vtkInteractorStyle()

        self._show_cursor()
        self._poll_timer.start(16)
        self._poll_mouse()

    def disable(self):

        if not self.enabled:
            return
        self.enabled = False
        self._poll_timer.stop()
        self._hide_cursor()
        self._was_down = False

        if self._saved_style is not None:
            self.viewer.plotter.iren.style = self._saved_style
            self._saved_style = None

    # ── Polling ─────────────────────────────────────────

    def _poll_mouse(self):

        widget = self.viewer.plotter

        if not widget.isVisible():
            return

        local = widget.mapFromGlobal(QCursor.pos())

        in_widget = (
            local.x() >= 0
            and local.y() >= 0
            and local.x() < widget.width()
            and local.y() < widget.height()
        )

        if not in_widget:
            self._set_cursor_visible(False)
            return

        buttons = QApplication.mouseButtons()
        left_down = bool(buttons & Qt.LeftButton)

        center = self._pick_screen(
            int(local.x()), int(local.y()),
            widget.width(), widget.height(),
        )

        if center is None:
            if self._last_center is not None and self._pick_age < 10:
                center = self._last_center
                self._pick_age += 1
                self._set_cursor_visible(True)
                self._cursor_actor.SetPosition(center)
                self.viewer.plotter.render()
                self._was_down = left_down
                return
            self._last_center = None
            self._pick_age = 0
            self._set_cursor_visible(False)
            if not left_down and self._was_down:
                if self._modified:
                    self._debounce.stop()
                    self._apply_and_update()
            self._was_down = left_down
            return

        self._last_center = center
        self._pick_age = 0
        self._set_cursor_visible(True)
        self._cursor_actor.SetPosition(center)

        if left_down and not self._was_down:
            self._modified = False
            self.brush._push_undo()
            if self.brush.erase_no_undo(center):
                self._modified = True
                self._debounce.start(200)

        elif left_down and self._was_down:
            if self.brush.erase_no_undo(center):
                self._modified = True
                self._debounce.start(200)

        elif not left_down and self._was_down:
            if self._modified:
                self._debounce.stop()
                self._apply_and_update()

        self._was_down = left_down
        self.viewer.plotter.render()

    # ── Picking ─────────────────────────────────────────

    def _pick_screen(self, x, y, w, h):

        ratio = self.viewer.plotter.devicePixelRatio()
        x_px = int(x * ratio)
        y_px = int((h - 1 - y) * ratio)

        picker = vtk.vtkCellPicker()
        picker.SetTolerance(0.001)
        picker.Pick(x_px, y_px, 0, self.viewer.plotter.renderer)

        if picker.GetCellId() < 0:
            return None

        return np.array(picker.GetPickPosition())

    # ── Mesh ────────────────────────────────────────────

    def _apply_and_update(self):

        if not self._modified:
            return
        self._modified = False
        mesh = volume_to_mesh(self.brush.volume)
        self.viewer.update_mesh(mesh)

    # ── Cursor ──────────────────────────────────────────

    def _show_cursor(self):

        self._hide_cursor()
        self._rebuild_cursor()

        if self._cursor is not None:
            self._cursor_actor = self.viewer.plotter.add_mesh(
                self._cursor,
                color="red",
                opacity=0.30,
                style="surface",
                smooth_shading=True,
            )
            self._cursor_actor.SetPickable(False)

    def _hide_cursor(self):

        if self._cursor_actor is not None:
            self.viewer.plotter.remove_actor(self._cursor_actor)
            self._cursor_actor = None
        self._cursor = None

    def _set_cursor_visible(self, visible):

        if self._cursor_actor is not None:
            cur = self._cursor_actor.GetVisibility()
            if cur != visible:
                self._cursor_actor.SetVisibility(visible)

    def _rebuild_cursor(self):

        r = float(self.brush.radius)

        if self.brush.shape == "sphere":
            self._cursor = pv.Sphere(radius=r, theta_resolution=24, phi_resolution=24)
        else:
            self._cursor = pv.Cube()
            self._cursor.scale([r * 2] * 3, inplace=True)

    def rebuild_cursor(self):

        if self.enabled:
            self._show_cursor()
