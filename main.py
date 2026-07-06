import sys
import numpy as np

from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QFileDialog,
    QMessageBox,
    QSpinBox,
)
from PySide6.QtCore import QThread, Signal

from app.viewer import Viewer
from app.io import load_volume
from app.volume import volume_to_mesh
from app.brush import BrushEngine
from app.editor import Editor3D
from app.nca import NCAEngine


class NCAWorker(QThread):

    finished = Signal(object)

    def __init__(self, volume, original=None, steps=100):
        super().__init__()
        self.volume = volume
        self.original = original
        self.steps = steps
        self._abort = False
        self.engine = NCAEngine()

    def run(self):
        if self.original is not None:
            out = self.engine.reconstruct_masked(self.volume, self.original, self.steps)
        else:
            state = self.engine.init_state(self.volume)
            for _ in range(self.steps):
                if self._abort:
                    break
                state = self.engine.step(state)
            out = self.engine._decode(state)
        self.finished.emit(out)

    def abort(self):
        self._abort = True


class MainWindow(QMainWindow):

    def __init__(self):

        super().__init__()

        self.setWindowTitle("NCA Explorer")
        self.resize(1200, 900)

        self.brush_engine = BrushEngine()
        self.editor = None
        self._nca_worker = None
        self._original_volume = None

        self._setup_toolbar()

        self.viewer = Viewer()
        self.setCentralWidget(self.viewer)

        self._load_volume("data/skull_deformed.npy")

    # ── Toolbar ─────────────────────────────────────────────

    def _setup_toolbar(self):

        toolbar = self.addToolBar("Principal")
        toolbar.setMovable(False)

        # ── Archivo ──
        btn_load = toolbar.addAction("Cargar")
        btn_load.triggered.connect(self._on_load)

        btn_export = toolbar.addAction("Exportar")
        btn_export.triggered.connect(self._on_export)

        toolbar.addSeparator()

        # ── Brush ──
        self.brush_action = toolbar.addAction("Brush")
        self.brush_action.setCheckable(True)
        self.brush_action.triggered.connect(self._on_brush_toggle)

        # Shape: Sphere / Cube
        self.shape_action = toolbar.addAction("Sphere")
        self.shape_action.setCheckable(True)
        self.shape_action.setChecked(True)
        self.shape_action.triggered.connect(self._on_shape_toggle)

        # Radius
        lbl = QSpinBox()
        lbl.setRange(1, 30)
        lbl.setValue(5)
        lbl.setPrefix("R: ")
        lbl.valueChanged.connect(self._on_radius_changed)
        toolbar.addWidget(lbl)
        self._radius_spin = lbl

        toolbar.addSeparator()

        # Undo / Redo
        self._undo_action = toolbar.addAction("Undo")
        self._undo_action.setEnabled(False)
        self._undo_action.triggered.connect(self._on_undo)

        self._redo_action = toolbar.addAction("Redo")
        self._redo_action.setEnabled(False)
        self._redo_action.triggered.connect(self._on_redo)

        toolbar.addSeparator()

        # NCA (v0.5)
        btn_run = toolbar.addAction("Run NCA")
        btn_run.triggered.connect(self._on_run_nca)

        btn_stop = toolbar.addAction("Stop")
        btn_stop.triggered.connect(self._on_stop_nca)

        toolbar.addSeparator()

        # Animación (v0.6)
        self.anim_action = toolbar.addAction("Animar")
        self.anim_action.setCheckable(True)
        self.anim_action.triggered.connect(self._on_animate_toggle)

        toolbar.addSeparator()

        # Vista
        btn_reset = toolbar.addAction("Reset View")
        btn_reset.triggered.connect(self._on_reset_view)

        btn_screenshot = toolbar.addAction("Captura")
        btn_screenshot.triggered.connect(self._on_screenshot)

    # ── Volumen ─────────────────────────────────────────────

    def _load_volume(self, path):

        volume = load_volume(path)

        if np.issubdtype(volume.dtype, np.floating) and volume.min() < 0:
            volume = volume.astype(np.float32)

        self._original_volume = volume.copy()
        self.brush_engine.set_volume(volume)

        if self.editor is not None:
            self.editor.disable()

        self.editor = Editor3D(self.viewer, self.brush_engine)

        mesh = volume_to_mesh(volume)
        self.viewer.show_mesh(mesh)

        self._update_undo_buttons()

    def _on_load(self):

        path, _ = QFileDialog.getOpenFileName(
            self, "Cargar volumen", "data/", "NumPy (*.npy);;Todos (*)"
        )

        if path:
            self._load_volume(path)

    def _on_export(self):

        path, _ = QFileDialog.getSaveFileName(
            self, "Exportar malla", "output/",
            "STL (*.stl);;PLY (*.ply);;OBJ (*.obj)",
        )

        if path and self.viewer.mesh is not None:
            self.viewer.mesh.save(path)
            QMessageBox.information(
                self, "Exportar", f"Malla guardada en:\n{path}"
            )

    # ── Brush (v0.4) ────────────────────────────────────────

    def _on_brush_toggle(self, checked):

        if self.editor is None:
            return

        if checked:
            self.editor.enable()
        else:
            self.editor.disable()

    def _on_shape_toggle(self, checked):

        if not checked:
            self.shape_action.setText("Cube")
            self.brush_engine.shape = "cube"
        else:
            self.shape_action.setText("Sphere")
            self.brush_engine.shape = "sphere"

        if self.editor is not None:
            self.editor.rebuild_cursor()

    def _on_radius_changed(self, value):

        self.brush_engine.radius = value

        if self.editor is not None:
            self.editor.rebuild_cursor()

    def _on_undo(self):

        if self.brush_engine.undo():
            mesh = volume_to_mesh(self.brush_engine.volume)
            self.viewer.update_mesh(mesh)
            self._update_undo_buttons()

    def _on_redo(self):

        if self.brush_engine.redo():
            mesh = volume_to_mesh(self.brush_engine.volume)
            self.viewer.update_mesh(mesh)
            self._update_undo_buttons()

    def _update_undo_buttons(self):

        self._undo_action.setEnabled(self.brush_engine.can_undo())
        self._redo_action.setEnabled(self.brush_engine.can_redo())

    # ── NCA (v0.5) ──────────────────────────────────────────

    def _on_run_nca(self):

        if self._nca_worker is not None and self._nca_worker.isRunning():
            return

        self.statusBar().showMessage("NCA corriendo...")

        if self.editor is not None and self.editor.enabled:
            self.editor.disable()
            self.brush_action.setChecked(False)

        vol = self.brush_engine.volume.copy()

        self._nca_worker = NCAWorker(vol, original=self._original_volume, steps=100)
        self._nca_worker.finished.connect(self._on_nca_done)
        self._nca_worker.start()

    def _on_stop_nca(self):

        if self._nca_worker is not None:
            self._nca_worker.abort()

    def _on_nca_done(self, volume):

        self.brush_engine.set_volume(volume)
        mesh = volume_to_mesh(volume)
        self.viewer.update_mesh(mesh)
        self.statusBar().showMessage("NCA listo", 3000)

    # ── Animación (v0.6) ────────────────────────────────────

    def _on_animate_toggle(self, checked):
        pass

    # ── Vista ───────────────────────────────────────────────

    def _on_reset_view(self):
        self.viewer.plotter.reset_camera()

    def _on_screenshot(self):

        path, _ = QFileDialog.getSaveFileName(
            self, "Guardar captura", "output/",
            "PNG (*.png);;JPG (*.jpg)",
        )

        if path:
            self.viewer.plotter.screenshot(path)


if __name__ == "__main__":

    app = QApplication(sys.argv)

    window = MainWindow()
    window.show()

    sys.exit(app.exec())
