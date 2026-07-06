import pyvista as pv
from pyvistaqt import QtInteractor

from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
)


class Viewer(QWidget):

    def __init__(self):

        super().__init__()

        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)

        self.plotter = QtInteractor(self)
        layout.addWidget(self.plotter)
        self.setLayout(layout)

        self.mesh = None
        self._mesh_actor = None

    def show_mesh(self, mesh):

        self.plotter.clear()
        self.mesh = mesh

        self._mesh_actor = self.plotter.add_mesh(
            mesh,
            color="lightgray",
            smooth_shading=True,
        )

        self.plotter.reset_camera()

    def update_mesh(self, mesh):

        if self._mesh_actor is not None:
            self.plotter.remove_actor(self._mesh_actor)

        self.mesh = mesh

        self._mesh_actor = self.plotter.add_mesh(
            mesh,
            color="lightgray",
            smooth_shading=True,
        )

        self.plotter.render()
