import numpy as np
import pyvista as pv


def _guess_level(volume):

    if np.issubdtype(volume.dtype, np.floating) and volume.min() < 0:
        return 0.0
    return 0.5


def volume_to_mesh(volume, level=None):

    if level is None:
        level = _guess_level(volume)

    grid = pv.ImageData(dimensions=volume.shape)
    grid["values"] = volume.ravel(order="F")

    mesh = grid.contour(isosurfaces=[level])

    return mesh
