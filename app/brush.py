import numpy as np


class BrushEngine:

    def __init__(self, volume=None):

        self._original = volume.copy() if volume is not None else None
        self.volume = volume.copy() if volume is not None else None
        self.radius = 5
        self.shape = "sphere"
        self._undo_stack = []
        self._redo_stack = []
        self._max_undo = 50

    def set_volume(self, volume):

        self._original = volume.copy()
        self.volume = volume.copy()
        self._undo_stack.clear()
        self._redo_stack.clear()

    def _push_undo(self):

        if self.volume is not None:
            self._undo_stack.append(self.volume.copy())
            if len(self._undo_stack) > self._max_undo:
                self._undo_stack.pop(0)
            self._redo_stack.clear()

    def _empty_value(self):

        if np.issubdtype(self.volume.dtype, np.floating) and self.volume.min() < 0:
            return float(self.volume.max())
        return type(self.volume.flat[0])(0)

    def erase_no_undo(self, center):

        if self.volume is None:
            return False

        c = np.round(center).astype(int)
        r = int(self.radius)
        shp = self.volume.shape
        empty = self._empty_value()

        x0 = max(0, c[0] - r)
        x1 = min(shp[0], c[0] + r + 1)
        y0 = max(0, c[1] - r)
        y1 = min(shp[1], c[1] + r + 1)
        z0 = max(0, c[2] - r)
        z1 = min(shp[2], c[2] + r + 1)

        region = self.volume[x0:x1, y0:y1, z0:z1]

        if self.shape == "cube":
            mask = region > 0 if empty == 0 else region < 0
        else:
            xs = np.arange(x0, x1) - c[0]
            ys = np.arange(y0, y1) - c[1]
            zs = np.arange(z0, z1) - c[2]
            xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
            inside = xx ** 2 + yy ** 2 + zz ** 2 <= r ** 2
            mask = inside & (region > 0 if empty == 0 else region < 0)

        changed = bool(np.any(mask))
        region[mask] = empty
        return changed

    def erase(self, center):

        self._push_undo()
        return self.erase_no_undo(center)

    def undo(self):

        if not self._undo_stack:
            return False

        self._redo_stack.append(self.volume.copy())
        self.volume = self._undo_stack.pop()
        return True

    def redo(self):

        if not self._redo_stack:
            return False

        self._undo_stack.append(self.volume.copy())
        self.volume = self._redo_stack.pop()
        return True

    def can_undo(self):

        return len(self._undo_stack) > 0

    def can_redo(self):

        return len(self._redo_stack) > 0

    def reset(self):

        if self._original is not None:
            self.volume = self._original.copy()
            self._undo_stack.clear()
            self._redo_stack.clear()
