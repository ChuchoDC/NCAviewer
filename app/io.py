import numpy as np


def load_volume(filename):

    volume = np.load(filename)

    return volume