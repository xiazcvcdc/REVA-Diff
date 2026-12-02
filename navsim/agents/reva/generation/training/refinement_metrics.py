import numpy as np


def diversity(xy):
    if len(xy) < 2:
        return np.nan
    i, j = np.triu_indices(len(xy), 1)
    return np.linalg.norm(xy[i] - xy[j], axis=-1).mean()
