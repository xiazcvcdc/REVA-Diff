import numpy as np

SOURCE_NAMES = ["STAGE1", "LOCAL", "EXPERT", "INVALID"]
TRANSITION_NAMES = ["KEEP", "IMPROVE", "RECOVERY", "DEAD"]


def safe(metrics):
    return (metrics[..., 1] == 1) & (metrics[..., 2] == 1)


def nearest_anchor(xy, anchors):
    return (
        np.linalg.norm(xy[..., None, :, :] - anchors, axis=-1)
        .mean(axis=-1)
        .argmin(axis=-1)
    )
