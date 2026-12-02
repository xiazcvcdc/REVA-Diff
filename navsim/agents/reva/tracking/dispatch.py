import numpy as np


def track_one(args):
    from navsim.agents.reva.tracking.histories import tracker_scene

    times, poses, segments, predictions, cls, limit = args
    boxes = np.zeros((len(times), 128, 5), np.float32)
    scores = np.zeros((len(times), 128), np.float32)
    for i, p in predictions.items():
        keep = np.flatnonzero((p["classes"] == cls) & (p["scores"] >= 0.1))
        keep = keep[np.argsort(-p["scores"][keep], kind="stable")[:128]]
        boxes[i, : len(keep)] = p["boxes"][keep][:, [0, 1, 6, 3, 4]]
        scores[i, : len(keep)] = p["scores"][keep]
    h, v, _, _ = tracker_scene(
        None, times, poses, boxes, scores, len(times) - 1, segments, limit
    )
    return h, v, np.full(len(h), cls, np.int64)
