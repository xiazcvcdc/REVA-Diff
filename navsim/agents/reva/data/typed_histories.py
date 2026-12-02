import numpy as np


def typed_histories(times, poses, segments, predictions, anchor):
    from navsim.agents.reva.tracking.histories import tracker_scene

    histories = []
    valids = []
    classes = []
    for cls, limit in ((0, 64), (1, 16), (2, 16)):
        boxes = np.zeros((len(times), 128, 5), np.float32)
        scores = np.zeros((len(times), 128), np.float32)
        for i in range(max(0, anchor - 3), anchor + 1):
            if i not in predictions or segments[i] != segments[anchor]:
                continue
            p = predictions[i]
            keep = np.flatnonzero((p["classes"] == cls) & (p["scores"] >= 0.1))
            keep = keep[np.argsort(-p["scores"][keep], kind="stable")[:128]]
            boxes[i, : len(keep)] = p["boxes"][keep][:, [0, 1, 6, 3, 4]]
            scores[i, : len(keep)] = p["scores"][keep]
        h, v, _, _ = tracker_scene(
            None, times, poses, boxes, scores, anchor, segments, limit
        )
        histories.append(h)
        valids.append(v)
        classes.append(np.full(len(h), cls, np.int64))
    return np.concatenate(histories), np.concatenate(valids), np.concatenate(classes)
