import numpy as np

import shapely


def corners(boxes):
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 5)
    base = (
        np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]], dtype=np.float64)[None]
        * b[:, None, 3:5]
        / 2
    )
    co = np.cos(b[:, 2, None])
    si = np.sin(b[:, 2, None])
    x = base[..., 0]
    y = base[..., 1]
    return np.stack(
        [x * co - y * si + b[:, 0, None], x * si + y * co + b[:, 1, None]], -1
    )


def bev5(boxes):
    return np.asarray(boxes)[:, [0, 1, 6, 3, 4]]


def rotated_nms(boxes, scores, classes, threshold=0.2, max_output=300):
    boxes = np.asarray(boxes)
    scores = np.asarray(scores)
    classes = np.asarray(classes)
    order = np.argsort(-scores, kind="stable")
    keep = []
    c = corners(bev5(boxes))
    lo = c.min(1)
    hi = c.max(1)
    polygons = None
    while len(order) and len(keep) < max_output:
        i = order[0]
        keep.append(int(i))
        rest = order[1:]
        possible = (classes[rest] == classes[i]) & (
            (hi[i] >= lo[rest]) & (hi[rest] >= lo[i])
        ).all(1)
        suppress = np.zeros(len(rest), bool)
        if possible.any():
            if polygons is None:
                polygons = shapely.polygons(c)
            js = rest[possible]
            inter = shapely.area(shapely.intersection(polygons[i], polygons[js]))
            union = shapely.area(polygons[i]) + shapely.area(polygons[js]) - inter
            suppress[possible] = inter / np.maximum(union, 1e-12) > threshold
        order = rest[~suppress]
    return np.asarray(keep, np.int64)
