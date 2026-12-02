import types
import numpy as np
import torch
import shapely
from navsim.agents.reva.perception.detection_geometry import corners, bev5


def rotated_nms_cached(boxes, scores, classes, threshold=0.2, max_output=300):
    boxes = np.asarray(boxes)
    scores = np.asarray(scores)
    classes = np.asarray(classes)
    order = np.argsort(-scores, kind="stable")
    keep = []
    c = corners(bev5(boxes))
    lo = c.min(1)
    hi = c.max(1)
    polygons = areas = None
    possible = (
        (classes[:, None] == classes[None, :])
        & (hi[:, None, 0] >= lo[None, :, 0])
        & (hi[None, :, 0] >= lo[:, None, 0])
        & (hi[:, None, 1] >= lo[None, :, 1])
        & (hi[None, :, 1] >= lo[:, None, 1])
    )
    while len(order) and len(keep) < max_output:
        i = order[0]
        keep.append(int(i))
        rest = order[1:]
        overlap = possible[i, rest]
        suppress = np.zeros(len(rest), bool)
        if overlap.any():
            if polygons is None:
                polygons = shapely.polygons(c)
                areas = shapely.area(polygons)
            js = rest[overlap]
            inter = shapely.area(shapely.intersection(polygons[i], polygons[js]))
            union = areas[i] + areas[js] - inter
            suppress[overlap] = inter / np.maximum(union, 1e-12) > threshold
        order = rest[~suppress]
    return np.asarray(keep, np.int64)


def decode_fast(*args, **kwargs):
    from navsim.agents.reva.perception.detection import decode

    fn = decode.__wrapped__
    env = dict(fn.__globals__, rotated_nms=rotated_nms_cached)
    fast = types.FunctionType(
        fn.__code__, env, fn.__name__, fn.__defaults__, fn.__closure__
    )
    with torch.no_grad():
        return fast(*args, **kwargs)


class Float64R:
    def __getitem__(self, items):
        items = items if isinstance(items, tuple) else (items,)
        if all(
            (isinstance(v, np.ndarray) and v.ndim == 1 and v.dtype == np.float64)
            or isinstance(v, (float, np.float64))
            for v in items
        ):
            return np.concatenate(
                [np.asarray(v, dtype=np.float64).reshape(-1) for v in items]
            )
        return np.r_[items]


class NumpyFacade:
    r_ = Float64R()

    def __getattr__(self, key):
        return getattr(np, key)


def install_tracker_fast():
    from navsim.agents.reva.tracking.base import VehicleTracker
    from navsim.agents.reva.tracking.association import RefinedVehicleTracker

    for cls, method in [
        (VehicleTracker, "step"),
        (RefinedVehicleTracker, "step"),
        (RefinedVehicleTracker, "_assign"),
    ]:
        fn = getattr(cls, method)
        if isinstance(fn.__globals__.get("np"), NumpyFacade):
            continue
        env = dict(fn.__globals__, np=NumpyFacade())
        new = types.FunctionType(
            fn.__code__, env, fn.__name__, fn.__defaults__, fn.__closure__
        )
        setattr(cls, method, new)


def score_parallel(model, stream, reference, execution, diagnostics, state):
    from navsim.agents.reva.scoring.candidates.dual_view import factor

    parent = torch.cuda.current_stream()
    stream.wait_stream(parent)
    with torch.cuda.stream(stream):
        zr = model.reference_base.representation(reference, state)
        ref = torch.stack(
            [
                model.reference_base.heads[k](zr).squeeze(-1)
                for k in ["NC", "DAC", "EP", "TTC", "C"]
            ],
            -1,
        )
        rf = factor(ref)
    ze = model.base.representation(execution, state)
    model.base.last_temporal = None
    exe = torch.stack(
        [model.base.heads[k](ze).squeeze(-1) for k in ["NC", "DAC", "EP", "TTC", "C"]],
        -1,
    )
    ef = factor(exe)
    parent.wait_stream(stream)
    return dict(
        reference_sub_logits=ref,
        execution_sub_logits=exe,
        reference_factor=rf,
        execution_factor=ef,
        blend_factor=0.5 * (rf + ef),
    )
