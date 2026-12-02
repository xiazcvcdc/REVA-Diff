import types
import time, os
import numpy as np
from scipy.optimize import linear_sum_assignment
from concurrent.futures import ThreadPoolExecutor

STATS = {}
POOL = None


def add(key, value):
    STATS[key] = STATS.get(key, 0) + value


def assign(self, ti, di, detections, R):
    if not ti or not di:
        return []
    begin = time.perf_counter()
    cfg = self.cfg
    selected = detections[np.asarray(di)]
    cost = np.full((len(ti), len(di)), 1e6)

    def row(job):
        ii, i = job
        tr = self.tracks[i]
        v = tr["x"][2:]
        speed = np.linalg.norm(v)
        heading = (
            np.arctan2(v[1], v[0])
            if tr["hits"] >= cfg.confirm_hits and speed > 2
            else tr["shape"][0]
        )
        c, s = np.cos(heading), np.sin(heading)
        mature = tr["hits"] >= cfg.confirm_hits and tr.get("motion_initialized", False)
        longitudinal = (
            cfg.mature_longitudinal_gate + 0.3 * speed
            if mature
            else cfg.initial_longitudinal_gate
        )
        t = time.perf_counter()
        delta = selected[:, :2] - tr["x"][:2]
        along = c * delta[:, 0] + s * delta[:, 1]
        across = -s * delta[:, 0] + c * delta[:, 1]
        ids = np.flatnonzero(
            (abs(across) <= cfg.lateral_gate) & (abs(along) <= longitudinal)
        )
        distance_pass = len(ids)
        if len(ids):
            ratios = np.log(selected[ids, 3:5] / tr["shape"][1:])
            ids = ids[np.max(abs(ratios), axis=1) <= np.log(cfg.max_shape_ratio)]
        gate_s = time.perf_counter() - t
        t = time.perf_counter()
        prediction = np.concatenate([tr["x"][:2], tr["shape"]])
        values = []
        from navsim.agents.reva.tracking.association import rectangle_iou
        from navsim.agents.reva.tracking.base import wrap

        for jj in ids:

            b = selected[jj]
            d = b[:2] - tr["x"][:2]
            a = c * d[0] + s * d[1]
            z = -s * d[0] + c * d[1]
            ratio = np.log(b[3:5] / tr["shape"][1:])
            angle = abs(wrap(b[2] - tr["shape"][0]))
            angle = min(angle, np.pi - angle)
            loc = np.sqrt((a / longitudinal) ** 2 + (z / cfg.lateral_gate) ** 2)
            overlap = rectangle_iou(prediction, b)
            values.append(
                (
                    jj,
                    loc
                    + 0.55 * (1 - overlap)
                    + 0.25 * np.linalg.norm(ratio)
                    + 0.15 * angle,
                )
            )
        return ii, values, gate_s, time.perf_counter() - t, distance_pass, len(ids)

    global POOL
    threads = int(os.environ.get("NATIVE_TRACKER_ROW_THREADS", "1"))
    if threads > 1 and len(ti) >= 16 and len(ti) * len(di) >= 1024:
        if POOL is None:
            POOL = ThreadPoolExecutor(threads)
        rows = POOL.map(row, enumerate(ti))
        add("parallel_assign_calls", 1)
    else:
        rows = map(row, enumerate(ti))
    for ii, values, gate_s, cost_s, dp, sp in rows:
        for jj, value in values:
            cost[ii, jj] = value
        add("gate_row_cpu_wall_s", gate_s)
        add("valid_pair_cost_row_s", cost_s)
        add("pairs_distance_pass", dp)
        add("pairs_shape_pass", sp)
    add("pairs_total", len(ti) * len(di))
    add("association_build_s", time.perf_counter() - begin)
    t = time.perf_counter()
    dummy = np.full((len(ti), len(ti)), 1e6)
    np.fill_diagonal(dummy, cfg.unmatched_cost)
    ii, jj = linear_sum_assignment(np.column_stack([cost, dummy]))
    add("hungarian_s", time.perf_counter() - t)
    t = time.perf_counter()
    pairs = []
    for i, j in zip(ii, jj):
        if j >= len(di) or cost[i, j] >= cfg.unmatched_cost:
            continue
        other_row = np.delete(cost[i], j)
        other_col = np.delete(cost[:, j], i)
        second = min(
            np.min(other_row, initial=cfg.unmatched_cost),
            np.min(other_col, initial=cfg.unmatched_cost),
        )
        margin = float(second - cost[i, j])
        if margin < cfg.ambiguity_margin:
            continue
        self.margin[self.tracks[ti[i]]["id"]] = margin
        pairs.append((ti[i], di[j]))
    add("ambiguity_s", time.perf_counter() - t)
    add("assign_calls", 1)
    return pairs


def install():
    from navsim.agents.reva.tracking.association import RefinedVehicleTracker

    if getattr(RefinedVehicleTracker, "_exact_gate_installed", False):
        return
    RefinedVehicleTracker._assign = assign
    RefinedVehicleTracker._exact_gate_installed = True


def tracker_task(task):
    from navsim.agents.reva.runtime.profiling import tracker_task as original

    STATS.clear()
    value, stats = original(task)
    stats["association_detail"] = dict(STATS)
    return value, stats


def install_diagnostics():

    from navsim.agents.reva.tracking.base import VehicleTracker
    from navsim.agents.reva.tracking.association import RefinedVehicleTracker

    def timed(fn, label):
        def call(*args, **kw):
            start = time.perf_counter()
            try:
                return fn(*args, **kw)
            finally:
                add(label + "_s", time.perf_counter() - start)
                add(label + "_calls", 1)

        return call

    class Linalg:
        def __getattr__(self, k):
            f = getattr(np.linalg, k)
            return timed(f, "linalg_" + k) if k in ["solve", "lstsq", "eigvalsh"] else f

    class Facade:
        linalg = Linalg()

        def __init__(self, old):
            self.old = old

        def __getattr__(self, k):
            return getattr(self.old, k)

    for cls, name in [(VehicleTracker, "step"), (RefinedVehicleTracker, "step")]:
        fn = getattr(cls, name)
        env = dict(fn.__globals__)
        env["np"] = Facade(env["np"])
        for helper in ["measurement_cov", "robust_velocity"]:
            if helper in env:
                f = env[helper]
                if helper == "robust_velocity":
                    inner = dict(f.__globals__)
                    inner["np"] = Facade(inner["np"])
                    f = types.FunctionType(
                        f.__code__, inner, f.__name__, f.__defaults__, f.__closure__
                    )
                env[helper] = timed(f, helper)
        setattr(
            cls,
            name,
            types.FunctionType(
                fn.__code__, env, fn.__name__, fn.__defaults__, fn.__closure__
            ),
        )
    VehicleTracker._predict = timed(VehicleTracker._predict, "kalman_predict")
