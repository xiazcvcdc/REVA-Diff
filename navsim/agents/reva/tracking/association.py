from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment
from navsim.agents.reva.tracking.base import (
    TrackerConfig,
    VehicleTracker,
    rotation,
    wrap,
)


@dataclass
class RefinedTrackerConfig(TrackerConfig):
    lateral_gate: float = 2.0
    initial_longitudinal_gate: float = 12.0
    mature_longitudinal_gate: float = 3.0
    unmatched_cost: float = 1.5
    ambiguity_margin: float = 0.08
    max_shape_ratio: float = 2.0
    use_robust_motion: bool = True
    motion_process_std: float = 0.5
    motion_noise_floor: float = 0.35
    huber_radius: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        for k in (
            "lateral_gate",
            "initial_longitudinal_gate",
            "mature_longitudinal_gate",
            "unmatched_cost",
            "max_shape_ratio",
            "motion_process_std",
            "motion_noise_floor",
            "huber_radius",
        ):
            if getattr(self, k) <= 0:
                raise ValueError("Require positive " + k)
        if self.ambiguity_margin < 0:
            raise ValueError("Negative ambiguity margin")


def rectangle_iou(a, b):

    c, s = np.cos(a[2]), np.sin(a[2])
    delta = b[:2] - a[:2]
    d = np.array([c * delta[0] + s * delta[1], -s * delta[0] + c * delta[1]])
    angle = b[2] - a[2]
    c0, s0 = abs(np.cos(angle)), abs(np.sin(angle))
    extent = np.array([b[3] * c0 + b[4] * s0, b[3] * s0 + b[4] * c0])
    overlap = np.maximum(
        0,
        np.minimum(a[3:5] / 2, d + extent / 2)
        - np.maximum(-a[3:5] / 2, d - extent / 2),
    )
    inter = float(np.prod(overlap))
    return inter / max(float(np.prod(a[3:5]) + np.prod(extent) - inter), 1e-6)


def robust_velocity(history, noise, radius):
    if len(history) < 3 or history[-1][0] - history[0][0] < 0.9:
        return None
    t = np.array([v[0] - history[-1][0] for v in history])
    p = np.stack([v[1] for v in history])
    A = np.column_stack([t, np.ones(len(t))])
    w = np.ones(len(t))
    coef = np.linalg.lstsq(A, p, rcond=None)[0]
    for _ in range(3):
        residual = np.linalg.norm(p - A @ coef, axis=1)
        w = np.minimum(1.0, radius / np.maximum(residual, 1e-6))
        coef = np.linalg.lstsq(
            A * np.sqrt(w[:, None]), p * np.sqrt(w[:, None]), rcond=None
        )[0]
    residual = p - A @ coef
    spread = float(np.sum(w * (t - np.average(t, weights=w)) ** 2))
    variance = np.maximum(
        np.sum(w[:, None] * residual**2, axis=0) / max(float(w.sum()) - 2, 1), noise**2
    )
    return (
        coef[0],
        variance / max(spread, 1e-6),
        float(np.sqrt(np.mean(residual**2))),
        float(np.min(w)),
    )


class RefinedVehicleTracker(VehicleTracker):
    def __init__(self, config=None):
        super().__init__(config or RefinedTrackerConfig())
        self.margin = {}

    def _assign(self, ti, di, detections, R):
        if not ti or not di:
            return []
        cfg = self.cfg
        cost = np.full((len(ti), len(di)), 1e6)
        for ii, i in enumerate(ti):
            tr = self.tracks[i]
            v = tr["x"][2:]
            speed = np.linalg.norm(v)
            heading = (
                np.arctan2(v[1], v[0])
                if tr["hits"] >= cfg.confirm_hits and speed > 2
                else tr["shape"][0]
            )
            c, s = np.cos(heading), np.sin(heading)
            mature = tr["hits"] >= cfg.confirm_hits and tr.get(
                "motion_initialized", False
            )
            longitudinal = (
                cfg.mature_longitudinal_gate + 0.3 * speed
                if mature
                else cfg.initial_longitudinal_gate
            )
            prediction = np.r_[tr["x"][:2], tr["shape"]]
            for jj, j in enumerate(di):
                b = detections[j]
                delta = b[:2] - tr["x"][:2]
                along = c * delta[0] + s * delta[1]
                across = -s * delta[0] + c * delta[1]
                if abs(across) > cfg.lateral_gate or abs(along) > longitudinal:
                    continue
                ratio = np.log(b[3:5] / tr["shape"][1:])
                if np.max(abs(ratio)) > np.log(cfg.max_shape_ratio):
                    continue
                angle = abs(wrap(b[2] - tr["shape"][0]))
                angle = min(angle, np.pi - angle)
                loc = np.sqrt(
                    (along / longitudinal) ** 2 + (across / cfg.lateral_gate) ** 2
                )
                overlap = rectangle_iou(prediction, b)
                cost[ii, jj] = (
                    loc
                    + 0.55 * (1 - overlap)
                    + 0.25 * np.linalg.norm(ratio)
                    + 0.15 * angle
                )

        dummy = np.full((len(ti), len(ti)), 1e6)
        np.fill_diagonal(dummy, cfg.unmatched_cost)
        ii, jj = linear_sum_assignment(np.column_stack([cost, dummy]))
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
        return pairs

    def step(self, timestamp_us, ego_pose, boxes, scores):
        self.margin = {}
        outputs = super().step(timestamp_us, ego_pose, boxes, scores)
        if not self.cfg.use_robust_motion:
            return outputs
        cfg = self.cfg
        time = timestamp_us / 1e6
        rot = rotation(ego_pose[2])
        byid = {o["id"]: o for o in outputs}
        for tr in self.tracks:
            out = byid[tr["id"]]
            fit = robust_velocity(tr["history"], cfg.measurement_std, cfg.huber_radius)
            dt = max(self.dt, 0.001)
            if "motion_x" in tr:
                F = np.eye(4)
                F[0, 2] = F[1, 3] = dt
                G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
                tr["motion_x"] = F @ tr["motion_x"]
                tr["motion_P"] = (
                    F @ tr["motion_P"] @ F.T + G @ G.T * cfg.motion_process_std**2
                )
            if fit is not None and tr["det_index"] >= 0:
                v, variance, residual, minweight = fit
                variance = np.maximum(variance, cfg.motion_noise_floor**2)
                if "motion_x" not in tr:
                    tr["motion_x"] = np.r_[v, 0.0, 0.0]
                    tr["motion_P"] = np.diag(np.r_[variance, np.ones(2) * 2])
                    tr["motion_initialized"] = True
                else:
                    state = tr["motion_x"]
                    P = tr["motion_P"]
                    S = P[:2, :2] + np.diag(variance)
                    K = np.linalg.solve(S, P[:, :2].T).T
                    innovation = v - state[:2]

                    normalized = innovation @ np.linalg.solve(S, innovation)
                    if normalized > 9:
                        variance *= normalized / 9
                        S = P[:2, :2] + np.diag(variance)
                        K = np.linalg.solve(S, P[:, :2].T).T
                    state += K @ innovation
                    L = np.eye(4)
                    L[:, :2] -= K
                    tr["motion_P"] = L @ P @ L.T + K @ np.diag(variance) @ K.T
                tr["motion_residual"] = residual
                tr["motion_minweight"] = minweight
                tr["fit_variance"] = variance
                tr["raw_fit_v"] = v
            if "motion_x" in tr:
                velocity = tr["motion_x"][:2]
                Pv = tr["motion_P"][:2, :2]
                tr["x"][2:] = velocity

                tr["P"][:2, 2:] = 0
                tr["P"][2:, :2] = 0
                tr["P"][2:, 2:] = Pv
                sigma = float(np.sqrt(np.linalg.eigvalsh(Pv).max()))
                diff = float(np.linalg.norm(velocity - tr["raw_fit_v"]))
                matched = tr["det_index"] >= 0
                initialized = tr["hits"] >= cfg.confirm_hits
                valid = (
                    initialized
                    and sigma <= cfg.max_velocity_std
                    and diff <= cfg.velocity_disagreement
                    and tr["motion_residual"] <= cfg.measurement_std * 1.5
                )
                quality = (
                    valid
                    and matched
                    and out["position_std"] <= cfg.max_position_std
                    and self.margin.get(tr["id"], cfg.unmatched_cost)
                    >= cfg.ambiguity_margin
                )
                out.update(
                    velocity=(velocity @ rot).astype(np.float32),
                    velocity_std=sigma,
                    ols_velocity=(tr["raw_fit_v"] @ rot).astype(np.float32),
                    ols_std=float(np.sqrt(max(tr["fit_variance"]))),
                    velocity_disagreement=diff,
                    velocity_valid=valid,
                    quality=quality,
                    motion_state=0,
                )
                out["covariance"][2:, 2:] = (rot.T @ Pv @ rot).astype(np.float32)
                out["covariance"][:2, 2:] = 0
                out["covariance"][2:, :2] = 0
                if valid:
                    if np.linalg.norm(velocity) + 2 * sigma < cfg.static_upper_speed:
                        out["motion_state"] = 1
                    elif np.linalg.norm(velocity) - 2 * sigma > cfg.static_upper_speed:
                        out["motion_state"] = 2
            else:

                tr["x"][2:] = 0
                out["velocity_valid"] = False
                out["quality"] = False
                out["motion_state"] = 0
        return outputs
