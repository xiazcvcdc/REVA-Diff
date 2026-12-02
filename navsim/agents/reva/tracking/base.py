from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class TrackerConfig:
    high_score: float = 0.5
    low_score: float = 0.1
    measurement_std: float = 0.9
    acceleration_std: float = 2.0
    initial_velocity_std: float = 10.0
    mahalanobis_gate: float = 13.82
    base_distance_gate: float = 3.0
    max_distance_gate: float = 18.0
    confirm_hits: int = 3
    max_coast_seconds: float = 1.0
    shape_alpha: float = 0.25
    history_seconds: float = 2.5
    max_velocity_std: float = 2.0
    max_position_std: float = 1.5
    velocity_disagreement: float = 2.0
    static_upper_speed: float = 0.5

    def __post_init__(self):
        if not 0 <= self.low_score <= self.high_score <= 1:
            raise ValueError("Require0<=low_score<=high_score<=1")
        if not 0 < self.shape_alpha <= 1 or self.confirm_hits < 1:
            raise ValueError("Invalid shape smoothing/confirmation")
        for name in (
            "measurement_std",
            "acceleration_std",
            "initial_velocity_std",
            "mahalanobis_gate",
            "base_distance_gate",
            "max_distance_gate",
            "max_coast_seconds",
            "history_seconds",
            "max_velocity_std",
            "max_position_std",
            "velocity_disagreement",
            "static_upper_speed",
        ):
            if getattr(self, name) <= 0:
                raise ValueError("Require positive " + name)


def wrap(x):
    return np.arctan2(np.sin(x), np.cos(x))


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def measurement_cov(box, score, cfg):
    sigma = (
        cfg.measurement_std
        * (1 + np.linalg.norm(box[:2]) / 50)
        * (1 + 0.5 * (1 - score))
    )
    return np.eye(2) * sigma * sigma


class VehicleTracker:
    def __init__(self, config=None):
        self.cfg = config or TrackerConfig()
        self.tracks = []
        self.next_id = 0
        self.last_time = None
        self.origin = None

    def reset(self):
        self.tracks = []
        self.last_time = None
        self.origin = None

    def _predict(self, tr, dt):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        tr["x"] = F @ tr["x"]
        tr["P"] = F @ tr["P"] @ F.T + G @ G.T * self.cfg.acceleration_std**2

    def _assign(self, ti, di, detections, R):
        if not ti or not di:
            return []
        cost = np.full((len(ti), len(di)), 1e6)
        for ii, i in enumerate(ti):
            tr = self.tracks[i]
            sigma_v = np.sqrt(np.linalg.eigvalsh(tr["P"][2:, 2:]).max())
            distance_gate = min(
                self.cfg.max_distance_gate,
                self.cfg.base_distance_gate + 3 * sigma_v * max(self.dt, 0.1),
            )
            for jj, j in enumerate(di):
                b = detections[j]
                delta = b[:2] - tr["x"][:2]
                S = tr["P"][:2, :2] + R[j]
                maha = delta @ np.linalg.solve(S, delta)
                if (
                    maha > self.cfg.mahalanobis_gate
                    or np.linalg.norm(delta) > distance_gate
                ):
                    continue

                angle = abs(wrap(b[2] - tr["shape"][0]))
                angle = min(angle, np.pi - angle)
                ratio = np.log(
                    np.maximum(b[3:5], 0.2) / np.maximum(tr["shape"][1:], 0.2)
                )
                if np.max(abs(ratio)) > np.log(3.0):
                    continue
                c, s = np.cos(tr["shape"][0]), np.sin(tr["shape"][0])
                along = c * delta[0] + s * delta[1]
                across = -s * delta[0] + c * delta[1]
                cost[ii, jj] = (
                    np.sqrt(maha / self.cfg.mahalanobis_gate)
                    + 0.05 * np.sqrt(0.5 * along**2 + 2 * across**2)
                    + 0.2 * angle
                    + 0.2 * np.linalg.norm(ratio)
                )
        ii, jj = linear_sum_assignment(cost)
        return [(ti[i], di[j]) for i, j in zip(ii, jj) if cost[i, j] < 1e5]

    def step(self, timestamp_us, ego_pose, boxes, scores):
        time = float(timestamp_us) / 1e6
        pose = np.asarray(ego_pose, float)
        rot = rotation(pose[2])
        if self.origin is None:
            self.origin = pose[:2].copy()
        if self.last_time is not None and time <= self.last_time:
            raise ValueError("Tracker timestamps must increase")
        self.dt = 0.0 if self.last_time is None else time - self.last_time
        self.last_time = time
        for tr in self.tracks:
            self._predict(tr, self.dt)
            tr["det_index"] = -1
        valid = (
            np.isfinite(boxes).all(1)
            & np.isfinite(scores)
            & (scores >= self.cfg.low_score)
            & (boxes[:, 3] > 0.2)
            & (boxes[:, 3] < 25)
            & (boxes[:, 4] > 0.2)
            & (boxes[:, 4] < 8)
        )
        original_ids = np.flatnonzero(valid)
        detections = np.asarray(boxes[valid], float).copy()
        prob = np.asarray(scores[valid], float)
        R = [measurement_cov(b, p, self.cfg) for b, p in zip(detections, prob)]
        detections[:, :2] = detections[:, :2] @ rot.T + pose[:2] - self.origin
        detections[:, 2] = wrap(detections[:, 2] + pose[2])
        high = list(np.flatnonzero(prob >= self.cfg.high_score))
        low = list(np.flatnonzero(prob < self.cfg.high_score))
        pairs = self._assign(list(range(len(self.tracks))), high, detections, R)
        used_tracks = {i for i, j in pairs}
        used_det = {j for i, j in pairs}
        pairs += self._assign(
            [i for i in range(len(self.tracks)) if i not in used_tracks],
            low,
            detections,
            R,
        )
        for i, j in pairs:
            tr = self.tracks[i]
            b = detections[j]
            residual = b[:2] - tr["x"][:2]
            S = tr["P"][:2, :2] + R[j]
            K = np.linalg.solve(S, tr["P"][:, :2].T).T
            tr["x"] += K @ residual
            L = np.eye(4)
            L[:, :2] -= K
            tr["P"] = L @ tr["P"] @ L.T + K @ R[j] @ K.T
            tr["P"] = (tr["P"] + tr["P"].T) / 2
            dy = wrap(b[2] - tr["shape"][0])
            dy = wrap(dy - np.round(dy / np.pi) * np.pi)
            tr["shape"][0] = wrap(tr["shape"][0] + self.cfg.shape_alpha * dy)

            tr["shape"][1:] += self.cfg.shape_alpha * np.clip(
                b[3:5] - tr["shape"][1:], -0.5 * tr["shape"][1:], 0.5 * tr["shape"][1:]
            )
            tr["hits"] += 1
            tr["last_seen"] = time
            tr["score"] = float(prob[j])
            tr["det_index"] = int(original_ids[j])
            tr["history"].append((time, b[:2].copy()))
            tr["residual"] = float(np.linalg.norm(residual))
            tr["history"] = [
                v for v in tr["history"] if time - v[0] <= self.cfg.history_seconds
            ]
        used_det = {j for i, j in pairs}
        for j in high:
            if j in used_det:
                continue
            b = detections[j]
            self.tracks.append(
                dict(
                    id=self.next_id,
                    x=np.r_[b[:2], 0.0, 0.0],
                    P=np.diag(
                        [
                            R[j][0, 0],
                            R[j][1, 1],
                            self.cfg.initial_velocity_std**2,
                            self.cfg.initial_velocity_std**2,
                        ]
                    ),
                    shape=b[2:].copy(),
                    hits=1,
                    last_seen=time,
                    born=time,
                    score=float(prob[j]),
                    det_index=int(original_ids[j]),
                    history=[(time, b[:2].copy())],
                    residual=0.0,
                )
            )
            self.next_id += 1
        self.tracks = [
            tr
            for tr in self.tracks
            if time - tr["last_seen"] <= self.cfg.max_coast_seconds + 1e-6
        ]
        outputs = []
        for tr in self.tracks:
            hist = tr["history"]
            ols = None
            ols_std = np.inf
            if len(hist) >= 3 and hist[-1][0] - hist[0][0] >= 0.9:
                ts = np.array([v[0] - time for v in hist])
                positions = np.stack([v[1] for v in hist])
                design = np.column_stack([ts, np.ones(len(ts))])
                coef = np.linalg.lstsq(design, positions, rcond=None)[0]
                ols = coef[0]
                residual = positions - design @ coef
                variance = np.sum(residual**2, axis=0) / max(len(ts) - 2, 1)
                ols_std = float(
                    np.sqrt(np.max(variance) / max(np.sum((ts - ts.mean()) ** 2), 1e-6))
                )
            ps = float(np.sqrt(np.linalg.eigvalsh(tr["P"][:2, :2]).max()))
            vs = float(np.sqrt(np.linalg.eigvalsh(tr["P"][2:, 2:]).max()))
            gap = time - tr["last_seen"]
            confirmed = tr["hits"] >= self.cfg.confirm_hits
            diff = (
                float(np.linalg.norm(tr["x"][2:] - ols)) if ols is not None else np.inf
            )
            velocity_valid = (
                confirmed
                and ols is not None
                and vs <= self.cfg.max_velocity_std
                and diff <= self.cfg.velocity_disagreement + 2 * ols_std
            )
            quality = velocity_valid and ps <= self.cfg.max_position_std and gap <= 0.1

            upper = (
                max(
                    np.linalg.norm(tr["x"][2:]) + 2 * vs,
                    np.linalg.norm(ols) + 2 * ols_std,
                )
                if ols is not None
                else np.inf
            )
            lower = np.linalg.norm(tr["x"][2:]) - 2 * vs
            motion = (
                1
                if velocity_valid and upper < self.cfg.static_upper_speed
                else (
                    2 if velocity_valid and lower > self.cfg.static_upper_speed else 0
                )
            )
            covrot = np.zeros((4, 4))
            covrot[:2, :2] = rot.T
            covrot[2:, 2:] = rot.T
            outputs.append(
                dict(
                    id=tr["id"],
                    box=np.r_[
                        (tr["x"][:2] + self.origin - pose[:2]) @ rot,
                        wrap(tr["shape"][0] - pose[2]),
                        tr["shape"][1:],
                    ].astype(np.float32),
                    velocity=(tr["x"][2:] @ rot).astype(np.float32),
                    covariance=(covrot @ tr["P"] @ covrot.T).astype(np.float32),
                    position_std=ps,
                    velocity_std=vs,
                    ols_velocity=(
                        ols @ rot if ols is not None else np.array([np.nan, np.nan])
                    ).astype(np.float32),
                    ols_std=ols_std,
                    velocity_disagreement=diff,
                    score=tr["score"],
                    hits=tr["hits"],
                    since_measurement=gap,
                    det_index=tr["det_index"],
                    confirmed=confirmed,
                    velocity_valid=velocity_valid,
                    quality=quality,
                    motion_state=motion,
                )
            )
        return outputs
