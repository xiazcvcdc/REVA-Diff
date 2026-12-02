import numpy as np

from navsim.agents.reva.tracking.base import rotation


def frame_metadata(frame):
    T = np.asarray(frame["lidar2ego"], np.float64)
    cams = []
    for name in ["CAM_L0", "CAM_F0", "CAM_R0"]:
        c = frame["cams"][name]
        C = np.eye(4)
        C[:3, :3] = c["sensor2lidar_rotation"]
        C[:3, 3] = c["sensor2lidar_translation"]
        cams.append(
            dict(
                path=c["data_path"],
                intrinsics=np.asarray(c["cam_intrinsic"]).tolist(),
                distortion=np.asarray(c["distortion"]).reshape(-1).tolist(),
                ego_to_camera=np.linalg.inv(T @ C).tolist(),
            )
        )
    return dict(cameras=cams, lidar_path=frame["lidar_path"], lidar2ego=T.tolist())


def geometry_metadata(raw):
    ts = np.array([f["timestamp"] for f in raw], np.int64)
    poses = []
    segments = []
    segment = 0
    for i, f in enumerate(raw):
        T = np.asarray(f["ego2global"])
        p = np.array([T[0, 3], T[1, 3], np.arctan2(T[1, 0], T[0, 0])])
        poses.append(p)
        if i:
            dt = (ts[i] - ts[i - 1]) / 1e6
            if (
                dt <= 0
                or dt > 0.75
                or np.linalg.norm(p[:2] - poses[-2][:2]) > max(15, 50 * dt)
                or f["map_location"] != raw[i - 1]["map_location"]
            ):
                segment += 1
        segments.append(segment)
    return ts, np.array(poses), np.array(segments)


def tracker_scene(frames, times, poses, boxes, scores, anchor, segments, max_actors=64):
    from navsim.agents.reva.tracking.association import (
        RefinedVehicleTracker,
        RefinedTrackerConfig,
    )

    tracker = RefinedVehicleTracker(RefinedTrackerConfig(measurement_std=0.5))
    observations = []
    indices = []
    for i in range(max(0, anchor - 3), anchor + 1):
        if segments[i] != segments[anchor]:
            continue
        outputs = tracker.step(times[i], poses[i], boxes[i], scores[i])
        observations.append({o["id"]: o for o in outputs})
        indices.append(i)
    current = [o for o in outputs if o["det_index"] >= 0]
    current.sort(key=lambda o: (-o["score"], float(np.linalg.norm(o["box"][:2]))))
    omitted = max(0, len(current) - max_actors)
    current = current[:max_actors]
    history = np.zeros((len(current), 4, 14), np.float32)
    valid = np.zeros((len(current), 4), bool)
    R = rotation(poses[anchor, 2])
    origin = poses[anchor, :2]
    for k, o in enumerate(current):
        for slot, (i, row) in enumerate(
            zip(indices, observations), start=4 - len(indices)
        ):
            h = row.get(o["id"])
            if h is None or h["det_index"] < 0:
                continue
            b = h["box"]
            rot = rotation(poses[i, 2])
            xy = (b[:2] @ rot.T + poses[i, :2] - origin) @ R
            yaw = b[2] + poses[i, 2] - poses[anchor, 2]
            velocity = h["velocity"] @ rot.T @ R
            values = [
                *xy,
                np.sin(yaw),
                np.cos(yaw),
                *b[3:5],
                *velocity,
                h["score"],
                h["position_std"],
                h["velocity_std"],
                min(h["hits"], 4) / 4,
                float(h["quality"]),
                (times[i] - times[anchor]) / 1e6,
            ]
            history[k, slot] = np.nan_to_num(values, nan=0, posinf=10, neginf=-10)
            valid[k, slot] = True
    return history, valid, current, omitted
