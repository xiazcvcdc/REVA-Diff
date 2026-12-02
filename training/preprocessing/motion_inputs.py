import json, gzip, pickle, os
from pathlib import Path
from collections import OrderedDict
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from navsim.agents.reva.tracking.base import rotation
from navsim.agents.reva.data.detection import DetectionSensors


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
            dt = (ts[i] - ts[i - 1]) / 1000000.0
            if (
                dt <= 0
                or dt > 0.75
                or np.linalg.norm(p[:2] - poses[-2][:2]) > max(15, 50 * dt)
                or (f["map_location"] != raw[i - 1]["map_location"])
            ):
                segment += 1
        segments.append(segment)
    return (ts, np.array(poses), np.array(segments))


class SensorFrames:

    def __init__(self, metadata, root, split):
        self.reader = DetectionSensors(root, split, False, (256, 512), 80000)
        self.reader.tokens = list(metadata)
        self.reader.logs = ["one_log"] * len(metadata)
        self.reader.frames["one_log"] = metadata

    def __len__(self):
        return len(self.reader.tokens)

    def __getitem__(self, i):
        return self.reader[i]


def sensor_collate(samples):
    out = {
        k: torch.cat([s[k] for s in samples], 0)
        for k in ["image", "intrinsics", "ego_to_camera", "points"]
    }
    out["point_batch"] = torch.cat(
        [
            torch.full((len(s["points"]),), i, dtype=torch.long)
            for (i, s) in enumerate(samples)
        ]
    )
    return out
