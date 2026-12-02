import gzip, hashlib, io, json, os, pickle
from pathlib import Path
from collections import OrderedDict
import numpy as np
import torch
from torch.utils.data import Dataset

CAMERAS = ("CAM_L0", "CAM_F0", "CAM_R0")


def prepare_sensor_index(root, output, metadata):
    root = Path(root)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for split, meta in metadata.items():
        wanted = {token: log for (token, log) in zip(meta["tokens"], meta["logs"])}
        bylog = {}
        for token, log in wanted.items():
            bylog.setdefault(log, set()).add(token)
        source_split = "trainval" if split == "train" else "test"
        folder = output / split
        folder.mkdir(exist_ok=True)
        for i, (log, tokens) in enumerate(sorted(bylog.items())):
            path = folder / (log + ".json.gz")
            source = root / "navsim_logs" / source_split / (log + ".pkl")
            stat = source.stat()
            sig = [meta["id"], stat.st_size, stat.st_mtime_ns]
            if path.exists():
                with gzip.open(path, "rt") as f:
                    old = json.load(f)
                if old["signature"] == sig and set(old["frames"]) == tokens:
                    continue
                raise ValueError("Sensor index source changed: " + log)
            with source.open("rb") as f:
                frames = pickle.load(f)
            selected = {}
            for frame in frames:
                token = frame["token"]
                if token not in tokens:
                    continue
                cams = []
                lidar2ego = np.asarray(frame["lidar2ego"], dtype=np.float64)
                for name in CAMERAS:
                    cam = frame["cams"][name]
                    c2l = np.eye(4)
                    c2l[:3, :3] = cam["sensor2lidar_rotation"]
                    c2l[:3, 3] = cam["sensor2lidar_translation"]
                    cams.append(
                        dict(
                            path=cam["data_path"],
                            intrinsics=np.asarray(cam["cam_intrinsic"]).tolist(),
                            distortion=np.asarray(cam["distortion"])
                            .reshape(-1)
                            .tolist(),
                            ego_to_camera=np.linalg.inv(lidar2ego @ c2l).tolist(),
                        )
                    )
                status = np.r_[
                    frame["driving_command"], frame["ego_dynamic_state"]
                ].astype("float32")
                if status.shape != (8,):
                    raise ValueError("Expected command4 + velocity/acceleration4")
                selected[token] = dict(
                    cameras=cams,
                    lidar_path=frame["lidar_path"],
                    lidar2ego=lidar2ego.tolist(),
                    status=status.tolist(),
                )
            if set(selected) != tokens:
                raise ValueError("Missing raw frame tokens " + log)
            temp = path.with_suffix(".tmp")
            with gzip.open(temp, "wt", compresslevel=1) as f:
                json.dump(dict(signature=sig, frames=selected), f)
            os.replace(temp, path)
            if i % 25 == 0 or i + 1 == len(bylog):
                print(
                    f"SENSOR INDEX {split} {i + 1}/{len(bylog)} logs; no GPU/features loaded",
                    flush=True,
                )
