import gzip, io, json

from pathlib import Path

from collections import OrderedDict

import numpy as np

import torch

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "navsim").is_dir())

from reva_diff.common import EXP


class RoadRawReader:
    def __init__(self, data_root):
        self.root = EXP / "sensor_metadata"
        self.split = "test"
        self.data_root = Path(data_root)
        self.meta = json.loads((self.root / "test_index.json").read_text())
        self.tokens = self.meta["tokens"]
        self.logs = self.meta["logs"]
        self.index = {t: i for i, t in enumerate(self.tokens)}
        self.grid = json.loads((self.root / "contract.json").read_text())["grid"]
        self.frames = OrderedDict()
        self.remap = OrderedDict()
        self.image_size = (256, 512)
        self.max_points = 80000
        self.train = False
        self.epoch = 0

    def __getitem__(self, i):
        import cv2
        from nuplan.database.utils.pointclouds.lidar import LidarPointCloud

        cv2.setNumThreads(0)
        token = self.tokens[i]
        log = self.logs[i]
        if log not in self.frames:
            with gzip.open(
                self.root / "sensor_index" / self.split / (log + ".json.gz"), "rt"
            ) as f:
                self.frames[log] = json.load(f)["frames"]
            if len(self.frames) > 4:
                self.frames.popitem(last=False)
        frame = self.frames[log][token]
        blob = (
            self.data_root
            / "sensor_blobs"
            / ("trainval" if self.split == "train" else "test")
        )
        h, w = self.image_size
        rng = np.random.default_rng(20261106 + self.epoch * 1000003 + i)
        images = []
        Ks = []
        Es = []
        for cam in frame["cameras"]:
            im = cv2.imread(str(blob / cam["path"]), cv2.IMREAD_COLOR)
            if im is None:
                raise FileNotFoundError(blob / cam["path"])
            ih, iw = im.shape[:2]
            K = np.asarray(cam["intrinsics"], np.float64).copy()
            K[0] *= w / iw
            K[1] *= h / ih

            K[0, 2] += 0.5 * w / iw - 0.5
            K[1, 2] += 0.5 * h / ih - 0.5
            distortion = np.asarray(cam["distortion"], np.float64)
            key = (K.tobytes(), distortion.tobytes(), h, w)
            if key not in self.remap:
                self.remap[key] = cv2.initUndistortRectifyMap(
                    K, distortion, None, K, (w, h), cv2.CV_32FC1
                )
                if len(self.remap) > 16:
                    self.remap.popitem(last=False)
            im = cv2.resize(im, (w, h))
            im = cv2.remap(im, *self.remap[key], interpolation=cv2.INTER_LINEAR)
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
            if self.train:
                im = np.clip(im * rng.uniform(0.9, 1.1), 0, 1)
            images.append(im.transpose(2, 0, 1))
            Ks.append(K.astype(np.float32))
            Es.append(np.asarray(cam["ego_to_camera"], np.float32))
        pc = LidarPointCloud.from_buffer(
            io.BytesIO((blob / frame["lidar_path"]).read_bytes()), "pcd"
        ).points
        transform = np.asarray(frame["lidar2ego"], np.float32)
        xyz = pc[:3].T @ transform[:3, :3].T + transform[:3, 3]
        intensity = np.nan_to_num(
            pc[3] / 255 if pc.shape[0] > 3 else np.zeros(len(xyz)),
            nan=0,
            posinf=0,
            neginf=0,
        ).clip(0, 1)
        points = np.column_stack([xyz, intensity]).astype(np.float32)
        points = points[np.isfinite(points).all(1)]
        g = self.grid
        keep = (
            (points[:, 0] >= g["xmin"])
            & (points[:, 0] < g["xmax"])
            & (points[:, 1] >= g["ymin"])
            & (points[:, 1] < g["ymax"])
            & (points[:, 2] >= -3)
            & (points[:, 2] <= 6)
        )
        points = points[keep]
        if self.train:
            points = points[rng.random(len(points)) >= 0.02]
        if len(points) > self.max_points:
            points = points[rng.choice(len(points), self.max_points, replace=False)]
        return dict(
            image=torch.from_numpy(np.stack(images))[None],
            intrinsics=torch.from_numpy(np.stack(Ks))[None],
            ego_to_camera=torch.from_numpy(np.stack(Es))[None],
            points=torch.from_numpy(points),
            point_batch=torch.zeros(len(points), dtype=torch.long),
        )
