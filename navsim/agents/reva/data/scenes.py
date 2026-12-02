import pickle, time
from pathlib import Path
from collections import OrderedDict
import numpy as np
from torch.utils.data import Dataset


class OfficialSensorScenes(Dataset):
    def __init__(self, records, root):
        self.records = records
        self.root = Path(root)
        self.logs = OrderedDict()

    def __len__(self):
        return len(self.records)

    def __getstate__(self):
        d = dict(self.__dict__)
        d["logs"] = OrderedDict()
        return d

    def __getitem__(self, i):
        from pyquaternion import Quaternion
        from navsim.common.dataclasses import AgentInput, SensorConfig
        from navsim.agents.reva.generation.encoder.features import (
            TransfuserFeatureBuilder,
        )
        from navsim.agents.reva.generation.proposal.config import TransfuserConfig

        started = time.perf_counter()
        record = self.records[i]
        log = record["log_name"]
        metadata_start = time.perf_counter()
        if log not in self.logs:
            with (self.root / "navsim_logs/test" / (log + ".pkl")).open("rb") as f:
                raw = pickle.load(f)
            keys = (
                "token",
                "cams",
                "lidar_path",
                "ego2global_translation",
                "ego2global_rotation",
                "ego_dynamic_state",
                "driving_command",
                "timestamp",
            )
            self.logs[log] = {r["token"]: {k: r[k] for k in keys} for r in raw}
            del raw
            if len(self.logs) > 2:
                self.logs.popitem(last=False)
        frame = self.logs[log][record["token"]]
        q = Quaternion(*frame["ego2global_rotation"])
        pose = [*np.asarray(frame["ego2global_translation"])[:2], q.yaw_pitch_roll[0]]
        dyn = np.asarray(frame["ego_dynamic_state"], dtype=np.float32)
        metadata_s = time.perf_counter() - metadata_start
        sensor = SensorConfig(
            cam_f0=[0],
            cam_l0=[0],
            cam_l1=False,
            cam_l2=False,
            cam_r0=[0],
            cam_r1=False,
            cam_r2=False,
            cam_b0=False,
            lidar_pc=[0],
        )
        sensor_start = time.perf_counter()
        inp = AgentInput.from_scene_dict_list(
            [frame], self.root / "sensor_blobs/test", 1, sensor
        )
        sensors_s = time.perf_counter() - sensor_start
        preprocess_start = time.perf_counter()
        features = TransfuserFeatureBuilder(TransfuserConfig()).compute_features(inp)
        preprocess_s = time.perf_counter() - preprocess_start
        ready = time.perf_counter()
        return dict(
            ready_perf=ready,
            module_timing={
                "data.log_metadata_s": metadata_s,
                "data.sensor_read_s": sensors_s,
                "data.preprocessing_s": preprocess_s,
                "data.worker_total_s": ready - started,
            },
            token=record["token"],
            log_name=log,
            features=features,
            ego=dict(
                pose=pose,
                timestamp=int(frame["timestamp"]),
                velocity=dyn[:2].tolist(),
                acceleration=dyn[2:].tolist(),
            ),
        )
