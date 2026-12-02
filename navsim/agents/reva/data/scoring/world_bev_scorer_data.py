
import json
from pathlib import Path
from collections import OrderedDict
import torch
from torch.utils.data import Dataset
from torch.utils.data._utils.collate import default_collate
from navsim.agents.reva.data.candidates.selector_encoder_data import (
    SensorExecutionSource,
)
from navsim.agents.reva.perception.training.road_detection_data import DetectionSensors


class WorldGroups(Dataset):
    def __init__(self, base, source, sensor_root, split):
        self.base = base
        self.source = source
        self.meta = base.meta
        self.sensors = DetectionSensors(sensor_root, split, False, (256, 512), 80000)
        self.lookup = {t: i for i, t in enumerate(self.sensors.tokens)}
        if len(self.lookup) != len(self.sensors.tokens):
            raise ValueError("Duplicate sensor tokens")
        for record in source.records:
            i = self.lookup[record["token"]]
            if self.sensors.logs[i] != record["log_name"]:
                raise ValueError("Sensor log identity mismatch")
        self.recent = OrderedDict()

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        item = dict(self.base[i])
        token = item["token"]
        row = self.lookup[token]
        if row not in self.recent:
            sensor = self.sensors[row]
            frame = self.sensors.frames[self.sensors.logs[row]][token]
            self.recent[row] = (
                sensor,
                torch.tensor(frame["status"], dtype=torch.float32),
            )
            if len(self.recent) > 2:
                self.recent.popitem(last=False)
        item["sensors"], item["status"] = self.recent[row]
        item.pop("scene", None)
        return item


def collate(samples):
    out = default_collate(
        [{k: v for k, v in s.items() if k != "sensors"} for s in samples]
    )
    out["sensors"] = {
        k: torch.cat([s["sensors"][k] for s in samples], 0)
        for k in ["image", "intrinsics", "ego_to_camera", "points"]
    }
    out["sensors"]["point_batch"] = torch.cat(
        [
            torch.full((len(s["sensors"]["points"]),), i, dtype=torch.long)
            for i, s in enumerate(samples)
        ]
    )
    return out


def slice_batch(batch, start, end, device):

    def move(v):
        if isinstance(v, torch.Tensor):
            return v[start:end].to(device, non_blocking=True)
        if isinstance(v, dict):
            return {k: move(x) for k, x in v.items()}
        return v[start:end]

    out = {k: move(v) for k, v in batch.items() if k != "sensors"}
    s = batch["sensors"]
    ids = s["point_batch"]
    keep = (ids >= start) & (ids < end)
    out["sensors"] = {
        k: s[k][start:end].to(device, non_blocking=True)
        for k in ["image", "intrinsics", "ego_to_camera"]
    }
    out["sensors"].update(
        points=s["points"][keep].to(device, non_blocking=True),
        point_batch=(ids[keep] - start).to(device, non_blocking=True),
    )
    return out


def build_datasets(
    exp, bank, boundary, temporal, sensor_root, train_only=False, allow_partial=False
):
    from navsim.agents.reva.data.scoring.lqr_joint_boundary_data import (
        JointBoundaryDataset,
    )
    from navsim.agents.reva.data.scoring.lqr_ttc_progress_data import TTCProgressDataset
    from navsim.agents.reva.data.candidates.joint_selector_cache import file_hash

    bank = Path(bank)
    contract = json.loads((bank / "contract.json").read_text())
    data = {}
    sources = {}
    for split, index in [
        ("train", "joint_selector_dataset"),
        ("test", "joint_selector_navtest40_dataset"),
    ]:
        if train_only and split != "train":
            continue
        path = Path(exp) / index / "index.json"
        if file_hash(path) != contract["indices"][split]:
            raise ValueError("Candidate source contract changed")
        records = json.loads(path.read_text())["records"]
        sources[split] = SensorExecutionSource(
            records, bank, split, dict(contract["config"], allow_partial=allow_partial)
        )
        base = TTCProgressDataset(
            JointBoundaryDataset(sources[split], boundary, split), temporal, split
        )
        data[split] = WorldGroups(base, sources[split], sensor_root, split)
    if not allow_partial and (
        len(sources["train"]) != 103288
        or (not train_only and len(sources["test"]) != 12146)
    ):
        raise ValueError("Require full scene indices")
    if not train_only and set(data["train"].lookup) & set(data["test"].lookup):
        raise ValueError("Train/test token overlap")
    return data, sources
