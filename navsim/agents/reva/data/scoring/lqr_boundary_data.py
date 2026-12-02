

import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from navsim.agents.reva.data.candidates.joint_selector_cache import file_hash, digest


class BoundaryDataset(Dataset):
    def __init__(self, source, labels, split):
        self.source = source
        self.allow_partial = getattr(source, "allow_partial", False)
        self.root = Path(labels) / split
        self.contract = json.loads((Path(labels) / "contract.json").read_text())
        complete = json.loads((Path(labels) / "complete.json").read_text())
        meta = json.loads((self.root / "manifest.json").read_text())
        self.meta = meta
        if complete["id"] != digest(self.contract) or meta["id"] != complete["id"]:
            raise ValueError("Boundary contract identity differs")
        if (complete["smoke"] and not self.allow_partial) or not meta["complete"]:
            raise ValueError("A complete full boundary bank is required")
        if self.contract["bank_contract_hash"] != file_hash(
            source.bank.parent / "contract.json"
        ):
            raise ValueError("Boundary/execution bank contracts differ")
        if (
            meta["tokens"] != source.meta["tokens"]
            or meta["logs"] != source.meta["logs"]
            or meta["pools"] != source.meta["pools"]
        ):
            raise ValueError("Boundary/execution row alignment differs")
        self.groups = meta["pools"]
        self.arrays = None

    def __len__(self):
        return len(self.source) * self.groups

    def __getstate__(self):
        state = dict(self.__dict__)
        state["arrays"] = None
        return state

    def __getitem__(self, index):
        row, g = divmod(int(index), self.groups)
        sample = self.source[row]
        if self.arrays is None:
            self.arrays = {
                k: np.load(self.root / (k + ".npy"), mmap_mode="r")
                for k in ["margin", "offroad_bits", "first_offroad", "done"]
            }
            n = len(self.source)
            if (
                self.arrays["margin"].shape != (n, self.groups, 80, 41)
                or self.arrays["margin"].dtype != np.float32
            ):
                raise ValueError("Expected full FP32 boundary array")
        if not self.arrays["done"][row]:
            raise ValueError("Boundary row not committed")
        margin = np.array(self.arrays["margin"][row, g])
        offroad = np.unpackbits(
            self.arrays["offroad_bits"][row, g], axis=-1, count=41, bitorder="little"
        ).astype(bool)
        first = np.array(self.arrays["first_offroad"][row, g])
        expected = np.where(offroad.any(-1), offroad.argmax(-1), 255).astype(np.uint8)
        if not np.array_equal(expected, first) or not np.isfinite(margin).all():
            raise ValueError("Corrupt boundary targets")
        metrics = sample["metrics"][g]
        if not np.array_equal(first == 255, metrics[:, 2].numpy() == 1):
            raise ValueError("Boundary/DAC labels disagree")
        return dict(
            token=sample["token"],
            scene=sample["scene"],
            execution=sample["execution"][g],
            metrics=metrics,
            margin=torch.from_numpy(margin),
            offroad=torch.from_numpy(offroad),
            first=torch.from_numpy(first.astype(np.int64)),
            group_index=int(index),
        )
