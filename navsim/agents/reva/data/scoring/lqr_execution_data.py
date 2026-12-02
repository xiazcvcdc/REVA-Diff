

import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from navsim.agents.reva.data.candidates.joint_selector_cache import (
    load_array,
    array_hash,
)
from navsim.agents.reva.geometry.training.lqr_execution_core import (
    candidates,
    payload_hash,
)


class ExecutionDataset(Dataset):
    def __init__(self, records, bank, split, config):
        self.records = records
        self.bank = Path(bank) / split
        self.split = split
        self.config = config
        self.allow_partial = config.get("allow_partial", False)
        self.meta = json.loads((self.bank / "manifest.json").read_text())
        if not self.meta["complete"] or self.meta["tokens"] != [
            r["token"] for r in records
        ]:
            raise ValueError("Execution index alignment differs")
        self.arrays = None

    def __len__(self):
        return len(self.records)

    def __getstate__(self):
        state = dict(self.__dict__)
        state["arrays"] = None
        return state

    def __getitem__(self, i):
        if self.arrays is None:
            self.arrays = {
                k: np.load(self.bank / (k + ".npy"), mmap_mode="r")
                for k in [
                    "execution",
                    "diagnostics",
                    "ids",
                    "reference_hash",
                    "payload_hash",
                    "initial",
                    "done",
                ]
            }
        r = self.records[i]
        a = self.arrays
        if not a["done"][i]:
            raise ValueError("Uncommitted execution row")
        tr, m, ids = candidates(
            r,
            self.split,
            self.config["train_pools"],
            self.config["noise"],
            self.config["pools"],
            self.config["seed"],
        )
        reference = tr[ids]
        if (
            not np.array_equal(ids, a["ids"][i])
            or array_hash(reference) != a["reference_hash"][i].decode()
        ):
            raise ValueError("Reference/execution candidate identity mismatch")
        execution = np.array(a["execution"][i])
        diagnostics = np.array(a["diagnostics"][i])
        checksum = payload_hash(
            execution, diagnostics, ids, array_hash(reference), a["initial"][i]
        )
        if checksum != a["payload_hash"][i].decode():
            raise ValueError("Execution payload checksum mismatch")
        scene = load_array(
            r["paths"]["scene_features"], r["signatures"]["scene_features"]
        )
        if scene is None:
            raise ValueError("Missing frozen scene features")
        metrics = m[ids].astype(np.float32)
        return dict(
            token=r["token"],
            log_name=r["log_name"],
            reference=torch.from_numpy(reference),
            execution=torch.from_numpy(execution),
            diagnostics=torch.from_numpy(diagnostics),
            candidate_ids=torch.from_numpy(ids.astype(np.int64)),
            metrics=torch.from_numpy(metrics),
            valid=torch.from_numpy(
                np.isfinite(metrics) & (metrics >= 0) & (metrics <= 1)
            ),
            scene={k: torch.from_numpy(v) for k, v in scene.items()},
        )
