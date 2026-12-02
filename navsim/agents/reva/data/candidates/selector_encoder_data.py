import gzip, json, pickle


import numpy as np
import torch

from navsim.agents.reva.data.scoring.lqr_execution_data import ExecutionDataset
from navsim.agents.reva.geometry.training.lqr_execution_core import (
    candidates,
    payload_hash,
)
from navsim.agents.reva.data.candidates.joint_selector_cache import array_hash


class SensorExecutionSource(ExecutionDataset):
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
            raise ValueError("Candidate identity mismatch")
        execution = np.array(a["execution"][i])
        diagnostics = np.array(a["diagnostics"][i])
        rh = array_hash(reference)
        if (
            payload_hash(execution, diagnostics, ids, rh, a["initial"][i])
            != a["payload_hash"][i].decode()
        ):
            raise ValueError("Execution payload mismatch")
        metrics = m[ids].astype("float32")
        return dict(
            token=r["token"],
            log_name=r["log_name"],
            reference=torch.from_numpy(reference),
            execution=torch.from_numpy(execution),
            diagnostics=torch.from_numpy(diagnostics),
            metrics=torch.from_numpy(metrics),
            scene={},
        )
