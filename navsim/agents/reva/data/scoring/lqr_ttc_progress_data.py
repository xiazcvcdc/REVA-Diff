import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from navsim.agents.reva.data.candidates.joint_selector_cache import digest


class TTCProgressDataset(Dataset):

    def __init__(self, base, folder, split):
        self.base = base
        self.root = Path(folder) / split
        self.groups = base.groups
        self.arrays = None
        root = Path(folder)
        contract = json.loads((root / "contract.json").read_text())
        complete = json.loads((root / "complete.json").read_text())
        self.meta = json.loads((self.root / "manifest.json").read_text())
        if ((complete["smoke"] or contract["smoke"]) and not base.allow_partial) or not self.meta["complete"]:
            raise ValueError("Full TTC/progress labels not complete")
        if complete["id"] != digest(contract) or self.meta["id"] != complete["id"]:
            raise ValueError("TTC/progress contract identity differs")
        if contract["bank_contract_hash"] != base.contract["bank_contract_hash"]:
            raise ValueError("Execution bank differs")
        if any(self.meta[k] != base.meta[k] for k in ["tokens", "logs", "pools"]):
            raise ValueError("TTC/progress ordering differs")

    def __len__(self):
        return len(self.base)

    def __getstate__(self):
        state = dict(self.__dict__)
        state["arrays"] = None
        return state

    def __getitem__(self, i):
        row, g = divmod(int(i), self.groups)
        sample = dict(self.base[i])
        if self.arrays is None:
            self.arrays = {
                k: np.load(self.root / (k + ".npy"), mmap_mode="r")
                for k in [
                    "ttc_bits",
                    "first_ttc",
                    "route_progress",
                    "execution_speed",
                    "reference_progress",
                    "ep_high_distance",
                    "done",
                ]
            }
            for k in ["route_progress", "execution_speed"]:
                if self.arrays[k].dtype != np.float32:
                    raise ValueError("Expected FP32" + k)
        a = self.arrays
        if not a["done"][row]:
            raise ValueError("TTC/progress row not committed")
        grid = (
            np.unpackbits(a["ttc_bits"][row, g], axis=-1, count=164, bitorder="little")
            .reshape(80, 41, 4)
            .astype(bool)
        )
        any_time = grid.any(-1)
        first = np.where(any_time.any(-1), any_time.argmax(-1), 255).astype(np.uint8)
        if not np.array_equal(first, a["first_ttc"][row, g]) or not np.array_equal(
            first == 255, sample["metrics"][:, 4].numpy() == 1
        ):
            raise ValueError("TTC teacher mismatch")
        speed = np.array(a["execution_speed"][row, g])
        progress = np.array(a["route_progress"][row, g])
        ref = np.array(a["reference_progress"][row])
        if not all(np.isfinite(v).all() for v in [speed, progress, ref]):
            raise FloatingPointError("Nonfinite speed/progress")

        sample["execution_speed"] = torch.from_numpy(speed)
        sample["ttc_progress_targets"] = dict(
            ttc_grid=torch.from_numpy(grid),
            first_ttc=torch.from_numpy(first.astype(np.int64)),
            route_progress=torch.from_numpy(progress),
            reference_progress=torch.from_numpy(ref),
            ep_high_distance=torch.from_numpy(
                np.array(a["ep_high_distance"][row, g], dtype=bool)
            ),
        )
        return sample
