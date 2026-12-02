from pathlib import Path
import json

import numpy as np
import torch


def load_cluster_labels(folder, bank_id, scenes):

    p = Path(folder)
    complete = json.loads((p / "complete.json").read_text())
    contract = json.loads((p / "contract.json").read_text())
    if complete["bank_id"] != bank_id or contract["bank_id"] != bank_id:
        raise ValueError("Cluster/execution bank differs")
    if (
        contract["tokens"] != scenes.meta["tokens"]
        or contract["pools"] != scenes.meta["pools"]
    ):
        raise ValueError("Cluster group ordering differs")
    labels = np.load(p / "cluster_ids.npy", allow_pickle=False)
    if labels.shape != (len(scenes) * scenes.meta["pools"],):
        raise ValueError("Cluster label count differs")
    from navsim.agents.reva.data.candidates.joint_selector_cache import file_hash

    if file_hash(p / "cluster_ids.npy") != complete["labels_sha256"]:
        raise ValueError("Cluster IDs integrity differs")
    return labels, complete
