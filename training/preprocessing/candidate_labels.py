import json, lzma, pickle
from pathlib import Path
import numpy as np
from navsim.agents.reva.data.candidates.joint_selector_cache import (
    load_array,
    save_array,
    array_hash,
    digest,
)

_SCORER = None
_LIMIT = None


def init_worker():
    global _SCORER, _LIMIT
    import torch
    from threadpoolctl import threadpool_limits
    from navsim.evaluate.refinement_scoring import Stage2PDM

    torch.set_num_threads(1)
    _LIMIT = threadpool_limits(1)
    _SCORER = Stage2PDM(128)


def label_payload(trajectories, metric_path, path, signature):
    if _SCORER is None:
        init_worker()
    hashes = np.asarray([array_hash(t) for t in trajectories])
    old = load_array(path, signature)
    metrics = np.zeros((len(trajectories), 6), np.float32)
    computed = np.zeros(len(trajectories), bool)
    if old is not None:
        lookup = {
            h: i for (i, h) in enumerate(old["trajectory_hashes"]) if old["computed"][i]
        }
        for i, h in enumerate(hashes):
            if h in lookup:
                metrics[i] = old["metrics"][lookup[h]]
                computed[i] = True
    missing = np.flatnonzero(~computed)
    new = len(missing)
    for start in range(0, new, 128):
        ids = missing[start : start + 128]
        metrics[ids] = _SCORER.score(metric_path, trajectories[ids])
        computed[ids] = True
        valid = np.isfinite(metrics) & (metrics >= 0) & (metrics <= 1)
        save_array(
            path,
            signature,
            metrics=metrics,
            valid=valid,
            computed=computed,
            trajectory_hashes=hashes,
            zero=metrics[:, 0] <= 1e-07,
            collision=metrics[:, 1] < 1,
            offroad=metrics[:, 2] < 1,
            ttc_failure=metrics[:, 4] < 1,
        )
    return (load_array(path, signature), new)
