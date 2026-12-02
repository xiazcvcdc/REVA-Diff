import json, os, time
from pathlib import Path
import numpy as np
from navsim.agents.reva.data.candidates.joint_selector_cache import (
    digest,
    load_array,
    save_array,
    array_hash,
    atomic_json,
)


def augment_half(g1, g2, token, seed, std_min=0.1, std_max=0.2):
    if g1.shape != (800, 8, 3) or g2.shape != (800, 8, 3):
        raise ValueError("Expected800/source")
    if not 0 < std_min <= std_max < 1:
        raise ValueError("Invalid multiplicative noise range")
    import torch
    from navsim.agents.reva.generation.proposal.model import TrajectoryHead

    rng = np.random.default_rng(
        int(digest([seed, token, "multiplicative_half_v1"])[:16], 16)
    )
    original = np.concatenate(
        [g1[:400].reshape(20, 20, 8, 3), g2[:400].reshape(20, 20, 8, 3)], axis=1
    )
    sigma = rng.uniform(std_min, std_max, (20, 1, 1, 1)).astype(np.float32)
    scale = (1 + rng.normal(size=(20, 40, 1, 2)).astype(np.float32) * sigma).astype(
        np.float32
    )
    xy = (original[..., :2] * scale).reshape(1, 800, 8, 2)
    with torch.no_grad():
        aug = (
            TrajectoryHead.bezier_xyyaw(None, torch.from_numpy(xy))[0]
            .numpy()
            .reshape(20, 40, 8, 3)
        )
    one = np.concatenate([g1[:400], aug[:, :20].reshape(400, 8, 3)]).astype(np.float32)
    two = np.concatenate([g2[:400], aug[:, 20:].reshape(400, 8, 3)]).astype(np.float32)
    if not np.isfinite(one).all() or not np.isfinite(two).all():
        raise ValueError("Nonfinite augmented path")
    return (one, two)
