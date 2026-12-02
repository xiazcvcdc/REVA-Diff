import os

for _key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[_key] = "1"

import numpy as np


def noise_groups(g1, g2, token, seed):
    import torch
    from navsim.agents.reva.data.utils import digest
    from navsim.agents.reva.generation.proposal.model import TrajectoryHead

    rng = np.random.default_rng(
        int(digest([seed, token, "multiplicative_half_v1"])[:16], 16)
    )
    sigma = rng.uniform(0.1, 0.2, (20, 1, 1, 1)).astype(np.float32)
    scales = (1 + rng.normal(size=(20, 40, 1, 2)).astype(np.float32) * sigma).astype(
        np.float32
    )
    xy = np.concatenate(
        [
            g1[..., :2] * scales[0, :20],
            g2[..., :2] * scales[0, 20:],
            g1[..., :2] * scales[1, :20],
            g1[..., :2] * scales[2, :20],
        ]
    )
    with torch.no_grad():
        return (
            TrajectoryHead.bezier_xyyaw(None, torch.from_numpy(xy)[None])[0]
            .numpy()
            .reshape(4, 20, 8, 3)
        )
