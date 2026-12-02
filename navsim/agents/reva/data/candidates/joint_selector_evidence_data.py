import json, multiprocessing as mp

import numpy as np
import torch

from navsim.agents.reva.data.candidates.joint_selector_cache import digest


def pool_indices(g, a=None, b=None):
    def block(source, group):
        return source * 800 + group * 20 + np.arange(20)

    if a is None:
        return np.concatenate(
            [block(0, g), block(1, g), block(0, g + 20), block(1, g + 20)]
        )
    return np.concatenate(
        [block(0, a + 20), block(1, a + 20), block(0, b + 20), block(1, b + 20)]
    )


def choices(token, seed, epoch):
    rng = np.random.default_rng(
        int(digest([seed, token, int(epoch), "evidence80_1to2"])[:16], 16)
    )
    return rng.choice(20, 5, replace=False)
