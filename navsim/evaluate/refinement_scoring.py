import lzma
import pickle
import os
import signal
import time
import numpy as np
from hydra.utils import instantiate
from omegaconf import OmegaConf
from pathlib import Path
from navsim.evaluate.pdm_score import pdm_score_para
from navsim.agents.reva.generation.proposal.model import _pairwise_subscores

METRICS = ["reward", "NC", "DAC", "EP", "TTC", "C"]


class Stage2PDM:
    def __init__(self, chunk_size=64):
        if chunk_size < 1:
            raise ValueError("PDM chunk must be positive")
        root = Path(__file__).resolve().parents[2]
        cfg = OmegaConf.load(
            root
            / "navsim/planning/script/config/pdm_scoring/default_scoring_parameters.yaml"
        )
        self.simulator, self.scorer = instantiate(cfg.simulator), instantiate(
            cfg.scorer
        )
        self.chunk_size = chunk_size

    def score(self, cache_path, trajectories):
        with lzma.open(cache_path, "rb") as stream:
            cache = pickle.load(stream)
        shape = trajectories.shape[:-2]
        trajectories = np.asarray(trajectories, dtype=np.float32).reshape(-1, 8, 3)
        if not np.isfinite(trajectories).all():
            raise ValueError("Nonfinite trajectory")
        results = []
        for start in range(0, len(trajectories), self.chunk_size):
            pdm_score_para(
                cache,
                trajectories[start : start + self.chunk_size],
                self.simulator.proposal_sampling,
                self.simulator,
                self.scorer,
            )
            subs = _pairwise_subscores(self.scorer)
            results.append(
                np.stack(
                    [
                        subs[k]
                        for k in [
                            "final",
                            "no_collision",
                            "drivable_area",
                            "progress",
                            "ttc",
                            "comfort",
                        ]
                    ],
                    axis=-1,
                )
            )
        return np.concatenate(results).astype(np.float32).reshape(*shape, 6)


_MINING_WORKER = None
_THREAD_LIMIT = None
