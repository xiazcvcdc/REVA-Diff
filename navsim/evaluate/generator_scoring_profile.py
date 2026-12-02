from collections import OrderedDict
import lzma
import pickle
import time
import numpy as np
from navsim.evaluate.refinement_scoring import Stage2PDM
from navsim.evaluate.pdm_score import pdm_score_para
from navsim.agents.reva.generation.proposal.model import (
    _pairwise_subscores,
)


class ProfiledScorer(Stage2PDM):
    def __init__(self, table=False, profile=False, capacity=8):
        super().__init__(128)
        if table:
            from navsim.agents.reva.geometry.lookup_simulator import (
                TablePDMSimulator,
            )

            self.simulator = TablePDMSimulator(self.simulator.proposal_sampling)
        self.table = table
        self.checked = False
        self.profile = profile
        self.capacity = capacity
        self.caches = OrderedDict()
        self.last_timing = {}

    def score(self, path, trajectories):
        started = time.perf_counter()
        key = str(path)
        if key not in self.caches:
            with lzma.open(path, "rb") as stream:
                self.caches[key] = pickle.load(stream)
            if len(self.caches) > self.capacity:
                self.caches.popitem(last=False)
        self.caches.move_to_end(key)
        cache = self.caches[key]
        loaded = time.perf_counter()
        samples = np.asarray(trajectories, np.float32)
        shape = samples.shape[:-2]
        samples = samples.reshape(-1, 8, 3)
        if not np.isfinite(samples).all():
            raise ValueError("Nonfinite trajectories")
        times = {"lqr_s": 0.0, "pdm_metrics_s": 0.0}
        original_sim = self.simulator.simulate_proposals
        original_score = self.scorer.score_proposals

        def timed_sim(*a, **kw):
            t = time.perf_counter()
            v = original_sim(*a, **kw)
            times["lqr_s"] += time.perf_counter() - t
            return v

        def timed_score(*a, **kw):
            t = time.perf_counter()
            v = original_score(*a, **kw)
            times["pdm_metrics_s"] += time.perf_counter() - t
            return v

        if self.profile:
            self.simulator.simulate_proposals = timed_sim
            self.scorer.score_proposals = timed_score
        result = []
        try:
            for start in range(0, len(samples), 128):
                pdm_score_para(
                    cache,
                    samples[start : start + 128],
                    self.simulator.proposal_sampling,
                    self.simulator,
                    self.scorer,
                )
                subs = _pairwise_subscores(self.scorer)
                result.append(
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
                        -1,
                    )
                )
        finally:
            if self.profile:
                self.simulator.simulate_proposals = original_sim
                self.scorer.score_proposals = original_score
        self.last_timing = dict(
            cache_read_s=loaded - started,
            total_s=time.perf_counter() - started,
            **times,
        )
        output = np.concatenate(result).astype(np.float32).reshape(*shape, 6)
        if self.table and not self.checked:
            original = Stage2PDM(128).score(path, trajectories)
            if not np.array_equal(original, output):
                raise RuntimeError(
                    "Table/nominal PDM label mismatch: "
                    + str(float(np.max(abs(original - output))))
                )
            self.checked = True
            print(
                "TABLE LQR LABEL PARITY PASS (first payload in this process)",
                flush=True,
            )
        return output
