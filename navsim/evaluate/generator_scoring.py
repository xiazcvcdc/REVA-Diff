from collections import OrderedDict
import lzma
import pickle
import time
import numpy as np
from navsim.evaluate.refinement_scoring import Stage2PDM
from navsim.evaluate.pdm_score import get_trajectory_as_array
from navsim.agents.reva.geometry.parallel_rollout import prepare_states_exact
from navsim.agents.reva.generation.proposal.model import (
    _pairwise_subscores,
)


class ExactFastScorer(Stage2PDM):
    def __init__(self, chunk_size=128):
        super().__init__(chunk_size)
        if chunk_size != 128:
            raise ValueError("Preserve original chunk boundaries")
        self.caches = OrderedDict()
        self.calls = 0
        self.last_timing = {}

    def score(self, path, trajectories):
        begin = time.perf_counter()
        key = str(path)
        if key not in self.caches:
            with lzma.open(path, "rb") as stream:
                cache = pickle.load(stream)
            gt = get_trajectory_as_array(
                cache.trajectory,
                self.simulator.proposal_sampling,
                cache.ego_state.time_point,
            )
            self.caches[key] = (cache, gt)
            if len(self.caches) > 8:
                self.caches.popitem(last=False)
        self.caches.move_to_end(key)
        cache, gt = self.caches[key]
        timing = dict(
            cache_read_s=time.perf_counter() - begin,
            prepare_s=0.0,
            lqr_s=0.0,
            pdm_metrics_s=0.0,
        )
        paths = np.asarray(trajectories, np.float32)
        shape = paths.shape[:-2]
        paths = paths.reshape(-1, 8, 3)
        if not len(paths) or not np.isfinite(paths).all():
            raise ValueError("Invalid candidate trajectories")
        result = []
        for start in range(0, len(paths), 128):
            t = time.perf_counter()
            states = prepare_states_exact(
                paths[start : start + 128],
                cache.ego_state,
                self.simulator.proposal_sampling,
            )
            states = np.concatenate([gt[None], states])
            timing["prepare_s"] += time.perf_counter() - t
            t = time.perf_counter()
            actual = self.simulator.simulate_proposals(states, cache.ego_state)
            timing["lqr_s"] += time.perf_counter() - t
            t = time.perf_counter()
            self.scorer.score_proposals(
                actual,
                cache.observation,
                cache.centerline,
                cache.route_lane_ids,
                cache.drivable_area_map,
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
            timing["pdm_metrics_s"] += time.perf_counter() - t
        output = np.concatenate(result).astype(np.float32).reshape(*shape, 6)
        self.calls += 1

        if self.calls <= 2 or self.calls % 100 == 0:
            expected = Stage2PDM(128).score(path, trajectories)
            if not np.array_equal(expected, output):
                raise RuntimeError(
                    "FAST/ORIGINAL LABEL PARITY FAILED: "
                    + str(float(abs(expected - output).max()))
                )
            if self.calls == 1:
                print("EXACT FAST SCORER: original label parity PASS", flush=True)
        timing["total_s"] = time.perf_counter() - begin
        self.last_timing = timing
        return output
