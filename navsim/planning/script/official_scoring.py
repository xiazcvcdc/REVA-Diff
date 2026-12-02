import json, pickle, lzma, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp


def init(config):
    from omegaconf import OmegaConf
    from hydra.utils import instantiate
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)
    global SIM, SCORER
    cfg = OmegaConf.load(config)
    SIM = instantiate(cfg.simulator)
    SCORER = instantiate(cfg.scorer)


def score(job):
    from dataclasses import asdict
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score

    token, path, poses = job
    with lzma.open(path, "rb") as f:
        cache = pickle.load(f)
    return dict(
        token=token,
        valid=True,
        **asdict(
            pdm_score(
                metric_cache=cache,
                model_trajectory=Trajectory(poses),
                future_sampling=SIM.proposal_sampling,
                simulator=SIM,
                scorer=SCORER,
            )
        ),
    )


class LiveV1:
    def __init__(self, root, cache, workers, every, asynchronous=False):
        from navsim.common.dataloader import MetricCacheLoader

        self.root = Path(root)
        self.path = self.root / "live_official_rows.jsonl"
        self.known = {}
        self.pending = []
        self.futures = []
        self.asynchronous = asynchronous
        self.every = every
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                row = json.loads(line)
                self.known[row["token"]] = row
        self.cache = MetricCacheLoader(Path(cache)).metric_cache_paths
        config = (
            Path(__file__).parent / "config/pdm_scoring/default_scoring_parameters.yaml"
        )
        self.pool = ProcessPoolExecutor(
            workers,
            mp_context=mp.get_context("spawn"),
            initializer=init,
            initargs=(str(config),),
        )

    def add(self, token, poses):
        if token in self.known:
            return
        self.pending.append((token, str(self.cache[token]), poses))
        if len(self.pending) >= self.every:
            self.flush(wait=not self.asynchronous)

    def flush(self, wait=True):
        start = time.perf_counter()
        if self.asynchronous:
            self.futures.extend(self.pool.submit(score, job) for job in self.pending)
            self.pending = []
            ready, remaining = [], []
            for future in self.futures:
                if wait or future.done():
                    ready.append(future.result())
                else:
                    remaining.append(future)
            self.futures = remaining
            rows = ready
        else:
            if not self.pending:
                return
            rows = list(self.pool.map(score, self.pending))
            self.pending = []
        if not rows:
            return
        with self.path.open("a") as f:
            for row in rows:
                if row["token"] in self.known:
                    raise ValueError("重复的官方评分token：" + row["token"])
                f.write(json.dumps(row) + "\n")
                self.known[row["token"]] = row
        avg = (
            100 * sum(float(r["score"]) for r in self.known.values()) / len(self.known)
        )
        mode = "overlapped" if self.asynchronous else "blocking"
        print(
            f"LIVE OFFICIAL V1 {len(self.known)}/12146 cumulative_PDMS={avg:.6f} scoring_wait={time.perf_counter()-start:.2f}s mode={mode}",
            flush=True,
        )

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
