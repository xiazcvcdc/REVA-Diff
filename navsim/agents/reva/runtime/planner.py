

import os, json, time, hashlib, pickle, gzip, threading

from pathlib import Path

from collections import OrderedDict

from concurrent.futures import ThreadPoolExecutor, Future

from contextlib import contextmanager

import numpy as np

import torch

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "navsim").is_dir())

from reva_diff.common import EXP

RISK_EXPORT = EXP / "native949221_runtime/zero357.ckpt"


def paths():
    from reva_diff.checkpoints import component_path

    return {
        name: component_path(name)
        for name in ["world", "native", "motion", "pair", "zero"]
    }


class Times(dict):
    def __init__(self, enabled=True):
        super().__init__()
        self.enabled = enabled
        self.events = []

    @contextmanager
    def block(self, name, gpu=False):
        if not self.enabled:
            yield
            return
        begin = time.perf_counter()
        if gpu:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
        try:
            yield
        finally:
            self[name + ".host_s"] = (
                self.get(name + ".host_s", 0) + time.perf_counter() - begin
            )
            if gpu:
                end.record()
                self.events.append((name, start, end))

    def finish(self):
        if not self.enabled:
            return {}
        torch.cuda.synchronize()
        for name, a, b in self.events:
            self[name + ".device_s"] = (
                self.get(name + ".device_s", 0) + a.elapsed_time(b) / 1000
            )
        return dict(self)


def table_worker_init(queue, barrier):
    from navsim.agents.reva.geometry.parallel_rollout import _simulation_worker_init

    cpu = queue.get(timeout=60)
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {cpu})
    _simulation_worker_init()
    barrier.wait(timeout=60)


def table_pool(workers):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    from navsim.planning.script.cpu_topology import cpu_order

    cpus = cpu_order()[:workers]
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    for cpu in cpus:
        queue.put(cpu)
    pool = ProcessPoolExecutor(
        len(cpus),
        mp_context=ctx,
        initializer=table_worker_init,
        initargs=(queue, ctx.Barrier(len(cpus))),
    )
    return pool, cpus, queue


def fast_cpu_worker_init():
    from navsim.agents.reva.geometry.parallel_rollout import _simulation_worker_init
    from navsim.agents.reva.runtime.kernels import install_tracker_fast

    _simulation_worker_init()
    install_tracker_fast()
    from navsim.agents.reva.tracking.gates import install, install_diagnostics

    install()
    if os.environ.get("NATIVE_TRACKER_DETAIL") == "1":
        install_diagnostics()


def pool_ping():
    return os.getpid()


def risk_worker(task):
    from navsim.agents.reva.prediction.collision_risk import risk

    dense, h, future = task
    return np.array(risk(dense, h, future, moving_yaw=True), np.float32)


def track_one(args):
    from navsim.agents.reva.tracking.histories import tracker_scene

    times, poses, segments, predictions, cls, limit = args
    boxes = np.zeros((len(times), 128, 5), np.float32)
    scores = np.zeros((len(times), 128), np.float32)
    for i, p in predictions.items():
        keep = np.flatnonzero((p["classes"] == cls) & (p["scores"] >= 0.1))
        keep = keep[np.argsort(-p["scores"][keep], kind="stable")[:128]]
        boxes[i, : len(keep)] = p["boxes"][keep][:, [0, 1, 6, 3, 4]]
        scores[i, : len(keep)] = p["scores"][keep]
    h, v, _, _ = tracker_scene(
        None, times, poses, boxes, scores, len(times) - 1, segments, limit
    )
    return h, v, np.full(len(h), cls, np.int64)


class NativeSensors:
    """读取当前和历史传感器，保留原始采样顺序。"""

    def __init__(self, records, data_root, workers=6, cache=True):
        from navsim.agents.reva.data.scenes import OfficialSensorScenes
        from navsim.agents.reva.data.detection import DetectionSensors

        self.records = records
        self.root = Path(data_root)
        self.main = OfficialSensorScenes(records, self.root)
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(workers)
        self.local = threading.local()
        self.io_details = {}
        self.diagnostic = False
        self.base_cache = OrderedDict()
        self.cache = OrderedDict()
        self.use_cache = cache
        self.log = None
        self.meta_root = EXP / "sensor_metadata"
        meta = json.load(open(self.meta_root / "test_index.json"))
        self.global_ids = {t: i for i, t in enumerate(meta["tokens"])}
        self.wanted = {}
        for t, l in zip(meta["tokens"], meta["logs"]):
            self.wanted.setdefault(l, set()).add(t)

    def close(self):
        self.pool.shutdown(wait=True)

    def _read(self, key, seed_index, metadata):
        from navsim.agents.reva.data.detection import DetectionSensors

        with self.lock:
            if self.use_cache and key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]

        signature = hashlib.sha256(
            json.dumps(
                {k: metadata[k] for k in ["cameras", "lidar_path", "lidar2ego"]},
                sort_keys=True,
            ).encode()
        ).hexdigest()
        basekey = (key[0], signature)
        with self.lock:
            owner = basekey not in self.base_cache
            if owner:
                self.base_cache[basekey] = Future()
            pending = self.base_cache[basekey]
            self.base_cache.move_to_end(basekey)
        if owner:
            try:
                if not hasattr(self.local, "reader"):
                    self.local.reader = DetectionSensors(
                        self.meta_root, "test", False, (256, 512), 80000
                    )
                    self.local.reader.data_root = self.root
                reader = self.local.reader
                reader.max_points = 2**60
                reader.tokens = {seed_index: key[0]}
                reader.logs = {seed_index: "request"}
                reader.frames["request"] = {key[0]: metadata}
                if self.diagnostic:
                    from navsim.agents.reva.runtime.profiling import profiled_call

                    value, stats = profiled_call(reader.__getitem__, seed_index)
                    with self.lock:
                        self.io_details[key[0] + ":base"] = stats
                else:
                    value = reader[seed_index]
                pending.set_result(value)
            except BaseException as e:
                pending.set_exception(e)
                raise
        full = pending.result()
        value = dict(full)
        points = full["points"]
        if len(points) > 80000:
            rng = np.random.default_rng(20261106 + seed_index)
            selected = rng.choice(len(points), 80000, replace=False)
            value["points"] = points[selected]
            value["point_batch"] = torch.zeros(80000, dtype=torch.long)
        with self.lock:
            while len(self.base_cache) > 12:
                oldest = next(iter(self.base_cache))
                if not self.base_cache[oldest].done():
                    break
                self.base_cache.popitem(last=False)
        with self.lock:
            if self.use_cache:
                self.cache[key] = value
                while len(self.cache) > 12:
                    self.cache.popitem(last=False)
        return value

    def __getitem__(self, i):
        from navsim.agents.reva.tracking.histories import (
            geometry_metadata,
            frame_metadata,
        )

        start = time.perf_counter()
        self.io_details = {}
        record = self.records[i]
        log = record["log_name"]
        token = record["token"]
        if self.log != log:
            with (self.root / "navsim_logs/test" / (log + ".pkl")).open("rb") as f:
                raw = pickle.load(f)
            self.times, self.poses, self.segments = geometry_metadata(raw)
            self.lookup = {v["token"]: j for j, v in enumerate(raw)}
            anchors = [j for j, v in enumerate(raw) if v["token"] in self.wanted[log]]
            needed = sorted(
                {
                    k
                    for j in anchors
                    for k in range(max(0, j - 3), j + 1)
                    if self.segments[k] == self.segments[j]
                }
            )
            ready = np.ones(len(raw), bool)
            for j in needed:
                ready[j] = all(
                    (self.root / "sensor_blobs/test" / q).is_file()
                    for q in [
                        raw[j]["cams"][k]["data_path"]
                        for k in ["CAM_L0", "CAM_F0", "CAM_R0"]
                    ]
                    + [raw[j]["lidar_path"]]
                )
            track_segments = np.zeros(len(raw), np.int64)
            for j in range(1, len(raw)):
                track_segments[j] = track_segments[j - 1] + int(
                    self.segments[j] != self.segments[j - 1]
                    or not ready[j]
                    or not ready[j - 1]
                )
            needed = [j for j in needed if ready[j]]
            self.sensor_index = {j: k for k, j in enumerate(needed)}
            self.sensor_meta = {j: frame_metadata(raw[j]) for j in needed}
            self.frame_tokens = {j: raw[j]["token"] for j in needed}
            self.track_segments = track_segments
            del raw
            with gzip.open(
                self.meta_root / "sensor_index/test" / (log + ".json.gz"), "rt"
            ) as f:
                self.global_meta = json.load(f)["frames"]
            self.log = log
        j = self.lookup[token]
        hist = [
            k
            for k in range(max(0, j - 3), j + 1)
            if k in self.sensor_index and self.segments[k] == self.segments[j]
        ]
        futures = {
            k: self.pool.submit(
                self._read,
                (self.frame_tokens[k], self.sensor_index[k]),
                self.sensor_index[k],
                self.sensor_meta[k],
            )
            for k in hist
        }
        gi = self.global_ids[token]
        fg = self.pool.submit(self._read, (token, gi), gi, self.global_meta[token])
        if self.diagnostic:
            from navsim.agents.reva.runtime.profiling import profiled_call

            item, stats = profiled_call(self.main.__getitem__, i)
            self.io_details["generator_input"] = stats
        else:
            item = self.main[i]
        item.update(
            auxiliary_futures=futures,
            global_sensor_future=fg,
            read_started=start,
            frame_tokens={k: self.frame_tokens[k] for k in hist},
            frame_seed={k: self.sensor_index[k] for k in hist},
            anchor=j,
            times=self.times[max(0, j - 3) : j + 1].copy(),
            poses=self.poses[max(0, j - 3) : j + 1].copy(),
            track_segments=self.track_segments[max(0, j - 3) : j + 1].copy(),
            start_index=max(0, j - 3),
            status=np.asarray(self.global_meta[token]["status"], np.float32),
        )
        item["read_s"] = time.perf_counter() - start
        return item


def zero_select(base, scores, p, numeric):
    r = np.arange(len(base))
    alt = 1 - base
    risk = np.stack([1 - p[..., 0], p[..., 1] + p[..., 3], p[..., 2] + p[..., 3]], -1)
    cur = risk[r, base]
    other = risk[r, alt]
    nc = (
        (cur[:, 1] >= 0.125)
        & (cur[:, 1] - other[:, 1] >= 0.005)
        & (other[:, 2] <= cur[:, 2])
    )
    dac = (
        (cur[:, 2] >= 0.125)
        & (cur[:, 2] - other[:, 2] >= 0.005)
        & (other[:, 1] <= cur[:, 1])
    )
    n = numeric[r, alt]
    guard = (
        (n[:, 14] > 0)
        & (n[:, 17] > 0)
        & (n[:, 24] > 0)
        & (n[:, 25] > 0)
        & (n[:, 15] >= 0)
        & (n[:, 16] >= 0)
        & (n[:, 10] <= 0.5)
    )
    change = (
        np.where(cur[:, 1] >= cur[:, 2], nc, dac)
        & (other[:, 0] < cur[:, 0])
        & (scores[r, alt] >= scores[r, base] - 0.03)
        & guard
        & (n[:, 18] >= numeric[r, base, 18])
    )
    return np.where(change, alt, base)


class PlannerEngine:
    def __init__(self, cpu_workers=32, optimized=True):
        self.cpu_workers = cpu_workers
        self.optimized = optimized
        self.detection_cache = OrderedDict()
        self.ft_cache = OrderedDict()

    def initialize(self):
        from unittest.mock import patch
        import timm
        from navsim.agents.reva.generation.frozen_candidates import FrozenJointGenerator
        from navsim.agents.reva.scoring.candidates.native_bev import (
            load_native_world_scorer,
        )
        from navsim.agents.reva.perception.world import load_unified
        from navsim.agents.reva.prediction.typed import load_patch
        from navsim.agents.reva.scoring.finalists.comparison import StructureScorer
        from navsim.agents.reva.scoring.finalists.zero_risk import RiskHead

        self.g2_stream = torch.cuda.Stream()
        self.scorer_stream = torch.cuda.Stream()
        self.settings = json.load(open(EXP / "generator_metadata/index.json"))["config"]
        original = timm.create_model

        def offline(*args, **kw):
            kw["pretrained"] = False
            return original(*args, **kw)

        with patch.object(timm, "create_model", side_effect=offline):
            self.generator = FrozenJointGenerator(self.settings).cuda().eval()
        w = paths()
        self.native, _ = load_native_world_scorer(w["native"], "cuda")
        self.world, _ = load_unified(w["world"], "cuda")
        self.ranker, self.motion, _ = load_patch(w["motion"], "cuda")
        from types import MethodType
        from navsim.agents.reva.geometry.deterministic import (
            lidar_bev_compat,
            project_compat,
        )
        from navsim.agents.reva import sensor_route_from_map

        sensor_route_from_map.project = project_compat
        self.world.road.lidar_bev = MethodType(lidar_bev_compat, self.world.road)
        saved = torch.load(w["pair"], map_location="cpu")
        self.pair = StructureScorer(
            saved["model"]["mean"], saved["model"]["std"], saved["config"]
        ).cuda()
        self.pair.load_state_dict(saved["model"])
        saved = torch.load(w["zero"], map_location="cpu")
        self.zero = RiskHead(
            saved["model"]["mean"],
            saved["model"]["std"],
            saved["config"],
            saved["prior"],
        ).cuda()
        self.zero.load_state_dict(saved["model"])
        for m in [
            self.generator,
            self.native,
            self.world,
            self.ranker,
            self.motion,
            self.pair,
            self.zero,
        ]:
            m.eval()
            m.requires_grad_(False)
        self.lqr_workers = min(8, self.cpu_workers)
        self.table_pool, self.lqr_cpus, self._table_cpu_queue = table_pool(
            self.lqr_workers
        )
        [
            f.result()
            for f in [
                self.table_pool.submit(pool_ping) for _ in range(self.lqr_workers)
            ]
        ]
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing as mp

        self.pool = ProcessPoolExecutor(
            min(8, self.cpu_workers),
            mp_context=mp.get_context("spawn"),
            initializer=fast_cpu_worker_init,
        )
        [
            f.result()
            for f in [self.pool.submit(pool_ping) for _ in range(self.cpu_workers)]
        ]
        self.coordinator = ThreadPoolExecutor(2)
        self.tracker_pool = self.pool
        rng = np.random.RandomState(20261113)
        self.projection = {
            k: torch.tensor(
                rng.choice([-1.0, 1.0], (ch, 64)).astype(np.float32) / 8, device="cuda"
            )
            for k, ch in [("old", 256), ("new", 192)]
        }
        from navsim.agents.reva.scoring.rules.selection import fixed_rules

        self.rules = fixed_rules()
        from types import MethodType
        from navsim.agents.reva.runtime.kernels import score_parallel

        original_score = self.native.scorer.score
        owner = self

        def score_dispatch(
            model, reference, execution, diagnostics, state, with_boundary=True
        ):
            if not owner.optimized or with_boundary:
                return original_score(
                    reference, execution, diagnostics, state, with_boundary
                )
            return score_parallel(
                model, owner.scorer_stream, reference, execution, diagnostics, state
            )

        self.native.scorer.score = MethodType(score_dispatch, self.native.scorer)

    def close(self):
        self.coordinator.shutdown(wait=True)
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.table_pool.shutdown(wait=True, cancel_futures=True)

    def reset(self):
        self.detection_cache.clear()
        self.ft_cache.clear()

    def _execute(self, reference, ego):
        from navsim.agents.reva.geometry.parallel_rollout import execute_fast
        from navsim.agents.reva.geometry.lookup_simulator import (
            ParallelTablePDMSimulator,
        )
        from navsim.agents.reva.geometry.rollout import execute
        from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import (
            PDMSimulator,
        )
        from nuplan.planning.simulation.trajectory.trajectory_sampling import (
            TrajectorySampling,
        )
        from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import (
            ego_is_comfortable,
        )

        parent = ParallelTablePDMSimulator if self.optimized else PDMSimulator
        diag_worker = bool(getattr(self, "diagnostic", False)) and self.optimized

        class Capture(parent):
            def simulate_proposals(self, states, initial):
                t = time.perf_counter()
                if diag_worker:
                    from navsim.agents.reva.runtime.profiling import table_task

                    parts = [v for v in np.array_split(states, self.workers) if len(v)]
                    submit = time.perf_counter()
                    results = list(
                        self.pool.map(
                            table_task,
                            [
                                (self.proposal_sampling, v, initial, submit)
                                for v in parts
                            ],
                        )
                    )
                    self.actual = np.concatenate([v[0] for v in results])
                    self.worker_details = [v[1] for v in results]
                else:
                    self.actual = super().simulate_proposals(states, initial)
                self.sim_s = time.perf_counter() - t
                return self.actual

        sim = (
            Capture(
                TrajectorySampling(num_poses=40, interval_length=0.1),
                self.table_pool,
                self.lqr_workers,
            )
            if self.optimized
            else Capture(TrajectorySampling(num_poses=40, interval_length=0.1))
        )
        start = time.perf_counter()
        exe, diag, initial = (execute_fast if self.optimized else execute)(
            reference, ego, sim
        )
        a = sim.actual
        p = ego.rear_axle
        c, s = np.cos(p.heading), np.sin(p.heading)
        xy = a[..., :2] - [p.x, p.y]
        dense = np.stack(
            [
                xy[..., 0] * c + xy[..., 1] * s,
                -xy[..., 0] * s + xy[..., 1] * c,
                np.arctan2(
                    np.sin(a[..., 2] - p.heading), np.cos(a[..., 2] - p.heading)
                ),
                np.linalg.norm(a[..., 3:5], axis=-1),
            ],
            -1,
        ).astype(np.float32)
        C = (
            ego_is_comfortable(a, np.arange(41, dtype=np.float64) * 0.1)
            .all(-1)
            .astype(np.float32)
        )
        if diag_worker:
            self.diagnostic_workers.setdefault("lqr", []).append(sim.worker_details)
        return (
            exe,
            diag,
            dense,
            C,
            dict(total_s=time.perf_counter() - start, simulation_s=sim.sim_s),
        )

    def _track(self, item, predictions):
        from navsim.agents.reva.data.typed_histories import typed_histories

        start = time.perf_counter()
        if self.optimized:
            jobs = [
                (
                    item["times"],
                    item["poses"],
                    item["track_segments"],
                    predictions,
                    c,
                    limit,
                )
                for c, limit in [(0, 64), (1, 16), (2, 16)]
            ]
            if getattr(self, "diagnostic", False):
                from navsim.agents.reva.tracking.gates import tracker_task

                submit = time.perf_counter()
                results = list(
                    self.tracker_pool.map(
                        tracker_task, [(*job, submit) for job in jobs]
                    )
                )
                groups = [v[0] for v in results]
                self.diagnostic_workers["tracker"] = [v[1] for v in results]
            else:
                groups = list(self.tracker_pool.map(track_one, jobs))
            h, hv, classes = [np.concatenate([g[k] for g in groups]) for k in range(3)]
        else:
            h, hv, classes = typed_histories(
                item["times"],
                item["poses"],
                item["track_segments"],
                predictions,
                len(item["times"]) - 1,
            )
        return h, hv, classes, time.perf_counter() - start

    def _risk_timed(self, dense, h, future):
        start = time.perf_counter()
        value = self._risk(dense, h, future)
        return value, time.perf_counter() - start

    def _risk(self, dense, h, future):
        if not self.optimized:
            return risk_worker((dense, h, future))
        chunks = [
            v
            for v in np.array_split(dense, min(8, self.cpu_workers, len(dense)))
            if len(v)
        ]
        return np.concatenate(
            list(self.pool.map(risk_worker, [(v, h, future) for v in chunks])), axis=1
        )

    @torch.inference_mode()
    def plan(self, item):
        from navsim.agents.reva.geometry.ego_state import ego_from_metadata
        from navsim.planning.script.candidate_perturbation import noise_groups
        from navsim.agents.reva.perception.world import (
            road_output,
            forecast_with_features,
        )
        from navsim.agents.reva.perception.detection import decode as original_decode
        from navsim.agents.reva.runtime.kernels import decode_fast

        decode = decode_fast if self.optimized else original_decode
        from navsim.agents.reva.data.typed_histories import typed_histories
        from navsim.agents.reva.scoring.rules.selection import select_pair
        from navsim.planning.script.score_correction_rules import factor
        from navsim.agents.reva.perception.bev import query_field
        from navsim.agents.reva.perception.route import execution_progress
        from navsim.planning.script.braking_profile import brake_trajectory
        from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
        import torch.nn.functional as F

        torch.cuda.synchronize()
        start = time.perf_counter()
        self.diagnostic_workers = {}
        tm = Times(enabled=getattr(self, "timing_enabled", True))
        token = item["token"]
        ego = ego_from_metadata(item["ego"])
        features = {k: v[None].cuda() for k, v in item["features"].items()}

        def gpu_sensors(sensor, label):
            with tm.block(label, True):
                return {name: v.cuda() for name, v in sensor.items()}

        with torch.backends.cudnn.flags(
            enabled=True, benchmark=False, deterministic=False, allow_tf32=True
        ):
            if self.optimized:
                with torch.cuda.stream(self.g2_stream):
                    with tm.block("generator.encoder_g2", True):
                        g2_context = self.generator.rl.encode(features)
            with tm.block("generator.encoder_g1", True):
                context = self.generator.scene(features)
            with tm.block("generator.denoise_g1", True):
                g1 = self.generator.generate_g1(context, token, 1)
            if self.optimized:
                torch.cuda.current_stream().wait_stream(self.g2_stream)
                from navsim.agents.reva.generation.frozen_candidates import denoise
                from navsim.agents.reva.generation.cache_data import seed_for

                with tm.block("generator.denoise_g2", True):
                    seed_for(token, "joint_g2_0", self.settings["seed"])
                    g2 = denoise(
                        self.generator.g2,
                        g1[..., :2],
                        g2_context,
                        torch.randn_like(g1[:, :20, :, :2]),
                        True,
                    )
            else:
                with tm.block("generator.encoder_denoise_g2", True):
                    g2 = self.generator.generate_g2(features, g1, token, 1)
        original = torch.cat([g1, g2], 1)[0].cpu().numpy()
        with tm.block("generator.noise80"):
            noise = noise_groups(original[:20], original[20:], token, 20261026)
            reference = np.concatenate([original, noise[0], noise[1]]).astype(
                np.float32
            )
        future = self.coordinator.submit(self._execute, reference, ego)
        with tm.block("data.auxiliary_wait"):
            if "history_sensors" not in item:
                item["history_sensors"] = {
                    k: f.result() for k, f in item["auxiliary_futures"].items()
                }
                item["aux_sensor"] = item["global_sensor_future"].result()
        predictions = {}
        current_ft = None

        for k, sensor in item["history_sensors"].items():
            key = (item["frame_tokens"][k], item["frame_seed"][k])
            hit = self.optimized and key in self.detection_cache
            if hit:
                predictions[k - item["start_index"]] = self.detection_cache[key]
            else:
                with tm.block("perception.history_encode", True):
                    with torch.autocast("cuda", dtype=torch.float16):
                        ft, _ = self.world.encode(
                            gpu_sensors(sensor, "perception.sensor_to_gpu")
                        )
                with tm.block("perception.detection_head", True):
                    with torch.autocast("cuda", dtype=torch.float16):
                        det = self.world.detection(ft)
                with tm.block("perception.decode_nms"):
                    if getattr(self, "diagnostic", False):
                        from navsim.agents.reva.runtime.profiling import profiled_call

                        pred, stats = profiled_call(
                            lambda _: decode(
                                det,
                                self.world.grid,
                                score_floor=0.1 if self.optimized else 0.01,
                            )[0],
                            None,
                        )
                        self.diagnostic_workers.setdefault("decode_nms", []).append(
                            stats
                        )
                    else:
                        pred = decode(
                            det,
                            self.world.grid,
                            score_floor=0.1 if self.optimized else 0.01,
                        )[0]
                predictions[k - item["start_index"]] = {
                    name: pred[name] for name in ["boxes", "scores", "classes"]
                }
                self.detection_cache[key] = predictions[k - item["start_index"]]
                if k == item["anchor"]:
                    current_ft = ft
            if k == item["anchor"] and current_ft is None:
                current_ft = self.ft_cache.get(key)
            if not hit and k == item["anchor"]:
                self.ft_cache[key] = current_ft
            while len(self.detection_cache) > 32:
                self.detection_cache.popitem(last=False)
            while len(self.ft_cache) > 4:
                self.ft_cache.popitem(last=False)
        tracking_future = self.coordinator.submit(self._track, item, predictions)
        sensor = item["aux_sensor"]
        motion_sensor = item["history_sensors"][item["anchor"]]
        identical = all(torch.equal(sensor[k], motion_sensor[k]) for k in sensor)
        if not (self.optimized and identical and current_ft is not None):
            with tm.block("world.current_encode", True):
                with torch.autocast("cuda", dtype=torch.float16):
                    global_ft, _ = self.world.encode(
                        gpu_sensors(sensor, "world.sensor_to_gpu")
                    )
        else:
            global_ft = current_ft
        with tm.block("tracker.wait"):
            h, hv, classes, track_s = tracking_future.result()
        tm["tracker.association_velocity.host_s"] = track_s
        if current_ft is None:
            with tm.block("perception.current_feature_reload", True):
                with torch.autocast("cuda", dtype=torch.float16):
                    current_ft, _ = self.world.encode(
                        gpu_sensors(motion_sensor, "perception.reload_to_gpu")
                    )
        gathered = {
            k: []
            for k in [
                "decoded",
                "context",
                "trajectory",
                "scale",
                "probabilities",
                "match_logit",
            ]
        }
        with tm.block("motion.six_mode_backbone", True):
            for mask in [classes == 0, classes > 0]:
                ii = np.flatnonzero(mask)
                if not len(ii):
                    continue
                ht = torch.tensor(h[ii][None], device="cuda")
                vt = torch.tensor(hv[ii][None], device="cuda")
                av = torch.ones((1, len(ii)), dtype=torch.bool, device="cuda")
                with torch.autocast("cuda", dtype=torch.float16):
                    forecast = forecast_with_features(
                        self.world.motion,
                        torch.cat([current_ft["fusion"], current_ft["decoded"]], 1),
                        ht,
                        vt,
                        av,
                    )
                for name in gathered:
                    gathered[name].append(
                        (
                            forecast["mode_logits"].float().softmax(-1)
                            if name == "probabilities"
                            else forecast[name]
                        )[0]
                        .cpu()
                        .numpy()
                    )
        n = len(h)
        N = max(n, 1)
        mb = dict(
            history=torch.zeros((1, N, 4, 14), device="cuda"),
            actor_class=torch.zeros((1, N), device="cuda", dtype=torch.long),
        )
        shapes = dict(
            decoded=(6, 128),
            context=(128,),
            trajectory=(6, 10, 2),
            scale=(6, 10, 2),
            probabilities=(6,),
            match_logit=(),
        )
        mb["history"][0, :n] = torch.tensor(h, device="cuda")
        mb["actor_class"][0, :n] = torch.tensor(classes, device="cuda")
        for name, shape in shapes.items():
            val = (
                np.concatenate(gathered[name])
                if gathered[name]
                else np.zeros((0, *shape), np.float32)
            )
            mb[name] = torch.zeros(
                (1, N, *shape), device="cuda", dtype=torch.from_numpy(val).dtype
            )
            mb[name][0, :n] = torch.tensor(val, device="cuda")
        with tm.block("motion.typed_ranker", True):
            with torch.autocast("cuda", dtype=torch.float16):
                forecast = self.motion(mb, self.ranker)
            match = forecast["match_logit"][0, :n].float().sigmoid().cpu().numpy()
            modes = forecast["mode"][0, :n]
            xy = (
                forecast["trajectory"][0, torch.arange(n, device="cuda"), modes]
                .float()
                .cpu()
                .numpy()
            )
        current = h[:, -1]
        used = (
            (classes == 0)
            & (current[:, 12] > 0.5)
            & np.isfinite(current[:, 6:8]).all(1)
            & (np.linalg.norm(current[:, 6:8], axis=-1) <= 45)
        ) | (
            (classes > 0) & (current[:, 8] >= 0.5) & (hv.sum(-1) >= 2) & (match >= 0.5)
        )
        with tm.block("lqr.wait"):
            execution, diagnostics, dense, C, lqr_s = future.result()
        tm.update({"lqr." + k: v for k, v in lqr_s.items()})
        rfuture = self.coordinator.submit(
            self._risk_timed, dense, current[used], xy[used]
        )
        with tm.block("scorer.native80_input_prepare", True):
            ft = {k: v.float() for k, v in global_ft.items()}
            status = torch.tensor(item["status"][None], device="cuda")
            ref = torch.tensor(reference[None], device="cuda")
            exe = torch.tensor(execution[None], device="cuda")
            diag = torch.tensor(diagnostics[None], device="cuda")
            speed = dense[:, 5::5, 3]
            sp = torch.tensor(speed[None], device="cuda")
        with tm.block("scorer.native80", True):
            pred = self.native(ft, status, ref, exe, diag, sp, False)
            logits = (
                torch.stack(
                    [pred["reference_sub_logits"], pred["execution_sub_logits"]], -2
                )[0]
                .cpu()
                .numpy()
            )
        car = get_pacifica_parameters()
        offset = exe.new_tensor(
            [
                [car.rear_axle_to_center, 0],
                [car.front_length, car.half_width],
                [car.front_length, -car.half_width],
                [-car.rear_length, car.half_width],
                [-car.rear_length, -car.half_width],
            ]
        )
        with tm.block("road.fields_route", True):
            road = road_output(self.world.road, ft)
            route = self.world.route(ft["decoded"], status)
        tr = torch.tensor(dense[None, :, :, :3], device="cuda")
        co, si = tr[..., 2, None].cos(), tr[..., 2, None].sin()
        points = tr[..., :2].unsqueeze(-2) + torch.stack(
            [
                co * offset[:, 0] - si * offset[:, 1],
                si * offset[:, 0] + co * offset[:, 1],
            ],
            -1,
        )
        with tm.block("road.body80_query", True):
            local = self.world.query_local(
                ft, road, points[..., 1:, :].reshape(1, -1, 2), chunk=4096
            )
            local = {
                k: v[0].float().cpu().numpy().reshape(80, 41, 4)
                for k, v in local.items()
            }
        with tm.block("geometry.wait"):
            gaps, risk_s = rfuture.result()
        tm["geometry.total80_s"] = risk_s
        w = dict(
            local_risk=(1 / (1 + np.exp(np.clip(local["road_logit"], -80, 80)))).max(
                (1, 2)
            ),
            margin=local["sdf"].min((1, 2)),
            lower=local["lower"].min((1, 2)),
            upper=local["upper"].min((1, 2)),
            supported=local["supported"].astype(bool).all((1, 2)),
            risks=gaps,
        )
        with tm.block("selection.independent_ref_exec"):
            probs = 1 / (1 + np.exp(-np.clip(logits, -80, 80)))
            src = dict(
                reference_subscores=probs[:, 0][None],
                execution_subscores=probs[:, 1][None],
                reference_factor=factor(probs[:, 0][None]),
                execution_factor=factor(probs[:, 1][None]),
            )
            choice = select_pair(
                src, {k: v[None] for k, v in w.items()}, C[None], self.rules
            )[0]

        def pair_inputs():
            paths_np = np.stack([reference[choice], execution[choice]], 1)
            pt = torch.tensor(paths_np[None], device="cuda")
            co, si = pt[..., 2, None].cos(), pt[..., 2, None].sin()
            pts = pt[..., :2].unsqueeze(-2) + torch.stack(
                [
                    co * offset[:, 0] - si * offset[:, 1],
                    si * offset[:, 0] + co * offset[:, 1],
                ],
                -1,
            )
            nf, nv = query_field(
                torch.cat([ft["fusion"], ft["decoded"]], 1),
                pts,
                dict(self.world.grid, pixel=self.world.grid["bev_pixel"]),
            )
            nf = nf * nv[..., None]
            of = (
                F.grid_sample(
                    context["bev"],
                    (pts / 32)[..., [1, 0]].reshape(1, -1, 1, 2),
                    align_corners=False,
                )
                .squeeze(-1)
                .transpose(1, 2)
                .reshape(1, 2, 2, 8, 5, 256)
            )
            ov = ((pts >= -32) & (pts < 32)).all(-1)
            corners = lambda z: torch.stack([z[..., 0, :], z[..., 1:, :].mean(-2)], -2)
            visibility = torch.stack(
                [
                    torch.stack([ov[..., 0], ov[..., 1:].float().mean(-1)], -1),
                    torch.stack([nv[..., 0], nv[..., 1:].float().mean(-1)], -1),
                ],
                -1,
            )[0].half()
            roadseq = np.stack(
                [
                    (
                        local[k][choice].min(-1)
                        if k != "road_logit"
                        else local[k][choice].max(-1)
                    )
                    for k in ["sdf", "lower", "upper", "road_logit"]
                ],
                -1,
            )
            ep = execution_progress(route, tr[:, choice], self.world.grid)
            epnum = np.stack(
                [
                    ep[k][0].float().cpu().numpy()
                    for k in [
                        "raw_progress",
                        "cross_track",
                        "supported",
                        "ep",
                        "ep_lower",
                        "ep_upper",
                    ]
                ],
                -1,
            )
            summary = np.stack(
                [
                    w[k][choice]
                    for k in ["local_risk", "margin", "lower", "upper", "supported"]
                ]
                + [gaps[k, choice] for k in range(3)]
                + [C[choice]],
                -1,
            )
            finite = np.isfinite(summary)
            summary = np.nan_to_num(summary, nan=0, posinf=50, neginf=-50)
            numeric = np.concatenate(
                [
                    logits[choice].reshape(2, 10),
                    summary,
                    finite.astype(np.float32),
                    epnum,
                    roadseq.reshape(2, -1),
                    paths_np.reshape(2, -1),
                    speed[choice],
                    np.broadcast_to(item["status"], (2, 8)),
                ],
                -1,
            ).astype(np.float32)
            base = dict(
                numeric=torch.tensor(numeric[None], device="cuda"),
                paths=pt,
                visible=visibility[None],
                old=corners(of).half(),
                new=corners(nf).half(),
            )
            risk = dict(
                base,
                old=(corners(of)[0] @ self.projection["old"]).half()[None],
                new=(corners(nf)[0] @ self.projection["new"]).half()[None],
            )
            return base, risk, numeric

        with tm.block("scorer.pair_feature_query", True):
            inputs, zinputs, numeric = pair_inputs()
        with tm.block("scorer.pair", True):
            q = self.pair(inputs)["score"][0].cpu().numpy()
        with tm.block("scorer.zero", True):
            with torch.backends.cudnn.flags(
                enabled=True, benchmark=False, deterministic=True, allow_tf32=False
            ):
                prob = self.zero(zinputs).softmax(-1)[0].cpu().numpy()
        with tm.block("selection.zero_policy"):
            slot = int(
                zero_select(
                    np.array([int(q[0] <= q[1])]), q[None], prob[None], numeric[None]
                )[0]
            )
            selected = int(choice[slot])
            brake_dense = None
        safe = (
            (gaps[2, choice] > 0)
            & np.isfinite(gaps[0, choice])
            & np.isfinite(gaps[1, choice])
            & w["supported"][choice]
            & (gaps[0, choice] > 0)
            & (gaps[1, choice] > 0.5)
            & (w["local_risk"][choice] <= 0.25)
        )
        hard = (gaps[2, selected] > 0) & (
            (gaps[0, selected] <= 0) | (gaps[1, selected] <= 0)
        )
        brakes = None
        if hard and not safe.any():
            with tm.block("brake.lqr"):
                brakes = np.stack(
                    [brake_trajectory(ego, 2, 1.5)[0], brake_trajectory(ego, 3.5, 3)[0]]
                )
                _, _, brake_dense, bc, _ = self._execute(brakes, ego)
            with tm.block("brake.geometry"):
                bg = self._risk(brake_dense, current[used], xy[used])
            bt = torch.tensor(brake_dense[None, :, :, :3], device="cuda")
            co, si = bt[..., 2, None].cos(), bt[..., 2, None].sin()
            bp = bt[..., :2].unsqueeze(-2) + torch.stack(
                [
                    co * offset[1:, 0] - si * offset[1:, 1],
                    si * offset[1:, 0] + co * offset[1:, 1],
                ],
                -1,
            )
            with tm.block("brake.road", True):
                bl = self.world.query_local(ft, road, bp.reshape(1, -1, 2), chunk=4096)
                br = (
                    (1 - bl["road_logit"][0].sigmoid())
                    .reshape(2, -1)
                    .max(-1)
                    .values.cpu()
                    .numpy()
                )
                bs = bl["supported"][0].reshape(2, -1).all(-1).cpu().numpy()
            allowed = (
                (bg[2] > 0)
                & (bg[0] > 1)
                & (bg[1] > 1)
                & bs
                & (br <= 0.5)
                & (bc >= C[selected])
            )
            dist = np.linalg.norm(np.diff(brake_dense[:, :, :2], axis=1), axis=-1).sum(
                -1
            )
            if allowed.any():
                selected = 80 + int(np.where(allowed, dist, -np.inf).argmax())

        incumbent = selected
        preselected = int(choice[slot])
        learned = float(1 - prob[slot, 0])

        def sigmoid_scalar(v):
            return 1 / (1 + np.exp(-np.clip(v, -40, 40)))

        if incumbent < 80:
            cn, ct, cr, cv = (
                gaps[0, incumbent],
                gaps[1, incumbent],
                w["local_risk"][incumbent],
                bool(gaps[2, incumbent] > 0 and w["supported"][incumbent]),
            )
        else:
            bi = incumbent - 80
            cn, ct, cr, cv = (
                bg[0, bi],
                bg[1, bi],
                br[bi],
                bool(bg[2, bi] > 0 and bs[bi]),
            )

        physical = max(sigmoid_scalar(-cn / 0.25), sigmoid_scalar(-ct / 0.5), cr)
        trigger = (0.1 * learned + 0.9 * physical) >= 0.4
        if trigger and cv:
            if brakes is None:
                with tm.block("extra_brake.lqr"):
                    brakes = np.stack(
                        [
                            brake_trajectory(ego, 2, 1.5)[0],
                            brake_trajectory(ego, 3.5, 3)[0],
                        ]
                    )
                    _, _, brake_dense, bc, _ = self._execute(brakes, ego)
                with tm.block("extra_brake.geometry"):
                    bg = self._risk(brake_dense, current[used], xy[used])
                bt = torch.tensor(brake_dense[None, :, :, :3], device="cuda")
                co, si = bt[..., 2, None].cos(), bt[..., 2, None].sin()
                bp = bt[..., :2].unsqueeze(-2) + torch.stack(
                    [
                        co * offset[1:, 0] - si * offset[1:, 1],
                        si * offset[1:, 0] + co * offset[1:, 1],
                    ],
                    -1,
                )
                with tm.block("extra_brake.road", True):
                    bl = self.world.query_local(
                        ft, road, bp.reshape(1, -1, 2), chunk=4096
                    )
                    br = (
                        (1 - bl["road_logit"][0].sigmoid())
                        .reshape(2, -1)
                        .max(-1)
                        .values.cpu()
                        .numpy()
                    )
                    bs = bl["supported"][0].reshape(2, -1).all(-1).cpu().numpy()
            with tm.block("extra_brake.select"):
                dist = np.linalg.norm(
                    np.diff(brake_dense[:, :, :2], axis=1), axis=-1
                ).sum(-1)
                selected = choose_extra_brake(
                    incumbent,
                    learned,
                    cn,
                    ct,
                    cr,
                    cv,
                    bg,
                    br,
                    bs,
                    bc,
                    C[preselected],
                    dist,
                )
        torch.cuda.synchronize()
        total = time.perf_counter() - start if tm.enabled else None
        timing = tm.finish()
        if tm.enabled:
            timing["planner.total_s"] = total
        return (reference[selected] if selected < 80 else brakes[selected - 80]), dict(
            selected=selected,
            choices=choice,
            reference=reference,
            execution=execution,
            dense=dense,
            logits=logits,
            world=w,
            numeric=numeric,
            pair_scores=q,
            zero_probabilities=prob,
            comfort=C,
            brake_dense=brake_dense,
            final_reference=(
                reference[selected] if selected < 80 else brakes[selected - 80]
            ),
            timing=timing,
            timeline=getattr(tm, "timeline", []),
            diagnostic_workers=self.diagnostic_workers,
            actor_classes=classes,
        )


_original_block = Times.block


@contextmanager
def _traced_block(self, name, gpu=False):
    if not hasattr(self, "timeline"):
        self.timeline = []
    begin = time.perf_counter()
    cpu = time.thread_time()
    try:
        with _original_block(self, name, gpu):
            yield
    finally:
        self.timeline.append(
            dict(
                name=name,
                start_s=begin,
                end_s=time.perf_counter(),
                thread_cpu_s=time.thread_time() - cpu,
                thread=threading.get_ident(),
                gpu=gpu,
            )
        )


Times.block = _traced_block


def choose_extra_brake(
    incumbent,
    learned,
    cn,
    ct,
    cr,
    valid,
    gaps,
    road,
    support,
    comfort,
    original_comfort,
    distance,
):
    sigmoid = lambda x: 1 / (1 + np.exp(-np.clip(x, -40, 40)))
    physical = max(sigmoid(-cn / 0.25), sigmoid(-ct / 0.5), cr)
    if not valid or 0.1 * learned + 0.9 * physical < 0.4:
        return incumbent
    allowed = (
        (gaps[2] > 0)
        & np.isfinite(gaps[0])
        & np.isfinite(gaps[1])
        & (gaps[0] > 0.75)
        & (gaps[1] > 0.5)
        & support
        & (road <= 0.1)
        & (comfort >= original_comfort)
    )
    allowed &= (
        np.maximum(np.maximum(sigmoid(-gaps[0] / 0.25), sigmoid(-gaps[1] / 0.5)), road)
        <= physical
    )
    dominant = int(np.argmax([sigmoid(-cn / 0.5), sigmoid(-ct), cr]))
    allowed &= (
        (gaps[0] >= cn - (0 if dominant == 0 else 0.25))
        & (gaps[1] >= ct - (0 if dominant == 1 else 0.25))
        & (road <= cr + 1e-7)
    )
    return (
        80 + int(np.where(allowed, distance, -np.inf).argmax())
        if allowed.any()
        else incumbent
    )
