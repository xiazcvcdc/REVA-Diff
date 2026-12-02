

import os

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
import json, argparse, time, signal, hashlib, shutil, fcntl
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
from navsim.agents.reva.data.scoring.scorer_data import EXP, file_hash, atomic_json


def dense_job(job):
    ref, expected, path = job
    from navsim.agents.reva.geometry.training.lqr_execution_core import initial_state
    from navsim.agents.reva.geometry.parallel_rollout import execute_fast
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import (
        PDMSimulator,
    )
    from nuplan.planning.simulation.trajectory.trajectory_sampling import (
        TrajectorySampling,
    )
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import (
        ego_is_comfortable,
    )

    class Capture(PDMSimulator):
        def simulate_proposals(self, states, ego):
            self.actual = super().simulate_proposals(states, ego)
            return self.actual

    ego = initial_state(Path(path))
    sim = Capture(TrajectorySampling(num_poses=40, interval_length=0.1))
    sampled, _, _ = execute_fast(ref, ego, sim)
    if abs(sampled - expected).max() > 1e-5:
        raise ValueError("Train dense execution mismatches frozen candidates")
    a = sim.actual
    pose = ego.rear_axle
    xy = a[..., :2] - np.array([pose.x, pose.y])
    c, s = np.cos(pose.heading), np.sin(pose.heading)
    dense = np.stack(
        [
            xy[..., 0] * c + xy[..., 1] * s,
            -xy[..., 0] * s + xy[..., 1] * c,
            np.arctan2(
                np.sin(a[..., 2] - pose.heading), np.cos(a[..., 2] - pose.heading)
            ),
            np.linalg.norm(a[..., 3:5], axis=-1),
        ],
        -1,
    ).astype(np.float32)
    return dense, ego_is_comfortable(a, np.arange(41, dtype=np.float64) * 0.1).all(
        -1
    ).astype(np.float32)


class Inputs:
    def __init__(self, rows, split, cache, records):
        from navsim.agents.reva.perception.training.road_detection_data import (
            DetectionSensors,
        )

        self.rows = rows
        self.cache = cache
        self.records = records
        self.reader = DetectionSensors(
            EXP / "sensor_road_mapping_labels", split, False, (256, 512), 80000
        )
        self.ids = {t: i for i, t in enumerate(self.reader.tokens)}
        self.arrays = {}
        self.bank = EXP / "lqr_execution_evidence" / split
        self.bankids = {
            t: i
            for i, t in enumerate(
                json.load(open(self.bank / "manifest.json"))["tokens"]
            )
        }
        self.diag = np.load(self.bank / "diagnostics.npy", mmap_mode="r")
        self.exe = np.load(self.bank / "execution.npy", mmap_mode="r")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        key = r["shard"]
        if key not in self.arrays:
            self.arrays[key] = {
                k: np.load(self.cache / "shards" / key / (k + ".npy"), mmap_mode="r")
                for k in (
                    "logits",
                    "reference",
                    "execution",
                    "execution_speed",
                    "status",
                    "metrics",
                )
            }

        while len(self.arrays) > 2:
            self.arrays.pop(next(iter(self.arrays)))
        rec = self.records[r["token"]]
        from navsim.agents.reva.data.candidates.joint_selector_cache import load_array

        stored = load_array(
            rec["paths"]["scene_features"], rec["signatures"]["scene_features"]
        )
        if stored is None:
            raise ValueError("Old generator feature signature differs")
        old = np.array(stored["bev"])
        bi = self.bankids[r["token"]]
        if not np.array_equal(self.exe[bi, 0], self.arrays[key]["execution"][r["row"]]):
            raise ValueError("Bank candidate execution mismatch")
        return dict(
            row=r,
            record=rec,
            diagnostics=np.array(self.diag[bi, 0]),
            sensors=self.reader[self.ids[r["token"]]],
            old=old,
            **{k: np.array(v[r["row"]]) for k, v in self.arrays[key].items()},
        )


def collate(items):
    from navsim.agents.reva.prediction.training.tracker_motion_data import (
        sensor_collate,
    )

    return items, sensor_collate([x["sensors"] for x in items])


def main():
    import torch, torch.nn.functional as F
    from torch.utils.data import DataLoader
    from navsim.agents.reva.data.scoring.scorer_data import audit_cache
    from navsim.agents.reva.perception.training.unified_world_model import (
        load_unified,
        road_output,
    )
    from navsim.agents.reva.prediction.training.unified_motion_repair_data import (
        RepairDataset,
        collate as motion_collate,
    )
    from navsim.agents.reva.prediction.training.unified_motion_repairs import (
        load_patch,
        INPUTS,
    )
    from navsim.agents.reva.prediction.collision_risk import risk
    from navsim.agents.reva.perception.bev import query_field
    from navsim.agents.reva.perception.training.sensor_route_from_map import (
        execution_progress,
    )
    from navsim.planning.script import physical_score_correction as rules
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters

    ap = argparse.ArgumentParser()
    ap.add_argument("--scorer", type=Path, required=True)
    ap.add_argument(
        "--output", type=Path, default=EXP / "best_pair_zero_20261113/cache"
    )
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cpu-workers", type=int, default=12)
    ap.add_argument("--smoke-scenes", type=int, default=0)
    ap.add_argument(
        "--train-only", action="store_true", help="仅缓存NAVTRAIN，不读取测试特征与标签"
    )
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    lock = (a.output / ".lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cache = EXP / "local_scorer_cache_20261111"
    groups, prov = audit_cache(cache, a.smoke_scenes, train_only=a.train_only)
    if a.smoke_scenes and not a.train_only:
        with np.load(Path(str(a.scorer) + ".predictions.npz")) as exported:
            requested = [str(token) for token in exported["tokens"]]
        if len(requested) != a.smoke_scenes:
            raise ValueError("小样本评分导出数量不一致")
        rows = json.loads((cache / "index.json").read_text())
        lookup = {
            row["token"]: row
            for row in rows
            if row["source_split"] == "test" and row["pool"] == 0
        }
        groups["test"] = [lookup[token] for token in requested]
        prov["counts"] = {split: len(values) for split, values in groups.items()}

    from navsim.agents.reva.scoring.finalists.recommendation_rules import (
        fixed_rules,
        select_pair,
    )

    configs = fixed_rules()
    root, guard = {}, {}
    worldpath = EXP / "unified_world_joint15_20261109/epoch_003.ckpt"
    patchpath = EXP / "unified_motion_repairs_20261111/typed/best.ckpt"
    contract = dict(
        schema="native_clean_pair_cache_v2",
        scorer=file_hash(a.scorer),
        scorer_checkpoint=str(a.scorer.resolve()),
        scorer_precision="AMP16 world -> FP32 scorer; TEST immutable checkpoint prediction export; TRAIN fresh logits",
        pair_rules=configs,
        pair_selection_code=file_hash(
            Path(__file__).parents[2] / "agents/reva/recommendation_rules.py"
        ),
        data=prov,
        world=file_hash(worldpath),
        patch=file_hash(patchpath),
        writer=file_hash(__file__),
        repair_cache=file_hash(
            EXP / "unified_motion_repairs_20261111/cache/contract.json"
        ),
        test_risks=(
            None
            if a.train_only
            else file_hash(
                EXP / "unified_motion_repairs_20261111/typed/epoch_004.risks.npz"
            )
        ),
        checkpoint_export=(
            None
            if a.train_only
            else file_hash(Path(str(a.scorer) + ".predictions.npz"))
        ),
        root=root,
        guard=guard,
        order=["reference", "execution"],
        local_precision="AMP16 trunk -> FP32 interpolation -> FP16 center/corner-mean cache; online same cast",
        smoke=a.smoke_scenes,
        old_bev="Generator256x64x64, source scene_features signed by original dataset index; not old scorer output",
        batch_size=a.batch_size,
    )
    cp = a.output / "contract.json"
    if cp.exists() and json.load(open(cp)) != contract:
        raise ValueError("Cache contract differs")
    atomic_json(cp, contract)
    atomic_json(a.output / "index.json", groups)
    if shutil.disk_usage(a.output).free < 15 * 2**30:
        raise RuntimeError("Need15GiB free for compact local features plus reserve")
    stop = [False]
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__(0, True))
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from navsim.agents.reva.scoring.candidates.training.world_bev_scorer_native import (
        load_native_world_scorer,
    )

    scorer, state = load_native_world_scorer(a.scorer, "cuda")
    scorer.eval().requires_grad_(False)
    if state["world_sha"] != file_hash(worldpath):
        raise ValueError("Scorer/world provenance differs")
    world, _ = load_unified(worldpath, "cuda")
    world.requires_grad_(False)
    ranker, adapter, _ = load_patch(patchpath, "cuda")
    ranker.requires_grad_(False)
    adapter.requires_grad_(False)
    if not a.train_only:
        rules.prepare(
            EXP
            / "native05m_e2_rule_adaptation_expanded_20261110/epoch_002_raw/new_predictions.npz",
            EXP / "unified_world_epoch3_replay",
        )
        testS = rules.S
        if a.smoke_scenes:
            wanted = {row["token"] for row in groups["test"]}
            selected = np.array(
                [
                    i
                    for i, token in enumerate(testS["source"]["tokens"])
                    if str(token) in wanted
                ]
            )
            if len(selected) != len(wanted):
                raise ValueError("小样本场景缺少冻结物理证据")
            for section in ["source", "world"]:
                testS[section] = {
                    key: value[selected] for key, value in testS[section].items()
                }
            for key in ["baseline", "before", "comfort"]:
                testS[key] = testS[key][selected]
            testS["r"] = np.arange(len(selected))

        testid = {str(t): i for i, t in enumerate(testS["source"]["tokens"])}
        with np.load(
            EXP / "unified_motion_repairs_20261111/typed/epoch_004.risks.npz"
        ) as z:
            ix = {str(t): i for i, t in enumerate(z["tokens"])}
            testS["world"]["risks"] = z["risks"][
                [ix[str(t)] for t in testS["source"]["tokens"]]
            ]
        expected_path = Path(str(a.scorer) + ".predictions.npz")
        with np.load(expected_path) as z:
            pi = {str(t): i for i, t in enumerate(z["tokens"])}
            order = [pi[str(t)] for t in testS["source"]["tokens"]]
            if not np.array_equal(z["metrics"][order], testS["source"]["metrics"]):
                raise ValueError("Export candidate labels differ")
            expected_source = {
                k: z[k][order]
                for k in [
                    "reference_subscores",
                    "execution_subscores",
                    "reference_factor",
                    "execution_factor",
                ]
            }
        expected_choices = select_pair(
            expected_source, testS["world"], testS["comfort"], configs
        )
        dm = json.load(open(EXP / "motion_dense_execution41/manifest.json"))
        dense_test = np.load(
            EXP / "motion_dense_execution41/pose_speed.npy", mmap_mode="r"
        )
        denseid = {str(t): i for i, t in enumerate(dm["tokens"])}
    data_root = Path(
        json.load(open(EXP / "lqr_execution_evidence/contract.json"))["config"][
            "data_root"
        ]
    )
    car = get_pacifica_parameters()
    offset = torch.tensor(
        [
            [car.rear_axle_to_center, 0],
            [car.front_length, car.half_width],
            [car.front_length, -car.half_width],
            [-car.rear_length, car.half_width],
            [-car.rear_length, -car.half_width],
        ],
        device="cuda",
    )
    print(
        "PREPARE target="
        + str({k: len(v) for k, v in groups.items()})
        + " estimated pair features~6.5GiB plus mmap~6.5GiB; frozen sensor encode + exact train LQR; full preparation may take hours, training follows automatically",
        flush=True,
    )
    start = time.monotonic()
    done = 0
    processed = 0
    with (
        ProcessPoolExecutor(a.cpu_workers, mp_context=mp.get_context("spawn")) as pool,
        torch.inference_mode(),
    ):
        for split in ["train"] if a.train_only else ["test", "train"]:
            records = {
                r["token"]: r
                for r in json.load(
                    open(
                        EXP
                        / (
                            "joint_selector_dataset"
                            if split == "train"
                            else "joint_selector_navtest40_dataset"
                        )
                        / "index.json"
                    )
                )["records"]
            }
            md = RepairDataset(EXP / "unified_motion_repairs_20261111/cache", split)
            mi = {r["token"]: i for i, r in enumerate(md.rows)}
            bylog = {}
            for row in groups[split]:
                bylog.setdefault(row["log"], []).append(row)
            for li, (log, rows) in enumerate(bylog.items()):
                dest = a.output / split / (log + ".npz")
                dest.parent.mkdir(exist_ok=True)
                if dest.exists():
                    done += len(rows)
                    continue
                values = {}
                ds = Inputs(rows, split, cache, records)
                for items, sensors in DataLoader(
                    ds,
                    batch_size=a.batch_size,
                    num_workers=a.workers,
                    collate_fn=collate,
                    pin_memory=True,
                ):
                    jobs = []
                    for it in items:
                        if split == "train":
                            jobs.append(
                                pool.submit(
                                    dense_job,
                                    (
                                        it["reference"],
                                        it["execution"],
                                        str(
                                            data_root
                                            / "preprocessed/diffusiondrivev2/train_pdm_cache"
                                            / log
                                            / "unknown"
                                            / it["row"]["token"]
                                            / "metric_cache.pkl"
                                        ),
                                    ),
                                )
                            )
                        else:
                            jobs.append(None)
                    sensors = {k: v.cuda(non_blocking=True) for k, v in sensors.items()}
                    with torch.autocast("cuda", dtype=torch.float16):
                        features, _ = world.encode(sensors)
                    features = {k: v.float() for k, v in features.items()}
                    scoring_features = features
                    pred = scorer(
                        scoring_features,
                        torch.from_numpy(np.stack([x["status"] for x in items])).cuda(),
                        torch.from_numpy(
                            np.stack([x["reference"] for x in items])
                        ).cuda(),
                        torch.from_numpy(
                            np.stack([x["execution"] for x in items])
                        ).cuda(),
                        torch.from_numpy(
                            np.stack([x["diagnostics"] for x in items])
                        ).cuda(),
                        torch.from_numpy(
                            np.stack([x["execution_speed"] for x in items])
                        ).cuda(),
                        False,
                    )
                    logits = (
                        torch.stack(
                            [
                                pred["reference_sub_logits"],
                                pred["execution_sub_logits"],
                            ],
                            2,
                        )
                        .cpu()
                        .numpy()
                    )
                    for j, it in enumerate(items):
                        it["logits"] = logits[j]
                    road = road_output(world.road, features)
                    status = torch.from_numpy(
                        np.stack([x["status"] for x in items])
                    ).cuda()
                    route = world.route(features["decoded"], status)
                    samples = [md[mi[x["row"]["token"]]] for x in items]
                    mb = motion_collate(samples)
                    mb = {k: mb[k].cuda() for k in INPUTS}
                    with torch.autocast("cuda", dtype=torch.float16):
                        forecast = adapter(mb, ranker)
                    for j, it in enumerate(items):
                        token = it["row"]["token"]
                        sample = samples[j]
                        n = len(sample["history"])
                        h = sample["history"][:, -1]
                        classes = sample["actor_class"]
                        match = (
                            forecast["match_logit"][j, :n]
                            .float()
                            .sigmoid()
                            .cpu()
                            .numpy()
                        )
                        used = (
                            (classes == 0)
                            & (h[:, 12] > 0.5)
                            & np.isfinite(h[:, 6:8]).all(1)
                            & (np.linalg.norm(h[:, 6:8], axis=-1) <= 45)
                        ) | (
                            (classes > 0)
                            & (h[:, 8] >= 0.5)
                            & (sample["history_valid"].sum(-1) >= 2)
                            & (match >= 0.5)
                        )
                        modes = forecast["mode"][j, :n]
                        future = (
                            forecast["trajectory"][
                                j, torch.arange(n, device="cuda"), modes
                            ]
                            .float()
                            .cpu()
                            .numpy()
                        )
                        dense, C = (
                            jobs[j].result()
                            if split == "train"
                            else (
                                np.array(dense_test[denseid[token]]),
                                it["metrics"][:, 5].copy(),
                            )
                        )
                        if not np.array_equal(C, it["metrics"][:, 5]):
                            raise ValueError("Deterministic comfort mismatch")
                        ft = {k: v[j : j + 1] for k, v in features.items()}
                        rd = {k: v[j : j + 1] for k, v in road.items()}
                        tr = torch.from_numpy(dense[None, :, :, :3]).cuda()
                        co, si = tr[..., 2, None].cos(), tr[..., 2, None].sin()
                        points = tr[..., :2].unsqueeze(-2) + torch.stack(
                            [
                                co * offset[:, 0] - si * offset[:, 1],
                                si * offset[:, 0] + co * offset[:, 1],
                            ],
                            -1,
                        )
                        local = world.query_local(
                            ft, rd, points[..., 1:, :].reshape(1, -1, 2), chunk=4096
                        )
                        local = {
                            k: v[0].float().cpu().numpy().reshape(80, 41, 4)
                            for k, v in local.items()
                        }
                        if True:
                            gaps = np.array(
                                risk(dense, h[used], future[used], moving_yaw=True),
                                dtype=np.float32,
                            )
                            w = dict(
                                local_risk=(
                                    1
                                    / (
                                        1
                                        + np.exp(np.clip(local["road_logit"], -80, 80))
                                    )
                                ).max((1, 2)),
                                margin=local["sdf"].min((1, 2)),
                                lower=local["lower"].min((1, 2)),
                                upper=local["upper"].min((1, 2)),
                                supported=local["supported"].astype(bool).all((1, 2)),
                                risks=gaps,
                            )
                            if split == "test":
                                if not np.array_equal(
                                    it["metrics"],
                                    testS["source"]["metrics"][testid[token]],
                                ):
                                    raise ValueError("Test candidate labels differ")
                                w = {
                                    k: v[testid[token]]
                                    for k, v in testS["world"].items()
                                }
                            probs = 1 / (1 + np.exp(-np.clip(it["logits"], -80, 80)))
                            src = dict(
                                reference_subscores=probs[:, 0][None],
                                execution_subscores=probs[:, 1][None],
                                reference_factor=rules.factor(probs[:, 0])[None],
                                execution_factor=rules.factor(probs[:, 1])[None],
                            )
                            rules.S = dict(
                                source=src,
                                world={k: v[None] for k, v in w.items()},
                                r=np.arange(1),
                                comfort=C[None],
                            )
                            rules.CACHE.clear()
                            choice = select_pair(
                                src,
                                {k: v[None] for k, v in w.items()},
                                C[None],
                                configs,
                            )[0]
                            if split == "test":
                                ii = testid[token]
                                frozen = np.stack(
                                    [
                                        expected_source["reference_subscores"][ii],
                                        expected_source["execution_subscores"][ii],
                                    ],
                                    1,
                                )
                                error = float(np.max(np.abs(probs - frozen)))
                                if error > 0.01:
                                    raise ValueError(
                                        "Large fresh/export neural probability discrepancy "
                                        + token
                                        + " error="
                                        + str(error)
                                    )
                                with (a.output / "prediction_replay_audit.jsonl").open(
                                    "a"
                                ) as af:
                                    af.write(
                                        json.dumps(
                                            dict(
                                                token=token,
                                                max_probability_error=error,
                                                fresh_choice=choice.tolist(),
                                                frozen_choice=expected_choices[
                                                    ii
                                                ].tolist(),
                                                role="Frozen checkpoint prediction replay, not online parity certification",
                                            )
                                        )
                                        + "\n"
                                    )
                                choice = expected_choices[ii].copy()
                                frozen = np.clip(frozen, 1e-7, 1 - 1e-7)
                                it["logits"] = (
                                    np.log(frozen) - np.log1p(-frozen)
                                ).astype(np.float32)
                        paths = np.stack(
                            [it["reference"][choice], it["execution"][choice]], 1
                        )
                        pt = torch.from_numpy(paths[None]).cuda()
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
                            dict(world.grid, pixel=world.grid["bev_pixel"]),
                        )
                        nf = nf * nv[..., None]
                        old = torch.from_numpy(it["old"][None]).cuda().float()
                        grid = (pts / 32)[..., [1, 0]].reshape(1, -1, 1, 2)
                        of = (
                            F.grid_sample(old, grid, align_corners=False)
                            .squeeze(-1)
                            .transpose(1, 2)
                            .reshape(1, 2, 2, 8, 5, 256)
                        )
                        ov = ((pts >= -32) & (pts < 32)).all(-1)

                        def poolcorner(z):
                            return torch.stack(
                                [z[..., 0, :], z[..., 1:, :].mean(-2)], -2
                            )

                        visibility = torch.stack(
                            [
                                torch.stack(
                                    [ov[..., 0], ov[..., 1:].float().mean(-1)], -1
                                ),
                                torch.stack(
                                    [nv[..., 0], nv[..., 1:].float().mean(-1)], -1
                                ),
                            ],
                            -1,
                        )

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
                        ep = execution_progress(
                            {k: v[j : j + 1] for k, v in route.items()},
                            tr[:, choice],
                            world.grid,
                        )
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
                                for k in [
                                    "local_risk",
                                    "margin",
                                    "lower",
                                    "upper",
                                    "supported",
                                ]
                            ]
                            + [w["risks"][k, choice] for k in range(3)]
                            + [C[choice]],
                            -1,
                        )
                        finite = np.isfinite(summary)
                        summary = np.nan_to_num(summary, nan=0, posinf=50, neginf=-50)
                        numeric = np.concatenate(
                            [
                                it["logits"][choice].reshape(2, 10),
                                summary,
                                finite.astype(np.float32),
                                epnum,
                                roadseq.reshape(2, -1),
                                paths.reshape(2, -1),
                                it["execution_speed"][choice],
                                np.broadcast_to(it["status"], (2, 8)),
                            ],
                            -1,
                        ).astype(np.float32)
                        data = dict(
                            numeric=numeric,
                            old=poolcorner(of)[0].half().cpu().numpy(),
                            new=poolcorner(nf)[0].half().cpu().numpy(),
                            visible=visibility[0].half().cpu().numpy(),
                            paths=paths.astype(np.float32),
                            labels=it["metrics"][choice],
                            choices=choice.astype(np.int16),
                        )
                        if not all(np.isfinite(v).all() for v in data.values()):
                            raise ValueError("Nonfinite candidate data")
                        for k, v in data.items():
                            values.setdefault(k, []).append(v)
                    if len(values.get("numeric", [])) % 64 < len(items):
                        print(
                            f'CACHE BATCH {split} {log} {len(values.get("numeric",[]))}/{len(rows)}',
                            flush=True,
                        )
                    if stop[0]:
                        print(
                            "STOP incomplete log discarded; completed logs retained",
                            flush=True,
                        )
                        return
                tmp = dest.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez(
                        f,
                        tokens=np.array([r["token"] for r in rows]),
                        **{k: np.stack(v) for k, v in values.items()},
                    )
                os.replace(tmp, dest)
                done += len(rows)
                processed += len(rows)
                print(
                    f"FINAL CACHE {split} log{li+1}/{len(bylog)} scenes={done} elapsed={(time.monotonic()-start)/60:.1f}min new_groups/s={processed/max(.01,time.monotonic()-start):.2f}",
                    flush=True,
                )
    atomic_json(
        a.output / "complete.json",
        dict(
            complete=True,
            counts={k: len(v) for k, v in groups.items()},
            train_test_proposal_protocol="E19 logits re-evaluated; released world and typed motion frozen; original fixed branch rules; same deployment pool on both splits.",
            seconds=time.monotonic() - start,
        ),
    )


if __name__ == "__main__":
    main()
