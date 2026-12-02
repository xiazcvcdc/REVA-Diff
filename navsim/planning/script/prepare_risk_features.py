

import os

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
import json, argparse, time, signal, hashlib, shutil, fcntl
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
from navsim.agents.reva.data.scoring.scorer_data import (
    EXP,
    ROOT,
    file_hash,
    atomic_json,
)


from navsim.planning.script.prepare_comparison_features import Inputs, dense_job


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
    ap.add_argument("--pair-cache", type=Path, required=True)
    ap.add_argument(
        "--output", type=Path, default=EXP / "zero_tail_candidates_20261114/cache"
    )
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--cpu-workers", type=int, default=32)
    ap.add_argument("--smoke-scenes", type=int, default=0)
    ap.add_argument("--max-actors", type=int, default=16)
    ap.add_argument(
        "--train-only", action="store_true", help="仅缓存NAVTRAIN，不读取测试特征与标签"
    )
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    lock = (a.output / ".lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cache = EXP / "local_scorer_cache_20261111"
    groups, prov = audit_cache(cache, a.smoke_scenes, train_only=a.train_only)
    if a.smoke_scenes:
        pair_groups = json.loads((a.pair_cache / "index.json").read_text())
        if any(len(pair_groups[split]) != a.smoke_scenes for split in groups):
            raise ValueError("小样本候选对与风险缓存规模不一致")
        groups = pair_groups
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
        schema="zero_tail_v1",
        scorer=file_hash(a.scorer),
        scorer_checkpoint=str(a.scorer.resolve()),
        scorer_precision="AMP16 world -> FP32 scorer; TEST frozen endpoint predictions",
        capacity=8,
        mining_code=file_hash(
            ROOT / "navsim/agents/reva/scoring/risk/zero_tail_mining.py"
        ),
        projection_seed=20261113,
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
        pair_rules=configs,
        pair_cache=file_hash(a.pair_cache / "contract.json"),
        root=root,
        guard=guard,
        order=["reference_best", "execution_best", "six_stratified_tail_slots"],
        local_precision="AMP16 trunk -> FP32 interpolation -> FP16 center/corner-mean cache; online same cast",
        smoke=a.smoke_scenes,
        old_bev="Generator256x64x64, source scene_features signed by original dataset index; not old scorer output",
        batch_size=a.batch_size,
    )
    cp = a.output / "contract.json"
    if cp.exists() and json.load(open(cp)) != contract:
        old_contract = json.load(open(cp))
        compatible = dict(old_contract)
        compatible["writer"] = contract["writer"]
        if (
            old_contract.get("writer")
            != "89c05abb4f945d8d23a8950915a123918f7bf3727b11eb0223599d29d2fc50de"
            or compatible != contract
        ):
            raise ValueError(
                "Cache contract differs beyond explicit fixed-recommendation patch"
            )
        backup = a.output / "contract_before_fixed_recommendations.json"
        if not backup.exists():
            atomic_json(backup, old_contract)
        atomic_json(
            a.output / "fixed_recommendations_patch.json",
            dict(
                old_writer=old_contract["writer"],
                new_writer=contract["writer"],
                reason="Previously completed logs all had identity agreement; retain them. New logs use frozen original IDs and audit regenerated disagreement. No change to sensor models, mining, projections or labels.",
            ),
        )
    atomic_json(cp, contract)
    atomic_json(a.output / "index.json", groups)
    estimated = sum(len(v) for v in groups.values()) * (
        8 * 2 * 8 * 2 * 128 * 2 + 8 * 262 * 4 + 4096
    )
    existing = sum(f.stat().st_size for f in a.output.glob("*/*.npz"))
    if shutil.disk_usage(a.output).free < max(0, estimated - existing) + 8 * 2**30:
        raise RuntimeError("Require remaining compact cache bytes plus8GiB reserve")
    stop = [False]
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__(0, True))
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from navsim.agents.reva.scoring.candidates.training.world_bev_scorer_native import (
        load_native_world_scorer,
    )

    scorer, scorer_state = load_native_world_scorer(a.scorer, "cuda")
    scorer.requires_grad_(False).eval()
    if scorer_state["world_sha"] != file_hash(worldpath):
        raise ValueError("Frozen world differs")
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
        testid = {str(t): i for i, t in enumerate(testS["source"]["tokens"])}
        with np.load(
            EXP / "unified_motion_repairs_20261111/typed/epoch_004.risks.npz"
        ) as z:
            ix = {str(t): i for i, t in enumerate(z["tokens"])}
            testS["world"]["risks"] = z["risks"][
                [ix[str(t)] for t in testS["source"]["tokens"]]
            ]
        pairtest, ptokens, _ = load_mapped(a.pair_cache, "test")
        testchoices = {
            str(t): pairtest["choices"][i].numpy() for i, t in enumerate(ptokens)
        }
        dm = json.load(open(EXP / "motion_dense_execution41/manifest.json"))
        dense_test = np.load(
            EXP / "motion_dense_execution41/pose_speed.npy", mmap_mode="r"
        )
        denseid = {str(t): i for i, t in enumerate(dm["tokens"])}
    pair_index = json.load(open(a.pair_cache / "index.json"))
    from navsim.agents.reva.data.scoring.diverse_cache_mmap import load_mapped

    pairtrain, traintokens, _ = load_mapped(a.pair_cache, "train")
    trainchoices = {
        str(t): pairtrain["choices"][i].numpy() for i, t in enumerate(traintokens)
    }
    train_index = {str(t): i for i, t in enumerate(traintokens)}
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
        + " tail mining all80 with frozen sensor encode + exact train LQR; offline preparation only, no training launched",
        flush=True,
    )

    rng = np.random.RandomState(20261113)
    projection = {
        k: torch.from_numpy(
            rng.choice([-1.0, 1.0], (ch, 64)).astype(np.float32) / 8
        ).cuda()
        for k, ch in [("old", 256), ("new", 192)]
    }
    projection_path = a.output / "projections.npz"
    if projection_path.exists():
        with np.load(projection_path) as z:
            if any(
                not np.array_equal(z[k], v.cpu().numpy()) for k, v in projection.items()
            ):
                raise ValueError("Frozen projection matrices differ")
    else:
        np.savez(projection_path, **{k: v.cpu().numpy() for k, v in projection.items()})
    print(
        f"TAIL cache uncompressed estimate {estimated/2**30:.1f}GiB; CPU LQR workers={a.cpu_workers}, sensor workers={a.workers}; fixed64-channel projection per BEV",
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
            pending = []
            for log, rr in bylog.items():
                dest = a.output / split / (log + ".npz")
                dest.parent.mkdir(exist_ok=True)
                if dest.exists():
                    with np.load(dest) as zz:
                        if list(zz["tokens"]) != [r["token"] for r in rr]:
                            raise ValueError("Resume token identity differs")
                    done += len(rr)
                else:
                    pending.append((log, rr))
            ds = Inputs([r for log, rr in pending for r in rr], split, cache, records)
            batches = []
            offset_index = 0
            for log, rr in pending:
                for lo in range(0, len(rr), a.batch_size):
                    batches.append(
                        list(
                            range(
                                offset_index + lo,
                                offset_index + min(lo + a.batch_size, len(rr)),
                            )
                        )
                    )
                offset_index += len(rr)
            loader = DataLoader(
                ds,
                batch_sampler=batches,
                num_workers=a.workers,
                collate_fn=collate,
                pin_memory=True,
                persistent_workers=bool(a.workers),
            )
            prepared = iter(loader)
            for li, (log, rows) in enumerate(pending):
                dest = a.output / split / (log + ".npz")
                values = {}
                for batch_index in range(
                    (len(rows) + a.batch_size - 1) // a.batch_size
                ):
                    items, sensors = next(prepared)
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
                        if split == "train":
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
                        else:
                            ii = testid[token]
                            w = {k: v[ii] for k, v in testS["world"].items()}
                            choice = np.array(testchoices[token])

                        if split == "train":
                            frozen = trainchoices[token]
                            original_labels = pairtrain["labels"][
                                train_index[token]
                            ].numpy()
                            if not np.array_equal(
                                it["metrics"][frozen], original_labels
                            ):
                                raise ValueError(
                                    "Frozen recommendation label/identity mismatch "
                                    + token
                                )
                            if not np.array_equal(choice, frozen):
                                cached_numeric = pairtrain["numeric"][
                                    train_index[token]
                                ].numpy()
                                fresh = np.stack(
                                    [
                                        w["local_risk"][frozen],
                                        w["risks"][0, frozen],
                                        w["risks"][1, frozen],
                                    ],
                                    -1,
                                )
                                audit = dict(
                                    token=token,
                                    log=log,
                                    regenerated=choice.tolist(),
                                    frozen=frozen.tolist(),
                                    fresh_road_nc_ttc=fresh.tolist(),
                                    cached_road_nc_ttc=cached_numeric[
                                        :, [10, 15, 16]
                                    ].tolist(),
                                )
                                with (
                                    a.output / "recommendation_disagreements.txt"
                                ).open("a") as af:
                                    af.write(json.dumps(audit) + "\n")
                                print(
                                    "PIN ORIGINAL recommendation; disagreement audited",
                                    token,
                                    choice.tolist(),
                                    frozen.tolist(),
                                    flush=True,
                                )
                            choice = frozen.copy()
                        if split == "test":
                            ii = {str(t): i for i, t in enumerate(ptokens)}[token]
                            it["logits"][choice] = (
                                pairtest["numeric"][ii, :, :10].numpy().reshape(2, 2, 5)
                            )
                            if not np.array_equal(
                                it["metrics"][choice], pairtest["labels"][ii].numpy()
                            ):
                                raise ValueError("Test endpoint identity differs")
                        final_choices = choice.copy()
                        from navsim.agents.reva.scoring.risk.zero_tail_mining import (
                            mine,
                        )

                        choice, origin, hard_masks, evidence_known, physical_bad = mine(
                            it["logits"],
                            it["metrics"],
                            w,
                            final_choices,
                            split,
                            token,
                            8,
                        )
                        query_ids = np.maximum(choice, 0)
                        K = len(choice)
                        paths = np.stack(
                            [it["reference"][query_ids], it["execution"][query_ids]], 1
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
                            .reshape(1, K, 2, 8, 5, 256)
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
                                    local[k][query_ids].min(-1)
                                    if k != "road_logit"
                                    else local[k][query_ids].max(-1)
                                )
                                for k in ["sdf", "lower", "upper", "road_logit"]
                            ],
                            -1,
                        )
                        ep = execution_progress(
                            {k: v[j : j + 1] for k, v in route.items()},
                            tr[:, query_ids],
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
                                w[k][query_ids]
                                for k in [
                                    "local_risk",
                                    "margin",
                                    "lower",
                                    "upper",
                                    "supported",
                                ]
                            ]
                            + [w["risks"][k, query_ids] for k in range(3)]
                            + [C[query_ids]],
                            -1,
                        )
                        finite = np.isfinite(summary)
                        summary = np.nan_to_num(summary, nan=0, posinf=50, neginf=-50)
                        numeric = np.concatenate(
                            [
                                it["logits"][query_ids].reshape(K, 10),
                                summary,
                                finite.astype(np.float32),
                                epnum,
                                roadseq.reshape(K, -1),
                                paths.reshape(K, -1),
                                it["execution_speed"][query_ids],
                                np.broadcast_to(it["status"], (K, 8)),
                            ],
                            -1,
                        ).astype(np.float32)
                        data = dict(
                            numeric=numeric,
                            old=(poolcorner(of)[0] @ projection["old"])
                            .half()
                            .cpu()
                            .numpy(),
                            new=(poolcorner(nf)[0] @ projection["new"])
                            .half()
                            .cpu()
                            .numpy(),
                            visible=visibility[0].half().cpu().numpy(),
                            paths=paths.astype(np.float32),
                            labels=it["metrics"][query_ids],
                            choices=choice.astype(np.int16),
                            final_choices=final_choices.astype(np.int16),
                        )
                        data.update(
                            origin=origin,
                            hard_masks=hard_masks,
                            evidence_known=evidence_known,
                            physical_bad=physical_bad,
                            all_labels=it["metrics"],
                            all_logits=it["logits"],
                            all_risks=np.nan_to_num(
                                w["risks"], nan=0, posinf=50, neginf=-50
                            ),
                            all_risks_finite=np.isfinite(w["risks"]),
                            all_local_risk=w["local_risk"],
                            all_road_supported=w["supported"],
                            all_road_lower=w["lower"],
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
                    np.savez_compressed(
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
            del prepared, loader, ds
    atomic_json(
        a.output / "complete.json",
        dict(
            complete=True,
            counts={k: len(v) for k, v in groups.items()},
            protocol="TRAIN all80 joint errors, keep original2 + up to6 hard; TEST original2 only no GT mining. Explicit origin,valid choices, all80 labels/logits/mining masks.",
            seconds=time.monotonic() - start,
        ),
    )


if __name__ == "__main__":
    main()
