

import os

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_key] = "1"
import argparse, copy, gc, json, math, signal, time, fcntl, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(os.environ.get("REVA_ARTIFACT_ROOT", str(ROOT.parent / "exp")))


JOINT30_TRAINER_SHA = "b650293cb670ed055d200e2e51c147cec75a59571fe8d43b688a881866fd8509"
LEGACY_TRAINER_SHA = "49b5a32a939c22017c466b1bd23414517ce87d7cc4eaa3c4f2e3c09f79a2b05a"


def extension_compatible(previous, current):

    before, after = copy.deepcopy(previous), copy.deepcopy(current)
    if int(after["args"]["epochs"]) < int(before["args"]["epochs"]):
        return False
    if before["trainer_sha"] not in (after["trainer_sha"], JOINT30_TRAINER_SHA):
        return False
    for value in (before, after):
        value["plan"].pop("epochs", None)
        value["plan"].pop("physical_forward", None)
        value["args"].pop("epochs", None)
        value["args"].pop("forward_chunk", None)
        value.pop("trainer_sha", None)
    return before == after


def already_complete(output, target_epochs):
    path = Path(output) / "complete.json"
    if not path.exists():
        return False
    if int(json.loads(path.read_text())["epochs"]) >= target_epochs:
        return True
    if not (Path(output) / "resume.ckpt").exists():
        raise ValueError(
            "Cannot extend completed run: resume.ckpt is missing; do not restart silently"
        )
    return False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--world-checkpoint",
        type=Path,
        required=True,
        help="Frozen unified_world_v1 checkpoint selected after auxiliary training finishes; no default epoch",
    )
    p.add_argument(
        "--output", type=Path, default=EXP / "REVA_diff_joint_original_recipe30"
    )
    p.add_argument(
        "--recipe",
        type=Path,
        default=EXP / "lqr_clean_refine7_2epoch_20261103/03_ep_rank005/manifest.json",
    )
    p.add_argument(
        "--sensor-root", type=Path, default=EXP / "sensor_road_mapping_labels"
    )
    p.add_argument("--bank", type=Path, default=EXP / "lqr_execution_evidence")
    p.add_argument("--boundary", type=Path, default=EXP / "lqr_boundary_labels_fp32")
    p.add_argument(
        "--temporal", type=Path, default=EXP / "lqr_ttc_progress_labels_fp32"
    )
    p.add_argument(
        "--baseline-predictions",
        type=Path,
        default=EXP
        / "world_bev_scorer_e3_recipe92216/epoch_003_ema.ckpt.predictions.npz",
    )
    p.add_argument("--bev-view", choices=["native", "matched"], default="native")
    p.add_argument("--attention-backend", choices=["sparse", "dense"], default="sparse")
    p.add_argument("--conv-dilation", type=int, choices=[1, 2], default=2)
    p.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Total target epochs, including completed epochs; may extend an existing run",
    )
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--accumulate", type=int, default=24)
    p.add_argument("--forward-chunk", type=int, default=1)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=4)
    p.add_argument("--eval-workers", type=int, default=4)
    p.add_argument("--precision", type=int, choices=[16, 32], default=32)
    p.add_argument("--device", default="cuda")
    p.add_argument("--delay-minutes", type=float, default=0)
    p.add_argument("--smoke-groups", type=int, default=0)
    p.add_argument("--plan-only", action="store_true")
    p.add_argument(
        "--train-only",
        action="store_true",
        help="仅训练NAVTRAIN，按固定轮数保存，不做测试集评测",
    )
    a = p.parse_args()
    if (
        min(a.epochs, a.batch_size, a.accumulate, a.forward_chunk, a.eval_batch_size)
        < 1
        or min(a.workers, a.eval_workers, a.smoke_groups, a.delay_minutes) < 0
    ):
        p.error("Invalid runtime dimensions")
    recipe = json.loads(a.recipe.read_text())["config"]
    recipe["cluster_contract"] = json.loads(
        (ROOT / "reva_diff/_internal/training_data.json").read_text()
    )

    recipe.update(
        effective_batch=1536,
        base_lr=2e-4,
        head_lr=2e-4,
        seed=20261028,
        EMA=0.99,
        weight_decay=5e-4,
        schedule_epochs=30,
        sampling="balanced",
        balance_power=1.0,
        weights=dict(boundary=0.0, ttc=0.0, progress=0.0),
        tuning={},
    )

    if a.batch_size * a.accumulate != recipe["effective_batch"] and not a.smoke_groups:
        p.error("Keep original effective batch1536; e.g.64x24")
    plan = dict(
        world_checkpoint=str(a.world_checkpoint),
        frozen_world=True,
        score_initial=None,
        epochs=a.epochs,
        schedule_epochs=recipe["schedule_epochs"],
        batch=a.batch_size,
        accumulate=a.accumulate,
        physical_forward=a.forward_chunk,
        precision=a.precision,
        base_lr=recipe["base_lr"],
        adapter_lr=recipe["head_lr"],
        sampling=recipe["sampling"],
        balance_power=recipe["balance_power"],
        seed=recipe["seed"],
        groups=309864,
        draws_per_epoch=103288,
        objective="original joint .5 fused + .25 reference + .25 execution; detached private risk/value",
        warmup_short_epochs=6,
        adaptation_auxiliary_losses=False,
        scenes=103288,
        test=0 if a.train_only else 12146,
        held_out_train=0,
        sampling_with_replacement=True,
        model=recipe["model"],
        tuning=recipe["tuning"],
        weights=recipe["weights"],
        EMA=recipe["EMA"],
        formula="original joint fused five-factor primary; also report independent views and50:50 blend",
        no_feature_cache=True,
        keep_top=3,
        new_labels_required=False,
        input_deviation_from_historical="frozen released world BEV with native scene adapter, not original generator BEV",
        random_branch_initialization="same random base deep-copied before joint training",
        native_queries=dict(
            pixel=0.5,
            view=a.bev_view,
            attention_backend=a.attention_backend,
            conv_dilation=a.conv_dilation,
        ),
        initialization="Random scorer initialization; no pretrained scorer weights loaded",
        baseline="Frozen1m E3 EMA predictions for reporting only; no fusion",
    )
    if a.plan_only:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    for process in Path("/proc").iterdir():
        if not process.name.isdigit() or int(process.name) == os.getpid():
            continue
        try:
            names = {
                Path(v.decode(errors="replace")).name
                for v in (process / "cmdline").read_bytes().split(b"\0")
                if v
            }
            if names & {
                "train_balanced_scorer_from_epoch2.py",
                "train_frozen_observation_scorer.py",
                "train_released_bev_scorer_scratch.py",
                "train_released_bev_scorer_natural.py",
                "pretrain_candidate_scorer.py",
            }:
                raise RuntimeError(
                    f"Another scorer trainer is active: PID {process.name}. Stop it before starting this run."
                )
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    deadline = time.monotonic() + a.delay_minutes * 60
    print(
        f"Start in {a.delay_minutes:g} minutes; no ML/GPU loaded during delay",
        flush=True,
    )
    while time.monotonic() < deadline:
        time.sleep(min(30, deadline - time.monotonic()))
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Subset
    from navsim.agents.reva.scoring.candidates.training.shared_bev_scorer import (
        JointWorldScorer as NativeWorldBEVScorer,
    )
    from navsim.agents.reva.data.scoring.world_bev_scorer_data import (
        build_datasets,
        collate,
        slice_batch,
    )
    from navsim.agents.reva.perception.training.unified_world_model import load_unified
    from navsim.agents.reva.scoring.candidates.training.shared_bev_scorer import (
        joint_training_loss as full_loss,
    )

    from navsim.agents.reva.scoring.training.lqr_cluster_sampling import (
        load_cluster_labels,
    )
    from navsim.agents.reva.data.candidates.joint_selector_cache import (
        file_hash,
        digest,
        atomic_json,
    )

    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    is_cuda = a.device.startswith("cuda")
    amp = is_cuda and a.precision == 16
    if not is_cuda:
        torch.backends.mkldnn.enabled = False
    out = a.output
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / ".training.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if shutil.disk_usage(out).free < 4 * 2**30:
        raise RuntimeError(
            "Need 4GiB free for scorer/EMA/optimizer atomic checkpoints; world is not duplicated"
        )
    log = (out / "train.log").open("a", buffering=1)

    def say(message):
        print(message, flush=True)
        log.write(str(message) + "\n")

    data, sources = build_datasets(
        EXP,
        a.bank,
        a.boundary,
        a.temporal,
        a.sensor_root,
        train_only=a.train_only,
        allow_partial=bool(a.smoke_groups),
    )
    labels, cluster = load_cluster_labels(
        EXP / "lqr_motion_clusters20",
        json.loads((a.bank / "complete.json").read_text())["id"],
        sources["train"],
    )
    bank_contract = json.loads((a.bank / "contract.json").read_text())
    if bank_contract.get("preparation") == "reva_raw_v1":
        if (not a.smoke_groups and cluster["clusters"] != 20) or cluster[
            "groups"
        ] != len(data["train"]):
            raise ValueError("新生成的聚类监督规格与训练配方不一致")
        recipe["cluster_contract"] = cluster
    if cluster != recipe["cluster_contract"]:
        raise ValueError("Balanced sampling differs from winning recipe")
    if a.smoke_groups:
        data = {
            k: Subset(v, range(min(a.smoke_groups, len(v)))) for k, v in data.items()
        }
        labels = labels[: len(data["train"])]
    runtime = {
        k: str(v.resolve()) if isinstance(v, Path) else v
        for k, v in vars(a).items()
        if k not in ("workers", "eval_workers", "delay_minutes", "plan_only")
    }
    source_files = [
        "world_bev_scorer_native.py",
        "world_bev_scorer.py",
        "sensor_road_mapping.py",
        "lqr_execution_strong_model.py",
        "lqr_joint_temporal_model.py",
        "modules/blocks.py",
        "world_bev_scorer_data.py",
        "lqr_clean_tuning.py",
        "lqr_clean_scorer.py",
        "unified_world_model.py",
        "scoring_objectives.py",
        "safety_features.py",
        "joint_selector_model.py",
        "shared_bev_scorer.py",
    ]
    baseline_file = out / "baseline_1m_predictions.npz"
    if not a.train_only and not baseline_file.exists():
        temporary = out / "baseline_1m.copying"
        shutil.copyfile(a.baseline_predictions, temporary)
        os.replace(temporary, baseline_file)
    contract = dict(
        plan=plan,
        args=runtime,
        world_sha=file_hash(a.world_checkpoint),
        joint_control_sha=file_hash(
            ROOT / "navsim/agents/reva/scoring/candidates/training/shared_bev_scorer.py"
        ),
        initial_sha=None,
        recipe_sha=file_hash(a.recipe),
        baseline_prediction_sha=None if a.train_only else file_hash(baseline_file),
        cluster=cluster,
        bank_sha=file_hash(a.bank / "contract.json"),
        boundary_sha=file_hash(a.boundary / "contract.json"),
        temporal_sha=file_hash(a.temporal / "contract.json"),
        sensor_sha=file_hash(a.sensor_root / "contract.json"),
        sources={f: file_hash(ROOT / "navsim/agents/reva" / f) for f in source_files},
        trainer_sha=file_hash(Path(__file__)),
    )
    identity = digest(contract)
    manifest = out / "manifest.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if previous["id"] != identity:
            if not extension_compatible(previous["config"], contract):
                raise ValueError(
                    "Training contract changed beyond epochs/forward-chunk/known native resume fix; use a new output directory"
                )

            say(
                f"EXTEND/RESUME target={a.epochs} forward_chunk={a.forward_chunk}; original training identity, optimizer and schedule retained"
            )
            identity = previous["id"]
            contract = previous["config"]
    else:
        atomic_json(manifest, dict(id=identity, config=contract))
    atomic_json(
        out / "training_target.json",
        dict(
            target_epochs=a.epochs,
            original_contract=identity,
            schedule_epochs=recipe["schedule_epochs"],
            trainer_sha=file_hash(Path(__file__)),
        ),
    )
    atomic_json(
        out / "runtime.json",
        dict(
            forward_chunk=a.forward_chunk,
            batch_size=a.batch_size,
            accumulate=a.accumulate,
            workers=a.workers,
            eval_batch_size=a.eval_batch_size,
            eval_workers=a.eval_workers,
            trainer_sha=file_hash(Path(__file__)),
            original_contract=identity,
        ),
    )
    if already_complete(out, a.epochs):
        say(f"SKIP already completed at least {a.epochs} epochs")
        return
    import random

    random.seed(recipe["seed"])
    torch.manual_seed(recipe["seed"])
    np.random.seed(recipe["seed"])
    if is_cuda:
        torch.cuda.manual_seed_all(recipe["seed"])
    world, saved_world = load_unified(a.world_checkpoint, a.device)
    world.eval().requires_grad_(False)
    model = NativeWorldBEVScorer(
        world.grid, recipe["model"], a.bev_view, a.attention_backend, a.conv_dilation
    )
    audit = dict(
        initialization="random", transferred_parameters=0, scorer_checkpoint=None
    )
    model.to(a.device)
    assert all(not p.requires_grad for p in world.parameters())
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    head_prefix = (
        "adapter.",
        "scorer.boundary.",
        "scorer.base.future_",
        "scorer.temporal_head.",
    )
    core = [v for k, v in model.named_parameters() if not k.startswith(head_prefix)]
    heads = [v for k, v in model.named_parameters() if k.startswith(head_prefix)]
    optimizer = torch.optim.AdamW(
        [
            dict(params=core, lr=recipe["base_lr"]),
            dict(params=heads, lr=recipe["head_lr"]),
        ],
        weight_decay=recipe["weight_decay"],
    )
    pool_size = len(data["train"])
    n = min(103288, pool_size) if a.smoke_groups else 103288
    if not a.smoke_groups and pool_size != 309864:
        raise ValueError("Expected the complete309864 candidate-group pool")
    batches = math.ceil(n / a.batch_size)
    per_epoch = math.ceil(batches / a.accumulate)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (
            (step + 1) / max(1, 6 * per_epoch)
            if step < 6 * per_epoch
            else 0.1
            + 0.9
            * 0.5
            * (
                1
                + math.cos(
                    math.pi * min(1.0, (step - 6 * per_epoch) / max(1, 24 * per_epoch))
                )
            )
        ),
    )
    scaler = torch.cuda.amp.GradScaler(
        enabled=amp, init_scale=256.0, growth_interval=1000000000
    )
    epoch = position = updates = 0
    top = []
    stopped = [False]

    def stop(*_):
        stopped[0] = True
        say("STOP requested: save at the next optimizer boundary; no next epoch")

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    def save(path, value):
        tmp = Path(str(path) + ".tmp")
        with tmp.open("wb") as handle:
            torch.save(value, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)

    def snapshot():
        save(
            out / "resume.ckpt",
            dict(
                id=identity,
                model=model.state_dict(),
                ema=ema.state_dict(),
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                scaler=scaler.state_dict(),
                epoch=epoch,
                position=position,
                updates=updates,
                top=top,
                target_epochs=a.epochs,
                python_rng=random.getstate(),
                numpy_rng=np.random.get_state(),
                rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if is_cuda else None,
            ),
        )

    if (out / "resume.ckpt").exists():
        state = torch.load(out / "resume.ckpt", map_location="cpu")
        if state["id"] != identity:
            raise ValueError("Resume provenance differs")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        epoch, position, updates, top = [
            state[k] for k in ("epoch", "position", "updates", "top")
        ]
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["rng"])
        if is_cuda:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        del state
        say(
            f"RESUME epoch={epoch+1} next_batch={position} target_epochs={a.epochs} optimizer_updates={updates}"
        )
        if epoch < a.epochs:
            (out / "complete.json").unlink(missing_ok=True)

    def loader(split, indices=None, batch_size=None, workers=None):
        workers = a.workers if workers is None else workers
        options = dict(
            batch_size=batch_size or a.batch_size,
            num_workers=workers,
            pin_memory=is_cuda,
            sampler=indices,
            shuffle=False,
            collate_fn=collate,
            generator=torch.Generator().manual_seed(recipe["seed"]),
        )
        if workers:
            options.update(multiprocessing_context="spawn", prefetch_factor=1)
        return DataLoader(data[split], **options)

    def features(batch):
        with (
            torch.no_grad(),
            torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp),
        ):
            f, _ = world.encode(batch["sensors"])
        return {k: f[k].detach().float() for k in ("fusion", "decoded")}

    def predict(network, f, batch, auxiliary=True):
        return network(
            f,
            batch["status"],
            batch["reference"],
            batch["execution"],
            batch["diagnostics"],
            batch["execution_speed"],
            auxiliary,
        )

    if not a.train_only:
        baseline = np.load(baseline_file)
        old_tokens = [str(t) for t in baseline["tokens"]]
        old_lookup = {t: i for i, t in enumerate(old_tokens)}

    def metrics(q, m):
        choice = q.argmax(1)
        selected = m[np.arange(len(m)), choice]
        return dict(
            PDMS=float(selected[:, 0].astype(float).mean() * 100),
            zero=int((selected[:, 0] <= 1e-7).sum()),
            NC_zero=int((selected[:, 1] <= 1e-7).sum()),
            DAC_zero=int((selected[:, 2] <= 1e-7).sum()),
            TTC_fail=int((selected[:, 4] < 1 - 1e-7).sum()),
            EP_mean=float(selected[:, 3].mean()),
            TTC_mean=float(selected[:, 4].mean()),
            C_mean=float(selected[:, 5].mean()),
        )

    def evaluate():
        model.eval()
        ema.eval()
        parts = {"raw": [], "ema": []}
        tokens = []
        truths = []
        start = time.monotonic()
        for host in loader(
            "test", batch_size=a.eval_batch_size, workers=a.eval_workers
        ):

            for first in range(0, len(host["token"]), a.forward_chunk):
                batch = slice_batch(host, first, first + a.forward_chunk, a.device)
                f = features(batch)
                with torch.no_grad():
                    for name, network in [("raw", model), ("ema", ema)]:
                        pred = predict(network, f, batch, False)
                        parts[name].append(
                            {
                                k: pred[k].cpu().numpy()
                                for k in (
                                    "reference_factor",
                                    "execution_factor",
                                    "blend_factor",
                                    "factor",
                                )
                            }
                            | dict(
                                reference_subscores=pred["reference_sub_logits"]
                                .sigmoid()
                                .cpu()
                                .numpy(),
                                execution_subscores=pred["execution_sub_logits"]
                                .sigmoid()
                                .cpu()
                                .numpy(),
                            )
                        )
                tokens.extend(batch["token"])
                truths.append(batch["metrics"].cpu().numpy())
                del batch, f, pred
            if len(tokens) % 128 < a.eval_batch_size or len(tokens) == len(
                data["test"]
            ):
                say(
                    f'WORLD TEST {len(tokens)}/{len(data["test"])} groups/s={len(tokens)/max(.01,time.monotonic()-start):.1f}'
                )
            if stopped[0]:
                raise InterruptedError(
                    "Stopped during validation; resume repeats validation from saved epoch boundary"
                )
        m = np.concatenate(truths)
        ids = [old_lookup[t] for t in tokens]
        if not np.array_equal(m, baseline["metrics"][ids]):
            raise ValueError("Old/new candidate metrics do not align")
        old = baseline["blend_factor"][ids]
        reports = {}
        arrays = {}
        for name in parts:
            values = {
                k: np.concatenate([v[k] for v in parts[name]]) for k in parts[name][0]
            }
            values.update(tokens=np.asarray(tokens), metrics=m)
            arrays[name] = values
            reports[name] = dict(
                policies={
                    k: metrics(values[k], m)
                    for k in (
                        "reference_factor",
                        "execution_factor",
                        "blend_factor",
                        "factor",
                    )
                },
                subscore_MAE={
                    view: np.abs(values[view + "_subscores"] - m[..., 1:])
                    .mean((0, 1))
                    .astype(float)
                    .tolist()
                    for view in ("reference", "execution")
                },
                baseline_1m=metrics(old, m),
                oracle_PDMS=float(m[..., 0].max(1).astype(float).mean() * 100),
                paired_vs_1m=dict(
                    changed=int(
                        (values["blend_factor"].argmax(1) != old.argmax(1)).sum()
                    ),
                    rescued=int(
                        (
                            (m[np.arange(len(m)), old.argmax(1), 0] == 0)
                            & (
                                m[
                                    np.arange(len(m)),
                                    values["blend_factor"].argmax(1),
                                    0,
                                ]
                                > 0
                            )
                        ).sum()
                    ),
                    introduced=int(
                        (
                            (m[np.arange(len(m)), old.argmax(1), 0] > 0)
                            & (
                                m[
                                    np.arange(len(m)),
                                    values["blend_factor"].argmax(1),
                                    0,
                                ]
                                == 0
                            )
                        ).sum()
                    ),
                ),
            )
        return reports, arrays

    say(
        "WORLD SCORER "
        + json.dumps(
            dict(
                plan=plan,
                transfer=audit,
                trainable_parameters=sum(p.numel() for p in model.parameters()),
                frozen_parameters=sum(p.numel() for p in world.parameters()),
                group_draws=n,
                test=len(data.get("test", [])),
            )
        )
    )
    del saved_world
    if not (out / "resume.ckpt").exists():
        snapshot()
    diagnostic_prefix = ("scorer.risk_heads.", "scorer.value_head.")
    primary_params = [
        v for k, v in model.named_parameters() if not k.startswith(diagnostic_prefix)
    ]
    diagnostic_params = [
        v for k, v in model.named_parameters() if k.startswith(diagnostic_prefix)
    ]
    params = list(model.parameters())
    while epoch < a.epochs:
        from navsim.agents.reva.scoring.candidates.training.shared_bev_scorer import (
            short_balanced_order,
        )

        order = short_balanced_order(labels, recipe["seed"], epoch, n)
        if len(order) != n:
            raise ValueError("Sampler length differs")
        atomic_json(
            out / f"sampling_{epoch+1:03d}.json",
            dict(
                draws=n,
                unique_groups=len(np.unique(order)),
                unique_scenes=len(np.unique(order // 3)),
                with_replacement=True,
                cluster_counts={
                    str(int(k)): int((labels[order] == k).sum())
                    for k in np.unique(labels)
                },
            ),
        )
        model.train()
        optimizer.zero_grad(set_to_none=True)
        started = time.monotonic()
        initial_position = position
        running = {}
        running_count = 0
        loader_iterator = iter(loader("train", order[position * a.batch_size :]))
        for host in loader_iterator:
            count = len(host["token"])
            window_start = (position // a.accumulate) * a.accumulate * a.batch_size
            denominator = min(a.accumulate * a.batch_size, n - window_start)
            for first in range(0, count, a.forward_chunk):
                batch = slice_batch(
                    host, first, min(count, first + a.forward_chunk), a.device
                )
                f = features(batch)
                with torch.autocast(
                    device_type="cuda", dtype=torch.float16, enabled=amp
                ):
                    pred = predict(model, f, batch)
                loss = full_loss(
                    pred,
                    batch["metrics"],
                    batch["margin"],
                    batch["offroad"],
                    batch["first"],
                    batch["ttc_progress_targets"],
                    epoch + position / batches,
                    recipe["weights"],
                    recipe["tuning"],
                )
                if not torch.isfinite(loss["total"]):
                    raise FloatingPointError("Nonfinite loss; no update committed")
                chunk_count = len(batch["token"])
                scaler.scale(loss["total"] * chunk_count / denominator).backward()
                for k in (
                    "sub",
                    "risk",
                    "value",
                    "rank",
                    "safety",
                    "total",
                    "original_loss",
                    "score_loss",
                    "NC",
                    "DAC",
                    "EP",
                    "TTC",
                    "C",
                    "safety_rank",
                    "safe_EP_rank",
                    "boundary_loss",
                    "ttc_loss",
                    "progress_loss",
                ):
                    if k in loss:
                        running[k] = (
                            running.get(k, 0.0) + float(loss[k].detach()) * chunk_count
                        )
                running_count += chunk_count
                del batch, f, pred, loss
            position += 1
            boundary = position % a.accumulate == 0 or position == batches
            if boundary:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    primary_params, 1.0, error_if_nonfinite=not amp
                )
                torch.nn.utils.clip_grad_norm_(
                    diagnostic_params, 1.0, error_if_nonfinite=not amp
                )
                before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scaler.get_scale() >= before:
                    scheduler.step()
                    updates += 1
                    with torch.no_grad():
                        current = model.state_dict()
                        for k, v in ema.state_dict().items():
                            if v.is_floating_point():
                                v.mul_(recipe["EMA"]).add_(
                                    current[k], alpha=1 - recipe["EMA"]
                                )
                            else:
                                v.copy_(current[k])
                if updates % 50 == 0 or stopped[0]:
                    snapshot()
            if position % 25 == 0 or position == batches:
                say(
                    f"WORLD epoch{epoch+1}/{a.epochs} batch{position}/{batches} groups/s={(position-initial_position)*a.batch_size/max(.01,time.monotonic()-started):.1f} "
                    + json.dumps(
                        dict(
                            losses={k: v / running_count for k, v in running.items()},
                            lrs=[g["lr"] for g in optimizer.param_groups],
                            optimizer_updates=updates,
                            amp_scale=scaler.get_scale(),
                            peak_gpu_GiB=(
                                torch.cuda.max_memory_allocated() / 2**30
                                if is_cuda
                                else 0.0
                            ),
                        )
                    )
                )
                running = {}
                running_count = 0
            if stopped[0] and boundary:
                snapshot()
                return
        del loader_iterator
        host = None
        gc.collect()
        snapshot()
        if a.train_only:
            for name, network in [("raw", model), ("ema", ema)]:
                save(
                    out / f"epoch_{epoch+1:03d}_{name}.ckpt",
                    dict(
                        schema="joint_world_original_recipe_control_v1",
                        model=network.state_dict(),
                        scorer_config=recipe["model"],
                        grid=world.grid,
                        native_options=model.native_options,
                        world_checkpoint=str(a.world_checkpoint.resolve()),
                        world_sha=contract["world_sha"],
                        id=identity,
                        epoch=epoch + 1,
                        kind=name,
                        summary={"monitoring": "none"},
                    ),
                )
            atomic_json(
                out / f"epoch_{epoch+1:03d}.json",
                dict(
                    epoch=epoch + 1,
                    monitoring="none",
                    checkpoint_selection="fixed_epoch",
                ),
            )
            say(f"SAVED epoch={epoch+1} monitoring=none; no NAVTEST read/evaluation")
            epoch += 1
            position = 0
            snapshot()
            if stopped[0]:
                return
            continue
        reports, arrays = evaluate()
        atomic_json(
            out / f"epoch_{epoch+1:03d}.json",
            dict(
                epoch=epoch + 1,
                reports=reports,
                note="Public test development; native standalone predictions, no old/new score fusion",
            ),
        )
        for name, network in [("raw", model), ("ema", ema)]:
            score = reports[name]["policies"]["factor"]["PDMS"]
            filename = f"epoch_{epoch+1:03d}_{name}.ckpt"
            save(
                out / filename,
                dict(
                    schema="joint_world_original_recipe_control_v1",
                    model=network.state_dict(),
                    scorer_config=recipe["model"],
                    grid=world.grid,
                    native_options=model.native_options,
                    world_checkpoint=str(a.world_checkpoint.resolve()),
                    world_sha=contract["world_sha"],
                    id=identity,
                    epoch=epoch + 1,
                    kind=name,
                    summary=reports[name],
                ),
            )
            tmp = out / "prediction.tmp.npz"
            np.savez_compressed(tmp, **arrays[name])
            os.replace(tmp, out / (filename + ".predictions.npz"))
            top.append(dict(file=filename, score=score, epoch=epoch + 1, kind=name))
            with (out / "results.txt").open("a") as handle:
                handle.write(
                    json.dumps(dict(epoch=epoch + 1, kind=name, report=reports[name]))
                    + "\n"
                )
            say(
                "WORLD RESULT "
                + str(epoch + 1)
                + " "
                + name
                + " "
                + json.dumps(reports[name])
            )
        top.sort(key=lambda x: -x["score"])
        retained = top[:3]

        top = retained
        atomic_json(out / "top3.json", top)
        epoch += 1
        position = 0
        snapshot()
        del reports, arrays
        gc.collect()
        if stopped[0]:
            return
    atomic_json(out / "complete.json", dict(id=identity, epochs=epoch, top3=top))


if __name__ == "__main__":
    try:
        main()
    except InterruptedError as error:
        print(str(error), flush=True)
