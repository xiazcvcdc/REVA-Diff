"""冻结第一阶段，按原配方训练第二阶段策略。"""

import fcntl

import argparse
import copy
import csv
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
import math
import os
import random
import signal
from pathlib import Path
import time
from training.runner import settings


def arguments():
    from navsim.agents.reva.generation.training.refinement_data import (
        ROOT,
        DEFAULT_CACHE,
    )

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cache",
        type=Path,
        default=DEFAULT_CACHE,
        help="Use manifest split/index only; no mined targets used in RL",
    )
    p.add_argument(
        "--output", type=Path, default=ROOT.parent / "exp/g2_progressive_rl_random2000"
    )
    p.add_argument(
        "--profile",
        action="store_true",
        help="Synchronized module timing; disable for throughput measurement",
    )
    p.add_argument(
        "--score-backend", choices=["original", "cached", "table"], default="table"
    )
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--groups", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--workers", type=int, default=2, help="Feature loader workers")
    p.add_argument("--score-workers", type=int, default=8)
    p.add_argument("--ppo-updates", type=int, default=2)
    p.add_argument("--precision", choices=["16", "32"], default="16")
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--validate-every", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--structured-sigma", type=float, default=0.06)
    p.add_argument("--independent-sigma", type=float, default=0.002)
    p.add_argument("--clip-ratio", type=float, default=0.15)
    p.add_argument("--max-kl", type=float, default=0.03)
    p.add_argument("--initial-kl-weight", type=float, default=0.0001)
    p.add_argument("--keep-weight", type=float, default=0.1)
    p.add_argument("--expert-weight", type=float, default=0.02)
    p.add_argument(
        "--stop-after-batches",
        type=int,
        help="Stop cleanly after this batch within an epoch, saving resumable progress",
    )
    p.add_argument(
        "--checkpoint-every",
        type=int,
        default=250,
        help="Save intra-epoch last_update.ckpt every N batches; 0 disables",
    )
    p.add_argument(
        "--save-rollout-every",
        type=int,
        default=500,
        help="Save first-scene rollout diagnostic NPZ every N batches; 0 disables",
    )
    p.add_argument(
        "--stop-after-epoch",
        type=int,
        default=5,
        help="Stop without changing original20-epoch LR schedule",
    )
    p.add_argument(
        "--probe-scenes",
        type=int,
        default=64,
        help="Fixed disjoint navtrain monitor scenes, not used for gradient updates",
    )
    p.add_argument("--train-limit", type=int)
    p.add_argument("--validation-limit", type=int)
    p.add_argument("--max-batches", type=int)
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument("--skip-initial-validation", action="store_true")
    p.add_argument("--resume", type=Path)
    p.add_argument(
        "--import-checkpoint",
        type=Path,
        help="One-time migration from the previous hard-dev run; preserve optimizer/EMA/RNG",
    )
    p.add_argument(
        "--prepare-only",
        action="store_true",
        help="Prepare and verify the migrated checkpoint without CUDA or training",
    )
    p.add_argument("--validation-scenes", type=int, default=2000)
    p.add_argument("--validation-seed", type=int, default=20261023)
    p.add_argument(
        "--data-root",
        type=Path,
        default=Path(settings()["data_root"]),
        help="Current dataset mount; original cache manifest is never rewritten",
    )
    p.add_argument(
        "--train-only", action="store_true", help="关闭监控与验证，使用全部训练场景"
    )
    return p.parse_args()


class OnlineRLDataset:
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        from navsim.planning.training.dataset import load_feature_target_from_pickle

        item = self.items[index]
        features = load_feature_target_from_pickle(Path(item["feature_path"]))
        target = load_feature_target_from_pickle(Path(item["expert_path"]))
        return features, target["trajectory"], item


def collate_rl(batch):
    from torch.utils.data._utils.collate import default_collate

    return (
        default_collate([b[0] for b in batch]),
        default_collate([b[1] for b in batch]),
        [b[2] for b in batch],
    )


_SCORER = None
_THREAD_LIMIT = None


def initialize_score_worker():
    global _SCORER, _THREAD_LIMIT
    import torch
    from threadpoolctl import threadpool_limits
    from navsim.evaluate.generator_scoring import ExactFastScorer as Stage2PDM

    torch.set_num_threads(1)
    _THREAD_LIMIT = threadpool_limits(limits=1)
    from navsim.evaluate.generator_scoring_profile import ProfiledScorer

    backend = os.environ.get("REVA_G2_BACKEND", "table")
    _SCORER = (
        Stage2PDM(128)
        if backend == "original"
        else ProfiledScorer(
            table=backend == "table", profile=os.environ.get("REVA_G2_PROFILE") == "1"
        )
    )
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def score_task(path, trajectories):
    global _SCORER
    if _SCORER is None:
        initialize_score_worker()
    values = _SCORER.score(path, trajectories)
    return values, getattr(_SCORER, "last_timing", {})


@contextmanager
def use_ema(agent, ema):
    original = {k: v.detach().clone() for k, v in agent.g2.state_dict().items()}
    try:
        agent.g2.load_state_dict(ema.shadow, strict=True)
        yield
    finally:
        agent.g2.load_state_dict(original, strict=True)


def atomic_checkpoint(path, payload):
    import torch

    path = Path(path)
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    os.replace(temp, path)


def main():
    for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
        os.environ[key] = "1"
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    args = arguments()
    os.environ["REVA_G2_BACKEND"] = args.score_backend
    os.environ["REVA_G2_PROFILE"] = "1" if args.profile else "0"
    stop_requested = [False]

    def request_stop(*_):
        stop_requested[0] = True
        print(
            "STOP requested: finish current on-policy batch and save all resume states",
            flush=True,
        )

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, RandomSampler, BatchSampler
    from navsim.agents.reva.generation.training.refinement_data import ROOT, seed_for
    from navsim.agents.reva.generation.training.ema import (
        ModelEMA,
    )
    from navsim.agents.reva.generation.training.refinement_targets import (
        safe,
        nearest_anchor,
    )
    from navsim.agents.reva.generation.training.stage2_progressive_rl import (
        ProgressiveRLAgent,
        ProgressiveRLConfig,
        build_advantages,
    )
    from navsim.evaluate.generator_policy_validation import validate_progressive
    from navsim.evaluate.generator_scoring import ExactFastScorer as Stage2PDM
    from navsim.evaluate.diagnostic_reporting import write_json, sha256_file

    args.output, args.cache = args.output.resolve(), args.cache.resolve()
    os.chdir(ROOT)
    manifest = json.loads((args.cache / "manifest.json").read_text())
    package = Path(__file__).resolve().parents[3]
    from reva_diff.checkpoints import component_path

    manifest.update(
        g1_checkpoint=str(component_path("g2_context_encoder")),
        backbone=str(component_path("backbone")),
        anchors=str(package / "assets/anchors.npy"),
    )
    from navsim.planning.script.generator_policy_training import (
        relocate_manifest,
    )

    args.data_root = args.data_root.resolve()
    manifest = relocate_manifest(manifest, args.data_root)
    os.environ.setdefault("NUPLAN_MAPS_ROOT", str(Path(manifest["data_root"]) / "maps"))
    os.environ.setdefault("OPENSCENE_DATA_ROOT", manifest["data_root"])
    for value in [args.epochs, args.batch_size, args.ppo_updates, args.validate_every]:
        if value < 1:
            raise ValueError(
                "Positive epochs/batch/PPO-updates/validation interval required"
            )
    if (
        args.workers < 0
        or args.score_workers < 0
        or args.checkpoint_every < 0
        or args.save_rollout_every < 0
        or args.probe_scenes < 0
        or not 0 <= args.ema_decay < 1
        or not math.isfinite(args.lr)
        or args.lr <= 0
    ):
        raise ValueError("Invalid workers/probe/EMA/LR")
    if args.stop_after_batches is not None and args.stop_after_batches < 1:
        raise ValueError("stop-after-batches must be positive")
    for value in [args.train_limit, args.validation_limit, args.max_batches]:
        if value is not None and (value < 1 or not args.allow_partial):
            raise ValueError("Partial runs require --allow-partial and positive limits")
    if not args.allow_partial and (
        len(manifest["train_items"]) != manifest["official_train_count"]
        or (
            not args.train_only
            and len(manifest["validation_items"])
            != manifest["hard_validation_full_count"]
        )
    ):
        raise ValueError("Incomplete split manifest")
    for digest, key in [
        ("g1_sha256", "g1_checkpoint"),
        ("backbone_sha256", "backbone"),
        ("anchors_sha256", "anchors"),
    ]:
        if sha256_file(manifest[key]) != manifest[digest]:
            raise ValueError(f"Changed original weights/anchors: {key}")
    train_items = manifest["train_items"][: args.train_limit]
    from navsim.planning.script.generator_policy_training import random_validation

    if args.validation_limit is not None:
        raise ValueError(
            "Use the fixed full random subset; validation-limit is unsupported here"
        )
    if args.train_only:
        validation_items, validation_protocol = [], {"monitoring": "none"}
        args.probe_scenes = 0
    else:
        validation_items, validation_protocol = random_validation(
            manifest, args.validation_scenes, args.validation_seed, args.output
        )
        if args.validation_scenes < 1:
            raise ValueError("validation-scenes must be positive")

    rng = np.random.default_rng(args.seed + 741)
    indices = set(
        rng.choice(
            len(train_items),
            min(args.probe_scenes, max(0, len(train_items) - 1)),
            replace=False,
        ).tolist()
    )
    probe = [item for i, item in enumerate(train_items) if i in indices]
    train_items = [item for i, item in enumerate(train_items) if i not in indices]
    if not train_items or (not args.train_only and not validation_items):
        raise ValueError("Empty split")
    if set(i["token"] for i in train_items) & set(i["token"] for i in validation_items):
        raise ValueError("Train/dev overlap")
    cfg = ProgressiveRLConfig(
        groups=args.groups,
        structured_sigma=args.structured_sigma,
        independent_sigma=args.independent_sigma,
        clip_ratio=args.clip_ratio,
        max_kl=args.max_kl,
        initial_kl_weight=args.initial_kl_weight,
        keep_weight=args.keep_weight,
        expert_weight=args.expert_weight,
    )
    settings = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items()
        if k
        not in [
            "output",
            "resume",
            "stop_after_batches",
            "import_checkpoint",
            "prepare_only",
            "stop_after_epoch",
            "profile",
        ]
    }
    sources = [
        ROOT / "navsim/evaluate/generator_resume.py",
        ROOT / "navsim/evaluate/generator_scoring.py",
        ROOT / "navsim/agents/reva/geometry/parallel_rollout.py",
        ROOT / "navsim/evaluate/generator_scoring_profile.py",
        ROOT / "navsim/agents/reva/geometry/lookup_simulator.py",
        Path(__file__),
        Path(__file__).with_name("generator_policy_training.py"),
        ROOT / "navsim/agents/reva/generation/training/stage2_progressive_rl.py",
        ROOT / "navsim/evaluate/generator_policy_validation.py",
        ROOT / "navsim/agents/reva/generation/training/stage2_g1.py",
        ROOT / "navsim/evaluate/refinement_scoring.py",
        ROOT / "navsim/agents/reva/generation/policy/model.py",
        ROOT / "navsim/agents/reva/generation/training/ema.py",
    ]
    settings.update(
        rl_config=asdict(cfg),
        manifest_sha256=sha256_file(args.cache / "manifest.json"),
        sources={str(p.relative_to(ROOT)): sha256_file(p) for p in sources},
    )
    settings["validation_protocol"] = validation_protocol
    signature = hashlib.sha256(
        json.dumps(settings, sort_keys=True).encode()
    ).hexdigest()
    if args.import_checkpoint:
        if args.resume:
            raise ValueError("Choose import-checkpoint or resume, not both")
        args.resume = __import__(
            "navsim.evaluate.generator_resume", fromlist=["migrate_score_checkpoint"]
        ).migrate_score_checkpoint(
            args.import_checkpoint, args.output, settings, signature, validation_items
        )
    resume = None
    if args.resume:
        if args.resume.resolve().parent != args.output:
            raise ValueError(
                "Resume in the original output directory to preserve log/checkpoint consistency"
            )
        resume = torch.load(args.resume, map_location="cpu")
        if resume.get("run_signature") != signature or "optimizer" not in resume:
            raise ValueError("Use compatible last.ckpt with identical settings/sources")
        completed = [
            int(p.stem.split("_")[-1]) for p in args.output.glob("epoch_*.json")
        ]
        if completed and max(completed) > resume["epoch"]:
            raise ValueError(
                "Selected checkpoint precedes completed epochs; use the latest last.ckpt/last_update.ckpt"
            )
        latest = args.output / "latest_update.json"
        if (
            latest.exists()
            and json.loads(latest.read_text())["global_updates"]
            > resume["global_updates"]
        ):
            raise ValueError(
                "Selected checkpoint precedes latest periodic progress; use last_update.ckpt"
            )
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        raise FileExistsError(f"Nonempty output: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)

    run_lock = (args.output / ".training.lock").open("a+")
    try:
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("Another training process owns this output directory")
    write_json(
        args.output / "training_manifest.json",
        dict(
            settings,
            run_signature=signature,
            train_scenes=len(train_items),
            probe_scenes=len(probe),
            validation_scenes=len(validation_items),
            probe_tokens=[i["token"] for i in probe],
            validation_tokens=[i["token"] for i in validation_items],
            note=(
                "No monitoring; fixed epoch selection"
                if args.train_only
                else "NAVTEST development subset"
            ),
        ),
    )
    write_json(
        args.output / "validation_subset.json",
        dict(protocol=validation_protocol, items=validation_items),
    )
    if args.prepare_only:
        if not args.resume:
            raise ValueError("prepare-only requires resume or import-checkpoint")
        print("Prepared resume:", args.resume, flush=True)
        print(
            "Resume at epoch",
            resume["epoch"] + 1,
            "next batch",
            resume.get("next_batch", 0) + 1,
            "global updates",
            resume["global_updates"],
            "validation scenes",
            len(validation_items),
            flush=True,
        )
        return
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    seed_for("init", "progressive_rl", args.seed)
    agent = ProgressiveRLAgent(
        manifest["g1_checkpoint"], manifest["backbone"], manifest["anchors"], cfg
    ).cuda()
    params = [p for p in agent.g2.parameters() if p.requires_grad]
    assert not any(p.requires_grad for p in agent.g1.parameters())
    assert not any(p.requires_grad for p in agent.initial_g2.parameters())
    audit = dict(
        g1=agent.g1.load_audit,
        trainable=sum(p.numel() for p in params),
        frozen_g1=True,
        frozen_initial_g2=True,
        initialization="native Stage2Refiner copies; zero-final ref fusion; no IL checkpoint",
        stochastic_policy="rank2 reference-scaled covariance + independent full rank, exact joint Gaussian",
        deployed_policy="original two-step [10,0], t8 initialization, eta0; no reward-based fallback",
    )
    write_json(args.output / "parameter_audit.json", audit)
    print("Parameter audit:", audit, flush=True)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    generator = torch.Generator()
    from navsim.planning.script.generator_policy_training import (
        ResumeBatchSampler,
    )

    dataset = OnlineRLDataset(train_items)
    batch_sampler = ResumeBatchSampler(
        BatchSampler(
            RandomSampler(dataset, generator=generator), args.batch_size, False
        )
    )
    loader_options = dict(
        batch_sampler=batch_sampler,
        num_workers=args.workers,
        pin_memory=True,
        collate_fn=collate_rl,
        generator=generator,
    )
    if args.workers:
        loader_options["multiprocessing_context"] = "spawn"
    loader = DataLoader(dataset, **loader_options)
    batches = min(len(loader), args.max_batches or len(loader))
    total_steps = batches * args.epochs * args.ppo_updates
    warmup = min(500, max(1, math.ceil(total_steps * 0.01)))

    def multiplier(step):
        if step < warmup:
            return (step + 1) / warmup
        t = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    scaler = torch.cuda.amp.GradScaler(enabled=args.precision == "16", init_scale=256.0)
    ema = ModelEMA(agent.g2, args.ema_decay)
    from navsim.evaluate.generator_scoring_profile import ProfiledScorer

    scorer = (
        Stage2PDM(128)
        if args.score_backend == "original"
        else ProfiledScorer(table=args.score_backend == "table", profile=args.profile)
    )
    pool = (
        ProcessPoolExecutor(
            max_workers=args.score_workers,
            mp_context=mp.get_context("spawn"),
            initializer=initialize_score_worker,
        )
        if args.score_workers
        else None
    )
    best_mean, best_oracle, best_progressive = -math.inf, -math.inf, -math.inf
    start_epoch, global_updates = 0, 0
    lr_scale = 1.0
    resume_next_batch = 0
    resume_progress = None
    resume_rng = None

    def save_inference(name, epoch, kind, result):
        weights = ema.shadow if kind == "ema" else agent.g2.state_dict()
        atomic_checkpoint(
            args.output / (name + ".ckpt"),
            dict(
                schema="g2_progressive_rl_v1",
                g2_state_dict=weights,
                epoch=epoch,
                weights_kind=kind,
                config=settings,
                run_signature=signature,
                g1_sha256=manifest["g1_sha256"],
                validation=result,
            ),
        )
        write_json(
            args.output / (name + ".json"),
            dict(
                epoch=epoch,
                kind=kind,
                g2_mean_pdms=result["g2_mean_pdms"],
                gain_mean_pdms=result["gain_mean_pdms"],
                g2_oracle_pdms=result["g2_oracle_pdms"],
                progressive_gate=result["progressive_gate"],
            ),
        )

    def evaluate(epoch, tag=None):
        nonlocal best_mean, best_oracle, best_progressive
        record = {}
        for kind in ["raw"] if epoch == 0 else ["raw", "ema"]:
            print(f"Epoch {epoch} validation [{kind.upper()}]", flush=True)

            def run():
                nonlocal best_mean, best_oracle, best_progressive
                result = validate_progressive(
                    agent,
                    validation_items,
                    scorer,
                    args.output / f"validation_{kind}" / (tag or f"epoch_{epoch:03}"),
                    args.seed,
                    args.precision,
                )
                if probe:
                    record["probe_" + kind] = validate_progressive(
                        agent,
                        probe,
                        scorer,
                        args.output / f"probe_{kind}" / (tag or f"epoch_{epoch:03}"),
                        args.seed,
                        args.precision,
                    )
                if result["g2_mean_pdms"] > best_mean:
                    best_mean = result["g2_mean_pdms"]
                    save_inference("best_mean", epoch, kind, result)
                if result["g2_oracle_pdms"] > best_oracle:
                    best_oracle = result["g2_oracle_pdms"]
                    save_inference("best_oracle", epoch, kind, result)
                if (
                    result["progressive_gate"]["passes"]
                    and result["g2_mean_pdms"] > best_progressive
                ):
                    best_progressive = result["g2_mean_pdms"]
                    save_inference("best_progressive", epoch, kind, result)
                return result

            if kind == "ema":
                with use_ema(agent, ema):
                    record["validation_" + kind] = run()
            else:
                record["validation_" + kind] = run()
        return record

    timing = {}

    def timed_method(owner, name, label):
        original = getattr(owner, name)

        def wrapped(*a, **kw):
            if not args.profile:
                return original(*a, **kw)
            torch.cuda.synchronize()
            t = time.perf_counter()
            value = original(*a, **kw)
            torch.cuda.synchronize()
            timing[label] = timing.get(label, 0.0) + time.perf_counter() - t
            return value

        setattr(owner, name, wrapped)

    for owner, name, label in [
        (agent, "prepare", "g1_prepare_s"),
        (agent, "collect", "g2_exploration_s"),
        (agent.g2, "refine", "g2_deterministic_s"),
        (agent, "loss", "ppo_loss_forward_s"),
        (agent, "behavior_kl", "post_update_kl_s"),
    ]:
        timed_method(owner, name, label)
    if resume:
        agent.g2.load_state_dict(resume["g2_state_dict"], strict=True)
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        scaler.load_state_dict(resume["scaler"])
        ema.load_state_dict(resume["ema"])
        best_mean, best_oracle, best_progressive = resume["best_scores"]
        start_epoch, global_updates = resume["epoch"], resume["global_updates"]
        lr_scale = resume.get("lr_scale", 1.0)
        resume_next_batch = resume.get("next_batch", 0)
        resume_progress = resume.get("epoch_progress")
        resume_rng = resume.get("rng")

        for name, offset in resume.get("log_offsets", {}).items():
            path = args.output / name
            if not path.exists() or path.stat().st_size < offset:
                raise ValueError(f"Missing/truncated resume log: {path}")
            with path.open("r+b") as stream:
                stream.truncate(offset)
        if (args.output / "history.jsonl").exists():
            kept = []
            for line in (args.output / "history.jsonl").read_text().splitlines():
                if line and json.loads(line)["epoch"] <= start_epoch:
                    kept.append(line)
            (args.output / "history.jsonl").write_text(
                "".join(line + "\n" for line in kept)
            )
        for old_record in args.output.glob("epoch_*.json"):
            if int(old_record.stem.split("_")[-1]) > start_epoch:
                old_record.unlink()
        for name, field in [
            ("best_mean", "g2_mean_pdms"),
            ("best_oracle", "g2_oracle_pdms"),
            ("best_progressive", "g2_mean_pdms"),
        ]:
            metadata = args.output / (name + ".json")
            if metadata.exists():
                score = json.loads(metadata.read_text())[field]
                if name == "best_mean":
                    best_mean = max(best_mean, score)
                elif name == "best_oracle":
                    best_oracle = max(best_oracle, score)
                else:
                    best_progressive = max(best_progressive, score)
        del resume

    def save_update_checkpoint(epoch, next_batch, elapsed):
        payload = dict(
            schema="g2_progressive_rl_v1",
            g2_state_dict=agent.g2.state_dict(),
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            scaler=scaler.state_dict(),
            ema=ema.state_dict(),
            epoch=epoch - 1,
            next_batch=next_batch,
            global_updates=global_updates,
            lr_scale=lr_scale,
            best_scores=[best_mean, best_oracle, best_progressive],
            config=settings,
            run_signature=signature,
            g1_sha256=manifest["g1_sha256"],
            epoch_progress=dict(
                totals=totals,
                steps=steps,
                seen=seen,
                skipped=skipped,
                early_stops=early_stops,
                rejected=rejected,
                attempted=attempted,
                successful=successful,
                elapsed=elapsed,
            ),
            log_offsets={
                name: (args.output / name).stat().st_size
                for name in ["batches.jsonl", "training_per_scene.csv"]
            },
            rng=dict(
                python=random.getstate(),
                numpy=np.random.get_state(),
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all(),
            ),
        )
        atomic_checkpoint(args.output / "last_update.ckpt", payload)
        write_json(
            args.output / "latest_update.json",
            dict(
                epoch=epoch,
                next_batch=next_batch,
                global_updates=global_updates,
                checkpoint=str(args.output / "last_update.ckpt"),
            ),
        )

    try:
        if (
            not args.train_only
            and args.resume
            and not (args.output / "resume_validation.json").exists()
        ):

            baseline_rng = (
                random.getstate(),
                np.random.get_state(),
                torch.get_rng_state(),
                torch.cuda.get_rng_state_all(),
            )
            tag = f"resume_update_{global_updates:06}"
            baseline = evaluate(start_epoch + 1, tag)
            write_json(
                args.output / "resume_validation.json",
                dict(
                    global_updates=global_updates,
                    next_epoch=start_epoch + 1,
                    next_batch=resume_next_batch,
                    tag=tag,
                    **baseline,
                ),
            )
            random.setstate(baseline_rng[0])
            np.random.set_state(baseline_rng[1])
            torch.set_rng_state(baseline_rng[2])
            torch.cuda.set_rng_state_all(baseline_rng[3])
        if not args.train_only and not args.resume and not args.skip_initial_validation:
            write_json(args.output / "initial_validation.json", evaluate(0))
        print(
            f"Training {len(train_items)} scenes, monitor {len(probe)}, evaluation scenes={len(validation_items)}, epochs={args.epochs}, "
            f"scenes/batch={args.batch_size}, samples/mode={cfg.groups}. No mined labels used.",
            flush=True,
        )
        anchors = np.load(manifest["anchors"])
        if not args.resume:
            atomic_checkpoint(
                args.output / "epoch_000_raw.ckpt",
                dict(
                    schema="g2_progressive_rl_v1",
                    g2_state_dict=agent.g2.state_dict(),
                    epoch=0,
                    weights_kind="raw",
                    config=settings,
                    run_signature=signature,
                    g1_sha256=manifest["g1_sha256"],
                ),
            )
        for epoch in range(
            start_epoch + 1, min(args.epochs, args.stop_after_epoch) + 1
        ):
            seed_for(str(epoch), "progressive_rl_epoch", args.seed)
            generator.manual_seed(args.seed + epoch)
            agent.train()
            totals = {}
            steps = 0
            skipped = 0
            early_stops = 0
            seen = 0
            rejected = 0
            attempted = 0
            successful = 0
            elapsed_before = 0.0
            if resume_progress is not None:
                totals = resume_progress["totals"]
                steps = resume_progress["steps"]
                seen = resume_progress["seen"]
                skipped = resume_progress["skipped"]
                early_stops = resume_progress["early_stops"]
                rejected = resume_progress["rejected"]
                attempted = resume_progress["attempted"]
                successful = resume_progress["successful"]
                elapsed_before = resume_progress["elapsed"]
            started = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            batch_sampler.skip = resume_next_batch
            if resume_next_batch:
                print(
                    f"Resuming epoch {epoch} at batch {resume_next_batch+1}/{batches}; committed features are not reread.",
                    flush=True,
                )
            loader_wait = [0.0]

            def measured_batches(source):
                iterator = iter(source)
                while True:
                    begin = time.perf_counter()
                    try:
                        batch = next(iterator)
                    except StopIteration:
                        return
                    loader_wait[0] = time.perf_counter() - begin
                    yield batch

            for step, (features, expert, items) in enumerate(
                measured_batches(loader), start=resume_next_batch
            ):
                if step >= batches:
                    break
                if resume_rng is not None:
                    random.setstate(resume_rng["python"])
                    np.random.set_state(resume_rng["numpy"])
                    torch.set_rng_state(resume_rng["torch"])
                    torch.cuda.set_rng_state_all(resume_rng["cuda"])
                    resume_rng = None
                batch_started = time.perf_counter()
                timing.clear()
                if args.profile:
                    timing["loader_wait_s"] = loader_wait[0]
                features = {k: v.cuda(non_blocking=True) for k, v in features.items()}
                expert = expert.cuda(non_blocking=True)
                t0 = time.perf_counter()
                with (
                    torch.no_grad(),
                    torch.autocast(
                        "cuda", dtype=torch.float16, enabled=args.precision == "16"
                    ),
                ):
                    context, reference = agent.prepare(features)
                    rollout = agent.collect(context, reference)
                    deterministic = agent.g2.refine(reference[..., :2], context)
                trajectories = rollout.pop("trajectories").float().cpu().numpy()
                reference_np = reference.float().cpu().numpy()
                det_np = deterministic.float().cpu().numpy()
                expert_np = expert.float().cpu().numpy()
                payloads = [
                    np.concatenate(
                        [
                            reference_np[i],
                            det_np[i],
                            trajectories[i].reshape(-1, 8, 3),
                            expert_np[i, None],
                        ]
                    )
                    for i in range(len(items))
                ]
                if pool:
                    futures = [
                        pool.submit(score_task, item["metric_path"], payload)
                        for item, payload in zip(items, payloads)
                    ]
                    values = [f.result() for f in futures]
                else:
                    values = [
                        scorer.score(item["metric_path"], payload)
                        for item, payload in zip(items, payloads)
                    ]
                worker_times = [v[1] for v in values if isinstance(v, tuple)]
                values = np.stack([v[0] if isinstance(v, tuple) else v for v in values])
                if args.profile and worker_times:
                    for key in ["total_s", "cache_read_s", "lqr_s", "pdm_metrics_s"]:
                        timing["cpu_worker_max_" + key] = max(
                            v.get(key, 0.0) for v in worker_times
                        )
                        timing["cpu_worker_sum_" + key] = sum(
                            v.get(key, 0.0) for v in worker_times
                        )
                reference_metrics = torch.as_tensor(values[:, :20], device="cuda")
                sample_metrics = torch.as_tensor(
                    values[:, 40:-1].reshape(len(items), cfg.groups, 20, 6),
                    device="cuda",
                )
                advantages, explore = build_advantages(
                    sample_metrics, reference_metrics, cfg
                )
                gt_mode = np.array(
                    [nearest_anchor(x[..., :2], anchors) for x in expert_np]
                )
                gt_base = values[np.arange(len(items)), gt_mode, 0]
                allowed = safe(values[:, -1]) & (
                    values[:, -1, 0] >= gt_base - cfg.reward_tolerance
                )
                expert_mode = torch.as_tensor(gt_mode, device="cuda", dtype=torch.long)
                expert_allowed = torch.as_tensor(allowed, device="cuda")
                explore.update(
                    deployed_batch_gain_pdms=float(
                        (values[:, 20:40, 0] - values[:, :20, 0]).mean() * 100
                    ),
                    deployed_batch_oracle_gain_pdms=float(
                        (values[:, 20:40, 0].max(1) - values[:, :20, 0].max(1)).mean()
                        * 100
                    ),
                    rollout_and_score_seconds=time.perf_counter() - t0,
                    expert_allowed_rate=float(allowed.mean()),
                )
                train_rows = []
                for scene_index, item in enumerate(items):
                    first, second = values[scene_index, :20], values[scene_index, 20:40]
                    samples = values[scene_index, 40:-1].reshape(cfg.groups, 20, 6)
                    row = dict(
                        epoch=epoch,
                        batch=step + 1,
                        token=item["token"],
                        log_name=item["log_name"],
                        g1_mean_pdms=float(first[:, 0].mean() * 100),
                        g1_oracle_pdms=float(first[:, 0].max() * 100),
                        g2_mean_pdms=float(second[:, 0].mean() * 100),
                        g2_oracle_pdms=float(second[:, 0].max() * 100),
                        explored_mean_pdms=float(samples[..., 0].mean() * 100),
                        explored_best_per_mode_pdms=float(
                            samples[..., 0].max(0).mean() * 100
                        ),
                        explored_oracle_pdms=float(samples[..., 0].max() * 100),
                        sampled_safe_rate=float(safe(samples).mean()),
                    )
                    row["gain_mean_pdms"] = row["g2_mean_pdms"] - row["g1_mean_pdms"]
                    train_rows.append(row)
                csv_path = args.output / "training_per_scene.csv"
                write_header = not csv_path.exists()
                with csv_path.open("a", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(train_rows[0]))
                    if write_header:
                        writer.writeheader()
                    writer.writerows(train_rows)
                if args.save_rollout_every and (
                    step == 0 or (step + 1) % args.save_rollout_every == 0
                ):
                    directory = args.output / f"rollout_diagnostics/epoch_{epoch:03}"
                    directory.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(
                        directory / (items[0]["token"] + ".npz"),
                        g1=reference_np[0],
                        g2=det_np[0],
                        explored=trajectories[0],
                        scores=values[0],
                        expert=expert_np[0],
                        advantages=advantages[0].cpu().numpy(),
                        old_logps=torch.stack(rollout["old_logps"])[:, : cfg.groups]
                        .cpu()
                        .numpy(),
                        states=torch.stack(rollout["states"])[:, : cfg.groups]
                        .cpu()
                        .numpy(),
                        actions=torch.stack(rollout["actions"])[:, : cfg.groups]
                        .cpu()
                        .numpy(),
                    )

                ppo_started = time.perf_counter()
                batch_loss_logs = []
                for update in range(args.ppo_updates):
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(
                        "cuda", dtype=torch.float16, enabled=args.precision == "16"
                    ):
                        losses, cheap = agent.loss(
                            rollout,
                            advantages,
                            expert[..., :2],
                            expert_mode,
                            expert_allowed,
                            reference_metrics,
                        )
                    if not all(torch.isfinite(x) for x in losses.values()):
                        raise FloatingPointError("Nonfinite RL loss/KL")
                    if float(losses["behavior_kl"].detach()) > cfg.max_kl:
                        early_stops += 1
                        break
                    scaler.scale(losses["total"]).backward()
                    scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
                    if not torch.isfinite(grad_norm) and not scaler.is_enabled():
                        raise FloatingPointError("Nonfinite FP32 gradients")

                    losslog = {
                        k: float(v.detach()) for k, v in dict(losses, **cheap).items()
                    }
                    losslog.update(
                        grad_norm=(
                            float(grad_norm) if torch.isfinite(grad_norm) else 0.0
                        ),
                        post_behavior_kl=0.0,
                        update_accepted=0.0,
                    )
                    saved_weights = {
                        k: v.detach().clone() for k, v in agent.g2.state_dict().items()
                    }
                    saved_optimizer = copy.deepcopy(optimizer.state_dict())
                    before = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    attempted += 1
                    if scaler.get_scale() >= before:
                        try:
                            with torch.autocast(
                                "cuda",
                                dtype=torch.float16,
                                enabled=args.precision == "16",
                            ):
                                post_kl = float(agent.behavior_kl(rollout))
                        except (ValueError, FloatingPointError):
                            post_kl = math.inf
                        if not math.isfinite(post_kl) or post_kl > cfg.max_kl:
                            agent.g2.load_state_dict(saved_weights, strict=True)
                            optimizer.load_state_dict(saved_optimizer)
                            lr_scale = max(0.001, lr_scale * 0.5)
                            for group, scheduled in zip(
                                optimizer.param_groups, scheduler.get_last_lr()
                            ):
                                group["lr"] = scheduled * lr_scale
                            losslog["post_behavior_kl"] = (
                                post_kl if math.isfinite(post_kl) else None
                            )
                            batch_loss_logs.append(losslog)
                            rejected += 1
                            del saved_weights, saved_optimizer
                            break
                        losslog.update(post_behavior_kl=post_kl, update_accepted=1.0)
                        if post_kl < cfg.max_kl * 0.25:
                            lr_scale = min(1.0, lr_scale * 1.01)
                        global_updates += 1
                        successful += 1
                        scheduler.step()
                        for group, scheduled in zip(
                            optimizer.param_groups, scheduler.get_last_lr()
                        ):
                            group["lr"] = scheduled * lr_scale
                        ema.update(agent.g2)
                    else:
                        skipped += 1
                    del saved_weights, saved_optimizer
                    batch_loss_logs.append(losslog)
                if args.profile:
                    torch.cuda.synchronize()
                    timing["ppo_total_s"] = time.perf_counter() - ppo_started
                cheaplog = dict(explore)
                for key in batch_loss_logs[0] if batch_loss_logs else []:
                    cheaplog[key] = (
                        float(
                            np.mean(
                                [x[key] for x in batch_loss_logs if x[key] is not None]
                            )
                        )
                        if any(x[key] is not None for x in batch_loss_logs)
                        else 0.0
                    )
                cheaplog["accepted_updates_this_batch"] = sum(
                    x["update_accepted"] for x in batch_loss_logs
                )
                cheaplog["attempted_updates_this_batch"] = len(batch_loss_logs)
                cheaplog["lr_scale"] = lr_scale
                for key, value in cheaplog.items():
                    totals[key] = totals.get(key, 0.0) + value
                steps += 1
                seen += len(items)
                with (args.output / "batches.jsonl").open("a") as stream:
                    stream.write(
                        json.dumps(
                            dict(epoch=epoch, batch=step + 1, **cheaplog),
                            allow_nan=False,
                        )
                        + "\n"
                    )
                if args.profile:
                    timing["batch_wall_s"] = time.perf_counter() - batch_started
                    with (args.output / "timing.jsonl").open("a") as timing_file:
                        timing_file.write(
                            json.dumps(dict(epoch=epoch, batch=step + 1, **timing))
                            + "\n"
                        )
                    if (step + 1) % 25 == 0:
                        print("TIMING " + json.dumps(timing), flush=True)
                if stop_requested[0]:
                    save_update_checkpoint(
                        epoch, step + 1, elapsed_before + time.perf_counter() - started
                    )
                    print(
                        "PAUSED checkpoint committed; same command resumes", flush=True
                    )
                    return
                if (
                    args.stop_after_batches is not None
                    and step + 1 >= args.stop_after_batches
                ):
                    save_update_checkpoint(
                        epoch, step + 1, elapsed_before + time.perf_counter() - started
                    )
                    print(
                        "Stopped at requested batch. Resume checkpoint:",
                        args.output / "last_update.ckpt",
                        flush=True,
                    )
                    return
                if (
                    args.checkpoint_every
                    and (step + 1) % args.checkpoint_every == 0
                    and step + 1 < batches
                ):
                    save_update_checkpoint(
                        epoch, step + 1, elapsed_before + time.perf_counter() - started
                    )
                if (step + 1) % 25 == 0 or step + 1 == batches:
                    print(
                        f"Epoch {epoch} batch {step+1}/{batches} gain={explore['deployed_batch_gain_pdms']:.2f} "
                        f"explore_improve={explore['improvement_found_rate']:.3f} pos_adv={explore['positive_adv_rate']:.3f} "
                        f"KL={cheaplog.get('behavior_kl',0):.5f} updates={global_updates}",
                        flush=True,
                    )
            if resume_rng is not None:
                random.setstate(resume_rng["python"])
                np.random.set_state(resume_rng["numpy"])
                torch.set_rng_state(resume_rng["torch"])
                torch.cuda.set_rng_state_all(resume_rng["cuda"])
            resume_next_batch = 0
            resume_progress = None
            resume_rng = None
            record = dict(
                epoch=epoch,
                samples=seen,
                training_seconds=elapsed_before + time.perf_counter() - started,
                train={k: v / steps for k, v in totals.items()},
                global_updates=global_updates,
                amp_skipped_steps=skipped,
                kl_early_stops=early_stops,
                kl_rejected_updates=rejected,
                optimizer_attempts=attempted,
                successful_updates=successful,
                lr_scale=lr_scale,
                peak_gpu_gib=torch.cuda.max_memory_allocated() / 2**30,
                lr=optimizer.param_groups[0]["lr"],
            )
            record["training_advice"] = []
            if rejected / max(1, attempted) > 0.3:
                record["training_advice"].append(
                    "Frequent KL rejections: reduce base LR or audit covariance/log-prob consistency; inspect lr_scale."
                )
            if record["train"].get("improvement_found_rate", 0) < 0.05:
                record["training_advice"].append(
                    "Little exploratory headroom: inspect safe candidates before changing exploration scale; more IL epochs will not solve missing exploration."
                )
            if record["train"].get("new_unsafe_rate_among_safe_references", 0) > 0.3:
                record["training_advice"].append(
                    "Exploration damages originally safe references: inspect per-mode failures and reduce excessive noise."
                )
            if (
                record["train"].get("sampled_safe_rate", 0) < 0.3
                and record["train"].get("reference_safe_rate", 0) < 0.5
            ):
                record["training_advice"].append(
                    "G1 is already mostly unsafe: inspect safe recovery headroom and per-mode exploration; low safety alone does not imply noise is too large."
                )
            if (
                record["train"].get("deployed_batch_gain_pdms", 0) <= 0
                and record["train"].get("improvement_found_rate", 0) > 0.1
            ):
                record["training_advice"].append(
                    "Exploration can improve but deployed means do not: inspect stochastic/deterministic gap, PPO learning signal and reference regularization."
                )
            if not args.train_only and (
                epoch % args.validate_every == 0 or epoch == args.epochs
            ):
                record.update(evaluate(epoch))
            atomic_checkpoint(
                args.output / "last.ckpt",
                dict(
                    schema="g2_progressive_rl_v1",
                    g2_state_dict=agent.g2.state_dict(),
                    optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(),
                    scaler=scaler.state_dict(),
                    ema=ema.state_dict(),
                    epoch=epoch,
                    global_updates=global_updates,
                    rng=dict(
                        python=random.getstate(),
                        numpy=np.random.get_state(),
                        torch=torch.get_rng_state(),
                        cuda=torch.cuda.get_rng_state_all(),
                    ),
                    lr_scale=lr_scale,
                    best_scores=[best_mean, best_oracle, best_progressive],
                    config=settings,
                    run_signature=signature,
                    g1_sha256=manifest["g1_sha256"],
                    log_offsets={
                        name: (args.output / name).stat().st_size
                        for name in ["batches.jsonl", "training_per_scene.csv"]
                    },
                ),
            )
            import shutil

            shutil.copy2(
                args.output / "last.ckpt", args.output / f"epoch_{epoch:03}_resume.ckpt"
            )
            for kind, weights in [("raw", agent.g2.state_dict()), ("ema", ema.shadow)]:
                atomic_checkpoint(
                    args.output / f"epoch_{epoch:03}_{kind}.ckpt",
                    dict(
                        schema="g2_progressive_rl_v1",
                        g2_state_dict=weights,
                        epoch=epoch,
                        weights_kind=kind,
                        config=settings,
                        run_signature=signature,
                        g1_sha256=manifest["g1_sha256"],
                    ),
                )
            write_json(args.output / f"epoch_{epoch:03}.json", record)
            with (args.output / "history.jsonl").open("a") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
            if args.train_only:
                print(
                    f"Epoch {epoch} saved; monitoring=none; fixed epoch selection",
                    flush=True,
                )
            else:
                print(
                    f"Epoch {epoch} done; best_mean={best_mean:.3f}, best_oracle={best_oracle:.3f}, "
                    f'qualified_progressive={best_progressive if math.isfinite(best_progressive) else "NONE"}',
                    flush=True,
                )
    finally:
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)
    print("Finished:", args.output, flush=True)


if __name__ == "__main__":
    main()
