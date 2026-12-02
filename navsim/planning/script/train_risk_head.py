

import fcntl
import shutil

import argparse
import json
import os
import signal
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from navsim.agents.reva.data.scoring.diverse_cache_mmap import load_mapped
from navsim.agents.reva.data.scoring.scorer_data import atomic_json, file_hash
from navsim.agents.reva.scoring.risk.risk_head_training import RiskHead, Data
from navsim.agents.reva.scoring.finalists.pair_evaluation import evaluate
from navsim.agents.reva.scoring.finalists.balanced_pair_structures import (
    StructureScorer,
)


def causes(y):
    nc, dac = y[..., 1] == 0, y[..., 2] == 0
    return torch.where(
        nc & dac,
        3,
        torch.where(nc, 1, torch.where(dac, 2, torch.where(y[..., 0] == 0, 4, 0))),
    ).long()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--tail-cache", type=Path, required=True)
    parser.add_argument("--pair", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--smoke-scenes", type=int, default=0)
    parser.add_argument("--stop-after-updates", type=int)
    parser.add_argument(
        "--train-only", action="store_true", help="不读取测试数据，不评测或选择权重"
    )
    args = parser.parse_args()
    if args.stop_after_updates is not None and args.stop_after_updates < 1:
        parser.error("更新次数必须为正数")
    if args.smoke_scenes < 0:
        parser.error("小样本数量不能为负数")
    args.output.mkdir(parents=True, exist_ok=True)

    lock = (args.output / ".lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    stop = [False]

    def stopping(*_):
        stop[0] = True
        print("STOP: commit current batch; same command resumes", flush=True)

    signal.signal(signal.SIGINT, stopping)
    signal.signal(signal.SIGTERM, stopping)
    torch.set_num_threads(2)
    torch.manual_seed(20261114)
    data = {
        s: load_mapped(args.cache, s)[0]
        for s in (["train"] if args.train_only else ["train", "test"])
    }
    if args.smoke_scenes:
        data = {
            split: {key: value[: args.smoke_scenes] for key, value in values.items()}
            for split, values in data.items()
        }
    mean = data["train"]["numeric"].float().mean((0, 1))
    std = data["train"]["numeric"].float().std((0, 1)).clamp_min(0.01)
    if not args.train_only:
        state = torch.load(args.pair, map_location="cpu")
        pair = StructureScorer(mean, std, state["config"]).cuda().eval()
        pair.load_state_dict(state["model"], strict=True)
        pair.requires_grad_(False)
        with torch.no_grad():
            pair_metrics, pair_scores, _, _ = evaluate(
                pair, data["test"], "cuda", args.batch_size
            )
    tail = Data(args.tail_cache, args.smoke_scenes, train_only=args.train_only)
    if any(
        not np.array_equal(
            tail.tokens[s], load_mapped(args.cache, s)[1][: args.smoke_scenes or None]
        )
        for s in (["train"] if args.train_only else ["train", "test"])
    ):
        raise ValueError("Tail and pair tokens differ")
    if not args.train_only and not torch.equal(
        tail.d["test"]["choices"][:, :2], data["test"]["choices"]
    ):
        raise ValueError("Tail and pair recommendations differ")
    prior = tail.prior
    from training.runner import settings

    release = settings()["zero"]
    if release["status"] != "selected" or not release["config"]:
        raise ValueError("零分头配置尚未确定")
    config = dict(release["config"])
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    head = RiskHead(tail.mean, tail.std, config, prior).cuda()
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )

    def inputs(split, ids):
        scene = torch.arange(len(tail.tokens[split]))[ids]
        slots = torch.tensor([0, 1]).expand(len(scene), -1)
        return tail.gather(split, scene, slots, config, "cuda")

    identity = dict(
        cache=file_hash(args.cache / "contract.json"),
        pair=file_hash(args.pair),
        tail=file_hash(args.tail_cache / "contract.json"),
        config=config,
        epochs=args.epochs,
        batch=args.batch_size,
        smoke=args.smoke_scenes,
        sampling="Released trial357 rotate; ordinary/mined/original-zero 72/20/8; TRAIN-only mining",
        test_role="none" if args.train_only else "legacy_development",
    )
    cp = args.output / "contract.json"
    if cp.exists() and json.loads(cp.read_text()) != identity:
        raise ValueError("Run contract changed; use a new output directory")
    atomic_json(cp, identity)
    resume = args.output / "resume.ckpt"
    epoch0 = position = 0
    if resume.exists():
        saved = torch.load(resume, map_location="cpu")
        head.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        epoch0, position = saved["epoch"], saved["position"]
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])

    def save(epoch, position):
        tmp = resume.with_suffix(".tmp")
        torch.save(
            dict(
                model=head.state_dict(),
                optimizer=optimizer.state_dict(),
                config=config,
                prior=prior,
                epoch=epoch,
                position=position,
                rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all(),
            ),
            tmp,
        )
        os.replace(tmp, resume)

    for epoch in range(epoch0, args.epochs):
        head.train()
        scene, slots, target, _, sampling = tail.sample(config, epoch)
        order = torch.arange(len(scene))
        for lo in range(position, len(order), args.batch_size):
            ids = order[lo : lo + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = head(tail.gather("train", scene[ids], slots[ids], config, "cuda"))
            flat = logits.flatten(0, 1)
            truth = target[ids].cuda().flatten()
            ce = F.cross_entropy(flat, truth, reduction="none")
            if config["objective"] == "focal":
                loss = (
                    ce * (1 - flat.softmax(-1).gather(1, truth[:, None])[:, 0]) ** 2
                ).mean()
            elif config["objective"] == "ce":
                loss = ce.mean()
            else:
                raise ValueError("不支持的已选损失")
            if not torch.isfinite(loss):
                save(epoch, lo)
                raise FloatingPointError("Nonfinite loss; committed resume retained")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 5)
            if not torch.isfinite(norm):
                save(epoch, lo)
                raise FloatingPointError(
                    "Nonfinite gradient; committed resume retained"
                )
            optimizer.step()
            updates = (
                epoch * ((len(order) + args.batch_size - 1) // args.batch_size)
                + (lo // args.batch_size)
                + 1
            )
            print(
                f"TRAIN risk epoch={epoch+1} pairs={lo+len(ids)}/{len(order)} updates={updates} loss={float(loss):.6f}",
                flush=True,
            )
            if stop[0] or (
                args.stop_after_updates is not None
                and updates >= args.stop_after_updates
            ):
                save(epoch, lo + len(ids))
                return
        position = 0
        if args.train_only:
            entry = dict(
                epoch=epoch + 1, sampling=sampling, loss=float(loss), monitoring="none"
            )
            atomic_json(args.output / f"epoch_{epoch+1:03d}.json", entry)
            save(epoch + 1, 0)
            shutil.copyfile(resume, args.output / f"epoch_{epoch+1:03d}.ckpt")
            print(f"SAVED risk epoch={epoch+1} monitoring=none", flush=True)
            continue
        head.eval()
        with torch.no_grad():
            probabilities = torch.cat(
                [
                    head(inputs("test", slice(lo, lo + args.batch_size)))
                    .softmax(-1)
                    .cpu()
                    for lo in range(0, len(data["test"]["labels"]), args.batch_size)
                ]
            )
        y = data["test"]["labels"]
        truth = y[..., 0] == 0
        risk = 1 - probabilities[..., 0]
        single = truth[:, 0] != truth[:, 1]
        risk_order = (
            float(
                (risk[single].argmax(-1) == truth[single].long().argmax(-1))
                .float()
                .mean()
            )
            if single.any()
            else None
        )
        entry = dict(
            epoch=epoch + 1,
            sampling=sampling,
            pair=pair_metrics,
            cause_accuracy=float(
                (probabilities.argmax(-1) == causes(y)).float().mean()
            ),
            single_zero_count=int(single.sum()),
            single_zero_risk_order_accuracy=risk_order,
            zero_brier=float(((risk - truth.float()) ** 2).mean()),
        )
        
        from navsim.agents.reva.runtime.planner import zero_select

        base = np.where(pair_scores[:, 0] > pair_scores[:, 1], 0, 1)
        picked = zero_select(
            base, pair_scores, probabilities.numpy(), data["test"]["numeric"].numpy()
        )
        rows = torch.arange(len(picked))
        selected = y[rows, torch.from_numpy(picked)]
        previous = y[rows, torch.from_numpy(base)]
        entry["fixed_policy"] = dict(
            PDMS=float(selected[:, 0].double().mean() * 100),
            gain_vs_comparator=float(
                (selected[:, 0] - previous[:, 0]).double().mean() * 100
            ),
            changed=int((picked != base).sum()),
            rescued=int(((previous[:, 0] == 0) & (selected[:, 0] > 0)).sum()),
            introduced=int(((previous[:, 0] > 0) & (selected[:, 0] == 0)).sum()),
            NC_zero=int((selected[:, 1] == 0).sum()),
            DAC_zero=int((selected[:, 2] == 0).sum()),
            TTC_fail=int((selected[:, 4] < 1 - 1e-7).sum()),
        )
        atomic_json(args.output / f"epoch_{epoch+1:03d}.json", entry)
        np.savez_compressed(
            args.output / f"epoch_{epoch+1:03d}.npz",
            tokens=tail.tokens["test"],
            probabilities=probabilities.numpy(),
        )
        save(epoch + 1, 0)

        shutil.copyfile(resume, args.output / f"epoch_{epoch+1:03d}.ckpt")
        print("ZERO RESULT " + json.dumps(entry), flush=True)


if __name__ == "__main__":
    main()
