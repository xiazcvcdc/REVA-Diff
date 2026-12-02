

import os

for k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[k] = "1"
import argparse, json, signal, time, fcntl
from pathlib import Path
import numpy as np
import torch
from navsim.agents.reva.data.scoring.scorer_data import EXP, atomic_json, file_hash
from navsim.agents.reva.data.scoring.diverse_cache_mmap import load_mapped
from navsim.agents.reva.scoring.finalists.balanced_pair_structures import (
    StructureScorer,
    epoch_order,
    objective,
)
from navsim.agents.reva.scoring.finalists.pair_evaluation import inputs, evaluate


def main():
    from training.runner import settings

    recipe = settings()["comparator"]
    parser = argparse.ArgumentParser(description="训练固定 GRU 两候选比较器")
    parser.add_argument(
        "--cache", type=Path, default=EXP / "best_pair_zero_20261113/cache"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=recipe["epochs"])
    parser.add_argument("--batch-size", type=int, default=recipe["batch"])
    parser.add_argument("--epoch-samples", type=int, default=103288)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke-scenes", type=int, default=0)
    parser.add_argument("--stop-after-updates", type=int)
    parser.add_argument(
        "--train-only", action="store_true", help="不做监控评测，只保存固定轮次权重"
    )
    args = parser.parse_args()
    if (
        min(args.epochs, args.batch_size, args.epoch_samples) < 1
        or args.smoke_scenes < 0
    ):
        parser.error("训练规模必须为正数")
    if args.stop_after_updates is not None and args.stop_after_updates < 1:
        parser.error("更新次数必须为正数")
    if recipe["schedule"] != "constant":
        parser.error("发布配方使用恒定学习率")
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / ".lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    stopped = [False]

    def stop(*unused):
        stopped[0] = True
        print("收到暂停请求：保存当前更新，使用相同命令继续", flush=True)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    config = dict(
        recipe="gru",
        ratio=recipe["ratio"],
        width=128,
        dropout=recipe["dropout"],
        lr=recipe["lr"],
    )
    contract = dict(
        cache=file_hash(args.cache / "contract.json"),
        config=config,
        optimizer=dict(
            weight_decay=recipe["wd"],
            clip=recipe["clip"],
            extra_rank=recipe["extra_rank"],
            seed=recipe["seed"],
        ),
        epochs=args.epochs,
        batch=args.batch_size,
        samples=args.epoch_samples,
        smoke=args.smoke_scenes,
        monitoring="none" if args.train_only else "legacy_development",
        device=args.device,
    )
    marker = args.output / "contract.json"
    if marker.exists():
        previous = json.loads(marker.read_text())
        before, after = dict(previous), dict(contract)
        before.pop("epochs")
        after.pop("epochs")
        if before != after or args.epochs < previous["epochs"]:
            raise ValueError("训练配方或数据发生变化，请使用新的输出目录")
    atomic_json(marker, contract)
    data = {}
    tokens = {}
    for split in ["train"] if args.train_only else ["train", "test"]:
        data[split], tokens[split], _ = load_mapped(args.cache, split)
        if args.smoke_scenes:
            data[split] = {
                key: value[: args.smoke_scenes] for key, value in data[split].items()
            }
            tokens[split] = tokens[split][: args.smoke_scenes]
    if not args.smoke_scenes and (
        len(tokens["train"]) != 103288
        or (not args.train_only and len(tokens["test"]) != 12146)
    ):
        raise ValueError("需要完整的训练与测试候选对")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    labels = data["train"]["labels"]
    mean = data["train"]["numeric"].float().mean((0, 1))
    std = data["train"]["numeric"].float().std((0, 1)).clamp_min(0.01)
    torch.manual_seed(recipe["seed"])
    model = StructureScorer(mean, std, config).to(args.device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["lr"], weight_decay=recipe["wd"]
    )
    resume = args.output / "resume.ckpt"
    epoch = position = updates = 0
    history = []
    running = 0.0
    steps = 0
    if resume.exists():
        saved = torch.load(resume, map_location="cpu")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        epoch, position, updates = saved["epoch"], saved["position"], saved["updates"]
        history = saved["history"]
        running, steps = saved["running"], saved["steps"]
        torch.set_rng_state(saved["rng"])
        if args.device.startswith("cuda"):
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        print(
            f"RESUME comparator epoch={epoch+1} position={position} updates={updates}",
            flush=True,
        )

    def save():
        temporary = resume.with_suffix(".tmp")
        torch.save(
            dict(
                model=model.state_dict(),
                config=config,
                optimizer=optimizer.state_dict(),
                epoch=epoch,
                position=position,
                updates=updates,
                history=history,
                running=running,
                steps=steps,
                rng=torch.get_rng_state(),
                cuda_rng=(
                    torch.cuda.get_rng_state_all()
                    if args.device.startswith("cuda")
                    else None
                ),
            ),
            temporary,
        )
        os.replace(temporary, resume)

    while epoch < args.epochs:
        count = (
            min(args.epoch_samples, len(labels))
            if args.smoke_scenes
            else args.epoch_samples
        )
        order, groups = epoch_order(labels, epoch, config["ratio"], count)
        model.train()
        started = time.monotonic()
        for low in range(position, len(order), args.batch_size):
            ids = order[low : low + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            prediction = model(inputs(data["train"], ids, args.device))
            loss = objective(
                prediction,
                labels[ids].to(args.device),
                data["train"]["choices"][ids].to(args.device),
            )
            loss = loss + recipe["extra_rank"] * torch.nn.functional.smooth_l1_loss(
                prediction["score"][:, 0] - prediction["score"][:, 1],
                (labels[ids, 0, 0] - labels[ids, 1, 0]).to(args.device),
                beta=0.05,
            )
            if not torch.isfinite(loss):
                save()
                raise FloatingPointError("非有限损失，保留最后有效断点")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), recipe["clip"])
            if not torch.isfinite(norm):
                save()
                raise FloatingPointError("非有限梯度，保留最后有效断点")
            optimizer.step()
            updates += 1
            position = low + len(ids)
            running += float(loss)
            steps += 1
            print(
                f"TRAIN comparator epoch={epoch+1} pairs={position}/{len(order)} updates={updates} loss={float(loss):.6f}",
                flush=True,
            )
            if stopped[0] or (
                args.stop_after_updates is not None
                and updates >= args.stop_after_updates
            ):
                save()
                return
        if args.train_only:
            entry = dict(
                epoch=epoch + 1,
                loss=running / max(steps, 1),
                monitoring="none",
                sampled=len(order),
                unique_scene_coverage=int(order.unique().numel()),
            )
            history.append(entry)
            atomic_json(args.output / f"epoch_{epoch+1:03d}.json", entry)
            destination = args.output / f"epoch_{epoch+1:03d}.ckpt"
            temporary = destination.with_suffix(".tmp")
            torch.save(
                dict(model=model.state_dict(), config=config, contract=contract),
                temporary,
            )
            os.replace(temporary, destination)
            print(f"SAVED comparator epoch={epoch+1} monitoring=none", flush=True)
            epoch += 1
            position = 0
            running = 0.0
            steps = 0
            save()
            continue
        train, *_ = evaluate(model, data["train"], args.device, args.batch_size)
        test, scores, probabilities, choices = evaluate(
            model, data["test"], args.device, args.batch_size
        )
        entry = dict(
            epoch=epoch + 1,
            config=config,
            train=train,
            test=test,
            loss=running / max(steps, 1),
            sampled=len(order),
            sampled_counts=torch.bincount(groups[order], minlength=3).tolist(),
            unique_scene_coverage=int(order.unique().numel()),
            seconds=time.monotonic() - started,
        )
        history.append(entry)
        atomic_json(args.output / f"epoch_{epoch+1:03d}.json", entry)
        destination = args.output / f"epoch_{epoch+1:03d}.ckpt"
        temporary = destination.with_suffix(".tmp")
        torch.save(
            dict(model=model.state_dict(), config=config, contract=contract), temporary
        )
        os.replace(temporary, destination)
        np.savez_compressed(
            args.output / f"epoch_{epoch+1:03d}.npz",
            tokens=tokens["test"],
            choice=choices,
            scores=scores,
            subscores=probabilities,
        )
        print(
            f"RESULT comparator epoch={epoch+1} train_PDMS={train['PDMS']:.6f} test_PDMS={test['PDMS']:.6f}",
            flush=True,
        )
        epoch += 1
        position = 0
        running = 0.0
        steps = 0
        save()
    atomic_json(
        args.output / "complete.json",
        dict(complete=True, epochs=epoch, updates=updates),
    )


if __name__ == "__main__":
    main()
