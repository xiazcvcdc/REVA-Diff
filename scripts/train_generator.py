import argparse
import os
from pathlib import Path
import sys
from training.runner import settings, run, PACKAGE


def main():
    c = settings()
    if "--help" in sys.argv:
        print("训练二阶段生成器；配置：configs/local.json；同一命令断点续训")
        return

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--stop-after-epoch", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--initialization-checkpoint", type=Path, help="G2训练用的一阶段初始化包"
    )
    args, remaining = parser.parse_known_args()
    if args.initialization_checkpoint is not None:
        os.environ["REVA_GENERATOR_INITIALIZATION"] = str(
            args.initialization_checkpoint.resolve(strict=True)
        )
    g = dict(c["generator"])
    if args.stop_after_epoch is not None:
        if args.stop_after_epoch < 1:
            parser.error("目标轮次必须为正数")
        g["stop_after_epoch"] = args.stop_after_epoch
    import json
    from training.prepare_data import validate_navtrain_items

    manifest_path = Path(g["cache"]) / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        validate_navtrain_items(
            manifest["train_items"], allow_partial="--allow-partial" in remaining
        )
    output = args.output or (Path(c["output_root"]) / "generator")
    resume = []
    existing = [
        p for p in [output / "last_update.ckpt", output / "last.ckpt"] if p.exists()
    ]
    if existing:
        resume = ["--resume", max(existing, key=lambda p: p.stat().st_mtime)]
    run(
        "train_generator_policy.py",
        [
            "--output",
            output,
            "--cache",
            g["cache"],
            "--epochs",
            g["epochs"],
            "--stop-after-epoch",
            g["stop_after_epoch"],
            "--batch-size",
            g["batch_size"],
            "--groups",
            g["groups"],
            "--lr",
            g["lr"],
            "--workers",
            g["workers"],
            "--score-workers",
            g["score_workers"],
            "--ppo-updates",
            2,
            "--precision",
            16,
            "--ema-decay",
            0.999,
            "--seed",
            g["seed"],
            "--train-only",
            "--probe-scenes",
            0,
            "--validation-scenes",
            0,
            "--validation-seed",
            20261023,
            "--data-root",
            c["data_root"],
            "--score-backend",
            "original",
            *resume,
            *remaining,
        ],
    )
    from reva_diff.checkpoints import update_checkpoint

    selected = output / f"epoch_{g['stop_after_epoch']:03d}_raw.ckpt"
    if selected.exists():
        update_checkpoint(
            output / "generator.ckpt",
            "g2",
            selected,
            args.initialization_checkpoint or PACKAGE / "weights/generator.ckpt",
        )


if __name__ == "__main__":
    main()
