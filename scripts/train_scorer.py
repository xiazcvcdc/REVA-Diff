import argparse
import os
from pathlib import Path
import json
import sys
from training.runner import settings, run, require_complete, PACKAGE


def main():
    c = settings()
    if "--help" in sys.argv:
        print(
            "评分预训练、微调、离线特征、比较器及独立零分头训练；配置：configs/local.json"
        )
        return

    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-scenes", type=int, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--initialization-checkpoint",
        type=Path,
        help="冻结场景网络的预训练包，不含待训练评分头",
    )
    parser.add_argument(
        "--generator-checkpoint", type=Path, help="生成训练候选使用的生成器包"
    )
    args = parser.parse_args()
    if args.smoke_scenes < 0:
        parser.error("小样本数量不能为负数")
    if args.initialization_checkpoint is not None:
        os.environ["REVA_SCENE_INITIALIZATION"] = str(
            args.initialization_checkpoint.resolve(strict=True)
        )
    smoke = args.smoke_scenes
    root = args.output or (
        Path(c["output_root"]) / ("scorer_smoke" if smoke else "scorer")
    )
    from training.preprocessing.orchestration import prepare_training_inputs
    from training.prepare_data import scorer_check

    if smoke and not scorer_check(c)["prerequisite_files_present"]:
        c = dict(c, artifact_root=str(root / "inputs"))
        os.environ["REVA_ARTIFACT_ROOT"] = c["artifact_root"]
    prepare_training_inputs(c, args.generator_checkpoint, smoke)
    s = dict(c["scorer"])

    if smoke:
        s.update(
            pretrain_epochs=1,
            pretrain_selected_epoch=1,
            finetune_epochs=1,
            finetune_selected_epoch=1,
            batch_size=1,
            workers=0,
        )
    training_checks = ["--train-only"] + (
        ["--smoke-groups", smoke, "--eval-batch-size", 1, "--eval-workers", 0]
        if smoke
        else []
    )
    cache_checks = ["--train-only"] + (["--smoke-scenes", smoke] if smoke else [])
    from reva_diff.checkpoints import component_path, update_checkpoint

    s["world"] = component_path("world")
    unified = root / "scorer.ckpt"
    base = args.initialization_checkpoint or PACKAGE / "weights/scorer.ckpt"
    run(
        "pretrain_candidate_scorer.py",
        [
            "--world-checkpoint",
            s["world"],
            "--recipe",
            PACKAGE / "configs/scorer_recipe.json",
            "--output",
            root / "pretrain",
            "--epochs",
            s["pretrain_epochs"],
            "--batch-size",
            s["batch_size"],
            "--accumulate",
            1 if smoke else 24,
            "--forward-chunk",
            1 if smoke else 24,
            "--workers",
            s["workers"],
            "--eval-batch-size",
            12,
            "--precision",
            32,
            *training_checks,
        ],
    )
    if not (root / "pretrain/complete.json").exists():
        return
    initial = root / "pretrain" / f"epoch_{s['pretrain_selected_epoch']:03d}_raw.ckpt"
    update_checkpoint(unified, "native", initial, base)
    run(
        "finetune_candidate_scorer.py",
        [
            "--world-checkpoint",
            s["world"],
            "--recipe",
            PACKAGE / "configs/scorer_recipe.json",
            "--initial",
            initial,
            "--output",
            root / "finetune",
            "--epochs",
            s["finetune_epochs"],
            "--batch-size",
            s["batch_size"],
            "--accumulate",
            1 if smoke else 8,
            "--forward-chunk",
            1 if smoke else 4,
            "--workers",
            s["workers"],
            "--precision",
            16,
            *training_checks,
        ],
    )
    if not (root / "finetune/complete.json").exists():
        return
    selected = root / "finetune" / f"epoch_{s['finetune_selected_epoch']:03d}_raw.ckpt"
    update_checkpoint(unified, "native", selected, base)
    from training.preprocessing.orchestration import prepare_downstream_inputs

    prepare_downstream_inputs(c, selected, smoke)
    cache = root / "features"

    run(
        "prepare_comparison_features.py",
        [
            "--scorer",
            selected,
            "--output",
            cache,
            "--batch-size",
            4,
            "--workers",
            0 if smoke else 8,
            "--cpu-workers",
            2 if smoke else 32,
            *cache_checks,
        ],
    )
    require_complete(cache)
    tail = root / "tail_features"
    run(
        "prepare_risk_features.py",
        [
            "--scorer",
            selected,
            "--pair-cache",
            cache,
            "--output",
            tail,
            "--batch-size",
            4,
            "--workers",
            0 if smoke else 8,
            "--cpu-workers",
            2 if smoke else 32,
            *cache_checks,
        ],
    )
    require_complete(tail)
    run(
        "train_comparator.py",
        [
            "--cache",
            cache,
            "--output",
            root / "pair",
            "--train-only",
            *(
                ["--epochs", 1, "--batch-size", 2, "--smoke-scenes", smoke]
                if smoke
                else []
            ),
        ],
    )
    if not (
        root / ("pair/epoch_001.ckpt" if smoke else "pair/epoch_004.ckpt")
    ).exists():
        return
    update_checkpoint(
        unified,
        "pair",
        root / ("pair/epoch_001.ckpt" if smoke else "pair/epoch_004.ckpt"),
        base,
    )
    run(
        "train_risk_head.py",
        [
            "--cache",
            cache,
            "--tail-cache",
            tail,
            "--pair",
            root / ("pair/epoch_001.ckpt" if smoke else "pair/epoch_004.ckpt"),
            "--output",
            root / "zero",
            "--epochs",
            1 if smoke else c["zero"]["epochs"],
            "--batch-size",
            2 if smoke else c["zero"]["batch_size"],
            *cache_checks,
        ],
    )
    zero = root / "zero" / f"epoch_{1 if smoke else c['zero']['epochs']:03d}.ckpt"
    if zero.exists():
        update_checkpoint(unified, "zero", zero, base)


if __name__ == "__main__":
    main()
