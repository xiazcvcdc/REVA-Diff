"""四个公开入口内部使用的可恢复预处理调度。"""

import json
from pathlib import Path

from training.runner import PACKAGE, run
from reva_diff.checkpoints import component_path


def generator_for_training(config, requested=None):
    if requested is not None:
        return Path(requested)
    trained = Path(config["output_root"]) / "generator/generator.ckpt"
    return trained if trained.is_file() else PACKAGE / "weights/generator.ckpt"


def prepare_training_inputs(config, generator_checkpoint=None, smoke=0):
    from training.preprocessing.pipeline import prepare_upstream

    from training.prepare_data import scorer_check

    if smoke and scorer_check(config)["prerequisite_files_present"]:
        index_path = Path(config["artifact_root"]) / "joint_selector_dataset/index.json"
        index = json.loads(index_path.read_text())
        if index.get("complete") and len(index["records"]) > smoke:
            if not (
                Path(config["artifact_root"]) / "lqr_motion_clusters20/complete.json"
            ).exists():
                run("prepare_sampling_groups.py", [])
            return
    if not (Path(config["generator"]["cache"]) / "manifest.json").exists():
        from training.prepare_data import prepare_generator

        destination = (
            Path(config["artifact_root"]) / "generator_inputs" if smoke else None
        )
        prepare_generator(
            config,
            config["generator"]["workers"],
            1 if smoke else 0,
            smoke,
            destination,
        )
        if destination is not None:
            config["generator"] = dict(config["generator"], cache=str(destination))
    generator_checkpoint = generator_for_training(config, generator_checkpoint)
    prepare_upstream(
        config,
        (
            min(2, config["generator"]["score_workers"])
            if smoke
            else config["generator"]["score_workers"]
        ),
        limit=smoke,
        generator_checkpoint=generator_checkpoint,
    )
    root = Path(config["artifact_root"])
    run(
        "prepare_sampling_groups.py",
        [
            "--bank",
            root / "lqr_execution_evidence",
            "--output",
            root / "lqr_motion_clusters20",
            *(["--engineering-smoke", "--clusters", 2] if smoke else []),
        ],
    )


def prepare_downstream_inputs(config, scorer_checkpoint, smoke=0):
    root = Path(config["artifact_root"])
    cache = root / "local_scorer_cache_20261111"
    if not (cache / "complete.json").exists():
        run(
            "prepare_scorer_features.py",
            [
                "--checkpoint",
                scorer_checkpoint,
                "--output",
                cache,
                "--workers",
                0 if smoke else config["scorer"]["workers"],
                *(["--smoke-scenes", smoke] if smoke else []),
            ],
        )
    else:
        from navsim.agents.reva.data.candidates.joint_selector_cache import file_hash

        contract = json.loads((cache / "contract.json").read_text())
        if contract["bank_sha"] != file_hash(
            root / "lqr_execution_evidence/contract.json"
        ):
            raise ValueError("已有基础特征与候选执行库不一致，请选择独立artifact_root")
    motion = root / "unified_motion_repairs_20261111/cache"
    if not (motion / "complete.json").exists():
        run(
            "prepare_motion_inputs.py",
            [
                "--checkpoint",
                component_path("world"),
                "--output",
                motion,
                "--workers",
                0 if smoke else config["scorer"]["workers"],
                *(["--smoke-scenes", smoke] if smoke else []),
            ],
        )
