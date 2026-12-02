"""准备生成器输入和评分训练候选、标签及传感器索引。"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))

from training.runner import settings


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def atomic_pickle(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with gzip.open(temp, "wb", compresslevel=1) as stream:
        pickle.dump(value, stream, protocol=4)
    temp.replace(path)


def read_cache(path, keys):
    if not path.is_file():
        return False
    try:
        with gzip.open(path, "rb") as stream:
            value = pickle.load(stream)
        return isinstance(value, dict) and all(key in value for key in keys)
    except (OSError, EOFError, ValueError, pickle.UnpicklingError):
        return False


_DEFINITIONS = {}


def initialize_worker(definitions):
    global _DEFINITIONS
    _DEFINITIONS = definitions


def prepare_log(task):
    import numpy as np
    import torch
    from navsim.common.dataloader import SceneLoader
    from navsim.common.dataclasses import Scene, SceneFilter, SensorConfig
    from navsim.agents.reva.generation.encoder.config import TransfuserConfig
    from navsim.agents.reva.generation.encoder.features import TransfuserFeatureBuilder

    data_root, destination, split, log, config = task
    data_root, destination = Path(data_root), Path(destination)
    config = dict(config or _DEFINITIONS[split], log_names=[log])
    history = config["num_history_frames"]
    sensor = SensorConfig.build_no_sensors()
    for name in ("cam_l0", "cam_f0", "cam_r0", "lidar_pc"):
        setattr(sensor, name, [history - 1])
    directory = "trainval" if split == "navtrain" else "test"
    loader = SceneLoader(
        data_root / "navsim_logs" / directory,
        data_root / "sensor_blobs" / directory,
        SceneFilter(**config),
        sensor,
    )
    builder = TransfuserFeatureBuilder(TransfuserConfig())
    cache_name = "training_cache" if split == "navtrain" else "metric_feature_cache"
    metric_name = "train_pdm_cache" if split == "navtrain" else "metric_cache"
    rows = []
    for token in loader.tokens:
        root = destination / cache_name / log / token
        feature, target = root / "transfuser_feature.gz", root / "transfuser_target.gz"
        if not read_cache(
            feature, ("camera_feature", "lidar_feature", "status_feature")
        ):
            atomic_pickle(
                feature,
                builder.compute_features(loader.get_agent_input_from_token(token)),
            )
        if not read_cache(target, ("trajectory",)):
            # 复用官方未来轨迹变换，只构造标签所需的自车位姿，避免加载地图与额外传感器。
            frames = [
                SimpleNamespace(ego_status=Scene._build_ego_status(frame))
                for frame in loader.scene_frames_dicts[token]
            ]
            scene = SimpleNamespace(
                scene_metadata=SimpleNamespace(num_history_frames=history),
                frames=frames,
            )
            trajectory = Scene.get_future_trajectory(scene, 8).poses
            atomic_pickle(
                target,
                {
                    "trajectory": torch.from_numpy(
                        np.asarray(trajectory, dtype=np.float32)
                    )
                },
            )
        metric_root = data_root / "preprocessed/diffusiondrivev2" / metric_name
        metric_path = metric_root / log / "unknown" / token / "metric_cache.pkl"
        if not metric_path.is_file():
            from training.preprocessing.metric_cache import ensure_metric_cache

            generated = ensure_metric_cache(loader, token, metric_root, data_root)
            if generated != metric_path:
                raise ValueError("官方评分缓存路径与训练协议不一致")
        rows.append(
            dict(
                token=token,
                log_name=log,
                split=split,
                feature_path=str(feature),
                expert_path=str(target),
                metric_path=str(
                    data_root
                    / "preprocessed/diffusiondrivev2"
                    / metric_name
                    / log
                    / "unknown"
                    / token
                    / "metric_cache.pkl"
                ),
            )
        )
    return log, rows


def split_config(split):
    from omegaconf import OmegaConf

    path = (
        PACKAGE
        / "navsim/planning/script/config/common/train_test_split/scene_filter"
        / (split + ".yaml")
    )
    result = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    return {key: value for key, value in result.items() if not key.startswith("_")}


def validate_navtrain_items(items, allow_partial=False):
    expected = set(split_config("navtrain")["tokens"])
    actual = [item["token"] for item in items]
    if len(set(actual)) != len(actual):
        raise ValueError("训练输入存在重复token")
    if any(item.get("split") != "navtrain" for item in items) or not set(
        actual
    ).issubset(expected):
        raise ValueError("训练输入包含非官方NAVTRAIN场景")
    if not allow_partial and set(actual) != expected:
        raise ValueError("训练输入未覆盖完整官方NAVTRAIN")


def generator_check(config):
    path = Path(config["generator"]["cache"]) / "manifest.json"
    missing = []
    if not path.is_file():
        return {"ready": False, "missing": [str(path)]}
    manifest = json.loads(path.read_text())
    old_root = Path(manifest["data_root"])
    data_root = Path(config["data_root"])
    os.environ["NUPLAN_MAPS_ROOT"] = str(data_root / "maps")
    os.environ["OPENSCENE_DATA_ROOT"] = str(data_root)
    counts = {}
    for group in ("train_items",):
        items = manifest[group]
        counts[group] = len(items)
        for item in items:
            for key in ("feature_path", "expert_path", "metric_path"):
                value = Path(item[key])
                if old_root != data_root:
                    value = data_root / value.relative_to(old_root)
                if not value.is_file():
                    missing.append(str(value))
    return {
        "ready": not missing,
        "counts": counts,
        "missing_count": len(missing),
        "missing": missing[:20],
    }


def scorer_check(config):
    root = Path(config["artifact_root"])
    paths = [
        root / name
        for name in (
            "lqr_execution_evidence/contract.json",
            "lqr_execution_evidence/complete.json",
            "joint_selector_dataset/index.json",
            "sensor_road_mapping_labels/contract.json",
            "lqr_boundary_labels_fp32/contract.json",
            "lqr_ttc_progress_labels_fp32/contract.json",
            "sensor_road_mapping_labels/train_index.json",
        )
    ]
    missing = [str(path) for path in paths if not path.is_file()]
    return {
        "prerequisite_files_present": not missing,
        "missing": missing,
        "note": "候选、执行、边界和时序监督由本入口生成；训练时继续执行身份校验。",
    }


def generator_manifest(data_root, groups, expected_count):
    from reva_diff.checkpoints import component_path, digest

    g1, backbone = component_path("g2_context_encoder"), component_path("backbone")
    anchors = PACKAGE / "assets/anchors.npy"
    value = dict(
        schema="g2_stage1_il_v1",
        data_root=str(data_root),
        g1_checkpoint=str(g1),
        g1_sha256=digest(g1),
        backbone=str(backbone),
        backbone_sha256=digest(backbone),
        anchors=str(anchors),
        anchors_sha256=digest(anchors),
        official_train_count=expected_count,
        hard_validation_full_count=0,
        train_items=groups["navtrain"],
        validation_items=[],
    )
    value["cache_signature"] = hashlib.sha256(
        json.dumps(value, sort_keys=True).encode()
    ).hexdigest()
    return value


def prepare_generator(config, workers, max_logs, smoke_scenes=0, output=None):
    data_root = Path(config["data_root"])
    os.environ["NUPLAN_MAPS_ROOT"] = str(data_root / "maps")
    os.environ["OPENSCENE_DATA_ROOT"] = str(data_root.resolve())
    destination = (
        Path(output).resolve()
        if output
        else data_root / "preprocessed/diffusiondrivev2"
    )
    manifest_path = Path(config["generator"]["cache"]) / "manifest.json"
    # 已有manifest保持原样，避免使已有训练断点的签名失效。
    existing = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    groups = {}
    definitions = {split: split_config(split) for split in ("navtrain",)}
    for split in ("navtrain",):
        definition = definitions[split]
        if smoke_scenes:
            definition["max_scenes"] = smoke_scenes
        logs = (
            definition["log_names"][:max_logs] if max_logs else definition["log_names"]
        )
        tasks = [(str(data_root), str(destination), split, log, None) for log in logs]
        rows = []
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=initialize_worker,
            initargs=(definitions,),
        ) as pool:
            for number, (log, values) in enumerate(
                pool.map(prepare_log, tasks, chunksize=1), 1
            ):
                rows.extend(values)
                print(
                    f"PREPARE {split} logs={number}/{len(tasks)} scenes={len(rows)} {log}",
                    flush=True,
                )
        groups[split] = rows
        if not max_logs and {row["token"] for row in rows} != set(definition["tokens"]):
            raise ValueError(f"{split}场景不完整，禁止生成完整manifest")
    if max_logs or smoke_scenes:
        if output is not None:
            value = generator_manifest(
                data_root, groups, len(definitions["navtrain"]["tokens"])
            )
            value["partial"] = True
            atomic_json(destination / "manifest.json", value)
        print("小规模预处理完成，未改动正式manifest", flush=True)
        return dict(
            scope="partial",
            counts={k: len(v) for k, v in groups.items()},
            output=str(destination),
            full_training_ready=False,
        )
    if existing is not None:
        print("已有manifest保留，已检查／补齐传感器输入", flush=True)
        return
    atomic_json(
        manifest_path, generator_manifest(data_root, groups, len(groups["navtrain"]))
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=("generator", "scorer", "all"), default="generator"
    )
    parser.add_argument(
        "--check-only", action="store_true", help="只检查，不生成或修改数据"
    )
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument(
        "--max-logs",
        type=int,
        default=0,
        help="仅处理前N个训练日志，不写正式manifest",
    )
    parser.add_argument(
        "--smoke-scenes",
        type=int,
        default=0,
        help="仅处理一个训练日志内的N个场景，不扫描全量缓存",
    )
    parser.add_argument("--output", type=Path, help="小样本预处理的独立输出目录")
    parser.add_argument(
        "--generator-checkpoint", type=Path, help="生成训练候选使用的完整生成器权重包"
    )
    args = parser.parse_args()
    if args.workers < 1 or min(args.max_logs, args.smoke_scenes) < 0:
        parser.error("workers必须为正数，max-logs不能为负数")
    if args.output is not None and not (args.smoke_scenes or args.max_logs):
        parser.error("独立output仅用于小样本检查，正式训练输入位置保持不变")
    if args.smoke_scenes:
        args.max_logs = 1
        if args.output is None:
            parser.error("小样本检查必须指定独立output，避免修改正式缓存")
    if args.output is not None:
        destination = args.output.resolve()
        if destination.parent == Path(destination.anchor):
            parser.error(
                "输出目录不能直接位于文件系统根目录下；请用完整本地路径，不要使用未设置的环境变量"
            )
        try:
            destination.mkdir(parents=True, exist_ok=True)
            probe = destination / f".write_check_{os.getpid()}"
            probe.write_text("")
            probe.unlink()
        except OSError as error:
            parser.error("输出目录不可写：" + str(error))
    config = settings()
    os.environ["NUPLAN_MAPS_ROOT"] = str(Path(config["data_root"]) / "maps")
    os.environ["OPENSCENE_DATA_ROOT"] = config["data_root"]
    partial = None
    if not args.check_only and args.stage in ("generator", "all"):
        partial = prepare_generator(
            config, args.workers, args.max_logs, args.smoke_scenes, args.output
        )
    if not args.check_only and args.stage in ("scorer", "all"):
        from training.preprocessing.pipeline import prepare_upstream
        from training.preprocessing.orchestration import generator_for_training

        if args.max_logs and not args.smoke_scenes:
            parser.error("评分预处理请使用smoke-scenes或完整处理，不接受max-logs")
        if args.output is not None:
            config = dict(config, artifact_root=str(args.output))
            if args.stage == "all":
                config["generator"] = dict(config["generator"], cache=str(args.output))
        os.environ["REVA_ARTIFACT_ROOT"] = config["artifact_root"]
        os.environ["REVA_DATA_ROOT"] = config["data_root"]
        prepare_upstream(
            config,
            args.workers,
            args.smoke_scenes,
            generator_for_training(config, args.generator_checkpoint),
        )
    result = {}
    if args.stage in ("generator", "all"):
        result["generator"] = (
            partial if partial is not None else generator_check(config)
        )
    if args.stage in ("scorer", "all"):
        result["scorer"] = scorer_check(config)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    if ("generator" in result and not result["generator"].get("ready", True)) or (
        "scorer" in result and not result["scorer"]["prerequisite_files_present"]
    ):
        raise SystemExit(
            "前置数据尚未齐备；见缺失清单。官方PDM缓存与评分器候选监督库不会被伪造或跳过。"
        )


if __name__ == "__main__":
    main()
