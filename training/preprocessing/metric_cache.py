"""按NAVSIM原生算法生成缺失的官方评分上下文。"""

import lzma
import os
import pickle
from pathlib import Path


def atomic_metric_dump(cache):
    path = Path(cache.file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        stream.write(
            lzma.compress(
                pickle.dumps(cache, protocol=pickle.HIGHEST_PROTOCOL), preset=0
            )
        )
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def metric_cache_valid(path):
    path = Path(path)
    if not path.is_file():
        return False
    try:
        with lzma.open(path, "rb") as stream:
            value = pickle.load(stream)
        return all(
            hasattr(value, key)
            for key in [
                "trajectory",
                "ego_state",
                "observation",
                "centerline",
                "route_lane_ids",
                "drivable_area_map",
            ]
        )
    except (OSError, EOFError, ValueError, pickle.UnpicklingError, lzma.LZMAError):
        return False


def ensure_metric_cache(loader, token, cache_root, data_root):
    from navsim.common.dataclasses import SensorConfig, Scene
    from navsim.planning.metric_caching.metric_cache import MetricCache
    from navsim.planning.metric_caching.metric_cache_processor import (
        MetricCacheProcessor,
    )
    from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario

    frames = loader.scene_frames_dicts[token]
    scene = Scene.from_scene_dict_list(
        frames,
        loader._sensor_blobs_path,
        num_history_frames=loader._scene_filter.num_history_frames,
        num_future_frames=loader._scene_filter.num_future_frames,
        sensor_config=SensorConfig.build_no_sensors(),
    )
    scenario = NavSimScenario(
        scene, map_root=str(Path(data_root) / "maps"), map_version="nuplan-maps-v1.0"
    )
    processor = MetricCacheProcessor(str(cache_root), force_feature_computation=True)
    previous = MetricCache.dump
    MetricCache.dump = atomic_metric_dump
    try:
        entry = processor.compute_metric_cache(scenario)
    finally:
        MetricCache.dump = previous
    if entry is None or not metric_cache_valid(entry.file_name):
        raise RuntimeError("官方评分缓存生成未完成：" + token)
    return Path(entry.file_name)


def prepare_metric_log(task):
    data_root, cache_root, split, log, tokens = task
    from training.prepare_data import split_config
    from navsim.common.dataloader import SceneLoader
    from navsim.common.dataclasses import SceneFilter, SensorConfig

    data_root, cache_root = Path(data_root), Path(cache_root)
    config = split_config(split)
    config.update(log_names=[log], tokens=tokens)
    directory = "trainval" if split == "navtrain" else "test"
    loader = SceneLoader(
        data_root / "navsim_logs" / directory,
        data_root / "sensor_blobs" / directory,
        SceneFilter(**config),
        SensorConfig.build_no_sensors(),
    )
    for token in tokens:
        ensure_metric_cache(loader, token, cache_root, data_root)
    return len(tokens)


def write_metric_index(cache_root, records):
    root = Path(cache_root)
    folder = root / "metadata"
    folder.mkdir(parents=True, exist_ok=True)
    paths = [
        root / record["log_name"] / "unknown" / record["token"] / "metric_cache.pkl"
        for record in records
    ]
    if not all(path.is_file() for path in paths):
        raise ValueError("官方评分缓存未完整生成，禁止提交索引")
    target = folder / "reva_metric_cache.csv"
    temporary = target.with_name(target.name + f".{os.getpid()}.tmp")
    temporary.write_text("file_name\n" + "\n".join(str(path) for path in paths) + "\n")
    temporary.replace(target)


def prepare_metric_records(data_root, records, cache_root, workers=32, split="navtest"):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    from training.preprocessing.pipeline import bounded_map

    os.environ["NUPLAN_MAPS_ROOT"] = str(Path(data_root) / "maps")
    os.environ["OPENSCENE_DATA_ROOT"] = str(data_root)
    missing = {}
    for record in records:
        token, log = record["token"], record["log_name"]
        if not (
            Path(cache_root) / log / "unknown" / token / "metric_cache.pkl"
        ).is_file():
            missing.setdefault(log, []).append(token)
    if not missing:
        if not list((Path(cache_root) / "metadata").glob("*.csv")):
            write_metric_index(cache_root, records)
        return
    print(
        f"PREPARE OFFICIAL METRICS {sum(map(len,missing.values()))} scenes; excluded from planner timing",
        flush=True,
    )
    tasks = (
        (str(data_root), str(cache_root), split, log, tokens)
        for log, tokens in missing.items()
    )
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=mp.get_context("spawn")
    ) as pool:
        completed = 0
        for count in bounded_map(pool, prepare_metric_log, tasks, workers * 2):
            completed += count
            print(f"OFFICIAL METRICS {completed} completed", flush=True)
    write_metric_index(cache_root, records)
