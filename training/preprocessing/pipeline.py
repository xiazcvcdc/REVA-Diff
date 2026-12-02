"""从公开权重和NAVTRAIN构建评分训练所需缓存。"""

import fcntl
import json
import lzma
import multiprocessing as mp
import os
import shutil
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from training.runner import PACKAGE, settings
from navsim.agents.reva.data.candidates.joint_selector_cache import (
    array_hash,
    atomic_json,
    digest,
    file_hash,
    load_array,
    save_array,
)


def bounded_map(pool, function, tasks, limit):
    pending = deque()
    source = iter(tasks)
    for _ in range(limit):
        task = next(source, None)
        if task is None:
            break
        pending.append(pool.submit(function, task))
    while pending:
        yield pending.popleft().result()
        task = next(source, None)
        if task is not None:
            pending.append(pool.submit(function, task))


def require_metric_caches(items):
    missing = [
        item["metric_path"] for item in items if not Path(item["metric_path"]).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "请先按NAVSIM说明生成官方PDM metric cache：" + missing[0]
        )


def pin_contract(folder, contract):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "PRUNED").exists() or list(folder.glob("*PRUNED*")):
        raise ValueError("缓存已标记清理，请明确选择新的输出目录：" + str(folder))
    path = folder / "contract.json"
    if path.exists() and json.loads(path.read_text()) != contract:
        raise ValueError("缓存来源或配置改变，请使用独立artifact_root：" + str(folder))
    atomic_json(path, contract)
    return digest(contract)


def open_arrays(folder, definitions):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for key, (shape, dtype) in definitions.items():
        path = folder / (key + ".npy")
        if path.exists():
            value = np.load(path, mmap_mode="r+")
            if value.shape != shape or value.dtype != np.dtype(dtype):
                raise ValueError("缓存数组规格改变：" + str(path))
        else:
            value = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
            if key == "done":
                value[:] = 0
                value.flush()
        arrays[key] = value
    return arrays


def commit_row(arrays, row, values):
    for key, value in values.items():
        arrays[key][row] = value
        arrays[key].flush()
    arrays["done"][row] = 1
    arrays["done"].flush()


def label_scene(task):
    from training.preprocessing.candidate_labels import label_payload

    one = load_array(task["paths"]["g1"], task["signatures"]["g1"])
    two = load_array(task["paths"]["g2"], task["signatures"]["g2"])
    trajectories = np.concatenate([one["trajectories"], two["trajectories"]])
    label_payload(
        trajectories,
        task["metric_path"],
        task["paths"]["labels"],
        task["signatures"]["labels"],
    )
    return task["token"]


def cache_header_matches(path, signature):
    path = Path(path)
    try:
        integrity = json.loads(path.with_suffix(".integrity.json").read_text())
        return (
            path.is_file()
            and integrity["signature"] == signature
            and ("bytes" not in integrity or path.stat().st_size == integrity["bytes"])
        )
    except (OSError, ValueError, KeyError):
        return False


def prepare_candidates(config, workers=32, limit=0, generator_checkpoint=None):
    import torch
    from reva_diff.checkpoints import component_path
    from reva_diff.common import bootstrap
    from navsim.agents.reva.generation.frozen_candidates import FrozenJointGenerator
    from navsim.agents.reva.generation.training.refinement_data import (
        features_to_device,
    )
    from training.preprocessing.augmentation import augment_half

    bootstrap(training_only=True)
    manifest_path = Path(config["generator"]["cache"]) / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    old_root = Path(manifest["data_root"])
    items = []
    for original in manifest["train_items"][: limit or None]:
        item = dict(original)
        for key in ["feature_path", "metric_path", "expert_path"]:
            original_path = Path(item[key])
            if not original_path.is_file():
                item[key] = str(
                    Path(config["data_root"]) / original_path.relative_to(old_root)
                )
        items.append(item)
    if not limit and len(items) != 103288:
        raise ValueError("需要完整103288个NAVTRAIN场景")
    from training.prepare_data import validate_navtrain_items

    validate_navtrain_items(items, allow_partial=bool(limit))
    require_metric_caches(items)
    root = Path(config["artifact_root"]) / "joint_selector_dataset"
    root.mkdir(parents=True, exist_ok=True)
    if list(root.glob("*PRUNED*")) or list(root.glob("*pruned*")):
        raise ValueError("候选库标记已清理，请使用新的artifact_root")
    g1 = component_path("g1_selector")
    g2 = component_path("g2", generator_checkpoint)
    source_names = [
        "navsim/agents/reva/generation/frozen_candidates.py",
        "training/preprocessing/augmentation.py",
        "training/preprocessing/candidate_labels.py",
        "navsim/evaluate/pdm_score.py",
        "navsim/evaluate/refinement_scoring.py",
    ]
    source_names += [
        str(path.relative_to(PACKAGE))
        for path in sorted(
            (PACKAGE / "navsim/planning/simulation/planner/pdm_planner").rglob("*.py")
        )
    ]
    source_names += [
        "navsim/planning/script/config/pdm_scoring/default_scoring_parameters.yaml"
    ]
    provenance = dict(
        generator_g1_sha256=file_hash(g1),
        generator_g2_sha256=file_hash(g2),
        source_hashes={name: file_hash(PACKAGE / name) for name in source_names},
    )
    index_path = root / "index.json"
    if index_path.exists():
        existing = json.loads(index_path.read_text())
        expected = existing.get("expected_scenes", len(existing.get("records", [])))
        if expected != len(items):
            raise ValueError(
                "已有候选库规模与本次请求不同，禁止覆盖；请用独立artifact_root"
            )
        if existing.get("complete") and len(existing["records"]) == len(items):
            identities = existing.get("preparation", existing.get("frozen_inputs", {}))
            actual = identities.get(
                "generator_g2_sha256", identities.get("g2_checkpoint")
            )
            if actual != provenance["generator_g2_sha256"]:
                raise ValueError("已有候选库的G2来源不能与当前权重核对，禁止静默复用")
            if (
                "source_hashes" in identities
                and identities["source_hashes"] != provenance["source_hashes"]
            ):
                raise ValueError("候选或评分源码改变，请选择独立artifact_root")
            lookup = {item["token"]: item for item in items}
            if set(lookup) != {record["token"] for record in existing["records"]}:
                raise ValueError("候选缓存token集合与训练输入不一致")
            for record in existing["records"]:
                metric = Path(lookup[record["token"]]["metric_path"])
                stat = metric.stat()
                metric_changed = record.get("metric_stat") != [
                    stat.st_size,
                    stat.st_mtime_ns,
                ]
                if (
                    "metric_sha256" in record
                    and metric_changed
                    and file_hash(metric) != record["metric_sha256"]
                ):
                    raise ValueError("官方评分缓存已改变：" + record["token"])
                if any(
                    not cache_header_matches(
                        record["paths"][key], record["signatures"][key]
                    )
                    for key in ["g1", "g2", "labels", "scene_features"]
                ):
                    raise ValueError("候选库标记完整但文件损坏：" + record["token"])
            print(
                "CANDIDATE INDEX VERIFIED; payload checks run on training reads",
                len(items),
                flush=True,
            )
            return existing["records"]
    contract = dict(
        schema="reva_candidate_preparation_v1",
        **provenance,
        seed=20261024,
        augmentation_seed=20261026,
        noise_std=[0.1, 0.2],
        groups=40,
        split="navtrain",
        limit=limit,
        tokens=[x["token"] for x in items],
    )
    identity = pin_contract(root / "preparation", contract)
    generator = None
    records = []
    with (
        ProcessPoolExecutor(
            max_workers=workers, mp_context=mp.get_context("spawn")
        ) as pool,
        torch.inference_mode(),
    ):
        pending = []
        for i, item in enumerate(items):
            token = item["token"]
            if shutil.disk_usage(root).free < 2 * 2**30:
                raise RuntimeError("空间不足2GiB，已提交的场景保留，释放空间后可继续")
            input_hash = file_hash(item["feature_path"])
            metric_hash = file_hash(item["metric_path"])
            signatures = {
                key: digest([identity, token, key, input_hash])
                for key in ["g1", "g2", "labels", "scene_features"]
            }
            signatures["labels"] = digest([signatures["labels"], metric_hash])
            paths = {
                key: str(root / key / identity / token[:2] / (token + ".npz"))
                for key in signatures
            }
            record = dict(
                token=token,
                log_name=item["log_name"],
                split="train",
                paths=paths,
                signatures=signatures,
                metric_sha256=metric_hash,
                metric_stat=[
                    Path(item["metric_path"]).stat().st_size,
                    Path(item["metric_path"]).stat().st_mtime_ns,
                ],
            )
            if any(
                load_array(paths[k], signatures[k]) is None
                for k in ["g1", "g2", "scene_features"]
            ):
                if generator is None:
                    generator = (
                        FrozenJointGenerator(
                            dict(
                                selector_checkpoint=str(g1),
                                g2_checkpoint=str(g2),
                                seed=20261024,
                            )
                        )
                        .cuda()
                        .eval()
                    )
                features = features_to_device([item], "cuda")
                context = generator.scene(features)
                one = generator.generate_g1(context, token).cpu().numpy()[0]
                two = (
                    generator.generate_g2(
                        features, torch.from_numpy(one)[None].cuda(), token
                    )
                    .cpu()
                    .numpy()[0]
                )
                one, two = augment_half(one, two, token, 20261026)
                save_array(paths["g1"], signatures["g1"], trajectories=one)
                save_array(paths["g2"], signatures["g2"], trajectories=two)
                save_array(
                    paths["scene_features"],
                    signatures["scene_features"],
                    bev=context["bev"][0].float().cpu().numpy(),
                )
            pending.append(
                pool.submit(label_scene, dict(record, metric_path=item["metric_path"]))
            )
            records.append(record)
            if len(pending) >= workers * 2:
                pending.pop(0).result()
            if i % 10 == 0:
                print(f"CANDIDATES {i+1}/{len(items)}", flush=True)
        for job in pending:
            job.result()
    records.sort(key=lambda r: r["token"])
    atomic_json(
        index_path,
        dict(
            schema="joint_selector_v1",
            records=records,
            complete=True,
            preparation=provenance,
            expected_scenes=len(records),
            partial=bool(limit),
        ),
    )
    return records


def prepare_execution(config, records, workers, limit=0):
    from navsim.agents.reva.geometry.training.lqr_execution_core import (
        replay_record,
        DIAGNOSTICS,
    )

    root = Path(config["artifact_root"])
    bank = root / "lqr_execution_evidence"
    cp = bank / "contract.json"
    if cp.exists():
        current = json.loads(cp.read_text())
        if current["indices"]["train"] != file_hash(
            root / "joint_selector_dataset/index.json"
        ):
            raise ValueError("已有执行库与候选索引不一致")
        done = bank / "complete.json"
        if done.exists() and json.loads(done.read_text()).get("smoke", False) == bool(
            limit
        ):
            arrays = np.load(bank / "train/done.npy", mmap_mode="r")
            if len(arrays) == len(records) and arrays.all():
                return current
    source = (
        current["config"]
        if cp.exists()
        else dict(
            data_root=config["data_root"],
            train_pools=3,
            seed=20261024,
            noise="",
            pools="",
            partial=bool(limit),
        )
    )
    contract = dict(
        schema="lqr_execution_bank_v1",
        config=source,
        indices={"train": file_hash(root / "joint_selector_dataset/index.json")},
        sources={},
        noise_hashes={},
        smoke=bool(limit),
        preparation="reva_raw_v1",
    )
    if cp.exists():
        contract = current
    identity = pin_contract(bank, contract)
    n = len(records)
    definitions = dict(
        execution=((n, 3, 80, 8, 3), "float32"),
        diagnostics=((n, 3, 80, 12), "float32"),
        ids=((n, 3, 80), "uint16"),
        reference_hash=((n,), "S64"),
        initial=((n, 11), "float64"),
        payload_hash=((n,), "S64"),
        done=((n,), "uint8"),
    )
    arrays = open_arrays(bank / "train", definitions)
    todo = [i for i in range(n) if not arrays["done"][i]]
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=mp.get_context("spawn")
    ) as pool:
        tasks = ((records[i], "train", source) for i in todo)
        for i, value in zip(todo, bounded_map(pool, replay_record, tasks, workers * 2)):
            ex, diag, ids, rh, initial, checksum = value
            commit_row(
                arrays,
                i,
                dict(
                    execution=ex,
                    diagnostics=diag,
                    ids=ids,
                    reference_hash=rh,
                    initial=initial,
                    payload_hash=checksum,
                ),
            )
            print(f'EXECUTION {int(arrays["done"].sum())}/{n}', flush=True)
    atomic_json(
        bank / "train/manifest.json",
        dict(
            id=identity,
            complete=True,
            split="train",
            scenes=n,
            pools=3,
            diagnostics=DIAGNOSTICS,
            tokens=[r["token"] for r in records],
            logs=[r["log_name"] for r in records],
        ),
    )
    atomic_json(
        bank / "complete.json", dict(id=identity, complete=True, smoke=bool(limit))
    )
    return contract


def prepare_targets(config, records, bank_contract, workers, limit=0):
    from training.preprocessing import boundary, temporal

    root = Path(config["artifact_root"])
    bank = root / "lqr_execution_evidence"
    n = len(records)
    for name, module, definitions in [
        (
            "lqr_boundary_labels_fp32",
            boundary,
            dict(
                margin=((n, 3, 80, 41), "float32"),
                offroad_bits=((n, 3, 80, 6), "uint8"),
                first_offroad=((n, 3, 80), "uint8"),
            ),
        ),
        (
            "lqr_ttc_progress_labels_fp32",
            temporal,
            dict(
                ttc_bits=((n, 3, 80, 21), "uint8"),
                first_ttc=((n, 3, 80), "uint8"),
                route_progress=((n, 3, 80, 8), "float32"),
                execution_speed=((n, 3, 80, 8), "float32"),
                reference_progress=((n, 4), "float32"),
                ep_high_distance=((n, 3, 80), "uint8"),
            ),
        ),
    ]:
        folder = root / name
        if (folder / "complete.json").exists():
            contract = json.loads((folder / "contract.json").read_text())
            if contract["bank_contract_hash"] != file_hash(bank / "contract.json"):
                raise ValueError("标签库与执行库不一致：" + name)
            flags = np.load(folder / "train/done.npy", mmap_mode="r")
            if len(flags) == n and flags.all():
                continue
        contract = dict(
            schema=name,
            bank_contract_hash=file_hash(bank / "contract.json"),
            smoke=bool(limit),
        )
        identity = pin_contract(folder, contract)
        arrays = open_arrays(folder / "train", dict(definitions, done=((n,), "uint8")))
        todo = [i for i in range(n) if not arrays["done"][i]]
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context("spawn"),
            initializer=module.initialize,
            initargs=(str(bank),),
        ) as pool:
            tasks = ((records[i], "train", i, bank_contract["config"]) for i in todo)
            for i, result in zip(
                todo, bounded_map(pool, module.process_record, tasks, workers * 2)
            ):
                if name.startswith("lqr_boundary"):
                    result = dict(
                        zip(["margin", "offroad_bits", "first_offroad"], result[:3])
                    )
                commit_row(arrays, i, {k: result[k] for k in definitions})
                print(f'TARGET {name} {int(arrays["done"].sum())}/{n}', flush=True)
        meta = json.loads((bank / "train/manifest.json").read_text())
        meta["id"] = identity
        atomic_json(folder / "train/manifest.json", meta)
        atomic_json(
            folder / "complete.json",
            dict(id=identity, complete=True, smoke=bool(limit)),
        )


def prepare_sensors(config, records):
    from training.preprocessing.sensor_index import prepare_sensor_index
    from navsim.agents.reva.perception.bev import DEFAULT_GRID

    root = Path(config["artifact_root"]) / "sensor_road_mapping_labels"
    tokens = [r["token"] for r in records]
    logs = [r["log_name"] for r in records]
    if (root / "contract.json").exists():
        contract = json.loads((root / "contract.json").read_text())
        if Path(contract["data_root"]) != Path(config["data_root"]):
            raise ValueError("传感器缓存的数据根目录改变，请使用独立输出目录")
    else:
        contract = dict(
            schema="reva_frozen_sensor_index_v1",
            data_root=config["data_root"],
            grid=DEFAULT_GRID,
            cameras=["CAM_L0", "CAM_F0", "CAM_R0"],
        )
        pin_contract(root, contract)
    index = dict(tokens=tokens, logs=logs, id=digest(contract))
    prepare_sensor_index(config["data_root"], root / "sensor_index", {"train": index})
    atomic_json(root / "train_index.json", index)


def prepare_upstream(config, workers=32, limit=0, generator_checkpoint=None):
    os.chdir(PACKAGE)
    root = Path(config["artifact_root"])
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".preparation.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        records = prepare_candidates(config, workers, limit, generator_checkpoint)
        contract = prepare_execution(config, records, workers, limit)
        prepare_targets(config, records, contract, workers, limit)
        prepare_sensors(config, records)
    return records
