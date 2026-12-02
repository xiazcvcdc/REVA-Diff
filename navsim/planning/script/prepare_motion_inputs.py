import os

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
import argparse, json, pickle, signal, time, shutil, hashlib, fcntl
from pathlib import Path
from collections import OrderedDict
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(os.environ["REVA_ARTIFACT_ROOT"])


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def atomic(p, obj):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, p)


def prefetch(reader, ids, metadata, sensors, split, workers):
    from concurrent.futures import ThreadPoolExecutor
    from collections import deque
    import threading
    from training.preprocessing.motion_inputs import SensorFrames

    if not workers:
        for i in ids:
            yield reader[i]
        return
    local = threading.local()

    def read(i):
        if not hasattr(local, "reader"):
            local.reader = SensorFrames(metadata, sensors, split)
        return local.reader[i]

    with ThreadPoolExecutor(workers) as pool:
        source = iter(ids)
        pending = deque()
        for _ in range(2 * workers):
            i = next(source, None)
            if i is not None:
                pending.append(pool.submit(read, i))
        while pending:
            sample = pending.popleft().result()
            i = next(source, None)
            if i is not None:
                pending.append(pool.submit(read, i))
            yield sample


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=EXP / "unified_world_joint15_20261109/epoch_003.ckpt",
    )
    p.add_argument("--sensors", type=Path, default=EXP / "sensor_road_mapping_labels")
    p.add_argument(
        "--output", type=Path, default=EXP / "unified_motion_repairs_20261111/cache"
    )
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--feature-cache-mib", type=int, default=2048)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--smoke-scenes", type=int, default=0)
    p.add_argument("--plan-only", action="store_true")
    a = p.parse_args()
    if a.plan_only:
        print(
            json.dumps(
                dict(
                    train=103288,
                    test=12146,
                    held_out_train=0,
                    classes=["vehicle", "pedestrian", "bicycle"],
                    base=str(a.checkpoint),
                    cache="Native dtype context/decoded; original trajectory/history/targets precision; per-log lossless npz",
                    space_estimate="About2-5GiB depending actor count; actual compressed projection printed while preparing",
                    whole_BEV_saved=False,
                ),
                indent=2,
            )
        )
        return
    import torch
    from navsim.agents.reva.perception.world import load_unified, forecast_with_features
    from navsim.agents.reva.perception.detection import decode
    from training.preprocessing.motion_inputs import (
        geometry_metadata,
        frame_metadata,
        SensorFrames,
        sensor_collate,
    )
    from navsim.agents.reva.prediction.training.unified_motion_repair_data import (
        typed_histories,
        typed_labels,
        conflict_weights,
        KEYS,
    )

    torch.set_num_threads(1)
    device = torch.device(a.device)
    a.output.mkdir(parents=True, exist_ok=True)
    lock = (a.output / ".lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    contract = dict(
        schema="unified_motion_repair_cache_v1",
        base_checkpoint=str(a.checkpoint.resolve()),
        base_sha256=sha(a.checkpoint),
        sensors=sha(a.sensors / "contract.json"),
        code=sha(__file__),
        data_code=sha(ROOT / "navsim/agents/reva/data/typed_histories.py"),
        smoke=a.smoke_scenes,
        batch_size=a.batch_size,
        feature_cache_mib=a.feature_cache_mib,
        typed_groups="vehicle independent of VRU social context; classes from predictions only",
        target_scope="training future GT and all3 ego candidate pools; test labels evaluation only",
        precision="Preserve actual tensor dtype; lossless compressed arrays",
    )
    cp = a.output / "contract.json"
    if cp.exists() and json.loads(cp.read_text()) != contract:
        raise ValueError("Cache contract differs; choose new output")
    atomic(cp, contract)
    if (a.output / "complete.json").exists():
        print("Fresh E3 motion cache already complete", flush=True)
        return
    stopped = [False]

    def stop(*_):
        stopped[0] = True
        print("STOP after current atomic log; same command resumes", flush=True)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    root = Path(json.loads((a.sensors / "contract.json").read_text())["data_root"])
    (model, _) = load_unified(a.checkpoint, device)
    model.requires_grad_(False)
    index = {}
    counts = {}
    start = time.monotonic()
    written = 0
    done_scenes = 0
    total = sum(
        (
            min(
                a.smoke_scenes or 10**9,
                len(
                    json.loads((a.sensors / (s + "_index.json")).read_text())["tokens"]
                ),
            )
            for s in ("train",)
        )
    )
    with torch.inference_mode():
        for split in ("train",):
            source = json.loads((a.sensors / (split + "_index.json")).read_text())
            wanted = {}
            for token, log in zip(
                source["tokens"][: a.smoke_scenes or None],
                source["logs"][: a.smoke_scenes or None],
            ):
                wanted.setdefault(log, set()).add(token)
            folder = a.output / split
            folder.mkdir(exist_ok=True)
            index[split] = []
            counts[split] = dict(scenes=0, actors=[0, 0, 0], matched=[0, 0, 0])
            bank = EXP / "lqr_execution_evidence" / split
            bm = json.loads((bank / "manifest.json").read_text())
            ego = np.load(bank / "execution.npy", mmap_mode="r")
            egoindex = {t: i for (i, t) in enumerate(bm["tokens"])}
            for li, (log, tokens) in enumerate(sorted(wanted.items()), 1):
                dest = folder / (log + ".npz")
                meta = folder / (log + ".json")
                if not dest.exists() or not meta.exists():
                    if shutil.disk_usage(a.output).free < 768 * 2**20:
                        raise RuntimeError(
                            "Less than768MiB free: cache paused safely; free space then resume same command"
                        )
                    with (
                        root
                        / "navsim_logs"
                        / ("trainval" if split == "train" else "test")
                        / (log + ".pkl")
                    ).open("rb") as f:
                        raw = pickle.load(f)
                    (times, poses, segments) = geometry_metadata(raw)
                    anchors = [i for (i, x) in enumerate(raw) if x["token"] in tokens]
                    needed = sorted(
                        {
                            j
                            for i in anchors
                            for j in range(max(0, i - 3), i + 1)
                            if segments[j] == segments[i]
                        }
                    )
                    ready = np.ones(len(raw), bool)
                    for i in needed:
                        paths = [
                            raw[i]["cams"][c]["data_path"]
                            for c in ("CAM_L0", "CAM_F0", "CAM_R0")
                        ] + [raw[i]["lidar_path"]]
                        ready[i] = all(
                            (
                                (
                                    root
                                    / "sensor_blobs"
                                    / ("trainval" if split == "train" else "test")
                                    / x
                                ).is_file()
                                for x in paths
                            )
                        )
                    if not ready[anchors].all():
                        raise ValueError("Missing current sensors")
                    track_segments = np.zeros(len(raw), np.int64)
                    for i in range(1, len(raw)):
                        track_segments[i] = track_segments[i - 1] + int(
                            segments[i] != segments[i - 1]
                            or not ready[i]
                            or (not ready[i - 1])
                        )
                    needed = [i for i in needed if ready[i]]
                    sensor_meta = {
                        raw[i]["token"]: frame_metadata(raw[i]) for i in needed
                    }
                    reader = SensorFrames(sensor_meta, a.sensors, split)
                    lookup = {i: j for (j, i) in enumerate(needed)}
                    reads = iter(
                        prefetch(
                            reader,
                            list(range(len(needed))),
                            sensor_meta,
                            a.sensors,
                            split,
                            a.workers,
                        )
                    )
                    predictions = {}
                    cache = OrderedDict()
                    cache_bytes = 0
                    for lo in range(0, len(needed), a.batch_size):
                        ids = needed[lo : lo + a.batch_size]
                        samples = [next(reads) for _ in ids]
                        batch = sensor_collate(samples)
                        inputs = {k: v.to(device) for (k, v) in batch.items()}
                        with torch.autocast(
                            device.type,
                            dtype=torch.float16,
                            enabled=device.type == "cuda",
                        ):
                            (features, _) = model.encode(inputs)
                            det = model.detection(features)
                        for row, (i, pred) in enumerate(
                            zip(ids, decode(det, model.grid))
                        ):
                            predictions[i] = {
                                k: pred[k] for k in ("boxes", "scores", "classes")
                            }
                            if i in anchors:
                                value = {
                                    k: features[k][row : row + 1].detach().cpu()
                                    for k in ("fusion", "decoded")
                                }
                                size = sum(
                                    (
                                        v.numel() * v.element_size()
                                        for v in value.values()
                                    )
                                )
                                while (
                                    cache
                                    and cache_bytes + size > a.feature_cache_mib * 2**20
                                ):
                                    (_, old) = cache.popitem(last=False)
                                    cache_bytes -= sum(
                                        (
                                            v.numel() * v.element_size()
                                            for v in old.values()
                                        )
                                    )
                                if size <= a.feature_cache_mib * 2**20:
                                    cache[i] = value
                                    cache_bytes += size
                    reads.close()
                    parts = {k: [] for k in KEYS}
                    offsets = [0]
                    ct = []
                    for i in anchors:
                        token = raw[i]["token"]
                        (history, hv, classes) = typed_histories(
                            times, poses, track_segments, predictions, i
                        )
                        N = len(history)
                        values = dict(
                            history=history, history_valid=hv, actor_class=classes
                        )
                        features = cache.pop(i, None)
                        if features is None:
                            inputs = {
                                k: v.to(device) for (k, v) in reader[lookup[i]].items()
                            }
                            with torch.autocast(
                                device.type,
                                dtype=torch.float16,
                                enabled=device.type == "cuda",
                            ):
                                (features, _) = model.encode(inputs)
                        else:
                            features = {k: v.to(device) for (k, v) in features.items()}
                        gathered = {
                            k: []
                            for k in (
                                "decoded",
                                "context",
                                "trajectory",
                                "scale",
                                "probabilities",
                                "match_logit",
                            )
                        }
                        for mask in (classes == 0, classes > 0):
                            ids = np.flatnonzero(mask)
                            if not len(ids):
                                continue
                            h = torch.from_numpy(history[ids])[None].to(device)
                            v = torch.from_numpy(hv[ids])[None].to(device)
                            av = torch.ones(
                                (1, len(ids)), device=device, dtype=torch.bool
                            )
                            with torch.autocast(
                                device.type,
                                dtype=torch.float16,
                                enabled=device.type == "cuda",
                            ):
                                out = forecast_with_features(
                                    model.motion,
                                    torch.cat(
                                        [features["fusion"], features["decoded"]], 1
                                    ),
                                    h,
                                    v,
                                    av,
                                )
                            for k in gathered:
                                val = (
                                    out["mode_logits"].float().softmax(-1)
                                    if k == "probabilities"
                                    else out[k]
                                )
                                gathered[k].append(val[0].detach().cpu().numpy())
                        shapes = dict(
                            decoded=(0, 6, model.motion.width),
                            context=(0, model.motion.width),
                            trajectory=(0, 6, 10, 2),
                            scale=(0, 6, 10, 2),
                            probabilities=(0, 6),
                            match_logit=(0,),
                        )
                        for k in gathered:
                            values[k] = (
                                np.concatenate(gathered[k])
                                if gathered[k]
                                else np.empty(shapes[k], np.float32)
                            )
                        (future, valid, matched) = typed_labels(
                            raw, times, poses, segments, i, history, classes
                        )
                        values.update(
                            future=future,
                            future_valid=valid,
                            matched=matched,
                            conflict_weight=conflict_weights(
                                history, future, valid, np.array(ego[egoindex[token]])
                            ),
                        )
                        for k in KEYS:
                            parts[k].append(values[k])
                        offsets.append(offsets[-1] + N)
                        ct.append(token)
                    arrays = {k: np.concatenate(v) for (k, v) in parts.items()}
                    arrays.update(tokens=np.array(ct), offsets=np.array(offsets))
                    tmp = dest.with_suffix(".tmp")
                    with tmp.open("wb") as f:
                        np.savez_compressed(f, **arrays)
                    os.replace(tmp, dest)
                    info = dict(
                        tokens=ct,
                        scenes=len(ct),
                        actors=np.bincount(arrays["actor_class"], minlength=3).tolist(),
                        matched=np.bincount(
                            arrays["actor_class"][arrays["matched"]], minlength=3
                        ).tolist(),
                        bytes=dest.stat().st_size,
                    )
                    atomic(meta, info)
                info = json.loads(meta.read_text())
                index[split].extend(
                    (
                        dict(log=log, scene=j, token=t)
                        for (j, t) in enumerate(info["tokens"])
                    )
                )
                counts[split]["scenes"] += info["scenes"]
                done_scenes += info["scenes"]
                written += info["bytes"]
                for key in ("actors", "matched"):
                    counts[split][key] = np.add(counts[split][key], info[key]).tolist()
                estimate = written / max(1, done_scenes) * total / 2**30
                atomic(
                    a.output / "progress.json",
                    dict(
                        scenes=done_scenes,
                        total=total,
                        counts=counts,
                        compressed_GiB=written / 2**30,
                        estimated_total_GiB=estimate,
                        complete=False,
                    ),
                )
                print(
                    f"REPAIR CACHE {split} log{li}/{len(wanted)} scenes={done_scenes}/{total} compressed={written / 2 ** 30:.2f}GiB estimated={estimate:.2f}GiB elapsed={(time.monotonic() - start) / 60:.1f}min",
                    flush=True,
                )
                if stopped[0]:
                    return
    if not a.smoke_scenes and {k: len(v) for (k, v) in index.items()} != {
        "train": 103288
    }:
        raise ValueError("Full training scenes required")
    atomic(a.output / "index.json", index)
    atomic(
        a.output / "complete.json",
        dict(
            complete=True,
            counts=counts,
            width=model.motion.width,
            contract_sha256=sha(cp),
            compressed_GiB=written / 2**30,
        ),
    )
    print("REPAIR CACHE COMPLETE", flush=True)


if __name__ == "__main__":
    main()
