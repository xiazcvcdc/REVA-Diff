import os

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
import argparse, json, time, signal, hashlib, shutil
from pathlib import Path
from training.resources import resolve_artifact
from collections import OrderedDict
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from navsim.agents.reva.data.candidates.joint_selector_cache import (
    file_hash,
    atomic_json,
)

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(os.environ["REVA_ARTIFACT_ROOT"])
SPECS = dict(
    latent=((80, 1024), "float32"),
    local=((80, 8, 2, 192), "float16"),
    generator=((80, 256), "float32"),
    logits=((80, 2, 5), "float32"),
    geometry=((80, 8, 7), "float32"),
    status=((8,), "float32"),
    local_valid=((80, 8), "float32"),
    scene_tokens=((31, 256), "float16"),
    metrics=((80, 6), "float32"),
    reference=((80, 8, 3), "float32"),
    execution=((80, 8, 3), "float32"),
    execution_speed=((80, 8), "float32"),
)


class Source(Dataset):

    def __init__(self, data, sources, rows):
        self.data = data
        self.sources = sources
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        item = dict(self.data[r["source_split"]][r["dataset_index"]])
        record = self.sources[r["source_split"]].records[r["scene_index"]]
        with np.load(record["paths"]["scene_features"]) as z:
            item["generator_bev"] = torch.from_numpy(z["bev"])
        item["cache_id"] = r["cache_id"]
        return item


class Shards:

    def __init__(self, root, sizes):
        self.root = root
        self.sizes = sizes
        self.open = OrderedDict()

    def get(self, key):
        if key not in self.open:
            p = self.root / key
            p.mkdir(exist_ok=True, parents=True)
            n = self.sizes[key]
            a = {}
            for name, (shape, dtype) in dict(SPECS, done=((), "bool")).items():
                dest = p / (name + ".npy")
                a[name] = (
                    np.load(dest, mmap_mode="r+")
                    if dest.exists()
                    else np.lib.format.open_memmap(
                        dest, mode="w+", dtype=dtype, shape=(n,) + shape
                    )
                )
            self.open[key] = a
            if len(self.open) > 8:
                self.open.popitem(last=False)
        self.open.move_to_end(key)
        return self.open[key]


def main():
    from navsim.agents.reva.scoring.candidates.native_bev import (
        load_native_world_scorer,
    )
    from navsim.agents.reva.data.scoring.world_bev_scorer_data import (
        build_datasets,
        collate,
    )
    from navsim.agents.reva.perception.world import load_unified
    from navsim.agents.reva.perception.bev import query_field
    import torch.nn.functional as F, fcntl

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=EXP / "local_scorer_cache_20261111")
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=EXP / "world_bev_scorer_native05m_20261110/epoch_002_raw.ckpt",
    )
    p.add_argument("--train-pools", type=int, choices=(1, 3), default=1)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--smoke-scenes", type=int, default=0)
    p.add_argument("--plan-only", action="store_true")
    a = p.parse_args()
    indices = {
        s: json.loads((EXP / folder / "index.json").read_text())["records"]
        for (s, folder) in [("train", "joint_selector_dataset")]
    }
    split = {
        record["log_name"]: "train"
        for records in indices.values()
        for record in records
    }
    rows = []
    sizes = {}
    for source, records in indices.items():
        for i, record in enumerate(records[: a.smoke_scenes or None]):
            key = (
                source
                + "/"
                + hashlib.sha256(record["log_name"].encode()).hexdigest()[:20]
            )
            for pool in range(a.train_pools if source == "train" else 1):
                j = sizes.get(key, 0)
                sizes[key] = j + 1
                rows.append(
                    dict(
                        token=record["token"],
                        log=record["log_name"],
                        pool=pool,
                        source_split=source,
                        split="test" if source == "test" else split[record["log_name"]],
                        scene_index=i,
                        dataset_index=i * (3 if source == "train" else 1) + pool,
                        shard=key,
                        row=j,
                        cache_id=len(rows),
                    )
                )
    rows.sort(
        key=lambda r: (
            r["source_split"] != "train",
            r["log"],
            r["scene_index"],
            r["pool"],
        )
    )
    for i, r in enumerate(rows):
        r["cache_id"] = i
    perrow = sum(
        (np.prod(shape) * np.dtype(dtype).itemsize for (shape, dtype) in SPECS.values())
    )
    estimated = int(perrow * len(rows))
    plan = dict(
        rows=len(rows),
        train_pools=a.train_pools,
        raw_GiB=estimated / 2**30,
        reserve_GiB=20,
        fields=SPECS,
        frozen="world+adapter+full original representation; train readouts/residual only",
        extra_local_quantization="FP32 interpolation castFP16; online extra branch must use same cast",
        sampling="same per-scene deployment pool0; optional3 pools; log-split holdout",
    )
    if a.plan_only:
        print(json.dumps(plan, indent=2))
        return
    a.output.mkdir(exist_ok=True, parents=True)
    lock = (a.output / ".lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    core = (
        "world_bev_scorer_native.py",
        "world_bev_scorer.py",
        "world_bev_scorer_data.py",
        "unified_world_model.py",
        "sensor_road_mapping.py",
        "lqr_clean_scorer.py",
    )
    contract = dict(
        schema="local_scorer_cache_v1",
        checkpoint=str(a.checkpoint.resolve()),
        checkpoint_sha=file_hash(a.checkpoint),
        writer=file_hash(Path(__file__)),
        source_hashes={
            str(
                resolve_artifact(
                    ROOT / "navsim/agents/diffusiondrivev2" / k
                ).relative_to(ROOT / "navsim/agents/reva")
            ): file_hash(resolve_artifact(ROOT / "navsim/agents/diffusiondrivev2" / k))
            for k in core
        },
        bank_sha=file_hash(EXP / "lqr_execution_evidence/contract.json"),
        index_hashes={
            k: file_hash(EXP / v / "index.json")
            for (k, v) in [("train", "joint_selector_dataset")]
        },
        plan=plan,
        rows=rows,
        smoke=a.smoke_scenes,
        batch_size=a.batch_size,
    )
    cp = a.output / "contract.json"
    if cp.exists() and json.loads(cp.read_text()) != json.loads(json.dumps(contract)):
        raise ValueError("Cache contract changed; choose new output")
    existing = (
        sum((p.stat().st_size for p in (a.output / "shards").rglob("*.npy")))
        if (a.output / "shards").exists()
        else 0
    )
    if shutil.disk_usage(a.output).free < max(0, estimated - existing) + 20 * 2**30:
        raise RuntimeError(
            f"Need ~{max(0, estimated - existing) / 2 ** 30:.1f}GiB plus20GiB reserve; use pool1 or free space"
        )
    atomic_json(cp, contract)
    atomic_json(a.output / "index.json", rows)
    shards = Shards(a.output / "shards", sizes)
    flags = {}
    for key, n in sizes.items():
        path = a.output / "shards" / key / "done.npy"
        flags[key] = (
            np.load(path, mmap_mode="r") if path.exists() else np.zeros(n, bool)
        )
    missing = [r for r in rows if not flags[r["shard"]][r["row"]]]
    print(
        f"LOCAL PLAN rows={len(rows)} missing={len(missing)} raw={estimated / 2 ** 30:.2f}GiB;20GiB reserve; frozen original representations + new local center/corner-mean tokens",
        flush=True,
    )
    if not missing:
        atomic_json(a.output / "complete.json", dict(complete=True, rows=len(rows)))
        print("CACHE ALREADY COMPLETE")
        return
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    (model, saved) = load_native_world_scorer(a.checkpoint, "cuda")
    (world, _) = load_unified(saved["world_checkpoint"], "cuda")
    world.eval().requires_grad_(False)
    captured = {}
    for name, branch in [
        ("execution", model.scorer.base),
        ("reference", model.scorer.reference_base),
    ]:
        original = branch.representation

        def hook(*args, _original=original, _name=name, **kwargs):
            z = _original(*args, **kwargs)
            captured[_name] = z
            return z

        branch.representation = hook
    handle = model.adapter.register_forward_hook(
        lambda mod, inp, out: captured.__setitem__(
            "scene_tokens", torch.cat([out["ego"], out["agents"]], 1)
        )
    )
    (data, sources) = build_datasets(
        EXP,
        EXP / "lqr_execution_evidence",
        EXP / "lqr_boundary_labels_fp32",
        EXP / "lqr_ttc_progress_labels_fp32",
        EXP / "sensor_road_mapping_labels",
        train_only=True,
        allow_partial=bool(a.smoke_scenes),
    )
    loader = DataLoader(
        Source(data, sources, missing),
        batch_size=a.batch_size,
        num_workers=a.workers,
        collate_fn=collate,
        pin_memory=True,
    )
    stop = [False]
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__(0, True))
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))
    start = time.monotonic()
    done = 0
    max_replay = 0.0
    quant = 0.0
    with torch.inference_mode():
        for batch in loader:
            ids = batch["cache_id"].tolist()
            sensors = {
                k: v.cuda(non_blocking=True) for (k, v) in batch["sensors"].items()
            }
            with torch.autocast("cuda", dtype=torch.float16):
                (features, _) = world.encode(sensors)
            features = {k: features[k].float() for k in ("fusion", "decoded")}
            (ref, exe, diag, speed, status) = [
                batch[k].cuda(non_blocking=True)
                for k in (
                    "reference",
                    "execution",
                    "diagnostics",
                    "execution_speed",
                    "status",
                )
            ]
            pred = model(features, status, ref, exe, diag, speed, False)
            (zr, ze) = (captured["reference"], captured["execution"])
            logits = torch.stack(
                [pred["reference_sub_logits"], pred["execution_sub_logits"]], -2
            )
            replay = torch.stack(
                [
                    torch.stack(
                        [
                            branch.heads[k](z).squeeze(-1)
                            for k in ("NC", "DAC", "EP", "TTC", "C")
                        ],
                        -1,
                    )
                    for (branch, z) in [
                        (model.scorer.reference_base, zr),
                        (model.scorer.base, ze),
                    ]
                ],
                -2,
            )
            err = float((replay - logits).abs().max())
            max_replay = max(max_replay, err)
            if err > 1e-05:
                raise ValueError(
                    "Representation replay differs from frozen original heads"
                )
            points = model.scorer.base.footprint(exe)
            native = torch.cat([features["fusion"], features["decoded"]], 1)
            (local, valid) = query_field(
                native, points, dict(model.grid, pixel=model.grid["bev_pixel"])
            )
            local = local * valid[..., None]
            local = torch.stack([local[..., 0, :], local[..., 1:, :].mean(-2)], -2)
            quant = max(quant, float((local - local.half().float()).abs().max()))
            local_valid = valid.float().mean(-1)
            grid = (points / 32)[..., [1, 0]].reshape(len(ref), -1, 1, 2)
            gen = (
                F.grid_sample(batch["generator_bev"].cuda(), grid, align_corners=False)
                .squeeze(-1)
                .transpose(1, 2)
                .reshape(len(ref), 80, 8, 5, 256)
                .mean((-3, -2))
            )
            gv = (points.abs() <= 32).all(-1).float().mean(-1)
            geom = torch.cat(
                [
                    exe[..., :2] / exe.new_tensor([50, 20]),
                    exe[..., 2, None].sin(),
                    exe[..., 2, None].cos(),
                    speed[..., None] / 20,
                    local_valid[..., None],
                    gv[..., None],
                ],
                -1,
            )
            values = dict(
                latent=torch.cat([zr, ze], -1),
                local=local.half(),
                generator=gen,
                logits=logits,
                geometry=geom,
                status=status,
                local_valid=local_valid,
                scene_tokens=captured["scene_tokens"].half(),
                metrics=batch["metrics"],
                reference=ref,
                execution=exe,
                execution_speed=speed,
            )
            values = {k: v.cpu().numpy() for (k, v) in values.items()}
            touched = {}
            for j, i in enumerate(ids):
                r = rows[i]
                arrays = shards.get(r["shard"])
                for k, v in values.items():
                    arrays[k][r["row"]] = v[j]
                touched[r["shard"]] = arrays
            for arrays in touched.values():
                for k in SPECS:
                    arrays[k].flush()
            for i in ids:
                r = rows[i]
                touched[r["shard"]]["done"][r["row"]] = True
                done += 1
            for arrays in touched.values():
                arrays["done"].flush()
            if done % 128 < len(ids) or done == len(missing):
                print(
                    f"LOCAL CACHE {done}/{len(missing)} groups/s={done / max(0.01, time.monotonic() - start):.1f} original_logit_error={max_replay:.2g} local_FP16_abs_error={quant:.3g}",
                    flush=True,
                )
            if stop[0]:
                print("STOP atomic batch committed; same command resumes", flush=True)
                return
    handle.remove()
    atomic_json(
        a.output / "verification.json",
        dict(
            original_head_logit_max_error=max_replay,
            extra_local_FP16_max_abs_error=quant,
            FP32_latent=True,
            extra_branch_online_cast_required=True,
        ),
    )
    atomic_json(
        a.output / "complete.json",
        dict(
            complete=True,
            rows=len(rows),
            seconds=time.monotonic() - start,
            raw_GiB=estimated / 2**30,
        ),
    )
    print("LOCAL CACHE COMPLETE", flush=True)


if __name__ == "__main__":
    main()
