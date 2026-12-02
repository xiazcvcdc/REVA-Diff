import json, fcntl, shutil, os
from pathlib import Path
import numpy as np
import torch
from navsim.agents.reva.data.scoring.scorer_data import file_hash, atomic_json


def load_mapped(cache, split):
    cache = Path(cache)
    index = json.load(open(cache / "index.json"))[split]
    rows = {}
    for i, r in enumerate(index):
        rows.setdefault(r["log"], []).append((i, r["token"]))
    root = cache / "mapped_v1" / split
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / ".lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("WAIT ongoing mmap conversion " + split, flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
    paths = [cache / split / (log + ".npz") for log in rows]
    sources = [
        dict(name=p.name, size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns)
        for p in paths
    ]
    first = paths[0]
    with np.load(first) as z:
        specs = {
            k: dict(shape=[len(index), *z[k].shape[1:]], dtype=z[k].dtype.str)
            for k in z.files
            if k != "tokens"
        }
    contract = dict(
        schema="diverse_cache_mapped_v1",
        source_contract=file_hash(cache / "contract.json"),
        index=file_hash(cache / "index.json"),
        split=split,
        sources=sources,
        specs=specs,
    )
    cp = root / "contract.json"
    if cp.exists() and json.load(open(cp)) != contract:
        raise ValueError(
            "Mapped source/layout changed; preserve old mapping and use new layout"
        )
    estimate = sum(
        np.prod(v["shape"]) * np.dtype(v["dtype"]).itemsize for v in specs.values()
    )
    existing = sum(p.stat().st_size for p in root.glob("*.npy"))
    if shutil.disk_usage(root).free < max(0, estimate - existing) + 8 * 2**30:
        raise RuntimeError("Need remaining mmap layout bytes plus8GiB reserve")
    atomic_json(cp, contract)
    donepath = root / "done.npy"
    done = (
        np.load(donepath, mmap_mode="r+")
        if donepath.exists()
        else np.lib.format.open_memmap(
            donepath, mode="w+", dtype=bool, shape=(len(rows),)
        )
    )
    arrays = {}
    for k, v in specs.items():
        path = root / (k + ".npy")
        arrays[k] = (
            np.load(path, mmap_mode="r+")
            if path.exists()
            else np.lib.format.open_memmap(
                path, mode="w+", dtype=v["dtype"], shape=tuple(v["shape"])
            )
        )
        if arrays[k].shape != tuple(v["shape"]) or arrays[k].dtype.str != v["dtype"]:
            raise ValueError("Bad mapped shape " + k)
    for j, (log, entries) in enumerate(rows.items()):
        if done[j]:
            continue
        ids = np.array([i for i, t in entries])
        tokens = [t for i, t in entries]
        with np.load(cache / split / (log + ".npz")) as z:
            if list(z["tokens"]) != tokens:
                raise ValueError("Token order changed")
            for k, a in arrays.items():
                v = z[k]
                a[ids] = v
                a.flush()
                if not np.array_equal(a[ids[[0, -1]]], v[[0, -1]]):
                    raise ValueError("Mapped parity failed " + k)
        done[j] = True
        done.flush()
        if (j + 1) % 50 == 0 or j + 1 == len(rows):
            print(
                f"MMAP {split} logs{j+1}/{len(rows)}; on local SSD, per-log exact endpoint verification",
                flush=True,
            )
    assert done.all()
    atomic_json(
        root / "complete.json",
        dict(rows=len(index), fields=list(specs), bytes=int(estimate), complete=True),
    )
    arrays.clear()
    del done

    result = {
        k: torch.from_numpy(np.load(root / (k + ".npy"), mmap_mode="c")) for k in specs
    }
    fcntl.flock(lock, fcntl.LOCK_UN)
    lock.close()
    return (
        result,
        np.array([r["token"] for r in index]),
        np.array([r["log"] for r in index]),
    )
