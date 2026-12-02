import os

for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(os.environ["REVA_ARTIFACT_ROOT"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", type=Path, default=EXP / "lqr_execution_evidence")
    p.add_argument("--output", type=Path, default=EXP / "lqr_motion_clusters20")
    p.add_argument("--clusters", type=int, default=20)
    p.add_argument("--seed", type=int, default=20261028)
    p.add_argument("--engineering-smoke", action="store_true")
    a = p.parse_args()
    if a.clusters < 2:
        p.error("At least2 clusters")
    import fcntl
    from threadpoolctl import threadpool_limits
    from navsim.agents.reva.data.candidates.joint_selector_cache import (
        load_array,
        file_hash,
        digest,
        atomic_json,
    )
    from navsim.agents.reva.data.candidates.joint_selector_evidence_data import (
        choices,
        pool_indices,
    )
    from navsim.agents.reva.geometry.training.lqr_execution_core import payload_hash

    threadpool_limits(1)
    bank = a.bank.resolve()
    source = json.loads((bank / "contract.json").read_text())
    complete = json.loads((bank / "complete.json").read_text())
    meta = json.loads((bank / "train/manifest.json").read_text())
    if complete["smoke"] and (not a.engineering_smoke):
        raise ValueError("Smoke bank requires explicit flag")
    if not meta["complete"] or meta["pools"] != 3:
        raise ValueError("Completed3-pool training bank required")
    indexpath = EXP / "joint_selector_dataset/index.json"
    if file_hash(indexpath) != source["indices"]["train"]:
        raise ValueError("Train index changed")
    if any(
        (file_hash(ROOT / name) != sha for (name, sha) in source["sources"].items())
    ):
        raise ValueError("Execution source contract changed")
    records = json.loads(indexpath.read_text())["records"][: len(meta["tokens"])]
    if [r["token"] for r in records] != meta["tokens"]:
        raise ValueError("Train token ordering differs")
    n = len(records)
    groups = 3
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / ".lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    readlock = (bank / ".cache.lock").open("a+")
    fcntl.flock(readlock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    protocol = dict(
        schema="lqr_motion_clusters_v1",
        bank_id=complete["id"],
        tokens=meta["tokens"],
        pools=3,
        clusters=a.clusters,
        seed=a.seed,
        source_script=file_hash(__file__),
        source_index=file_hash(indexpath),
        execution_source_contract=file_hash(bank / "contract.json"),
        representation="8executedXY, global fixed scale x/50 y/20; preserve speeds; strict-PDMS ties seeded",
        zero_policy="all-zero groups ID=-1; retain their natural group fraction",
        smoke=bool(complete["smoke"]),
    )
    if (out / "contract.json").exists() and json.loads(
        (out / "contract.json").read_text()
    ) != protocol:
        raise ValueError("Cluster contract changed; use fresh output")
    atomic_json(out / "contract.json", protocol)
    if (out / "complete.json").exists():
        done = json.loads((out / "complete.json").read_text())
        if file_hash(out / "cluster_ids.npy") != done["labels_sha256"]:
            raise ValueError("Cluster IDs changed")
        print("CLUSTERS COMPLETE", out, flush=True)
        return
    defs = {
        "representatives": ((n, 3, 8, 2), "float32"),
        "best_score": ((n, 3), "float32"),
        "best_local_id": ((n, 3), "uint8"),
        "ties": ((n, 3), "uint16"),
        "done": ((n,), "uint8"),
    }
    arrays = {}
    for key, (shape, dtype) in defs.items():
        dest = out / (key + ".npy")
        if dest.exists():
            arr = np.load(dest, mmap_mode="r+")
            if arr.shape != shape or arr.dtype != np.dtype(dtype):
                raise ValueError("Extraction shape differs")
        else:
            arr = np.lib.format.open_memmap(dest, mode="w+", dtype=dtype, shape=shape)
            arr[:] = 0
            arr.flush()
        arrays[key] = arr
    cached = {
        key: np.load(bank / "train" / (key + ".npy"), mmap_mode="r")
        for key in [
            "execution",
            "diagnostics",
            "ids",
            "reference_hash",
            "payload_hash",
            "initial",
            "done",
        ]
    }
    if not cached["done"].all():
        raise ValueError("Uncommitted train bank")
    started = time.perf_counter()
    committed = []
    new = 0

    def commit():
        if not committed:
            return
        for key in defs:
            if key != "done":
                arrays[key].flush()
        arrays["done"][committed] = 1
        arrays["done"].flush()
        committed.clear()

    print(
        f"Train-only extraction {n} scenes x3={n * 3} groups; labels + existing executions only;1CPU thread",
        flush=True,
    )
    for i, r in enumerate(records):
        if arrays["done"][i]:
            continue
        labels = load_array(r["paths"]["labels"], r["signatures"]["labels"])
        if labels is None or not labels["computed"].all():
            raise ValueError("Invalid labels " + r["token"])
        (g, b, c, d, e) = [
            int(x) for x in choices(r["token"], source["config"]["seed"], 0)
        ]
        ids = np.stack([pool_indices(g), pool_indices(g, b, c), pool_indices(g, d, e)])
        if not np.array_equal(ids, cached["ids"][i]):
            raise ValueError("Group candidate identity differs")
        rh = cached["reference_hash"][i].decode()
        if (
            payload_hash(
                cached["execution"][i],
                cached["diagnostics"][i],
                ids.astype(np.uint16),
                rh,
                cached["initial"][i],
            )
            != cached["payload_hash"][i].decode()
        ):
            raise ValueError("Execution payload damaged")
        score = labels["metrics"][ids, 0]
        if not np.isfinite(score).all() or not ((score >= 0) & (score <= 1)).all():
            raise ValueError("Invalid PDMS")
        for j in range(3):
            best = score[j].max()
            tied = np.flatnonzero(score[j] == best)
            seed = int.from_bytes(
                hashlib.sha256(f"{a.seed}:{r['token']}:{j}".encode()).digest()[:8],
                "little",
            )
            local = int(tied[np.random.default_rng(seed).integers(len(tied))])
            arrays["best_score"][i, j] = best
            arrays["best_local_id"][i, j] = local
            arrays["ties"][i, j] = len(tied)
            arrays["representatives"][i, j] = cached["execution"][i, j, local, :, :2]
        committed.append(i)
        new += 1
        if len(committed) >= 256:
            commit()
        if new == 1 or new % 1000 == 0:
            elapsed = time.perf_counter() - started
            print(
                f"Extract {int(arrays['done'].sum()) + len(committed)}/{n} scenes; new={new};{new / max(elapsed, 0.001):.1f}scenes/s elapsed={elapsed:.1f}s",
                flush=True,
            )
    commit()
    best = np.asarray(arrays["best_score"]).reshape(-1)
    xy = np.asarray(arrays["representatives"]).reshape(-1, 8, 2)
    usable = best > 1e-07
    if usable.sum() < a.clusters:
        raise ValueError("Too few positive groups for requested clusters")
    x = (xy[usable] / np.array([50, 20], np.float32)).reshape(-1, 16)
    print(
        f"KMEANS positive={len(x)} allzero={int((~usable).sum())} K={a.clusters};1CPU thread",
        flush=True,
    )
    from sklearn.cluster import MiniBatchKMeans

    km = MiniBatchKMeans(
        n_clusters=a.clusters,
        batch_size=4096,
        n_init=10,
        max_iter=100,
        random_state=a.seed,
        reassignment_ratio=0.001,
    )
    ids = np.full(len(best), -1, np.int16)
    ids[usable] = km.fit_predict(x).astype(np.int16)
    counts = np.bincount(ids[usable], minlength=a.clusters)
    if not counts.all():
        raise RuntimeError("Empty motion cluster; no equal-cluster sampler published")
    for name, val in [
        ("cluster_ids", ids),
        (
            "centers",
            km.cluster_centers_.reshape(-1, 8, 2) * np.array([50, 20], np.float32),
        ),
    ]:
        with (out / (name + ".tmp")).open("wb") as f:
            np.save(f, val)
        (out / (name + ".tmp")).replace(out / (name + ".npy"))
    logs = np.repeat(np.asarray([r["log_name"] for r in records]), 3)
    scenes = np.repeat(np.arange(n), 3)
    stats = []
    for k in range(a.clusters):
        mask = ids == k
        stats.append(
            dict(
                cluster=k,
                groups=int(mask.sum()),
                unique_scenes=int(len(np.unique(scenes[mask]))),
                unique_logs=int(len(np.unique(logs[mask]))),
                mean_best_PDMS=float(best[mask].mean() * 100),
                min_best_PDMS=float(best[mask].min() * 100),
                mean_tied_best=float(
                    np.asarray(arrays["ties"]).reshape(-1)[mask].mean()
                ),
                expected_draws_per_epoch=float(usable.sum() / a.clusters),
                mean_repeats=float(usable.sum() / a.clusters / mask.sum()),
            )
        )
    atomic_json(
        out / "summary.json",
        dict(
            scenes=n,
            groups=n * 3,
            all_zero_groups=int((~usable).sum()),
            clusters=stats,
            seconds=time.perf_counter() - started,
            seed=a.seed,
        ),
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (fig, axes) = plt.subplots(
        int(np.ceil(a.clusters / 5)),
        5,
        figsize=(15, 3 * int(np.ceil(a.clusters / 5))),
        squeeze=False,
    )
    rng = np.random.default_rng(a.seed)
    for k, ax in enumerate(axes.flat):
        if k >= a.clusters:
            ax.axis("off")
            continue
        members = np.flatnonzero(ids == k)
        for t in rng.choice(members, min(40, len(members)), replace=False):
            ax.plot(
                np.r_[0, xy[t, :, 0]], np.r_[0, xy[t, :, 1]], color="gray", alpha=0.12
            )
        center = km.cluster_centers_[k].reshape(8, 2) * [50, 20]
        ax.plot(np.r_[0, center[:, 0]], np.r_[0, center[:, 1]], "o-", color="red")
        ax.set_title(f"cluster{k}: n={len(members)}")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "centers.png", dpi=120)
    plt.close(fig)
    atomic_json(
        out / "complete.json",
        dict(
            bank_id=complete["id"],
            signature=digest(protocol),
            labels_sha256=file_hash(out / "cluster_ids.npy"),
            groups=n * 3,
            clusters=a.clusters,
            smoke=protocol["smoke"],
        ),
    )
    print("CLUSTERS COMPLETE", out, flush=True)


if __name__ == "__main__":
    main()
