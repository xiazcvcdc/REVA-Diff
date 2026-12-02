import os

"""Read-only production feature reuse and training-only future supervision."""
import json, hashlib
from pathlib import Path

import numpy as np
import torch


ROOT = next(
    parent
    for parent in Path(__file__).resolve().parents
    if (parent / "configs/local.json").is_file()
)
EXP = Path(os.environ.get("REVA_ARTIFACT_ROOT", str(ROOT.parent / "exp")))
FIELDS = (
    "latent",
    "logits",
    "geometry",
    "status",
    "scene_tokens",
    "reference",
    "execution",
    "execution_speed",
    "metrics",
    "done",
)


def file_hash(p):
    from training.resources import resolve_artifact

    return hashlib.sha256(resolve_artifact(p).read_bytes()).hexdigest()


def atomic_json(path, value):
    import os

    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(tmp, path)


def audit_cache(cache, smoke=0, train_only=False):
    cache = Path(cache)
    contract = json.loads((cache / "contract.json").read_text())
    if not json.loads((cache / "complete.json").read_text())["complete"]:
        raise ValueError("Frozen feature cache incomplete")
    if file_hash(contract["checkpoint"]) != contract["checkpoint_sha"]:
        raise ValueError("Frozen scorer changed")
    for name, digest in contract["source_hashes"].items():
        if file_hash(ROOT / "navsim/agents/reva" / name) != digest:
            from training.resources import verify_source_migration

            verify_source_migration(
                name, digest, file_hash(ROOT / "navsim/agents/reva" / name)
            )
    if file_hash(EXP / "lqr_execution_evidence/contract.json") != contract["bank_sha"]:
        raise ValueError("LQR candidate version differs")
    rows = json.loads((cache / "index.json").read_text())
    groups = {
        k: [r for r in rows if r["source_split"] == k and r["pool"] == 0]
        for k in (("train",) if train_only else ("train", "test"))
    }
    if not smoke and {k: len(v) for k, v in groups.items()} != (
        {"train": 103288} if train_only else {"train": 103288, "test": 12146}
    ):
        raise ValueError(
            "Require all original103288/12146 scenes, one deployment pool each"
        )
    if not train_only and {r["token"] for r in groups["train"]} & {
        r["token"] for r in groups["test"]
    }:
        raise ValueError("Train/test token overlap")
    if not train_only and {r["log"] for r in groups["train"]} & {
        r["log"] for r in groups["test"]
    }:
        raise ValueError("Train/test log overlap")
    if train_only:
        groups = {"train": groups["train"]}
        rows = [r for r in rows if r["source_split"] == "train"]
    for shard in dict.fromkeys(r["shard"] for r in rows):
        for key in FIELDS:
            path = cache / "shards" / shard / (key + ".npy")
            if not path.is_file():
                raise FileNotFoundError(path)
        if not np.load(cache / "shards" / shard / "done.npy", mmap_mode="r").all():
            raise ValueError("Uncommitted feature rows " + shard)
    for split in groups:
        if len({r["token"] for r in groups[split]}) != len(groups[split]):
            raise ValueError("Duplicate tokens")
        if smoke:
            groups[split] = groups[split][:smoke]
    return groups, dict(
        cache_contract_sha=file_hash(cache / "contract.json"),
        checkpoint=contract["checkpoint"],
        checkpoint_sha=contract["checkpoint_sha"],
        counts={k: len(v) for k, v in groups.items()},
        all_train_used=not bool(smoke),
        held_out_train=0,
        test_role="none" if train_only else "legacy development evaluation",
        new_dense_BEV_cache=False,
    )
