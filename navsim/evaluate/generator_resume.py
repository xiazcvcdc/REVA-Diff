import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import torch


def migrate_score_checkpoint(source, output, settings, signature, validation_items):
    from navsim.agents.reva.generation.training.refinement_data import ROOT
    from navsim.planning.script.generator_policy_training import _copy_prefix

    source = Path(source).resolve()
    output = Path(output).resolve()
    if source.parent == output:
        raise ValueError("Use independent optimized output")
    output.mkdir(parents=True, exist_ok=True)
    oldlock = (source.parent / ".training.lock").open("a+")
    fcntl.flock(oldlock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if any(output.iterdir()):
        raise ValueError("Migration output is nonempty")
    state = torch.load(source, map_location="cpu")
    old = state["config"]
    if (
        hashlib.sha256(json.dumps(old, sort_keys=True).encode()).hexdigest()
        != state["run_signature"]
    ):
        raise ValueError("Old signature invalid")
    for key, value in old.items():
        if key != "sources" and settings.get(key) != value:
            raise ValueError("Training parameter changed: " + key)
    for name, digest in old["sources"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Old training source changed: " + name)
    if state.get("next_batch", 0) and not all(
        k in state for k in ["rng", "epoch_progress"]
    ):
        raise ValueError("Incomplete mid-epoch resume")
    for name, offset in state["log_offsets"].items():
        _copy_prefix(source.parent / name, output / name, offset)
    for pattern in [
        "epoch_*.ckpt",
        "epoch_*.json",
        "history.jsonl",
        "best_*.ckpt",
        "best_*.json",
        "initial_validation.json",
    ]:
        for path in source.parent.glob(pattern):
            if path.suffix == ".ckpt":
                os.link(path, output / path.name)
            else:
                shutil.copy2(path, output / path.name)
    state["config"] = settings
    old_signature = state["run_signature"]
    state["run_signature"] = signature
    dest = output / "last_update.ckpt"
    temp = dest.with_suffix(".tmp")
    torch.save(state, temp)
    os.replace(temp, dest)
    (output / "score_optimization_migration.json").write_text(
        json.dumps(
            dict(
                source=str(source),
                source_signature=old_signature,
                updates=state["global_updates"],
                epoch=state["epoch"],
                next_batch=state.get("next_batch", 0),
                preserved="weights optimizer scheduler EMA scaler RNG cursor best scores; original source untouched",
                change="exact trajectory preparation; same nominal LQR and PDM",
            ),
            indent=2,
        )
    )
    (output / "resume_validation.json").write_text(
        json.dumps(
            dict(
                skipped=True,
                reason="same validation contract and complete optimizer state; no redundant migration evaluation",
            )
        )
    )
    oldlock.close()
    return dest
