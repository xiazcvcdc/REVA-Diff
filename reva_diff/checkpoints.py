import hashlib
import json
import os
from pathlib import Path
import tempfile
from functools import lru_cache

PACKAGE = Path(__file__).resolve().parents[1]
INDEX = PACKAGE / "reva_diff/_internal/checkpoints.json"
_MATERIALIZED = {}
_FINGERPRINTS = {}


@lru_cache(maxsize=1)
def checkpoint_index():
    return json.loads(INDEX.read_text())


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def component_path(name, checkpoint=None):
    import torch

    index = checkpoint_index()
    entry = index["components"][name]
    group = Path(entry["file"]).stem
    initialization = None
    if name in {"g1_selector", "g2_context_encoder", "backbone"}:
        initialization = os.environ.get("REVA_GENERATOR_INITIALIZATION")
    elif name in {"world", "motion"}:
        initialization = os.environ.get("REVA_SCENE_INITIALIZATION")
    source = Path(
        checkpoint
        or initialization
        or os.environ.get(
            "REVA_" + group.upper() + "_CHECKPOINT", PACKAGE / "weights" / entry["file"]
        )
    )
    stat = source.stat()
    signature = (str(source.resolve()), stat.st_size, stat.st_mtime_ns)
    cached = _MATERIALIZED.get((signature, name))
    if cached is not None and cached.is_file():
        return cached
    if signature not in _FINGERPRINTS:
        _FINGERPRINTS[signature] = digest(source)
    folder = (
        Path(tempfile.gettempdir()) / "reva_diff_weights" / _FINGERPRINTS[signature]
    )
    target = folder / entry["name"]
    if target.is_file() and digest(target) == entry["sha256"]:
        _MATERIALIZED[signature, name] = target
        return target
    saved = torch.load(source, map_location="cpu")
    if saved.get("format") != "reva-checkpoint-v1":
        raise ValueError("Unsupported checkpoint format")
    if name not in saved["components"]:
        raise ValueError(f"权重包缺少所需组件 {name}: {source}")
    folder.mkdir(parents=True, exist_ok=True)
    for key, data in saved["components"].items():
        item = index["components"][key]
        expected = saved["component_sha256"][key]
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Corrupt checkpoint component: " + key)
        output = folder / item["name"]
        temporary = output.with_name(output.name + f".{os.getpid()}.tmp")
        temporary.write_bytes(data)
        temporary.replace(output)
        _MATERIALIZED[signature, key] = output
    return target


def resolve_component(path):
    value = str(path)
    index = checkpoint_index()
    for name, entry in index["components"].items():
        if (
            "/reva_diff_weights/" in value and Path(value).name == entry["name"]
        ) or any(
            value == alias or value.endswith("/" + alias) for alias in entry["aliases"]
        ):
            return component_path(name)
    if value.endswith("/kmeans_navsim_traj_20.npy") or value.endswith(
        "/weights/anchors.npy"
    ):
        return PACKAGE / "assets/anchors.npy"
    return Path(path)


def update_checkpoint(output, component, source, base=None):
    import torch

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    initial = output if output.exists() else Path(base)
    saved = torch.load(initial, map_location="cpu")
    if saved.get("format") != "reva-checkpoint-v1":
        raise ValueError("Unsupported checkpoint format")
    data = Path(source).read_bytes()
    saved["components"][component] = data
    saved["component_sha256"][component] = hashlib.sha256(data).hexdigest()
    temporary = output.with_suffix(".tmp")
    torch.save(saved, temporary, pickle_protocol=4)
    temporary.replace(output)
