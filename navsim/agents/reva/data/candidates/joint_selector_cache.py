import hashlib, json, os
from pathlib import Path
import numpy as np


SCHEMA = "joint_selector_v1"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_hash(path):
    from training.resources import resolve_artifact

    path = resolve_artifact(path)
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def array_hash(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w") as f:
        json.dump(value, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def load_array(path, signature=None):
    path = Path(path)
    try:
        integrity = json.loads(path.with_suffix(".integrity.json").read_text())
        if signature is not None and integrity["signature"] != signature:
            return None
        if file_hash(path) != integrity["sha256"]:
            return None
        with np.load(path, allow_pickle=False) as z:
            if str(z["signature"]) != integrity["signature"]:
                return None
            return {k: z[k] for k in z.files if k != "signature"}
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None


def save_array(path, signature, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f, signature=np.asarray(signature), **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)
    atomic_json(
        path.with_suffix(".integrity.json"),
        dict(signature=signature, sha256=file_hash(path), bytes=path.stat().st_size),
    )
