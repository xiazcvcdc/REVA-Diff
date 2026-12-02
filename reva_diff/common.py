import importlib
import hashlib
import json
import os
import sys
from training.runner import expand_paths
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
REPO = PACKAGE
EXP = PACKAGE / "assets/runtime"
INTERNAL = PACKAGE / "reva_diff/_internal"


def bootstrap(training_only=False):
    if str(PACKAGE) not in sys.path:
        sys.path.insert(0, str(PACKAGE))
    os.environ["PYTHONPATH"] = (
        str(PACKAGE) + os.pathsep + os.environ.get("PYTHONPATH", "")
    )
    for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
        os.environ[key] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    prepare_runtime_metadata(training_only=training_only)

    navsim = importlib.import_module("navsim")
    if not Path(navsim.__file__).resolve().is_relative_to(PACKAGE):
        raise RuntimeError("Another NAVSIM checkout is already imported")
    return PACKAGE


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def config():
    from .checkpoints import component_path

    prepare_runtime_metadata()
    data = json.loads(expand_paths((INTERNAL / "frozen.json").read_text()))
    data["weights"] = {
        name: str(component_path(name))
        for name in [
            "g1_selector",
            "g2",
            "g2_context_encoder",
            "backbone",
            "world",
            "native",
            "motion",
            "pair",
            "zero",
        ]
    }
    data["weights"]["anchors"] = str(PACKAGE / "assets/anchors.npy")
    return data


def prepare_runtime_metadata(training_only=False):
    from .checkpoints import resolve_component

    if training_only:
        name = "generator_initialization/manifest.json"
        templates = {name: (EXP / name).read_text()}
    else:
        templates = json.loads((INTERNAL / "runtime.json").read_text())
    index = json.loads((INTERNAL / "checkpoints.json").read_text())
    for name, template in templates.items():
        target = EXP / name
        text = expand_paths(template)

        def relocate(value):
            if isinstance(value, dict):
                return {key: relocate(item) for key, item in value.items()}
            if isinstance(value, list):
                return [relocate(item) for item in value]
            if isinstance(value, str) and value.startswith("/"):
                return str(resolve_component(value))
            return value

        text = json.dumps(relocate(json.loads(text)), indent=2) + "\n"
        if not target.exists() or target.read_text() != text:
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(f".{os.getpid()}.tmp")
            temporary.write_text(text)
            temporary.replace(target)
