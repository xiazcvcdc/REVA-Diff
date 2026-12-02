import json
import os
from pathlib import Path
import subprocess
import sys

PACKAGE = Path(__file__).resolve().parents[1]
BACKEND = PACKAGE


def settings():
    path = Path(os.environ.get("REVA_CONFIG", PACKAGE / "configs/local.json"))
    data = json.loads(path.read_text())
    roots = {
        "PACKAGE": str(PACKAGE),
        "DATA_ROOT": os.environ.get("REVA_DATA_ROOT", data["data_root"]),
        "ARTIFACT_ROOT": os.environ.get("REVA_ARTIFACT_ROOT", data["artifact_root"]),
    }
    for key in ("DATA_ROOT", "ARTIFACT_ROOT"):
        roots[key] = roots[key].replace("${PACKAGE}", str(PACKAGE))
    data["data_root"] = roots["DATA_ROOT"]
    data["artifact_root"] = roots["ARTIFACT_ROOT"]
    return json.loads(expand_paths(json.dumps(data), roots))


def expand_paths(text, roots=None):
    if roots is None:
        config = settings()
        roots = {
            "PACKAGE": str(PACKAGE),
            "DATA_ROOT": config["data_root"],
            "ARTIFACT_ROOT": config["artifact_root"],
        }
    for name, value in roots.items():
        text = text.replace("${" + name + "}", value)
    return text


def run(script, arguments):
    environment = dict(os.environ)
    environment.update(
        PYTHONPATH=os.pathsep.join([str(BACKEND), str(PACKAGE)]),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        REVA_ARTIFACT_ROOT=settings()["artifact_root"],
        REVA_DATA_ROOT=settings()["data_root"],
    )
    command = [
        sys.executable,
        "-u",
        "-B",
        str(BACKEND / "navsim/planning/script" / script),
    ]
    subprocess.run(
        command + list(map(str, arguments)), cwd=BACKEND, env=environment, check=True
    )


def require_complete(path):
    marker = Path(path) / "complete.json"
    if not marker.exists() or not json.loads(marker.read_text())["complete"]:
        raise RuntimeError("缓存尚未完成，请运行同一命令继续")
