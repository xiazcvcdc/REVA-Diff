import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"
import argparse, hashlib, itertools, json, multiprocessing as mp, random, shutil, signal, time
from pathlib import Path
from collections import OrderedDict

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(os.environ.get("REVA_ARTIFACT_ROOT", str(ROOT.parent / "exp")))
S = None
CACHE = OrderedDict()


def factor(p):
    return p[..., 0] * p[..., 1] * (5 * p[..., 2] + 5 * p[..., 3] + 2 * p[..., 4]) / 12


def load_world_evidence(folder, tokens):
    paths = sorted((Path(folder) / "logs").glob("*.npz"))
    lookup = {str(t): i for i, t in enumerate(tokens)}
    seen = np.zeros(len(tokens), bool)
    arrays = {}
    names = ["local_risk", "margin", "lower", "upper", "supported", "risks"]
    for path in paths:
        with np.load(path) as z:
            ids = np.array([lookup[str(t)] for t in z["tokens"]])
            if seen[ids].any():
                raise ValueError("Duplicate world evidence tokens")
            for k in names:
                v = z[k]
                if k not in arrays:
                    arrays[k] = np.empty((len(tokens),) + v.shape[1:], dtype=v.dtype)
                arrays[k][ids] = v
            seen[ids] = True
    if not seen.all():
        raise ValueError(f"Incomplete world evidence: {seen.sum()}/{len(tokens)}")
    return arrays


def prepare(prediction, evidence):
    global S
    with np.load(prediction) as z:
        source = {
            k: z[k]
            for k in [
                "tokens",
                "metrics",
                "reference_subscores",
                "execution_subscores",
                "reference_factor",
                "execution_factor",
                "blend_factor",
            ]
        }
    if len(source["tokens"]) != 12146:
        raise ValueError("Require full12146 scenes")
    verified = json.loads(
        (EXP / "exact_lqr_comfort_fusion_e10/verification.json").read_text()
    )
    if not verified["all_equal"]:
        raise ValueError("Known ego comfort not verified")
    world = load_world_evidence(evidence, source["tokens"])
    r = np.arange(len(source["tokens"]))
    base = source["blend_factor"].argmax(1)
    S = dict(
        source=source,
        world=world,
        r=r,
        baseline=base,
        before=source["metrics"][r, base],
        comfort=source["metrics"][..., 5],
    )
    CACHE.clear()
