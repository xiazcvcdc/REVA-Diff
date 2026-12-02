import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import numpy as np
import torch
from training.runner import settings


ROOT = next(p for p in Path(__file__).resolve().parents if (p / "navsim").is_dir())
DATA_ROOT = Path(settings()["data_root"])
DEFAULT_CACHE = ROOT / "assets/runtime/generator_initialization"
DEFAULT_BASELINE = ROOT.parent / "exp/ddv2_paper_diagnostics/samples.csv"


def seed_for(token, stream, seed=0):
    value = int.from_bytes(
        hashlib.sha256(f"g2v1:{seed}:{stream}:{token}".encode()).digest()[:4], "little"
    )
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)
    return value
