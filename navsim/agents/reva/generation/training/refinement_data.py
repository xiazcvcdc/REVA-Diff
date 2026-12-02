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
from tqdm import tqdm

from omegaconf import OmegaConf
from navsim.planning.training.dataset import load_feature_target_from_pickle

ROOT = next(
    parent
    for parent in Path(__file__).resolve().parents
    if (parent / "configs/local.json").is_file()
)
DATA_ROOT = Path(settings()["data_root"])
DEFAULT_CACHE = (
    Path(os.environ.get("REVA_ARTIFACT_ROOT", str(ROOT.parent / "exp")))
    / "g2_stage1_labels"
)
DEFAULT_BASELINE = (
    Path(os.environ.get("REVA_ARTIFACT_ROOT", str(ROOT.parent / "exp")))
    / "ddv2_paper_diagnostics/samples.csv"
)


def seed_for(token, stream, seed=0):
    value = int.from_bytes(
        hashlib.sha256(f"g2v1:{seed}:{stream}:{token}".encode()).digest()[:4], "little"
    )
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)
    return value


def split_index(data_root, split, progress=False):

    scene = OmegaConf.load(
        ROOT
        / f"navsim/planning/script/config/common/train_test_split/scene_filter/{split}.yaml"
    )
    wanted = set(scene.tokens)
    original = Path(data_root) / "preprocessed/diffusiondrivev2"
    features = original / (
        "training_cache" if split == "navtrain" else "metric_feature_cache"
    )
    metrics = original / ("train_pdm_cache" if split == "navtrain" else "metric_cache")
    entries = {}
    logs = sorted(scene.log_names)
    iterator = tqdm(
        logs, desc=f"Index {split}", unit="log", mininterval=1, disable=not progress
    )
    for log in iterator:
        directory = features / log

        try:
            tokens = os.listdir(directory)
        except FileNotFoundError:
            continue
        for token in sorted(tokens):
            if token in wanted:
                if token in entries:
                    raise ValueError(f"Duplicate token {token}")
                entries[token] = {
                    "token": token,
                    "log_name": log,
                    "split": split,
                    "feature_path": str(directory / token / "transfuser_feature.gz"),
                    "expert_path": str(directory / token / "transfuser_target.gz"),
                    "metric_path": str(
                        metrics / log / "unknown" / token / "metric_cache.pkl"
                    ),
                }
    return entries, wanted


def features_to_device(items, device):
    features = [
        load_feature_target_from_pickle(Path(item["feature_path"])) for item in items
    ]
    return {k: torch.stack([f[k] for f in features]).to(device) for k in features[0]}
