import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil


def relocate_manifest(manifest, data_root):

    data_root = Path(data_root)
    old = Path(manifest["data_root"])
    if not data_root.is_dir():
        raise FileNotFoundError(f"Dataset is not mounted: {data_root}")
    result = copy.deepcopy(manifest)
    if old != data_root:
        for split in ["train_items", "validation_items"]:
            for item in result[split]:
                for key in ["feature_path", "expert_path", "metric_path"]:
                    item[key] = str(data_root / Path(item[key]).relative_to(old))
        result["data_root"] = str(data_root)
        print(f"Dataset path remap (in memory only): {old} -> {data_root}", flush=True)
    for key in ["feature_path", "expert_path", "metric_path"]:
        if not Path(result["train_items"][0][key]).is_file():
            raise FileNotFoundError(result["train_items"][0][key])
    return result


def random_validation(manifest, count, seed, output):
    import numpy as np
    from omegaconf import OmegaConf
    from navsim.agents.reva.generation.training.refinement_data import ROOT, split_index
    from navsim.evaluate.diagnostic_reporting import sha256_file

    official = (
        ROOT
        / "navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml"
    )
    population = sorted(set(OmegaConf.load(official).tokens))
    if not 1 <= count <= len(population):
        raise ValueError("Requested subset exceeds official navtest")

    tokens = sorted(
        np.random.default_rng(seed).choice(population, count, replace=False).tolist()
    )
    protocol = dict(
        split="navtest",
        sampling="uniform_without_replacement_from_all_official_tokens",
        seed=seed,
        count=count,
        population_count=len(population),
        official_split_sha256=sha256_file(official),
        tokens_sha256=hashlib.sha256("\n".join(tokens).encode()).hexdigest(),
    )
    saved = Path(output) / "validation_subset.json"
    if saved.exists():
        record = json.loads(saved.read_text())
        if {
            k: v for k, v in record["protocol"].items() if k != "driving_logs"
        } != protocol or [i["token"] for i in record["items"]] != tokens:
            raise ValueError("Existing fixed validation subset changed")
        items = record["items"]
        original = Path(manifest["data_root"]) / "preprocessed/diffusiondrivev2"
        official_logs = set(OmegaConf.load(official).log_names)
        for item in items:
            log, token = item["log_name"], item["token"]
            expected = dict(
                token=token,
                log_name=log,
                split="navtest",
                feature_path=str(
                    original
                    / "metric_feature_cache"
                    / log
                    / token
                    / "transfuser_feature.gz"
                ),
                expert_path=str(
                    original
                    / "metric_feature_cache"
                    / log
                    / token
                    / "transfuser_target.gz"
                ),
                metric_path=str(
                    original
                    / "metric_cache"
                    / log
                    / "unknown"
                    / token
                    / "metric_cache.pkl"
                ),
            )
            if item != expected or log not in official_logs:
                raise ValueError("Cached validation paths changed")
    else:
        index, wanted = split_index(manifest["data_root"], "navtest", progress=True)
        if wanted != set(population) or set(index) != wanted:
            raise ValueError(
                "Incomplete official navtest feature index; no silent replacement allowed"
            )
        items = [index[token] for token in tokens]
        print(
            f"Checking cache files for {count}/{len(population)} uniformly sampled navtest frames...",
            flush=True,
        )
        for number, item in enumerate(items, 1):
            for key in ["feature_path", "expert_path", "metric_path"]:
                if not Path(item[key]).is_file():
                    raise FileNotFoundError(item[key])
            if number % 250 == 0:
                print(f"Validation cache check {number}/{count}", flush=True)
    train = set(i["token"] for i in manifest["train_items"])
    if train & set(tokens):
        raise ValueError("Train/navtest token overlap")
    protocol["driving_logs"] = len(set(i["log_name"] for i in items))

    if saved.exists() and json.loads(saved.read_text())["protocol"] != protocol:
        raise ValueError("Validation log membership changed")
    return items, protocol


def _copy_prefix(source, destination, length):
    if source.stat().st_size < length:
        raise ValueError(f"Truncated committed log: {source}")
    temporary = destination.with_suffix(".tmp")
    with source.open("rb") as src, temporary.open("wb") as dst:
        remaining = length
        while remaining:
            block = src.read(min(1024 * 1024, remaining))
            if not block:
                raise ValueError(f"Incomplete log prefix: {source}")
            dst.write(block)
            remaining -= len(block)
        dst.flush()
        os.fsync(dst.fileno())
    os.replace(temporary, destination)


class ResumeBatchSampler:

    def __init__(self, batch_sampler):
        self.batch_sampler = batch_sampler
        self.skip = 0

    def __len__(self):
        return max(0, len(self.batch_sampler) - self.skip)

    def __iter__(self):
        from itertools import islice

        return islice(iter(self.batch_sampler), self.skip, None)
