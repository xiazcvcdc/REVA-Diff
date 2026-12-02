import csv
import hashlib
import html
import json
from pathlib import Path

import numpy as np


METRIC_NAMES = [
    "no_collision",
    "drivable_area",
    "progress",
    "ttc",
    "comfort",
    "dir_weighted",
]
VARIANTS = ["coarse", "fine_0", "fine_1", "fine_2"]
COMFORT_NAMES = [
    "longitudinal_acceleration",
    "lateral_acceleration",
    "magnitude_jerk",
    "longitudinal_jerk",
    "yaw_acceleration",
    "yaw_rate",
]
STATE_NAMES = [
    "x",
    "y",
    "heading",
    "velocity_x",
    "velocity_y",
    "acceleration_x",
    "acceleration_y",
    "steering_angle",
    "steering_rate",
    "angular_velocity",
    "angular_acceleration",
]


def clean_json(value):
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean_json(value.tolist())
    if isinstance(value, np.generic):
        return clean_json(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(clean_json(value), ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path, rows, columns=None):
    if columns is None:
        columns = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
