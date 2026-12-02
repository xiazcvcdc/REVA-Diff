import gzip, json, os, pickle, sqlite3, time, zlib
from pathlib import Path
from collections import OrderedDict
import numpy as np
import torch

from navsim.agents.reva.data.candidates.reference_candidate_data import RoadRawReader

CLASSES = ("vehicle", "pedestrian", "bicycle", "static_object")
CLASS_MAP = dict(
    vehicle=0,
    pedestrian=1,
    bicycle=2,
    traffic_cone=3,
    barrier=3,
    czone_sign=3,
    generic_object=3,
)


class DetectionSensors(RoadRawReader):
    def __init__(self, root, split, train, image_size, max_points):
        self.root = Path(root)
        self.split = split
        self.train = train
        self.epoch = 0
        source = json.loads((self.root / "contract.json").read_text())
        self.data_root = Path(source["data_root"])
        self.grid = source["grid"]
        self.meta = json.loads((self.root / (split + "_index.json")).read_text())
        self.tokens = self.meta["tokens"]
        self.logs = self.meta["logs"]
        self.frames = OrderedDict()
        self.remap = OrderedDict()
        self.image_size = tuple(image_size)
        self.max_points = max_points
