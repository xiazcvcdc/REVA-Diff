import os

"""Raw sensor-only additions to the verified official evaluation reader."""
import gzip, io, json, pickle, time
from pathlib import Path
from collections import OrderedDict
import numpy as np
import torch
from navsim.agents.reva.data.sensors import RoadRawReader as RoadRawReaderShared


ROOT = next(
    parent
    for parent in Path(__file__).resolve().parents
    if (parent / "configs/local.json").is_file()
)
EXP = Path(os.environ.get("REVA_ARTIFACT_ROOT", str(ROOT.parent / "exp")))


class RoadRawReader:
    def __init__(self, data_root):
        self.root = EXP / "sensor_road_mapping_labels"
        self.split = "test"
        self.data_root = Path(data_root)
        self.meta = json.loads((self.root / "test_index.json").read_text())
        self.tokens = self.meta["tokens"]
        self.logs = self.meta["logs"]
        self.index = {t: i for i, t in enumerate(self.tokens)}
        self.grid = json.loads((self.root / "contract.json").read_text())["grid"]
        self.frames = OrderedDict()
        self.remap = OrderedDict()
        self.image_size = (256, 512)
        self.max_points = 80000
        self.train = False
        self.epoch = 0

    __getitem__ = RoadRawReaderShared.__getitem__
