import json, gzip, pickle, os


import numpy as np
import torch


def sensor_collate(samples):
    out = {
        k: torch.cat([s[k] for s in samples], 0)
        for k in ["image", "intrinsics", "ego_to_camera", "points"]
    }
    out["point_batch"] = torch.cat(
        [
            torch.full((len(s["points"]),), i, dtype=torch.long)
            for i, s in enumerate(samples)
        ]
    )
    return out
