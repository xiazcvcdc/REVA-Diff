import json
from collections import OrderedDict
from pathlib import Path
import numpy as np
import torch

KEYS = (
    "history",
    "history_valid",
    "decoded",
    "context",
    "trajectory",
    "scale",
    "probabilities",
    "match_logit",
    "actor_class",
    "future",
    "future_valid",
    "matched",
    "conflict_weight",
)


class RepairDataset:
    def __init__(self, root, split):
        self.root = Path(root)
        self.split = split
        self.rows = json.loads((self.root / "index.json").read_text())[split]
        self.logs = OrderedDict()

    def __len__(self):
        return len(self.rows)

    def preload(self, max_gib=20):

        used = 0
        for log in dict.fromkeys(x["log"] for x in self.rows):
            with np.load(
                self.root / self.split / (log + ".npz"), allow_pickle=False
            ) as z:
                arrays = {k: z[k] for k in ("tokens", "offsets") + KEYS}
            used += sum(x.nbytes for x in arrays.values())
            if used > max_gib * 2**30:
                raise MemoryError(
                    "Motion cache exceeds RAM budget; omit --preload-cache"
                )
            self.logs[log] = arrays
        self.preloaded = True
        return used / 2**30

    def __getstate__(self):
        d = self.__dict__.copy()
        d["logs"] = OrderedDict()
        return d

    def __getitem__(self, i):
        row = self.rows[i]
        log = row["log"]
        if log not in self.logs:
            with np.load(
                self.root / self.split / (log + ".npz"), allow_pickle=False
            ) as z:
                self.logs[log] = {k: z[k] for k in ("tokens", "offsets") + KEYS}
            if not getattr(self, "preloaded", False) and len(self.logs) > 2:
                self.logs.popitem(last=False)
        a = self.logs[log]
        j = row["scene"]
        lo, hi = a["offsets"][j : j + 2]
        if str(a["tokens"][j]) != row["token"]:
            raise ValueError("Cache token mismatch")
        return dict(token=row["token"], **{k: np.array(a[k][lo:hi]) for k in KEYS})


def collate(samples):
    B = len(samples)
    N = max(1, max(len(s["history"]) for s in samples))
    out = {}
    for k in KEYS:
        template = samples[0][k]
        out[k] = torch.zeros(
            (B, N, *template.shape[1:]), dtype=torch.from_numpy(template).dtype
        )
    out["actor_valid"] = torch.zeros(B, N, dtype=torch.bool)
    out["tokens"] = []
    for i, s in enumerate(samples):
        n = len(s["history"])
        out["actor_valid"][i, :n] = True
        out["tokens"].append(s["token"])
        for k in KEYS:
            out[k][i, :n] = torch.as_tensor(s[k])
    return out


def typed_labels(raw, times, poses, segments, anchor, history, classes):
    from scipy.optimize import linear_sum_assignment
    from navsim.agents.reva.tracking.base import rotation

    N = len(history)
    future = np.zeros((N, 10, 2), np.float32)
    valid = np.zeros((N, 10), bool)
    matched = np.zeros(N, bool)
    identity = np.full(N, "", dtype="<U64")
    ann = raw[anchor]["anns"]
    gt = np.asarray(ann["gt_boxes"])
    names = np.asarray(ann["gt_names"])
    ids = np.asarray(ann["track_tokens"]).astype(str)
    for cls, name in ((0, "vehicle"), (1, "pedestrian"), (2, "bicycle")):
        pp = np.flatnonzero(classes == cls)
        gg = np.flatnonzero(names == name)
        if not len(pp) or not len(gg):
            continue
        distance = np.linalg.norm(
            history[pp, -1, :2][:, None, :] - gt[gg, :2][None, :, :], axis=-1
        )
        (ii, jj) = linear_sum_assignment(np.where(distance <= 2, distance, 1000000.0))
        for i, j in zip(ii, jj):
            if distance[i, j] <= 2:
                matched[pp[i]] = True
                identity[pp[i]] = ids[gg[j]]
    R = rotation(poses[anchor, 2])
    origin = poses[anchor, :2]
    for step in range(10):
        target = times[anchor] + int((step + 1) * 500000.0)
        k = int(np.argmin(abs(times - target)))
        if abs(times[k] - target) > 100000 or segments[k] != segments[anchor]:
            continue
        a = raw[k]["anns"]
        lookup = {str(t): j for (j, t) in enumerate(a["track_tokens"])}
        boxes = np.asarray(a["gt_boxes"])
        for i, key in enumerate(identity):
            j = lookup.get(key)
            if matched[i] and j is not None:
                future[i, step] = (
                    boxes[j, :2] @ rotation(poses[k, 2]).T + poses[k, :2] - origin
                ) @ R
                valid[i, step] = True
    return (future, valid, matched)


def conflict_weights(history, future, valid, execution):
    """GT-derived TRAINING/diagnostic weights, never accepted by model forward.

    All available training pools/candidates participate; no test bad-case list.
    """
    N = len(history)
    w = np.ones((N, 10), np.float32)
    if not N:
        return w
    ego = np.asarray(execution).reshape(-1, 8, 3)
    center = ego[..., :2] + 1.461 * np.stack(
        [np.cos(ego[..., 2]), np.sin(ego[..., 2])], -1
    )
    radius = np.linalg.norm(history[:, -1, 4:6], axis=-1) / 2 + 3.0
    distance = (
        np.linalg.norm(future[:, None, :8] - center[None], axis=-1)
        - radius[:, None, None]
    )
    closest = distance.min(1).clip(0)
    w[:, :8] += 2 * np.exp(-0.5 * (closest / 4.0) ** 2) * valid[:, :8]
    return w


from navsim.agents.reva.data.typed_histories import typed_histories
