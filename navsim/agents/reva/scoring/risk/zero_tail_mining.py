import numpy as np
import hashlib


def mine(logits, metrics, w, original, split, token, capacity=8):
    p = 1 / (1 + np.exp(-np.clip(logits, -40, 40)))

    gap = w["risks"][0]
    known_nc = (w["risks"][2] > 0) & np.isfinite(gap)
    known_dac = np.asarray(w["supported"], bool) & np.isfinite(w["local_risk"])
    physical_bad = np.stack([gap < 0, w["local_risk"] >= 0.5], -1)
    known = np.stack([known_nc, known_dac], -1)
    pred_bad = p[:, :, :2] < 0.5
    truth = metrics[:, 0] == 0
    miss = np.zeros((2, 80), bool)
    false = np.zeros_like(miss)
    if split == "train":
        for b in range(2):
            miss[b] = (
                truth
                & (~pred_bad[:, b]).all(-1)
                & known.all(-1)
                & (~physical_bad).all(-1)
            )
            false[b] = (~truth) & (pred_bad[:, b] & physical_bad & known).any(-1)
    masks = np.stack([miss, false], 1)
    choice = list(map(int, original))
    origin = [np.array([True, False]), np.array([False, True])]
    rng = np.random.RandomState(int(hashlib.sha256(token.encode()).hexdigest()[:8], 16))
    buckets = [
        rng.permutation(np.flatnonzero(masks[b, k])).tolist()
        for b in range(2)
        for k in range(2)
    ]
    while len(choice) < capacity and any(buckets):
        for bucket in buckets:
            while bucket and bucket[-1] in choice:
                bucket.pop()
            if bucket and len(choice) < capacity:
                i = bucket.pop()
                choice.append(int(i))
                origin.append(masks[:, :, i].any(1))
    while len(choice) < capacity:
        choice.append(-1)
        origin.append(np.zeros(2, bool))
    return (
        np.array(choice, np.int16),
        np.array(origin, bool),
        masks,
        known,
        physical_bad,
    )
