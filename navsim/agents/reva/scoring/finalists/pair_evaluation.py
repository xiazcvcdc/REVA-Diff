import numpy as np
import torch


def inputs(d, ids, device):
    return {
        k: torch.empty(1, device=device) if k == "new" else d[k][ids].to(device)
        for k in ["numeric", "old", "new", "visible", "paths"]
    }


@torch.no_grad()
def evaluate(m, d, device, bs):
    m.eval()
    scores = []
    probs = []
    for lo in range(0, len(d["labels"]), bs):
        p = m(inputs(d, slice(lo, lo + bs), device))
        scores.append(p["score"].cpu().numpy())
        probs.append(p["logits"].sigmoid().cpu().numpy())
    score = np.concatenate(scores)
    prob = np.concatenate(probs)
    y = d["labels"].numpy()
    choices = d["choices"].numpy()
    pick = np.where(score[:, 0] > score[:, 1], 0, 1)
    r = np.arange(len(y))
    v = y[r, pick]
    b = y[:, 1]
    gain = v[:, 0] - b[:, 0]
    gap = y[:, 0, 0] - y[:, 1, 0]
    g = np.where(abs(gap) <= 1e-07, 0, np.where(gap > 0, 1, 2))
    correct = abs(v[:, 0] - y[..., 0].max(1)) <= 1e-07
    unequal = g != 0
    groups = {}
    for k, name in enumerate(["equal", "reference_better", "execution_better"]):
        mask = g == k
        groups[name] = dict(
            n=int(mask.sum()),
            accuracy=float(correct[mask].mean()) if mask.any() else None,
            net=float(gain[mask].astype(float).sum() / len(y) * 100),
            changed=int(((choices[r, pick] != choices[:, 1]) & mask).sum()),
        )
    metric = dict(
        PDMS=float(v[:, 0].astype(float).mean() * 100),
        gain_vs_execution=float(gain.astype(float).mean() * 100),
        zero=int((v[:, 0] == 0).sum()),
        NC=int((v[:, 1] == 0).sum()),
        DAC=int((v[:, 2] == 0).sum()),
        TTC=int((v[:, 4] < 1 - 1e-07).sum()),
        rescued=int(((b[:, 0] == 0) & (v[:, 0] > 0)).sum()),
        introduced=int(((b[:, 0] > 0) & (v[:, 0] == 0)).sum()),
        changed=int((choices[r, pick] != choices[:, 1]).sum()),
        better=int((gain > 1e-07).sum()),
        worse=int((gain < -1e-07).sum()),
        accuracy=float(correct[unequal].mean()) if unequal.any() else None,
        unique_count=int(unequal.sum()),
        groups=groups,
        subscore_MAE=list(map(float, abs(prob - y[..., 1:]).mean((0, 1)))),
    )
    return (metric, score, prob, choices[r, pick])
