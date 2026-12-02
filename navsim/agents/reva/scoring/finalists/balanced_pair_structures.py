

import itertools
import numpy as np
import torch

import torch.nn.functional as F
from navsim.agents.reva.scoring.finalists.candidate_pair_features import (
    CandidateComparisonBase,
)
from navsim.agents.reva.scoring.finalists.candidate_pair_features import factor


class StructureScorer(CandidateComparisonBase):
    """使用已验证的 GRU 配方比较两条推荐，保留原始参数命名。"""

    def __init__(self, mean, std, config):
        if config["recipe"] != "gru":
            raise ValueError("发布流程只支持 GRU 比较器")
        base = dict(
            config, bev="old", layers=1, relation=False, temporal="gru", keytime=None
        )
        super().__init__(len(mean), mean, std, base)
        self.recipe = "gru"

    def forward(self, inputs):
        output = super().forward(inputs)
        probability = output["logits"].sigmoid()
        output["score"] = factor(
            torch.cat([probability[..., :4], inputs["numeric"][..., 18:19].float()], -1)
        )
        return output


def epoch_order(labels, epoch, ratio, samples):
    diff = labels[:, 0, 0] - labels[:, 1, 0]
    g = torch.where(diff.abs() <= 1e-7, 0, torch.where(diff > 0, 1, 2))
    gen = torch.Generator().manual_seed(20261113 + epoch)
    if ratio == "natural":
        return (
            torch.randperm(len(labels), generator=gen)[:samples]
            if samples <= len(labels)
            else torch.randint(len(labels), (samples,), generator=gen)
        ), g
    present = [k for k in range(3) if (g == k).any()]
    weights = torch.tensor([ratio[k] for k in present], dtype=torch.float64)
    counts = torch.multinomial(weights, samples, replacement=True, generator=gen)
    parts = []
    for j, k in enumerate(present):
        pool = torch.where(g == k)[0]
        n = int((counts == j).sum())
        parts.append(pool[torch.randint(len(pool), (n,), generator=gen)])
    order = torch.cat(parts)
    return order[torch.randperm(len(order), generator=gen)], g


def objective(out, y, choices):
    target = y[..., 1:].float()
    bce = F.binary_cross_entropy_with_logits(
        out["logits"], target, reduction="none"
    ).mean(-1)
    hard = (
        (target[..., 0] == 0) | (target[..., 1] == 0) | (target[..., 3] < 1)
    ).float()
    sub = (bce * (1 + hard)).mean()
    score = out["score"]
    gap = y[:, 0, 0] - y[:, 1, 0]
    pred = score[:, 0] - score[:, 1]
    valid = choices[:, 0] != choices[:, 1]
    reg = F.smooth_l1_loss(score, y[..., 0], beta=0.05)
    rank = (
        F.softplus(-pred * gap.sign() / 0.1) * gap.abs() * valid
    ).sum() / valid.sum().clamp_min(1)
    return sub + 0.25 * reg + 0.25 * rank
