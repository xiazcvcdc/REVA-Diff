"""评分模型的损失函数与均衡采样。"""

import copy
import numpy as np
import torch
from torch import nn
from navsim.agents.reva.scoring.candidates.training.lqr_execution_strong_model import (
    StrongExecutionScorer,
    strong_loss,
)
from navsim.agents.reva.scoring.candidates.training.lqr_execution_paired import (
    tracking_sequence,
)
from navsim.agents.reva.scoring.candidates.training.safety_features import (
    safety_scratch_loss,
)


def factor(sub):
    nc, dac, ep, ttc, c = sub.sigmoid().unbind(-1)
    return nc * dac * (5 * ep + 5 * ttc + 2 * c) / 12


class OvernightScorer(StrongExecutionScorer):
    def __init__(self, variant, base_config):
        if variant not in ["reference", "joint", "reference_context_drop"]:
            raise ValueError("Unknown trial")
        super().__init__(
            "reference" if variant != "joint" else "execution", base_config
        )
        self.variant = variant
        self.settings = dict(variant=variant, base_config=base_config)
        if variant == "reference_context_drop":
            self.base.context_attention.register_forward_pre_hook(self.context_subset)
        if variant == "joint":
            self.reference_base = copy.deepcopy(self.base)
            self.tracking = nn.Sequential(
                nn.Linear(8, 128), nn.GELU(), nn.LayerNorm(128)
            )
            self.diag = nn.Sequential(nn.Linear(12, 128), nn.GELU(), nn.LayerNorm(128))
            self.fusion = nn.Sequential(
                nn.LayerNorm(1792),
                nn.Linear(1792, 512),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(512, 512),
            )
            nn.init.zeros_(self.fusion[-1].weight)
            nn.init.zeros_(self.fusion[-1].bias)

    def context_subset(self, module, args):
        if not self.training:
            return args
        query, key, value = args
        count = max(1, key.shape[1] // 2)
        ids = torch.randperm(key.shape[1], device=key.device)[:count]
        return query, key[:, ids], value[:, ids]

    def score(self, reference, execution, diagnostics, state):
        if self.variant != "joint":
            return super().score(reference, execution, diagnostics, state)
        ze = self.base.representation(execution, state)
        zr = self.reference_base.representation(reference, state)
        seq = self.tracking(tracking_sequence(reference, execution)).mean(-2)
        d = (
            diagnostics
            / execution.new_tensor([5, 10, 5, 10, 10, 1, 20, 10, 50, 1, 10, 2])
        ).clamp(-10, 10)
        z = 0.5 * (ze + zr) + self.fusion(
            torch.cat([ze, zr, ze - zr, seq, self.diag(d)], -1)
        )
        sub = torch.stack(
            [
                self.base.heads[k](z).squeeze(-1)
                for k in ["NC", "DAC", "EP", "TTC", "C"]
            ],
            -1,
        )
        rsub = torch.stack(
            [
                self.reference_base.heads[k](zr).squeeze(-1)
                for k in ["NC", "DAC", "EP", "TTC", "C"]
            ],
            -1,
        )
        esub = torch.stack(
            [
                self.base.heads[k](ze).squeeze(-1)
                for k in ["NC", "DAC", "EP", "TTC", "C"]
            ],
            -1,
        )
        evidence = torch.cat([z.detach(), d], -1)
        devices = [execution.device.index] if execution.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            risk = torch.cat([h(evidence) for h in self.risk_heads], -1)
            value = self.value_head(evidence).squeeze(-1).sigmoid()
        score = factor(sub)
        return dict(
            sub_logits=sub,
            combined=score,
            factor=score,
            risk_logits=risk,
            value=value,
            reference_sub_logits=rsub,
            execution_sub_logits=esub,
            reference_factor=factor(rsub),
            execution_factor=factor(esub),
        )


def experiment_loss(pred, metrics, valid, progress):
    parts = strong_loss(pred, metrics, valid, progress)
    if "reference_sub_logits" not in pred:
        return parts
    weight = 0.3 * min(1.0, max(0.0, (progress - 1) / 2))
    ref = safety_scratch_loss(
        dict(sub_logits=pred["reference_sub_logits"]),
        metrics,
        valid,
        safety_weight=weight,
        margin=0.7,
    )
    exe = safety_scratch_loss(
        dict(sub_logits=pred["execution_sub_logits"]),
        metrics,
        valid,
        safety_weight=weight,
        margin=0.7,
    )
    primary = 0.5 * parts["sub"] + 0.25 * ref["total"] + 0.25 * exe["total"]
    return dict(parts, total=primary + parts["risk"] + parts["value"], sub=primary)
