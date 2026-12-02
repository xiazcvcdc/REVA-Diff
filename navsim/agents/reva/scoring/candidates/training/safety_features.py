import math
import torch
from torch import nn
import torch.nn.functional as F
from navsim.agents.reva.scoring.candidates.training.joint_selector_classification import (
    ClassificationSelector,
)


class SafetyScratchSelector(ClassificationSelector):
    def __init__(self, config):
        super().__init__(config)
        drop = config["dropout"]
        attention = config["attention_dropout"]
        for module in self.modules():
            if isinstance(module, nn.Dropout):
                module.p = drop
            if isinstance(module, nn.MultiheadAttention):
                module.dropout = attention

        for layer in self.decoder.layers:
            layer.ffn = nn.Sequential(
                layer.ffn[0], layer.ffn[1], nn.Dropout(drop), layer.ffn[2]
            )
        self.encoder = nn.Sequential(
            *list(self.encoder.children())[:-1],
            nn.Dropout(drop),
            list(self.encoder.children())[-1],
        )
        for name, head in self.heads.items():
            self.heads[name] = nn.Sequential(
                *list(head.children())[:-1], nn.Dropout(drop), list(head.children())[-1]
            )

        for layer in [self.time_proj, self.context_out]:
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.zeros_(layer.bias)
        self.bev_channel_dropout = nn.Dropout2d(config["feature_dropout"])
        self.agent_channel_dropout = nn.Dropout1d(config["feature_dropout"])

    def regularize_scene(self, scene):

        return dict(
            scene,
            bev=self.bev_channel_dropout(scene["bev"]),
            agents=self.agent_channel_dropout(
                scene["agents"].transpose(1, 2)
            ).transpose(1, 2),
        )


def log_combined(sub_logits):

    lp = F.logsigmoid(sub_logits.float())
    quality = torch.logsumexp(
        torch.stack(
            [
                lp[..., 2] + math.log(5),
                lp[..., 3] + math.log(5),
                lp[..., 4] + math.log(2),
            ],
            -1,
        ),
        -1,
    ) - math.log(12)
    return lp[..., 0] + lp[..., 1] + quality


def safety_pair_loss(sub_logits, metrics, valid, margin=0.7, topk=4):
    ok = valid.bool() & torch.isfinite(metrics)
    target = torch.nan_to_num(metrics.float(), nan=0.0, posinf=0.0, neginf=0.0)
    eligible = ok[..., 0] & ok[..., 1] & ok[..., 2]
    terminal = (
        eligible
        & (target[..., 0] <= 1e-7)
        & ((target[..., 1] <= 1e-7) | (target[..., 2] <= 1e-7))
    )
    good = (
        eligible
        & (target[..., 1] >= 1 - 1e-7)
        & (target[..., 2] >= 1 - 1e-7)
        & (target[..., 0] >= 0.5)
    )
    best = target[..., 0].masked_fill(~good, -1).max(1).values
    good = good & (target[..., 0] >= best[:, None] - 0.05)
    score = log_combined(sub_logits)
    k = min(topk, score.shape[1])

    bad_ids = score.detach().masked_fill(~terminal, -1e6).topk(k, 1).indices
    good_ids = score.detach().masked_fill(~good, 1e6).topk(k, 1, largest=False).indices
    b = score.gather(1, bad_ids)
    g = score.gather(1, good_ids)
    pairs = (
        terminal.gather(1, bad_ids)[:, :, None] & good.gather(1, good_ids)[:, None, :]
    )
    violation = margin + b[:, :, None] - g[:, None, :]
    count = pairs.sum((1, 2))
    per_scene = (F.relu(violation) * pairs).sum((1, 2)) / count.clamp_min(1)

    loss = per_scene.mean()
    stats = dict(
        safety_usable_fraction=(count > 0).float().mean(),
        safety_violation_fraction=(
            ((violation > 0) & pairs).sum((1, 2)) / count.clamp_min(1)
        ).mean(),
    )
    return loss, stats


def safety_scratch_loss(pred, metrics, valid, safety_weight=0.3, margin=0.7, topk=4):
    mask = valid[..., 1:6].bool() & torch.isfinite(metrics[..., 1:6])
    target = torch.nan_to_num(
        metrics[..., 1:6].float(), nan=0.0, posinf=0.0, neginf=0.0
    ).clamp(0, 1)

    values = F.binary_cross_entropy_with_logits(
        pred["sub_logits"], target, reduction="none"
    )
    per_scene = (values * mask).sum(1) / mask.sum(1).clamp_min(1)
    parts = {
        key: per_scene[:, i].mean()
        for i, key in enumerate(["NC", "DAC", "EP", "TTC", "C"])
    }
    i, j = torch.triu_indices(
        metrics.shape[1], metrics.shape[1], 1, device=metrics.device
    )
    delta = target[:, i, 2] - target[:, j, 2]
    pairs = mask[:, i, 2] & mask[:, j, 2] & (delta != 0)
    ep = pred["sub_logits"][..., 2].sigmoid()
    rank = F.margin_ranking_loss(
        ep[:, i], ep[:, j], delta.sign(), margin=0.05, reduction="none"
    )
    parts["EP_rank"] = ((rank * pairs).sum(1) / pairs.sum(1).clamp_min(1)).mean()
    parts["safety_rank"], stats = safety_pair_loss(
        pred["sub_logits"], metrics, valid, margin, topk
    )
    parts.update(stats)
    parts["total"] = (
        sum(parts[k] for k in ["NC", "DAC", "EP", "TTC", "C"])
        + 2 * parts["EP_rank"]
        + safety_weight * parts["safety_rank"]
    )
    return parts
