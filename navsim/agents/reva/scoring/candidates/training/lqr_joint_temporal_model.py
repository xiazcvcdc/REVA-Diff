import torch
from torch import nn
import torch.nn.functional as F
from navsim.agents.reva.scoring.candidates.training.lqr_execution_strong_model import (
    FeatureSelector,
)
from navsim.agents.reva.scoring.candidates.temporal import (
    SharedExecutionSelector as SharedExecutionSelectorShared,
)


class SharedExecutionSelector(FeatureSelector):
    def __init__(self, config):
        super().__init__(config)
        d = config["temporal_dim"]
        self.future_bev = nn.Conv2d(256, 64, 1)
        self.future_local = nn.Sequential(
            nn.LayerNorm(4 * 5 * 65 + 1),
            nn.Linear(4 * 5 * 65 + 1, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        nn.init.zeros_(self.future_local[-1].weight)
        nn.init.zeros_(self.future_local[-1].bias)
        self.last_temporal = None

    temporal_features = SharedExecutionSelectorShared.temporal_features


class TemporalReadout(nn.Module):
    def __init__(self, d, width=128):
        super().__init__()
        self.memory = nn.Linear(d, width)
        self.context = nn.Linear(512, width)
        self.queries = nn.Parameter(torch.randn(41, width) * 0.02)
        self.attention = nn.MultiheadAttention(width, 4, dropout=0.1, batch_first=True)
        self.ffn = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(width * 2, width),
        )
        self.grid = nn.Linear(width, 4)
        self.first = nn.Linear(width, 1)
        nn.init.constant_(self.first.bias, -4.0)
        self.progress = nn.Sequential(
            nn.LayerNorm(d + 512), nn.Linear(d + 512, 128), nn.GELU(), nn.Linear(128, 1)
        )
        self.reference = nn.Sequential(
            nn.LayerNorm(256 * 3 + 8),
            nn.Linear(256 * 3 + 8, 256),
            nn.GELU(),
            nn.Linear(256, 1),
        )

    def forward(self, tokens, z, scene):
        b, n, _, _ = tokens.shape
        memory = self.memory(tokens).reshape(b * n, 8, -1)
        query = self.queries[None] + self.context(z).reshape(b * n, 1, -1)
        query = query + self.attention(query, memory, memory, need_weights=False)[0]
        query = query + self.ffn(query)
        query = query.reshape(b, n, 41, -1)
        candidate = (
            self.progress(
                torch.cat([tokens, z.unsqueeze(-2).expand(-1, -1, 8, -1)], -1)
            )
            .squeeze(-1)
            .float()
        )
        status = scene["status_raw"] / scene["status_raw"].new_tensor(
            [1, 1, 1, 1, 20, 20, 10, 10]
        )
        context = torch.cat(
            [
                scene["bev"].mean((-1, -2)),
                scene["agents"].mean(1),
                scene["ego"].mean(1),
                status.clamp(-10, 10),
            ],
            -1,
        )
        reference = F.softplus(self.reference(context).squeeze(-1).float())
        return dict(
            ttc_grid_logits=self.grid(query).float(),
            ttc_hazard_logits=self.first(query).squeeze(-1).float(),
            route_progress=candidate,
            reference_progress=reference,
        )


def safe_ep_rank(logits, metrics, gap=0.02):
    ep = metrics[..., 3].float()
    safe = (metrics[..., 1] == 1) & (metrics[..., 2] == 1)
    i, j = torch.triu_indices(ep.shape[1], ep.shape[1], 1, device=ep.device)
    delta = ep[:, i] - ep[:, j]
    eligible = (
        safe[:, i]
        & safe[:, j]
        & (metrics[:, i, 4] == metrics[:, j, 4])
        & (metrics[:, i, 5] == metrics[:, j, 5])
        & (delta.abs() >= gap)
    )

    q = logits.detach().sigmoid()
    top = q.topk(min(10, q.shape[1]), 1).indices
    selected = torch.zeros_like(safe)
    selected.scatter_(1, top, True)
    eligible &= selected[:, i] | selected[:, j]
    value = F.softplus(
        -delta.sign() * (logits[:, i].float() - logits[:, j].float())
    ) * (delta.abs().clamp(max=0.2) / 0.2)
    return (value * eligible).sum(1).div(eligible.sum(1).clamp_min(1)).mean()
