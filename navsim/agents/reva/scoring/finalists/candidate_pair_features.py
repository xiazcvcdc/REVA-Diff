import torch
from torch import nn
import torch.nn.functional as F

KEYS = {"numeric", "old", "new", "visible", "paths"}


def factor(p):
    return p[..., 0] * p[..., 1] * (5 * p[..., 2] + 5 * p[..., 3] + 2 * p[..., 4]) / 12


class CandidateComparisonBase(nn.Module):
    def __init__(self, dim, mean, std, c):
        super().__init__()
        self.c = c
        w = c["width"]
        self.register_buffer("mean", mean)
        self.register_buffer("std", std.clamp_min(0.01))
        self.num = nn.Sequential(nn.Linear(dim, w), nn.LayerNorm(w), nn.GELU())
        self.path = nn.Linear(3, w)
        self.time = nn.Parameter(torch.randn(1, 1, 1, 8, 1, w) * 0.01)
        self.branch = nn.Parameter(torch.randn(1, 1, 2, 1, 1, w) * 0.01)
        self.projections = nn.ModuleDict(
            {
                k: nn.Linear(ch, w)
                for k, ch in [("old", 256), ("new", 192)]
                if c["bev"] in [k, "dual"]
            }
        )
        self.attn = nn.MultiheadAttention(w, 4, batch_first=True, dropout=c["dropout"])
        self.sequence = (
            nn.GRU(w, w, batch_first=True) if c["temporal"] == "gru" else nn.Identity()
        )
        self.context = (
            nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    w, 4, w * 3, c["dropout"], batch_first=True, norm_first=True
                ),
                c["layers"],
                enable_nested_tensor=False,
            )
            if c["relation"]
            else nn.Identity()
        )
        self.out = nn.Sequential(
            nn.LayerNorm(w),
            nn.Linear(w, w),
            nn.GELU(),
            nn.Dropout(c["dropout"]),
            nn.Linear(w, 5),
        )
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x):
        if set(x) != KEYS:
            raise ValueError("Input whitelist violation")
        q = self.num(((x["numeric"].float() - self.mean) / self.std).clamp(-10, 10))
        B, N, W = q.shape
        tokens = []
        geo = x["paths"].float() / q.new_tensor([50, 20, 3.14159265])
        pos = self.path(geo)[..., None, :] + self.time + self.branch
        for k, proj in self.projections.items():
            valid = x["visible"][..., 0 if k == "old" else 1].float()
            z = proj(x[k].float()) * valid[..., None] + pos
            z = z.mean(-2).reshape(B * N * 2, 8, W)
            if self.c["temporal"] == "gru":
                z = self.sequence(z)[0]
            tokens.append(z.reshape(B, N, 16, W))
        if tokens:
            memory = torch.cat(tokens, 2).reshape(B * N, -1, W)
            a = self.attn(q.reshape(B * N, 1, W), memory, memory, need_weights=False)[0]
            q = q + a.reshape(B, N, W)
        q = self.context(q)
        delta = self.out(q).float()

        base = (
            0.25 * x["numeric"][..., :5].sigmoid()
            + 0.75 * x["numeric"][..., 5:10].sigmoid()
        )
        logits = torch.logit(base.clamp(0.0001, 0.9999)) + delta
        return dict(logits=logits, score=factor(logits.sigmoid()))
