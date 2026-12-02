import torch
from torch import nn
import torch.nn.functional as F


def inputs(batch):
    h = batch["history"].float()
    p = batch["trajectory"].float()
    s = batch["scale"].float()
    prob = batch["probabilities"].float()
    current = h[:, :, -1]
    norm = h.new_tensor([80, 32, 1, 1, 10, 4, 20, 20, 1, 3, 3, 1, 1, 2])
    history = (h / norm).flatten(-2)
    relative = (p - current[:, :, None, None, :2]) / 20
    common = torch.cat(
        [
            history,
            batch["context"].float(),
            prob,
            relative.flatten(-3),
            s.flatten(-3) / 10,
        ],
        -1,
    )
    return common, relative, s, prob


class ConditionalModeRanker(nn.Module):
    def __init__(self, width=128, hidden=192):
        super().__init__()
        self.width = width
        self.hidden = hidden
        self.adapt = nn.Sequential(
            nn.Linear(56 + width + 6 + 120 + 120 + width + 20 + 20 + 1, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.compare = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                hidden, 4, hidden * 2, 0.1, batch_first=True, norm_first=True
            ),
            1,
        )
        self.cost = nn.Linear(hidden, 10)

    def forward(self, batch):
        common, relative, scale, prob = inputs(batch)
        B, N, K = prob.shape
        common = common[:, :, None].expand(-1, -1, K, -1)
        x = torch.cat(
            [
                common,
                batch["decoded"].float(),
                relative.flatten(-2),
                scale.flatten(-2) / 10,
                prob[..., None],
            ],
            -1,
        )
        z = self.compare(self.adapt(x).reshape(B * N, K, -1)).reshape(B, N, K, -1)
        costs = F.softplus(self.cost(z))
        score = -costs.mean(-1)
        return dict(
            costs=costs,
            mode=score.argmax(-1),
            probabilities=score.softmax(-1),
            score=score,
        )
