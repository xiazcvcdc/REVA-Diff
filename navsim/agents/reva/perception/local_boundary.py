import torch
from torch import nn
import torch.nn.functional as F

from navsim.agents.reva.perception.bev import query_field


class LocalDistanceHead(nn.Module):
    def __init__(self, grid, width=192):
        super().__init__()
        self.grid = dict(grid)
        self.width = width
        self.network = nn.Sequential(
            nn.Linear(9 * 100 + 2, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 5),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)
        self.register_buffer(
            "offset",
            torch.tensor(
                [[x, y] for x in [-0.5, 0, 0.5] for y in [-0.5, 0, 0.5]],
                dtype=torch.float32,
            ),
        )

    def forward(self, latent, fields, points):
        points = points.float()
        patch = points[:, :, None] + self.offset
        g = dict(self.grid, pixel=self.grid["bev_pixel"])
        local, _ = query_field(latent.detach(), patch, g)
        base, valid = query_field(fields.detach(), patch, self.grid)
        base = base / 16.0
        feat = torch.cat([local, base], -1).flatten(-2)
        coord = points / points.new_tensor([80, 32])
        raw = self.network(torch.cat([feat, coord], -1)).float()
        center = 4
        old = base[:, :, center] * 16.0
        sdf = old[..., 1] + raw[..., 0]

        low_width = (old[..., 1] - old[..., 2]).clamp_min(0.01) * raw[..., 1].clamp(
            -5, 5
        ).exp()
        high_width = (old[..., 3] - old[..., 1]).clamp_min(0.01) * raw[..., 2].clamp(
            -5, 5
        ).exp()
        return dict(
            sdf=sdf,
            lower=sdf - low_width,
            upper=sdf + high_width,
            error_m=F.softplus(raw[..., 3]) + 0.01,
            road_logit=torch.logit(old[..., 0].clamp(0.0001, 0.9999)) + raw[..., 4],
            supported=valid[:, :, center],
            old_sdf=old[..., 1],
        )
