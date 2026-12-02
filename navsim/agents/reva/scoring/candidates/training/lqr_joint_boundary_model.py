import torch
from torch import nn
import torch.nn.functional as F


from navsim.agents.reva.scoring.candidates.training.lqr_boundary_model import (
    ExecutionBoundaryModel,
)


class BoundaryReadout(nn.Module):
    def __init__(self, base_config):
        super().__init__()

        prototype = ExecutionBoundaryModel(base_config)
        self.layers = nn.ModuleDict(
            {
                name: module
                for name, module in prototype.named_children()
                if name != "base"
            }
        )
        self.queries = prototype.queries

    def forward(self, path, z, scene, base, dac_logits):
        b, n, _, _ = path.shape
        full = torch.cat([torch.zeros_like(path[:, :, :1]), path], -2)
        points = base.footprint(full)
        grid = (points / 32)[..., [1, 0]].reshape(b, n * 9 * 5, 1, 2)
        local = F.grid_sample(
            scene["bev"],
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        local = local.squeeze(-1).transpose(1, 2).reshape(b, n, 9, 5 * 256)
        visible = (points.abs() <= 32).all(-1).to(local.dtype)
        time = (
            torch.linspace(0, 1, 9, device=path.device, dtype=path.dtype)
            .view(1, 1, 9, 1)
            .expand(b, n, -1, -1)
        )
        geometry = torch.cat(
            [
                full[..., :2] / full.new_tensor([50, 20]),
                full[..., 2:3].sin(),
                full[..., 2:3].cos(),
                time,
                time.square(),
            ],
            -1,
        )
        context = self.layers["context"](z)
        tokens = (
            self.layers["local"](torch.cat([local, visible], -1))
            + self.layers["geometry"](geometry)
            + context.unsqueeze(-2)
        )
        memory = self.layers["temporal"](tokens.reshape(b * n, 9, -1))
        query = self.queries.unsqueeze(0).expand(b * n, -1, -1) + context.reshape(
            b * n, 1, -1
        )
        query = (
            query
            + self.layers["query_attention"](query, memory, memory, need_weights=False)[
                0
            ]
        )
        query = query + self.layers["query_ffn"](query)
        query = query.reshape(b, n, 41, -1)
        dist = self.layers["margin"](query).float()
        return dict(
            margin_location=dist[..., 0],
            margin_scale=F.softplus(dist[..., 1]) + 0.01,
            offroad_logits=self.layers["offroad"](query).squeeze(-1).float(),
            hazard_logits=self.layers["hazard"](query).squeeze(-1).float(),
            dac_logits=dac_logits.float(),
        )
