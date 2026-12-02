import torch
from torch import nn
import torch.nn.functional as F
from navsim.agents.reva.perception.bev import block, query_field
from navsim.agents.reva.perception.route import in_grid, project, execution_progress


INPUTS = ("image", "points", "point_batch", "intrinsics", "ego_to_camera")
CENTER_OFFSET = 1.461


class OrderedRouteDecoder(nn.Module):
    def __init__(self, grid, width=192, layers=3, points=128):
        super().__init__()
        self.grid = dict(grid)
        self.adapt = nn.Sequential(block(96, 128, 2), block(128, width, 2))
        self.position = nn.Linear(2, width)
        self.status = nn.Sequential(
            nn.Linear(8, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.queries = nn.Parameter(torch.randn(points, width) * 0.02)
        self.layers = nn.ModuleList(
            [
                nn.TransformerDecoderLayer(
                    width, 6, width * 4, 0.1, batch_first=True, norm_first=True
                )
                for _ in range(layers)
            ]
        )
        self.local = nn.ModuleList([nn.Linear(width + 2, width) for _ in range(layers)])
        self.offsets = nn.ModuleList([nn.Linear(width, 2) for _ in range(layers)])
        self.uncertainty = nn.Linear(width, 1)
        self.validity = nn.Linear(width, 1)
        self.reference = nn.Sequential(
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3)
        )
        self.register_buffer(
            "anchor",
            torch.stack(
                [torch.arange(points).float() - 8 + CENTER_OFFSET, torch.zeros(points)],
                -1,
            ),
        )

        self.register_buffer(
            "refine_scale",
            torch.tensor(
                [(grid["xmax"] - grid["xmin"]) / 2, (grid["ymax"] - grid["ymin"]) / 2]
            ),
        )
        for layer in self.offsets:
            nn.init.normal_(layer.weight, std=0.001)
            nn.init.zeros_(layer.bias)
        nn.init.constant_(self.validity.bias, 2.0)

    def forward(self, latent, status):
        bev = self.adapt(latent)
        b, _, h, w = bev.shape
        x, y = torch.meshgrid(
            torch.linspace(-1 + 1 / h, 1 - 1 / h, h, device=bev.device),
            torch.linspace(-1 + 1 / w, 1 - 1 / w, w, device=bev.device),
            indexing="ij",
        )
        position = torch.stack([x, y], -1).flatten(0, 1)
        memory = bev.flatten(2).transpose(1, 2) + self.position(position)[None]
        condition = self.status(
            status.float() / status.new_tensor([1, 1, 1, 1, 20, 20, 5, 5])
        )
        query = self.queries[None].expand(b, -1, -1) + condition[:, None]
        xy = self.anchor[None].expand(b, -1, -1)
        for layer, local, offset in zip(self.layers, self.local, self.offsets):
            feature, _ = query_field(bev, xy, self.grid)
            query = layer(
                query
                + local(
                    torch.cat([feature.to(query.dtype), xy.to(query.dtype) / 80], -1)
                ),
                memory,
            )
            xy = xy + self.refine_scale * offset(query).float().tanh()

        error = F.softplus(self.uncertainty(query).float()[..., 0]) + 0.01
        raw = self.reference(memory.mean(1) + condition).float()
        median = F.softplus(raw[:, 0])

        ref = torch.stack(
            [
                (median - F.softplus(raw[:, 1])).clamp_min(0),
                median,
                median + F.softplus(raw[:, 2]),
            ],
            -1,
        )
        return dict(
            xy=xy,
            error_m=error,
            valid_logits=self.validity(query).float()[..., 0],
            reference_log_quantiles=ref,
        )
