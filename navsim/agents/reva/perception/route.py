import torch
from torch import nn
import torch.nn.functional as F
from navsim.agents.reva.perception.bev import block, query_field


INPUTS = ("image", "points", "point_batch", "intrinsics", "ego_to_camera")
CENTER_OFFSET = 1.461


def in_grid(xy, grid):
    return (
        (xy[..., 0] >= grid["xmin"] + grid["bev_pixel"] / 2)
        & (xy[..., 0] <= grid["xmax"] - grid["bev_pixel"] / 2)
        & (xy[..., 1] >= grid["ymin"] + grid["bev_pixel"] / 2)
        & (xy[..., 1] <= grid["ymax"] - grid["bev_pixel"] / 2)
    )


def project(points, line, valid):

    points, line = points.float(), line.float()
    d = line[:, 1:] - line[:, :-1]
    length = d.square().sum(-1).sqrt()
    good = valid[:, 1:].bool() & valid[:, :-1].bool() & (length > 1e-4)
    delta = points[:, :, None] - line[:, None, :-1]
    t = ((delta * d[:, None]).sum(-1) / length.square()[:, None].clamp_min(1e-8)).clamp(
        0, 1
    )
    dist2 = (delta - t[..., None] * d[:, None]).square().sum(-1)
    nearest = dist2.masked_fill(~good[:, None], float("inf")).argmin(-1)
    start = torch.cat([length.new_zeros(len(line), 1), length.cumsum(-1)[:, :-1]], -1)
    arc = start[:, None] + t * length[:, None]
    s = arc.gather(-1, nearest[..., None])[..., 0]
    distance = dist2.gather(-1, nearest[..., None])[..., 0].clamp_min(0).sqrt()
    supported = good.any(-1)[:, None].expand_as(s)
    return (
        torch.where(supported, s, 0.0),
        torch.where(supported, distance, 0.0),
        supported,
    )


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


def execution_progress(out, execution, grid, valid_override=None):

    shape = execution.shape[:-2]
    endpoint = execution[..., -1, :].float().reshape(len(execution), -1, 3)
    center = endpoint[..., :2] + CENTER_OFFSET * torch.stack(
        [endpoint[..., 2].cos(), endpoint[..., 2].sin()], -1
    )
    start = center.new_tensor([CENTER_OFFSET, 0.0])[None, None].expand(
        len(center), 1, -1
    )
    points = torch.cat([start, center], 1)
    valid = (
        (out["valid_logits"].sigmoid() >= 0.5) & in_grid(out["xy"], grid)
        if valid_override is None
        else valid_override
    )
    s, cross, support = project(points, out["xy"], valid)
    raw = s[:, 1:] - s[:, :1]

    a = out["xy"][:, 1:] - out["xy"][:, :-1]
    good = valid[:, 1:] & valid[:, :-1] & (a.square().sum(-1) > 1e-8)
    distance2 = (points[:, :, None] - out["xy"][:, None]).square().sum(-1)
    idx = distance2.masked_fill(~valid[:, None], float("inf")).argmin(-1)
    at_end = (
        idx
        == (
            valid.long() * torch.arange(1, valid.shape[1] + 1, device=valid.device)
        ).argmax(-1)[:, None]
    )
    supported = (
        support[:, 1:]
        & support[:, :1]
        & in_grid(center, grid)
        & ~at_end[:, 1:]
        & ~at_end[:, :1]
        & good.any(-1)[:, None]
    )
    ref = out["reference_log_quantiles"].expm1().clamp_min(0)
    clipped = raw.clamp_min(0)

    def ep(reference):
        den = torch.maximum(clipped, reference[:, None])
        return torch.where(
            den > 5.0, clipped / den.clamp_min(1e-6), torch.ones_like(den)
        )

    return dict(
        raw_progress=raw.reshape(shape),
        cross_track=cross[:, 1:].reshape(shape),
        supported=supported.reshape(shape),
        ep=ep(ref[:, 1]).reshape(shape),
        ep_lower=ep(ref[:, 2]).reshape(shape),
        ep_upper=ep(ref[:, 0]).reshape(shape),
        reference_quantiles=ref,
    )
