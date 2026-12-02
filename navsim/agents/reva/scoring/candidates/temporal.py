import torch
from torch import nn
import torch.nn.functional as F
from navsim.agents.reva.scoring.candidates.features import FeatureSelector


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

    def temporal_features(self, tr, scene):
        b, n, t, _ = tr.shape
        xy = tr[..., :2]
        yaw = tr[..., 2]
        prev = torch.cat([torch.zeros_like(xy[:, :, :1]), xy[:, :, :-1]], 2)
        vel = (xy - prev) / 0.5
        speed = torch.linalg.vector_norm(vel, dim=-1)
        acceleration = torch.cat(
            [torch.zeros_like(vel[:, :, :1]), (vel[:, :, 1:] - vel[:, :, :-1]) / 0.5], 2
        )
        dyaw = (
            torch.atan2(
                torch.sin(yaw[:, :, 1:] - yaw[:, :, :-1]),
                torch.cos(yaw[:, :, 1:] - yaw[:, :, :-1]),
            )
            / 0.5
        )
        rate = torch.cat([torch.zeros_like(yaw[:, :, :1]), dyaw], 2)
        curvature = torch.where(
            speed > 0.5, rate / speed.clamp_min(0.5), torch.zeros_like(rate)
        ).clamp(-2, 2)
        time = (
            torch.arange(1, 9, device=tr.device, dtype=tr.dtype)
            .view(1, 1, 8)
            .expand(b, n, -1)
            * 0.5
            / 4
        )
        k = torch.cat(
            [
                xy / xy.new_tensor([50, 20]),
                yaw.sin()[..., None],
                yaw.cos()[..., None],
                vel / 20,
                acceleration / 10,
                rate[..., None],
                curvature[..., None],
                time[..., None],
            ],
            -1,
        )
        points = (
            self.footprint(tr)
            if self.config.get("use_footprint", True)
            else xy.unsqueeze(-2).expand(-1, -1, -1, 5, -1)
        )
        grid = (points / 32)[..., [1, 0]].reshape(b, n * 8 * 5, 1, 2)
        sampled = F.grid_sample(
            scene["bev"],
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        sampled = sampled.squeeze(-1).transpose(1, 2).reshape(b, n, 8, 5 * 256)
        z = self.kinematics(k) + self.local(sampled)

        v = scene["execution_speed"]
        h = tr.new_tensor([0.0, 0.3, 0.6, 0.9])
        displacement = (
            v[..., None, None]
            * torch.stack([yaw.cos(), yaw.sin()], -1)[..., None, :]
            * h[None, None, None, :, None]
        )
        projected = points.unsqueeze(-3) + displacement.unsqueeze(-2)
        pgrid = (projected / 32)[..., [1, 0]].reshape(b, n * 8 * 4 * 5, 1, 2)
        compressed = self.future_bev(scene["bev"])
        roi = F.grid_sample(
            compressed,
            pgrid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        roi = roi.squeeze(-1).transpose(1, 2).reshape(b, n, 8, 4 * 5 * 64)
        visible = (projected.abs() <= 32).all(-1).to(roi.dtype).flatten(-2)
        shared_extra = self.future_local(
            torch.cat([roi, visible, v[..., None] / 20], -1)
        )
        z = z + shared_extra
        agents = self.agent_proj(scene["agents"])
        flat = z.reshape(b, n * 8, -1)
        flat = flat + self.temporal_agent(flat, agents, agents, need_weights=False)[0]
        encoded = self.temporal(flat.reshape(b * n, 8, -1))
        self.last_temporal = encoded.reshape(b, n, 8, -1)
        return self.time_proj(encoded.mean(1).reshape(b, n, -1))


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
