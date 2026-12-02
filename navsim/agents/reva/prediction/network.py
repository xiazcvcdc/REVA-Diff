import math
import torch
from torch import nn
import torch.nn.functional as F


class TrackerMotionPredictor(nn.Module):
    def __init__(self, grid, width=128, modes=6):
        super().__init__()
        self.grid = dict(grid)
        self.width = width
        self.modes = modes
        self.history = nn.Sequential(
            nn.Linear(14, width), nn.LayerNorm(width), nn.GELU()
        )
        self.temporal = nn.GRU(width, width, batch_first=True)
        self.social = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(width, 4, width * 4, 0.1, batch_first=True), 2
        )
        self.map_projection = nn.Linear(192, width)
        self.map_position = nn.Sequential(
            nn.Linear(4, width), nn.GELU(), nn.Linear(width, width)
        )
        self.intent = nn.Embedding(modes, width)
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(width, 4, width * 4, 0.1, batch_first=True), 3
        )
        self.residual = nn.Linear(width, 5 * 2)
        self.scale = nn.Linear(width, 10 * 2)
        self.probability = nn.Linear(width, 1)
        self.match = nn.Linear(width, 1)
        self.improvement = nn.Sequential(
            nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, 1)
        )
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)
        self.register_buffer("times", torch.arange(1, 11) * 0.5)
        x, y = torch.meshgrid(
            torch.tensor([-8.0, 0.0, 8.0, 16.0, 24.0]),
            torch.tensor([-8.0, -4.0, 0.0, 4.0, 8.0]),
            indexing="ij",
        )
        self.register_buffer("offsets", torch.stack([x.flatten(), y.flatten()], -1))

    def forward(self, bev, history, history_valid, actor_valid):

        B, N, T, _ = history.shape
        norm = history.new_tensor([80, 32, 1, 1, 10, 4, 20, 20, 1, 3, 3, 1, 1, 2])
        encoded = self.history(history / norm) * history_valid[..., None]
        _, hidden = self.temporal(encoded.reshape(B * N, T, self.width))
        z = hidden[-1].reshape(B, N, self.width)
        padding = ~actor_valid.clone()
        padding[:, 0] = False
        context = self.social(z, src_key_padding_mask=padding)
        current = history[:, :, -1]
        xy = current[..., :2]
        v = current[..., 6:8]
        heading = current[..., 2:4]
        forward = torch.stack([heading[..., 1], heading[..., 0]], -1)
        left = torch.stack([-forward[..., 1], forward[..., 0]], -1)
        sample = (
            xy[:, :, None]
            + self.offsets[None, None, :, 0, None] * forward[:, :, None]
            + self.offsets[None, None, :, 1, None] * left[:, :, None]
        )
        cv = xy[:, :, None] + v[:, :, None] * self.times[None, None, :, None]
        sample = torch.cat([sample, cv], 2)
        g = self.grid
        grid = torch.stack(
            [
                (sample[..., 1] - g["ymin"]) / (g["ymax"] - g["ymin"]) * 2 - 1,
                (sample[..., 0] - g["xmin"]) / (g["xmax"] - g["xmin"]) * 2 - 1,
            ],
            -1,
        )
        valid = (grid.abs() <= 1).all(-1)
        with torch.autocast(device_type=bev.device.type, enabled=False):
            sampled = (
                F.grid_sample(
                    bev.float(),
                    grid.reshape(B, N * 35, 1, 2).float(),
                    align_corners=False,
                )[..., 0]
                .transpose(1, 2)
                .reshape(B * N, 35, 192)
            )
        relative = (sample - xy[:, :, None]) / 20
        position = torch.cat(
            [relative, sample / sample.new_tensor([80, 32])], -1
        ).reshape(B * N, 35, 4)
        memory = self.map_projection(sampled) + self.map_position(position)
        memory = torch.cat([context.reshape(B * N, 1, self.width), memory], 1)
        memory_padding = torch.cat(
            [
                torch.zeros((B * N, 1), dtype=torch.bool, device=bev.device),
                ~valid.reshape(B * N, 35),
            ],
            1,
        )
        query = context.reshape(B * N, 1, self.width) + self.intent.weight[None]
        decoded = self.decoder(query, memory, memory_key_padding_mask=memory_padding)
        control = self.residual(decoded).reshape(B * N, self.modes, 5, 2)
        control = (
            F.interpolate(
                control.permute(0, 1, 3, 2).reshape(B * N * self.modes, 2, 5),
                size=10,
                mode="linear",
                align_corners=True,
            )
            .reshape(B, N, self.modes, 2, 10)
            .transpose(-1, -2)
        )

        speed = v.norm(dim=-1)
        direction = torch.where(
            (speed > 0.5)[..., None], v / speed.clamp_min(0.5)[..., None], forward
        )
        side = torch.stack([-direction[..., 1], direction[..., 0]], -1)
        accel = v.new_tensor([0.0, -1.0, 1.0, 0.0, 0.0, -2.0])[: self.modes]
        lateral = v.new_tensor([0.0, 0.0, 0.0, 0.5, -0.5, 0.0])[: self.modes]
        if self.modes != 6:
            raise ValueError("Six physical intention priors are defined")
        t = self.times[None, None, None, :, None]
        long = 0.5 * accel[None, None, :, None, None] * t * t
        long = torch.maximum(long, -speed[:, :, None, None, None] * t)
        prior = (
            cv[:, :, None]
            + long * direction[:, :, None, None]
            + 0.5 * lateral[None, None, :, None, None] * t * t * side[:, :, None, None]
        )
        trajectory = prior + control * (t / 5)
        logits = self.probability(decoded).reshape(B, N, self.modes)
        scale = 0.1 + F.softplus(self.scale(decoded).reshape(B, N, self.modes, 10, 2))
        improve = self.improvement(
            torch.cat([context, decoded.mean(1).reshape(B, N, self.width)], -1)
        ).squeeze(-1)
        return dict(
            trajectory=trajectory,
            scale=scale,
            mode_logits=logits,
            match_logit=self.match(context).squeeze(-1),
            improvement_logit=improve,
            cv=cv,
            actor_valid=actor_valid,
        )
