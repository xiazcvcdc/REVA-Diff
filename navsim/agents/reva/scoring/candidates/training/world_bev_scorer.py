import torch
from torch import nn
import torch.nn.functional as F
from navsim.agents.reva.scoring.candidates.training.lqr_clean_scorer import CleanScorer
from navsim.agents.reva.perception.bev import query_field


class TrainableSceneScorer(CleanScorer):
    def encode_scene(self, scene):
        if set(scene) != {"bev", "agents", "ego", "status", "status_raw"}:
            raise ValueError("Only adapted scene tensors are allowed")
        return self.base.regularize_scene(scene)


class SceneAdapter(nn.Module):
    def __init__(self, grid):
        super().__init__()
        self.grid = dict(grid)
        self.project = nn.Sequential(
            nn.Conv2d(192, 256, 1), nn.GroupNorm(16, 256), nn.GELU()
        )
        self.position = nn.Linear(2, 256)
        self.status = nn.Sequential(nn.Linear(8, 256), nn.GELU(), nn.LayerNorm(256))
        self.queries = nn.Parameter(torch.randn(31, 256) * 0.02)
        self.context = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(256, 8, 1024, dropout=0.25, batch_first=True), 1
        )
        x, y = torch.meshgrid(
            torch.arange(64).float() - 31.5,
            torch.arange(64).float() - 31.5,
            indexing="ij",
        )
        self.register_buffer("local_xy", torch.stack([x, y], -1), persistent=False)
        x, y = torch.meshgrid(
            torch.linspace(-1 + 1 / 24, 1 - 1 / 24, 24),
            torch.linspace(-1 + 1 / 16, 1 - 1 / 16, 16),
            indexing="ij",
        )
        self.register_buffer(
            "context_xy", torch.stack([x, y], -1).reshape(1, -1, 2), persistent=False
        )

    def forward(self, features, status):
        native = torch.cat([features["fusion"], features["decoded"]], 1).float()
        b = len(native)
        if status.shape != (b, 8):
            raise ValueError("Expected current ego status[B,8]")
        projected = self.project(native)

        local, valid = query_field(
            projected, self.local_xy[None].expand(b, -1, -1, -1), self.grid
        )
        local = (local * valid[..., None]).permute(0, 3, 1, 2).contiguous()
        memory = F.adaptive_avg_pool2d(projected, (24, 16)).flatten(2).transpose(1, 2)
        memory = memory + self.position(self.context_xy)
        s = self.status(status.float())[:, None]
        tokens = self.context(self.queries[None].expand(b, -1, -1) + s, memory)
        return dict(
            bev=local,
            agents=tokens[:, 1:],
            ego=tokens[:, :1],
            status=s,
            status_raw=status.float(),
        )
