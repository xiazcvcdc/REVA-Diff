import torch
from torch import nn
import torch.nn.functional as F
from navsim.agents.reva.scoring.candidates.training.lqr_execution_strong_model import (
    FeatureSelector,
)


class ExecutionBoundaryModel(nn.Module):
    def __init__(self, base_config, width=256, dropout=0.15):
        super().__init__()
        self.settings = dict(base_config=base_config, width=width, dropout=dropout)
        self.base = FeatureSelector(base_config)

        self.base.heads = nn.ModuleDict({"DAC": self.base.heads["DAC"]})
        self.base.pdms = nn.Identity()
        self.base.zero = nn.Identity()
        self.local = nn.Sequential(
            nn.Linear(256 * 5 + 5, width), nn.LayerNorm(width), nn.GELU()
        )
        self.geometry = nn.Sequential(
            nn.Linear(6, width), nn.GELU(), nn.Linear(width, width)
        )
        self.context = nn.Linear(512, width)
        layer = nn.TransformerEncoderLayer(
            width, 8, width * 4, dropout, batch_first=True, norm_first=True
        )
        self.temporal = nn.TransformerEncoder(layer, 2)
        self.queries = nn.Parameter(torch.randn(41, width) * 0.02)
        self.query_attention = nn.MultiheadAttention(
            width, 8, dropout=dropout, batch_first=True
        )
        self.query_ffn = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width * 2, width),
        )
        self.margin = nn.Linear(width, 2)
        self.offroad = nn.Linear(width, 1)
        self.hazard = nn.Linear(width, 1)
        nn.init.constant_(self.hazard.bias, -4.0)

    def initialize(self, path):
        state = torch.load(path, map_location="cpu")
        if (
            state.get("schema") != "lqr_overnight_v1"
            or state["config"]["model"]["variant"] != "joint"
        ):
            raise ValueError(
                "Expected best joint reference/execution scorer checkpoint"
            )
        if state["config"]["model"]["base_config"] != self.settings["base_config"]:
            raise ValueError("Base structure differs")

        target = self.base.state_dict()
        weights = {
            k[len("base.") :]: v
            for k, v in state["model"].items()
            if k.startswith("base.") and k[len("base.") :] in target
        }
        status = self.base.load_state_dict(weights, strict=True)
        return dict(
            checkpoint=str(path),
            epoch=state["epoch"],
            kind=state["kind"],
            strict=True,
            keys=len(weights),
            missing=list(status.missing_keys),
            unexpected=list(status.unexpected_keys),
            source_path="execution base only; new private copy",
        )

    def forward(self, execution, scene):
        if set(scene) - {"bev", "agents", "ego", "status", "status_raw"}:
            raise ValueError("Only frozen scene features may enter boundary network")
        if execution.shape[-2:] != (8, 3):
            raise ValueError(
                "Expected executed8 poses, not untracked reference trajectories"
            )
        scene = self.base.regularize_scene(scene)
        z = self.base.representation(execution, scene)
        b, n, _, _ = execution.shape
        path = torch.cat([torch.zeros_like(execution[:, :, :1]), execution], -2)
        points = self.base.footprint(path)

        grid = (points / 32)[..., [1, 0]].reshape(b, n * 9 * 5, 1, 2)
        local = F.grid_sample(
            scene["bev"],
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        local = local.squeeze(-1).transpose(1, 2).reshape(b, n, 9, 5 * 256)
        in_view = (points.abs() <= 32).all(-1).to(local.dtype)
        time = (
            torch.linspace(0, 1, 9, device=path.device, dtype=path.dtype)
            .view(1, 1, 9, 1)
            .expand(b, n, -1, -1)
        )
        geometry = torch.cat(
            [
                path[..., :2] / path.new_tensor([50, 20]),
                path[..., 2:3].sin(),
                path[..., 2:3].cos(),
                time,
                time.square(),
            ],
            -1,
        )
        tokens = (
            self.local(torch.cat([local, in_view], -1))
            + self.geometry(geometry)
            + self.context(z).unsqueeze(-2)
        )
        memory = self.temporal(tokens.reshape(b * n, 9, -1))

        query = self.queries.unsqueeze(0).expand(b * n, -1, -1) + self.context(
            z
        ).reshape(b * n, 1, -1)
        query = (
            query + self.query_attention(query, memory, memory, need_weights=False)[0]
        )
        query = query + self.query_ffn(query)
        query = query.reshape(b, n, 41, -1)
        dist = self.margin(query).float()
        return dict(
            margin_location=dist[..., 0],
            margin_scale=F.softplus(dist[..., 1]) + 0.01,
            offroad_logits=self.offroad(query).squeeze(-1).float(),
            hazard_logits=self.hazard(query).squeeze(-1).float(),
            dac_logits=self.base.heads["DAC"](z).squeeze(-1).float(),
        )
