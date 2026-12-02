import torch
from torch import nn
import torch.nn.functional as F
from navsim.agents.reva.scoring.candidates.training.lqr_execution_strong_model import (
    FeatureSelector,
)
from navsim.agents.reva.scoring.candidates.training.lqr_joint_temporal_model import (
    SharedExecutionSelector,
    TemporalReadout,
)
from navsim.agents.reva.scoring.candidates.training.lqr_joint_boundary_model import (
    BoundaryReadout,
)
from navsim.agents.reva.scoring.training.scoring_objectives import factor


class CleanBoundaryReadout(nn.Module):
    def __init__(self, config):
        super().__init__()
        prototype = BoundaryReadout(config)
        self.layers = nn.ModuleDict(
            {
                k: v
                for k, v in prototype.layers.items()
                if k not in ["margin", "hazard", "offroad"]
            }
        )
        self.queries = prototype.queries
        self.offroad = prototype.layers["offroad"]
        self.margin = nn.Linear(prototype.layers["margin"].in_features, 1)

    def forward(self, path, z, scene, base):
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
        return dict(
            margin_location=self.margin(query).squeeze(-1).float(),
            offroad_logits=self.offroad(query).squeeze(-1).float(),
        )


class CleanTemporalReadout(nn.Module):
    def __init__(self, d):
        super().__init__()
        prototype = TemporalReadout(d)
        for name in ["memory", "context", "attention", "ffn", "grid", "progress"]:
            setattr(self, name, getattr(prototype, name))
        self.queries = prototype.queries

    def forward(self, tokens, z):
        b, n, _, _ = tokens.shape
        memory = self.memory(tokens).reshape(b * n, 8, -1)
        query = self.queries[None] + self.context(z).reshape(b * n, 1, -1)
        query = query + self.attention(query, memory, memory, need_weights=False)[0]
        query = query + self.ffn(query)
        query = query.reshape(b, n, 41, -1)
        progress = (
            self.progress(
                torch.cat([tokens, z.unsqueeze(-2).expand(-1, -1, 8, -1)], -1)
            )
            .squeeze(-1)
            .float()
        )
        return dict(ttc_grid_logits=self.grid(query).float(), route_progress=progress)


def remove_dormant(base):

    base.pdms = nn.Identity()
    base.zero = nn.Identity()
    for layer in base.decoder.layers:
        layer.self_attn = nn.Identity()


class CleanScorer(nn.Module):
    def __init__(
        self, base_config, dropout=None, attention_dropout=None, feature_dropout=None
    ):
        super().__init__()
        self.base = SharedExecutionSelector(base_config)
        self.reference_base = FeatureSelector(base_config)
        for base in [self.base, self.reference_base]:
            remove_dormant(base)
        self.boundary = CleanBoundaryReadout(base_config)
        self.temporal_head = CleanTemporalReadout(base_config["temporal_dim"])
        for value in [dropout, attention_dropout, feature_dropout]:
            if value is not None and not 0 <= value < 0.8:
                raise ValueError("Invalid dropout")
        for module in self.modules():
            if dropout is not None and isinstance(module, nn.Dropout):
                module.p = dropout
            if attention_dropout is not None and isinstance(
                module, nn.MultiheadAttention
            ):
                module.dropout = attention_dropout
        if feature_dropout is not None:
            for base in [self.base, self.reference_base]:
                base.bev_channel_dropout.p = feature_dropout
                base.agent_channel_dropout.p = feature_dropout
        self.settings = dict(
            base_config=base_config,
            dropout=dropout,
            attention_dropout=attention_dropout,
            feature_dropout=feature_dropout,
        )

    def initialize(self, path):
        state = torch.load(path, map_location="cpu")
        if (
            state.get("schema") != "lqr_overnight_v1"
            or state["config"]["model"]["variant"] != "joint"
        ):
            raise ValueError(
                "Require the same original joint epoch6 RAW initialization as winning03 trial"
            )
        if state["config"]["model"]["base_config"] != self.settings["base_config"]:
            raise ValueError("Source architecture differs")
        target = self.state_dict()
        source = state["model"]
        loaded = {k: v for k, v in source.items() if k in target}
        expected = {
            k
            for k in target
            if k.startswith(("boundary.", "temporal_head.", "base.future_"))
        }
        missing = set(target) - set(loaded)
        if missing != expected:
            raise ValueError(
                "Unexpected retained-path transfer mismatch: " + str(missing ^ expected)
            )
        result = self.load_state_dict(loaded, strict=False)
        if set(result.missing_keys) != expected or result.unexpected_keys:
            raise ValueError("Unexpected checkpoint transfer")
        if any(not torch.equal(self.state_dict()[k], source[k]) for k in loaded):
            raise ValueError("Retained source weights changed during transfer")
        return dict(
            checkpoint=str(path),
            epoch=state["epoch"],
            kind=state["kind"],
            strict_retained_paths=True,
            loaded_keys=len(loaded),
            new_keys=len(expected),
            discarded_source_keys=len(source) - len(loaded),
            zero_future_projection=True,
            not_loaded_from_best919=True,
            retained_parameters=sum(
                v.numel() for k, v in target.items() if k in loaded
            ),
        )

    def encode_scene(self, scene):
        if set(scene) - {"bev", "agents", "ego", "status", "status_raw"}:
            raise ValueError("Teacher fields forbidden in model inputs")
        if any(v.requires_grad for v in scene.values()):
            raise ValueError("Scene cache must have no upstream gradient")
        return self.base.regularize_scene(scene)

    def score(self, reference, execution, diagnostics, state, with_boundary=True):
        ze = self.base.representation(execution, state)
        tokens = self.base.last_temporal
        self.base.last_temporal = None
        zr = self.reference_base.representation(reference, state)
        names = ["NC", "DAC", "EP", "TTC", "C"]
        ref = torch.stack(
            [self.reference_base.heads[k](zr).squeeze(-1) for k in names], -1
        )
        exe = torch.stack([self.base.heads[k](ze).squeeze(-1) for k in names], -1)
        pred = dict(
            reference_sub_logits=ref,
            execution_sub_logits=exe,
            reference_factor=factor(ref),
            execution_factor=factor(exe),
        )
        pred["blend_factor"] = 0.5 * (
            pred["reference_factor"] + pred["execution_factor"]
        )
        if with_boundary:
            if tokens is None:
                raise RuntimeError("Temporal features required")
            devices = [execution.device.index] if execution.is_cuda else []
            with torch.random.fork_rng(devices=devices):
                pred["boundary"] = self.boundary(execution, ze, state, self.base)
                pred["temporal"] = self.temporal_head(tokens, ze)
        return pred

    def forward(
        self,
        reference,
        execution,
        diagnostics,
        scene,
        execution_speed,
        with_boundary=True,
    ):
        if (
            execution_speed.shape != execution.shape[:-1]
            or not torch.isfinite(execution_speed).all()
            or (execution_speed < 0).any()
        ):
            raise ValueError("Expected known LQR ego speeds[B,N,8]")
        state = self.encode_scene(scene)
        return self.score(
            reference,
            execution,
            diagnostics,
            dict(state, execution_speed=execution_speed),
            with_boundary,
        )
