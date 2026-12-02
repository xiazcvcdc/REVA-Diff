import torch
from torch import nn
import torch.nn.functional as F
from navsim.agents.reva.scoring.candidates.training.world_bev_scorer import (
    SceneAdapter,
    TrainableSceneScorer,
)
from navsim.agents.reva.scoring.candidates.training.lqr_clean_scorer import (
    CleanBoundaryReadout,
    remove_dormant,
)
from navsim.agents.reva.scoring.candidates.training.lqr_execution_strong_model import (
    FeatureSelector,
)
from navsim.agents.reva.scoring.candidates.training.lqr_joint_temporal_model import (
    SharedExecutionSelector,
)
from navsim.agents.reva.generation.proposal.layers.attention import (
    GridSampleCrossBEVAttentionScorer,
    gen_sineembed_for_position,
    gen_sineembed_for_position_1d,
)
from navsim.agents.reva.perception.bev import query_field
from navsim.agents.reva.scoring.candidates.native_bev import (
    sampling_grid,
    sample_native,
    sparse_project_sample,
    clone_module,
    kinematics_and_points,
)


class NativeAttention(GridSampleCrossBEVAttentionScorer):
    def __init__(self, old, grid, backend, dilation):
        super().__init__(
            old.embed_dims,
            old.num_heads,
            old.num_levels,
            old.value_proj[0].in_channels,
            old.num_points,
            old.config,
        )
        self.grid = dict(grid)
        self.backend = backend
        self.value_proj[0].dilation = (dilation, dilation)
        self.value_proj[0].padding = (dilation, dilation)

    def forward(self, queries, traj_points, bev_feature, spatial_shape):
        if tuple(spatial_shape) != tuple(bev_feature.shape[-2:]):
            raise ValueError("Spatial shape differs")
        b, n, t, _ = traj_points.shape
        weights = self.attention_weights(queries).view(b, n, t).softmax(-1)
        if self.backend == "sparse":
            sampled = sparse_project_sample(
                bev_feature, traj_points, self.value_proj[0], self.grid
            )
        else:
            sampled, _ = sample_native(
                self.value_proj(bev_feature), traj_points, self.grid
            )
        out = (sampled * weights[..., None]).sum(-2)

        return self.dropout(self.output_proj(out)) + queries


def install_attention(selector, grid, backend, dilation):
    for layer in selector.decoder.layers:
        old = layer.cross_bev_attention
        layer.cross_bev_attention = clone_module(
            old, lambda old=old: NativeAttention(old, grid, backend, dilation)
        )


class NativeFeatureSelector(FeatureSelector):
    def __init__(self, config, grid, backend, dilation, matched):
        super().__init__(config)
        self.native_grid = dict(grid)
        self.matched = matched
        install_attention(self, grid, backend, dilation)
        remove_dormant(self)

    def representation(self, tr, scene):
        if tr.shape[-2:] != (8, 3):
            raise ValueError("Expected physical[B,N,8,3]")
        clamped = (tr / tr.new_tensor([50, 20, 1.57])).clamp(-1, 1) * tr.new_tensor(
            [50, 20, 1.57]
        )
        pos = gen_sineembed_for_position(clamped[..., :2], 64).flatten(-2)
        heading = gen_sineembed_for_position_1d(clamped[..., 2], 32).flatten(-2)
        feat = self.encoder(torch.cat([pos, heading], -1))

        xy = clamped[..., :2] if self.matched else tr[..., :2]
        if self.config.get("use_temporal", True):
            feat = feat + self.temporal_features(tr, scene)
        for layer in self.decoder.layers:
            feat = layer.cross_bev_attention(
                feat, xy, scene["bev"], scene["bev"].shape[-2:]
            )
            agents = layer.agent_input(scene["agents"])
            feat = layer.norm1(
                feat
                + layer.dropout(
                    layer.cross_agent_attention(
                        feat, agents, agents, need_weights=False
                    )[0]
                )
            )
            feat = layer.norm2(feat)
            ego = layer.ego_input(scene["ego"])
            feat = layer.norm3(
                feat
                + layer.dropout2(
                    layer.cross_ego_attention(feat, ego, ego, need_weights=False)[0]
                )
            )
            feat = layer.norm4(layer.ffn(feat))
        if self.config.get("use_context", True):
            feat = feat + self.context_out(
                self.context_attention(feat, feat, feat, need_weights=False)[0]
            )
        return feat

    def temporal_features(self, tr, scene):
        b, n, _, _ = tr.shape
        k, points, _, _ = kinematics_and_points(self, tr)
        sampled, _ = sample_native(scene["bev"], points, self.native_grid)
        z = self.kinematics(k) + self.local(sampled.reshape(b, n, 8, 5 * 256))
        agents = self.agent_proj(scene["agents"])
        flat = z.reshape(b, n * 8, -1)
        flat = flat + self.temporal_agent(flat, agents, agents, need_weights=False)[0]
        encoded = self.temporal(flat.reshape(b * n, 8, -1)).mean(1).reshape(b, n, -1)
        return self.time_proj(encoded)


class NativeExecutionSelector(SharedExecutionSelector):
    representation = NativeFeatureSelector.representation

    def __init__(self, config, grid, backend, dilation, matched):
        super().__init__(config)
        self.native_grid = dict(grid)
        self.matched = matched
        install_attention(self, grid, backend, dilation)
        remove_dormant(self)

    def temporal_features(self, tr, scene):
        b, n, _, _ = tr.shape
        k, points, _, yaw = kinematics_and_points(self, tr)
        sampled, _ = sample_native(scene["bev"], points, self.native_grid)
        z = self.kinematics(k) + self.local(sampled.reshape(b, n, 8, 5 * 256))
        v = scene["execution_speed"]
        h = tr.new_tensor([0.0, 0.3, 0.6, 0.9])
        displacement = (
            v[..., None, None]
            * torch.stack([yaw.cos(), yaw.sin()], -1)[..., None, :]
            * h[None, None, None, :, None]
        )
        projected = points.unsqueeze(-3) + displacement.unsqueeze(-2)
        roi, visible = sample_native(
            self.future_bev(scene["bev"]), projected, self.native_grid
        )
        shared = self.future_local(
            torch.cat(
                [
                    roi.reshape(b, n, 8, 4 * 5 * 64),
                    visible.to(roi.dtype).flatten(-2),
                    v[..., None] / 20,
                ],
                -1,
            )
        )
        z = z + shared
        agents = self.agent_proj(scene["agents"])
        flat = z.reshape(b, n * 8, -1)
        flat = flat + self.temporal_agent(flat, agents, agents, need_weights=False)[0]
        encoded = self.temporal(flat.reshape(b * n, 8, -1))
        self.last_temporal = encoded.reshape(b, n, 8, -1)
        return self.time_proj(encoded.mean(1).reshape(b, n, -1))


class NativeBoundary(CleanBoundaryReadout):
    def __init__(self, config, grid):
        super().__init__(config)
        self.native_grid = dict(grid)

    def forward(self, path, z, scene, base):
        b, n, _, _ = path.shape
        full = torch.cat([torch.zeros_like(path[:, :, :1]), path], -2)
        points = base.footprint(full)
        local, visible = sample_native(scene["bev"], points, self.native_grid)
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
            self.layers["local"](
                torch.cat(
                    [local.reshape(b, n, 9, 5 * 256), visible.to(local.dtype)], -1
                )
            )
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


class NativeCleanScorer(TrainableSceneScorer):
    def __init__(self, grid, backend, dilation, matched, **config):
        super().__init__(**config)
        base = config["base_config"]
        self.base = clone_module(
            self.base,
            lambda: NativeExecutionSelector(base, grid, backend, dilation, matched),
        )
        self.reference_base = clone_module(
            self.reference_base,
            lambda: NativeFeatureSelector(base, grid, backend, dilation, matched),
        )
        self.boundary = clone_module(self.boundary, lambda: NativeBoundary(base, grid))

        for module in self.modules():
            if config.get("dropout") is not None and isinstance(module, nn.Dropout):
                module.p = config["dropout"]
            if config.get("attention_dropout") is not None and isinstance(
                module, nn.MultiheadAttention
            ):
                module.dropout = config["attention_dropout"]
        if config.get("feature_dropout") is not None:
            for branch in (self.base, self.reference_base):
                branch.bev_channel_dropout.p = config["feature_dropout"]
                branch.agent_channel_dropout.p = config["feature_dropout"]


class NativeSceneAdapter(SceneAdapter):
    def __init__(self, grid, view):
        super().__init__(grid)
        self.view = view
        self.sampling_grid = sampling_grid(grid, view)
        g = self.sampling_grid
        pixel = g["pixel"]
        x = (
            g["xmin"]
            + (torch.arange(round((g["xmax"] - g["xmin"]) / pixel)) + 0.5) * pixel
        )
        y = (
            g["ymin"]
            + (torch.arange(round((g["ymax"] - g["ymin"]) / pixel)) + 0.5) * pixel
        )
        xx, yy = torch.meshgrid(x, y, indexing="ij")
        self.local_xy = torch.stack([xx, yy], -1)

    def forward(self, features, status):
        native = torch.cat([features["fusion"], features["decoded"]], 1).float()
        b = len(native)
        if status.shape != (b, 8):
            raise ValueError("Expected current ego status[B,8]")
        projected = self.project(native)
        if self.view == "native":
            local = projected
        else:
            local, valid = query_field(
                projected,
                self.local_xy[None].expand(b, -1, -1, -1),
                dict(self.grid, pixel=self.grid["bev_pixel"]),
            )
            local = (local * valid[..., None]).permute(0, 3, 1, 2).contiguous()
        memory = F.adaptive_avg_pool2d(projected, (24, 16)).flatten(2).transpose(
            1, 2
        ) + self.position(self.context_xy)
        s = self.status(status.float())[:, None]
        tokens = self.context(self.queries[None].expand(b, -1, -1) + s, memory)
        return dict(
            bev=local,
            agents=tokens[:, 1:],
            ego=tokens[:, :1],
            status=s,
            status_raw=status.float(),
        )


class NativeWorldBEVScorer(nn.Module):
    def __init__(
        self, grid, config, view="native", attention_backend="sparse", conv_dilation=2
    ):
        super().__init__()
        if attention_backend not in ("sparse", "dense") or conv_dilation not in (1, 2):
            raise ValueError("Invalid native query options")
        self.grid = dict(grid)
        self.config = config
        self.native_options = dict(
            view=view, attention_backend=attention_backend, conv_dilation=conv_dilation
        )
        g = sampling_grid(grid, view)
        self.adapter = NativeSceneAdapter(grid, view)
        self.scorer = NativeCleanScorer(
            g, attention_backend, conv_dilation, view == "matched", **config
        )

    def forward(
        self,
        features,
        status,
        reference,
        execution,
        diagnostics,
        execution_speed,
        with_boundary=True,
    ):
        return self.scorer(
            reference,
            execution,
            diagnostics,
            self.adapter(features, status),
            execution_speed,
            with_boundary,
        )


def load_native_world_scorer(path, device="cpu"):
    from training.resources import resolve_artifact

    path = resolve_artifact(path)
    from navsim.agents.reva.data.candidates.joint_selector_cache import file_hash

    saved = torch.load(path, map_location="cpu")
    if saved.get("schema") != "world_bev_scorer_native_v1":
        raise ValueError("Expected native0.5m scorer export")
    if file_hash(saved["world_checkpoint"]) != saved["world_sha"]:
        raise ValueError("Frozen world checkpoint changed")
    model = NativeWorldBEVScorer(
        saved["grid"], saved["scorer_config"], **saved["native_options"]
    )
    model.load_state_dict(saved["model"], strict=True)
    return model.to(device).eval(), saved
