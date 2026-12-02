import torch
from torch import nn
import torch.nn.functional as F
from navsim.agents.reva.generation.proposal.model import (
    ScorerTransformerDecoderLayer,
    ScorerTransformerDecoder,
)
from navsim.agents.reva.generation.proposal.config import TransfuserConfig
from navsim.agents.reva.generation.proposal.layers.attention import (
    linear_relu_ln,
    gen_sineembed_for_position,
    gen_sineembed_for_position_1d,
)


class JointSelector(nn.Module):
    def __init__(self, config, pretrained=None):
        super().__init__()
        self.config = config
        c = TransfuserConfig()
        self.encoder = nn.Sequential(
            *linear_relu_ln(256, 1, 1, 1024), nn.Linear(256, 512)
        )
        layer = ScorerTransformerDecoderLayer(8, 256, 1024, c)
        self.decoder = ScorerTransformerDecoder(layer, 3)
        self.heads = nn.ModuleDict(
            {
                name: nn.Sequential(
                    *linear_relu_ln(512, 2 if name == "EP" else 1, 2), nn.Linear(512, 1)
                )
                for name in ["NC", "DAC", "EP", "TTC", "C"]
            }
        )
        self.pdms = nn.Sequential(
            nn.LayerNorm(512), nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 1)
        )
        self.zero = nn.Sequential(
            nn.LayerNorm(512), nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 1)
        )
        d = config["temporal_dim"]
        self.kinematics = nn.Linear(11, d)
        self.local = nn.Linear(256 * 5, d)
        temporal = nn.TransformerEncoderLayer(
            d, config["temporal_heads"], d * 4, config["dropout"], batch_first=True
        )
        self.temporal = nn.TransformerEncoder(temporal, config["temporal_layers"])
        self.temporal_agent = nn.MultiheadAttention(
            d, config["temporal_heads"], dropout=config["dropout"], batch_first=True
        )
        self.agent_proj = nn.Linear(256, d)
        self.time_proj = nn.Linear(d, 512)
        nn.init.zeros_(self.time_proj.weight)
        nn.init.zeros_(self.time_proj.bias)
        self.context_attention = nn.MultiheadAttention(
            512, 16, dropout=config["dropout"], batch_first=True
        )
        self.context_out = nn.Linear(512, 512)
        nn.init.zeros_(self.context_out.weight)
        nn.init.zeros_(self.context_out.bias)
        from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters

        v = get_pacifica_parameters()
        self.register_buffer(
            "body_offsets",
            torch.tensor(
                [
                    [v.rear_axle_to_center, 0],
                    [v.front_length, v.half_width],
                    [v.front_length, -v.half_width],
                    [-v.rear_length, v.half_width],
                    [-v.rear_length, -v.half_width],
                ],
                dtype=torch.float32,
            ),
        )
        self.load_audit = {}
        if pretrained is not None:
            self.load_original(pretrained)

    def load_original(self, path):
        original = torch.load(path, map_location="cpu")["state_dict"]
        prefix = "agent._transfuser_model._trajectory_head."
        source = {
            k.removeprefix(prefix): v
            for k, v in original.items()
            if k.startswith(prefix)
        }
        if not source:
            raise ValueError("Unrecognized original selector checkpoint keys")
        mapping = {
            "encoder": "plan_anchor_scorer_encoder",
            "decoder": "fine_scorer_decoder",
        }
        for name in self.heads:
            mapping["heads." + name] = "fine_" + name + "_head"
        loaded = []
        for target, old in mapping.items():
            module = self.get_submodule(target)
            values = {
                k[len(old) + 1 :]: v
                for k, v in source.items()
                if k.startswith(old + ".")
            }
            module.load_state_dict(values, strict=True)
            loaded.append(target)
        self.context_attention.load_state_dict(
            self.decoder.layers[-1].self_attn.state_dict(), strict=True
        )
        self.load_audit = dict(
            strict_modules=loaded,
            new_modules=["temporal", "footprint", "pdms", "zero", "context_out"],
            original_subscore_heads=True,
        )

    def footprint(self, tr):
        yaw = tr[..., 2]
        c, s = yaw.cos(), yaw.sin()
        o = self.body_offsets
        dx = c[..., None] * o[:, 0] - s[..., None] * o[:, 1]
        dy = s[..., None] * o[:, 0] + c[..., None] * o[:, 1]
        return tr[..., :2].unsqueeze(-2) + torch.stack([dx, dy], -1)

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
            else tr[..., :2].unsqueeze(-2).expand(-1, -1, -1, 5, -1)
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
        agents = self.agent_proj(scene["agents"])
        flat = z.reshape(b, n * 8, -1)
        flat = flat + self.temporal_agent(flat, agents, agents, need_weights=False)[0]
        encoded = self.temporal(flat.reshape(b * n, 8, -1)).mean(1).reshape(b, n, -1)
        return self.time_proj(encoded)

    def forward(self, tr, scene, unary_only=False):
        if tr.shape[-2:] != (8, 3):
            raise ValueError("Expected physical [B,N,8,3]")
        normalized = tr / tr.new_tensor([50, 20, 1.57])
        clamped = normalized.clamp(-1, 1) * tr.new_tensor([50, 20, 1.57])
        pos = gen_sineembed_for_position(clamped[..., :2], 64).flatten(-2)
        heading = gen_sineembed_for_position_1d(clamped[..., 2], 32).flatten(-2)
        feat = self.encoder(torch.cat([pos, heading], -1))
        xy = clamped[..., :2]
        if self.config["architecture"] == "v0":

            feat = self.decoder(
                feat,
                xy,
                scene["bev"],
                (64, 64),
                scene["agents"],
                scene["ego"],
                None,
                scene["status"],
                None,
            )[-1]
        else:
            if self.config.get("use_temporal", True):
                feat = feat + self.temporal_features(tr, scene)
            for layer in self.decoder.layers:
                feat = layer.cross_bev_attention(feat, xy, scene["bev"], (64, 64))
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
            if not unary_only and self.config.get("use_context", True):
                feat = feat + self.context_out(
                    self.context_attention(feat, feat, feat, need_weights=False)[0]
                )
        sub = torch.stack(
            [self.heads[k](feat).squeeze(-1) for k in ["NC", "DAC", "EP", "TTC", "C"]],
            -1,
        )
        probability = sub.sigmoid()
        nc, dac, ep, ttc, comfort = probability.unbind(-1)
        return dict(
            sub_logits=sub,
            pdms=self.pdms(feat).squeeze(-1).sigmoid(),
            zero_logits=self.zero(feat).squeeze(-1),
            combined=nc * dac * (5 * ttc + 5 * ep + 2 * comfort) / 12,
        )
