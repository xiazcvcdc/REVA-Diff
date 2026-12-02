import torch
from torch import nn
import torch.nn.functional as F
from navsim.agents.reva.scoring.candidates.training.safety_features import (
    SafetyScratchSelector,
    safety_scratch_loss,
)
from navsim.agents.reva.generation.proposal.layers.attention import (
    gen_sineembed_for_position,
    gen_sineembed_for_position_1d,
)


class FeatureSelector(SafetyScratchSelector):
    def representation(self, tr, scene):

        if tr.shape[-2:] != (8, 3):
            raise ValueError("Expected physical[B,N,8,3]")
        normalized = tr / tr.new_tensor([50, 20, 1.57])
        clamped = normalized.clamp(-1, 1) * tr.new_tensor([50, 20, 1.57])
        pos = gen_sineembed_for_position(clamped[..., :2], 64).flatten(-2)
        heading = gen_sineembed_for_position_1d(clamped[..., 2], 32).flatten(-2)
        feat = self.encoder(torch.cat([pos, heading], -1))
        xy = clamped[..., :2]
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
        if self.config.get("use_context", True):
            feat = feat + self.context_out(
                self.context_attention(feat, feat, feat, need_weights=False)[0]
            )
        return feat


class StrongExecutionScorer(nn.Module):
    def __init__(self, mode, base_config):
        super().__init__()
        if mode not in ["reference", "execution", "execution_delta"]:
            raise ValueError("Unknown full-size control")
        self.mode = mode
        self.settings = dict(mode=mode, base_config=base_config)
        self.base = FeatureSelector(base_config)
        self.delta_adapter = nn.Sequential(
            nn.LayerNorm(512 * 3 + 12),
            nn.Linear(512 * 3 + 12, 256),
            nn.GELU(),
            nn.Linear(256, 512),
        )
        nn.init.zeros_(self.delta_adapter[-1].weight)
        nn.init.zeros_(self.delta_adapter[-1].bias)
        self.delta_adapter.requires_grad_(mode == "execution_delta")
        self.risk_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(524),
                    nn.Linear(524, 256),
                    nn.GELU(),
                    nn.Dropout(0.1),
                    nn.Linear(256, 1),
                )
                for _ in range(4)
            ]
        )
        self.value_head = nn.Sequential(
            nn.LayerNorm(524), nn.Linear(524, 128), nn.GELU(), nn.Linear(128, 1)
        )
        self.load_audit = {}

    def load_base(self, checkpoint):
        state = torch.load(checkpoint, map_location="cpu")
        if state.get("epoch") != 7 or state.get("kind") != "ema":
            raise ValueError("Expected fixed epoch7 EMA evidence80 checkpoint")
        weights = {
            k[len("base.") :]: v
            for k, v in state["model"].items()
            if k.startswith("base.")
        }
        status = self.base.load_state_dict(weights, strict=True)
        self.load_audit = dict(
            strict=True,
            keys=len(weights),
            missing=list(status.missing_keys),
            unexpected=list(status.unexpected_keys),
        )
        return self.load_audit

    def encode_scene(self, scene):
        if any(k in scene for k in ["metrics", "world_target", "valid"]):
            raise ValueError("Targets forbidden in network inputs")
        return self.base.regularize_scene(scene)

    def score(self, reference, execution, diagnostics, state):
        path = reference if self.mode == "reference" else execution
        devices = [path.device.index] if path.is_cuda else []
        z = self.base.representation(path, state)
        scales = path.new_tensor([5, 10, 5, 10, 10, 1, 20, 10, 50, 1, 10, 2])
        d = (
            (diagnostics / scales).clamp(-10, 10)
            if self.mode == "execution_delta"
            else torch.zeros_like(diagnostics)
        )
        if self.mode == "execution_delta":

            with torch.random.fork_rng(devices=devices), torch.no_grad():
                raw = self.base.representation(reference, state)
            z = z + self.delta_adapter(torch.cat([z, raw, z - raw, d], -1))
        sub = torch.stack(
            [
                self.base.heads[name](z).squeeze(-1)
                for name in ["NC", "DAC", "EP", "TTC", "C"]
            ],
            -1,
        )
        nc, dac, ep, ttc, comfort = sub.sigmoid().unbind(-1)
        factor = nc * dac * (5 * ep + 5 * ttc + 2 * comfort) / 12

        evidence = torch.cat([z.detach(), d], -1)
        with torch.random.fork_rng(devices=devices):
            risk = torch.cat([head(evidence) for head in self.risk_heads], -1)
            value = self.value_head(evidence).squeeze(-1).sigmoid()
        return dict(
            sub_logits=sub,
            combined=factor,
            factor=factor,
            value=value,
            risk_logits=risk,
        )

    def forward(self, reference, execution, diagnostics, scene):
        return self.score(reference, execution, diagnostics, self.encode_scene(scene))


def strong_loss(pred, metrics, valid, progress):

    ramp = min(1.0, max(0.0, (progress - 1) / 2))
    primary = safety_scratch_loss(
        pred, metrics, valid, safety_weight=0.3 * ramp, margin=0.7
    )

    def mean(x, mask):
        return ((x * mask).sum(1) / mask.sum(1).clamp_min(1)).mean()

    truth = torch.stack(
        [
            metrics[..., 0] <= 1e-7,
            metrics[..., 1] <= 1e-7,
            metrics[..., 2] <= 1e-7,
            metrics[..., 4] < 1 - 1e-7,
        ],
        -1,
    ).float()
    bce = F.binary_cross_entropy_with_logits(
        pred["risk_logits"], truth, reduction="none"
    )
    risk = (
        sum(mean(bce[..., i], valid[..., col]) for i, col in enumerate([0, 1, 2, 4]))
        / 4
    )
    value = mean(
        F.smooth_l1_loss(pred["value"], metrics[..., 0], beta=0.1, reduction="none"),
        valid[..., 0],
    )
    return dict(
        total=primary["total"] + risk + value,
        sub=primary["total"],
        risk=risk,
        value=value,
        rank=primary["EP_rank"],
        safety=primary["safety_rank"],
    )
