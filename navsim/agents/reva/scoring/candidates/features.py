import torch
from navsim.agents.reva.scoring.candidates.regularization import (
    SafetyScratchSelector,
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
