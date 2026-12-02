import torch
from torch import nn
import torch.nn.functional as F
from navsim.agents.reva.prediction.mode_ranking import ConditionalModeRanker

INPUTS = (
    "history",
    "decoded",
    "context",
    "trajectory",
    "scale",
    "probabilities",
    "match_logit",
    "actor_class",
)


class TypedMotionOutput(nn.Module):
    def __init__(self, width=128, hidden=64):
        super().__init__()
        self.kind = nn.Embedding(3, 8)
        self.network = nn.Sequential(
            nn.Linear(width * 2 + 8 + 8, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 32),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, batch, ranker):
        decoded = batch["decoded"].float()
        B, N, K, W = decoded.shape
        cls = batch["actor_class"].long().clamp(0, 2)
        kind = self.kind(cls)[:, :, None].expand(-1, -1, K, -1)
        context = batch["context"].float()[:, :, None].expand(-1, -1, K, -1)
        current = batch["history"][:, :, -1]
        physical = torch.cat([current[..., 2:8], current[..., 8:10]], -1)
        physical = physical / physical.new_tensor([1, 1, 10, 4, 20, 20, 1, 3])
        physical = physical[:, :, None].expand(-1, -1, K, -1)
        delta = self.network(torch.cat([decoded, context, kind, physical], -1))
        mask = (cls > 0)[:, :, None, None]
        control = delta[..., :10].reshape(B * N * K, 5, 2).transpose(1, 2)
        control = (
            F.interpolate(control, size=10, mode="linear", align_corners=True)
            .transpose(1, 2)
            .reshape(B, N, K, 10, 2)
        )
        times = torch.arange(1, 11, device=decoded.device, dtype=torch.float32) / 10
        trajectory = (
            batch["trajectory"].float()
            + control * times[None, None, None, :, None] * mask[..., None]
        )
        scale = batch["scale"].float() * torch.exp(
            delta[..., 10:30].reshape(B, N, K, 10, 2).clamp(-3, 3) * mask[..., None]
        )
        inputs = {
            k: batch[k] for k in ("history", "decoded", "context", "probabilities")
        }
        inputs.update(trajectory=trajectory, scale=scale)
        ranked = ranker(inputs)
        mode_score = ranked["score"] + delta[..., 30] * (cls > 0)[:, :, None]
        match = batch["match_logit"].float() + delta[..., 31].mean(-1) * (cls > 0)
        return dict(
            trajectory=trajectory,
            scale=scale,
            score=mode_score,
            mode=mode_score.argmax(-1),
            probabilities=mode_score.softmax(-1),
            match_logit=match,
        )


def load_patch(path, device="cpu"):
    from training.resources import resolve_artifact

    path = resolve_artifact(path)
    from navsim.agents.reva.data.candidates.joint_selector_cache import file_hash

    state = torch.load(path, map_location="cpu")
    if state["schema"] != "unified_motion_repair_v1":
        raise ValueError("Not a unified motion repair patch")
    if file_hash(state["base_checkpoint"]) != state["base_sha256"]:
        raise ValueError("Frozen E3 checkpoint changed")
    ranker = ConditionalModeRanker(state["width"]).to(device)
    ranker.load_state_dict(state["ranker"], strict=True)
    ranker.eval()
    adapter = None
    if state.get("adapter") is not None:
        adapter = TypedMotionOutput(state["width"]).to(device)
        adapter.load_state_dict(state["adapter"], strict=True)
        adapter.eval()
    return ranker, adapter, state
