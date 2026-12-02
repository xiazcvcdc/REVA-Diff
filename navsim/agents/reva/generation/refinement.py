import copy
import torch
from torch import nn
import torch.nn.functional as F

from navsim.agents.reva.generation.policy.model import V2TransfuserModel
from navsim.agents.reva.generation.policy.config import TransfuserConfig
from navsim.agents.reva.generation.layers.attention import (
    gen_sineembed_for_position,
)


class FrozenG1(nn.Module):
    def __init__(self, checkpoint, backbone, anchors):
        super().__init__()
        from training.resources import resolve_artifact

        checkpoint, backbone, anchors = map(
            resolve_artifact, (checkpoint, backbone, anchors)
        )
        config = TransfuserConfig()
        config.bkb_path, config.plan_anchor_path = str(backbone), str(anchors)
        self.model = V2TransfuserModel(config)
        self.model._trajectory_head._pdm_pool.shutdown(wait=True)
        state = torch.load(checkpoint, map_location="cpu")["state_dict"]
        state = {
            k.removeprefix("agent.").removeprefix("_transfuser_model."): v
            for k, v in state.items()
        }
        self.model.load_state_dict(state, strict=True)
        self.load_audit = {
            "checkpoint": str(checkpoint),
            "strict": True,
            "keys": len(state),
            "missing": [],
            "unexpected": [],
        }
        self.requires_grad_(False)
        self.eval()

    @property
    def head(self):
        return self.model._trajectory_head

    def train(self, mode=True):

        super().train(False)
        return self

    @torch.no_grad()
    def encode(self, features):

        model = self.model
        status = features["status_feature"]
        up, bev, _ = model._backbone(
            features["camera_feature"], features["lidar_feature"]
        )
        spatial_shape = up.shape[2:]
        bev_shape = bev.shape[2:]
        bev = model._bev_downscale(bev).flatten(-2, -1).permute(0, 2, 1)
        status_encoded = model._status_encoding(status)
        keyval = torch.cat([bev, status_encoded[:, None]], dim=1)
        keyval = keyval + model._keyval_embedding.weight[None]
        spatial = (
            keyval[:, :-1]
            .permute(0, 2, 1)
            .contiguous()
            .view(status.shape[0], -1, *bev_shape)
        )
        spatial = F.interpolate(
            spatial, size=spatial_shape, mode="bilinear", align_corners=False
        )
        spatial = torch.cat([spatial, up], dim=1)
        spatial = model.bev_proj(spatial.flatten(-2, -1).permute(0, 2, 1))
        spatial = (
            spatial.permute(0, 2, 1)
            .contiguous()
            .view(status.shape[0], -1, *spatial_shape)
        )
        query = model._query_embedding.weight[None].repeat(status.shape[0], 1, 1)
        query = model._tf_decoder(query, keyval)
        ego, agents = query.split(model._query_splits, dim=1)
        return dict(
            bev=spatial,
            spatial_shape=spatial_shape,
            ego=ego,
            agents=agents,
            status=status_encoded[:, None],
        )

    @torch.no_grad()
    def references(self, context):
        anchors = self.head.plan_anchor[None].expand(
            context["ego"].shape[0], -1, -1, -1
        )
        return rollout(self.head, context, anchors, [10, 0], eta=0)

    @torch.no_grad()
    def local_search(self, context, reference_xy, count=16, group_chunk=4):

        chunks = []
        for start in range(0, count, group_chunk):
            groups = min(group_chunk, count - start)
            center = reference_xy[:, None].expand(-1, groups, -1, -1, -1)
            center = center.reshape(reference_xy.shape[0], groups * 20, 8, 2)
            traj = rollout(self.head, context, center, list(range(18, -1, -2)), eta=1)
            chunks.append(traj.view(reference_xy.shape[0], groups, 20, 8, 3))
        return torch.cat(chunks, dim=1).transpose(1, 2).contiguous()


def rollout(head, context, center_xy, timesteps, eta):

    scheduler = head.diffusionrl_scheduler
    device = center_xy.device
    scheduler.set_timesteps(1000, device)
    center = head.norm_odo(center_xy)
    t = torch.full((center.shape[0],), 8, device=device, dtype=torch.long)
    state = scheduler.add_noise(center, torch.randn_like(center), t)
    for step in timesteps:
        xy = head.denorm_odo(state.clamp(-1, 1))
        current = head.plan_anchor_encoder(
            gen_sineembed_for_position(xy, hidden_dim=64).flatten(-2)
        )
        ts = torch.full((state.shape[0],), step, device=device, dtype=torch.long)
        embed = head.time_mlp(ts).view(state.shape[0], 1, -1)
        regression, _ = head.diff_decoder(
            current,
            xy,
            context["bev"],
            context["spatial_shape"],
            context["agents"],
            context["ego"],
            embed,
            context["status"],
            None,
        )
        state, _, _ = scheduler.step(
            head.norm_odo(regression[-1][..., :2]),
            torch.tensor(step, device=device),
            state,
            eta=eta,
        )
    return head.bezier_xyyaw(head.denorm_odo(state))


class Stage2Refiner(nn.Module):

    def __init__(self, g1_head):
        super().__init__()
        self.plan_anchor_encoder = copy.deepcopy(g1_head.plan_anchor_encoder)
        self.time_mlp = copy.deepcopy(g1_head.time_mlp)
        self.diff_decoder = copy.deepcopy(g1_head.diff_decoder)
        self.reference_encoder = copy.deepcopy(g1_head.plan_anchor_encoder)
        self.ref_fusion = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 256)
        )
        nn.init.zeros_(self.ref_fusion[-1].weight)
        nn.init.zeros_(self.ref_fusion[-1].bias)

        for name, parameter in self.diff_decoder.named_parameters():
            if "plan_cls_branch" in name:
                parameter.requires_grad_(False)
        self.diffusion_scheduler = copy.deepcopy(g1_head.diffusion_scheduler)
        self.diffusionrl_scheduler = copy.deepcopy(g1_head.diffusionrl_scheduler)
        self.requires_grad_(True)
        for name, parameter in self.diff_decoder.named_parameters():
            if "plan_cls_branch" in name:
                parameter.requires_grad_(False)

    @staticmethod
    def norm_odo(xy):
        return xy / xy.new_tensor([50, 20])

    @staticmethod
    def denorm_odo(xy):
        return xy * xy.new_tensor([50, 20])

    def predict_clean(self, state, times, reference_xy, context):
        xy = self.denorm_odo(state.clamp(-1, 1))
        current = self.plan_anchor_encoder(
            gen_sineembed_for_position(xy, hidden_dim=64).flatten(-2)
        )
        reference = self.reference_encoder(
            gen_sineembed_for_position(reference_xy, hidden_dim=64).flatten(-2)
        )
        fused = current + self.ref_fusion(torch.cat([current, reference], dim=-1))
        embed = self.time_mlp(times).view(state.shape[0], 1, -1)
        regression, _ = self.diff_decoder(
            fused,
            xy,
            context["bev"],
            context["spatial_shape"],
            context["agents"],
            context["ego"],
            embed,
            context["status"],
            None,
        )
        return regression[-1][..., :2]

    @torch.no_grad()
    def refine(self, reference_xy, context):

        device = reference_xy.device
        self.diffusionrl_scheduler.set_timesteps(1000, device)
        center = self.norm_odo(reference_xy)
        times = torch.full((reference_xy.shape[0],), 8, device=device, dtype=torch.long)
        state = self.diffusion_scheduler.add_noise(
            center, torch.randn_like(center), times
        )
        for step in [10, 0]:
            times.fill_(step)
            clean = self.predict_clean(state, times, reference_xy, context)
            state, _, _ = self.diffusionrl_scheduler.step(
                self.norm_odo(clean), torch.tensor(step, device=device), state, eta=0
            )

        from navsim.agents.reva.generation.policy.model import TrajectoryHead

        return TrajectoryHead.bezier_xyyaw(self, self.denorm_odo(state))
