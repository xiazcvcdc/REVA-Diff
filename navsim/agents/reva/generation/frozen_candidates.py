import json

import numpy as np
import torch
from torch import nn
from navsim.agents.reva.generation.refinement import FrozenG1, Stage2Refiner
from navsim.agents.reva.generation.cache_data import DEFAULT_CACHE, seed_for
from navsim.agents.reva.generation.proposal.model import V2TransfuserModel
from navsim.agents.reva.generation.proposal.config import TransfuserConfig
from navsim.agents.reva.generation.layers.attention import (
    gen_sineembed_for_position,
)


def load_selector(path, backbone, anchors):
    config = TransfuserConfig()
    config.bkb_path = str(backbone)
    config.plan_anchor_path = str(anchors)
    model = V2TransfuserModel(config)
    model._trajectory_head._pdm_pool.shutdown(wait=True)
    original = torch.load(path, map_location="cpu")["state_dict"]
    state = {
        k.removeprefix("agent.").removeprefix("_transfuser_model."): v
        for k, v in original.items()
    }
    ignored = state.pop("_trajectory_head.vocab", None)
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False).eval()
    return model, config


class FrozenJointGenerator(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.settings = config
        source = json.loads((DEFAULT_CACHE / "manifest.json").read_text())
        self.selector, self.selector_config = load_selector(
            config["selector_checkpoint"], source["backbone"], source["anchors"]
        )
        self.rl = FrozenG1(
            source["g1_checkpoint"], source["backbone"], source["anchors"]
        )
        self.g2 = Stage2Refiner(self.rl.head)
        state = torch.load(config["g2_checkpoint"], map_location="cpu")
        if state.get("weights_kind") != "raw" or int(state.get("epoch", 0)) < 1:
            raise ValueError("需要已完成训练轮次的 RAW 二阶段权重")
        if state["g1_sha256"] != source["g1_sha256"]:
            raise ValueError("G2/RL encoder mismatch")
        self.g2.load_state_dict(state["g2_state_dict"], strict=True)
        self.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def scene(self, features):

        class Proxy:
            pass

        proxy = Proxy()
        proxy.model = self.selector
        context = FrozenG1.encode(proxy, features)
        context["status_raw"] = features["status_feature"]
        return context

    @torch.no_grad()
    def generate_g1(self, context, token, groups=40):
        h = self.selector._trajectory_head
        center = h.plan_anchor[None].repeat(1, groups, 1, 1)
        noises = []
        for g in range(groups):
            seed_for(token, f"joint_g1_{g}", self.settings["seed"])
            noises.append(torch.randn_like(center[:, :20]))
        noise = torch.cat(noises, 1)
        return denoise(h, center, context, noise, False)

    @torch.no_grad()
    def generate_g2(self, features, g1, token, groups=40):
        context = self.rl.encode(features)
        noises = []
        for g in range(groups):
            seed_for(token, f"joint_g2_{g}", self.settings["seed"])
            noises.append(torch.randn_like(g1[:, :20, :, :2]))
        return denoise(self.g2, g1[..., :2], context, torch.cat(noises, 1), True)

    @torch.no_grad()
    def online(self, features, token):
        context = self.scene(features)
        g1 = self.generate_g1(context, token, 1)
        g2 = self.generate_g2(features, g1, token, 1)
        return context, torch.cat([g1, g2], 1)


def denoise(head, center, context, noise, reference_conditioned):
    device = center.device
    scheduler = head.diffusionrl_scheduler
    scheduler.set_timesteps(1000, device)
    t = torch.full((len(center),), 8, device=device, dtype=torch.long)
    state = head.diffusion_scheduler.add_noise(head.norm_odo(center), noise, t)
    for step in [10, 0]:
        t.fill_(step)
        if reference_conditioned:
            clean = head.predict_clean(state, t, center, context)
        else:
            xy = head.denorm_odo(state.clamp(-1, 1))
            query = head.plan_anchor_encoder(
                gen_sineembed_for_position(xy, hidden_dim=64).flatten(-2)
            )
            embed = head.time_mlp(t).view(len(center), 1, -1)
            regression = head.diff_decoder(
                query,
                xy,
                context["bev"],
                context["spatial_shape"],
                context["agents"],
                context["ego"],
                embed,
                context["status"],
                None,
            )[0]
            clean = regression[-1][..., :2]
        state, _, _ = scheduler.step(
            head.norm_odo(clean), torch.tensor(step, device=device), state, eta=0
        )

    if reference_conditioned:
        from navsim.agents.reva.generation.policy.model import TrajectoryHead

        return TrajectoryHead.bezier_xyyaw(head, head.denorm_odo(state))
    return head.bezier_xyyaw(head.denorm_odo(state))
