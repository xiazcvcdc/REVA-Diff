import copy
from dataclasses import dataclass, asdict
import math
import numpy as np
import torch
from torch import nn
from torch.distributions import LowRankMultivariateNormal, kl_divergence
from navsim.agents.reva.generation.training.stage2_g1 import FrozenG1, Stage2Refiner


@dataclass
class ProgressiveRLConfig:
    groups: int = 8
    structured_sigma: float = 0.06
    independent_sigma: float = 0.002
    clip_ratio: float = 0.15
    max_kl: float = 0.03
    initial_kl_weight: float = 0.0001
    keep_weight: float = 0.1
    expert_weight: float = 0.02
    keep_threshold: float = 0.8
    keep_tolerance_m: float = 0.25
    reward_tolerance: float = 0.005
    regression_margin: float = 0.02
    gain_scale: float = 0.1
    discount: float = 0.8

    def __post_init__(self):
        if self.groups < 2:
            raise ValueError("At least two samples per mode are required")
        for key, value in asdict(self).items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid RL setting: {key}")
        if min(self.independent_sigma, self.gain_scale, self.max_kl) <= 0:
            raise ValueError(
                "Independent noise, gain scale and KL limit must be positive"
            )
        if not 0 < self.clip_ratio < 1 or not 0 < self.discount <= 1:
            raise ValueError("Invalid PPO clipping/discount")
        if self.keep_threshold > 1:
            raise ValueError("keep threshold is reward in 0..1")


def build_advantages(metrics, reference_metrics, cfg):

    if (
        metrics.ndim != 4
        or metrics.shape[-2:] != (20, 6)
        or reference_metrics.shape != (metrics.shape[0], 20, 6)
    ):
        raise ValueError("Expected [B,G,20,6] candidate and [B,20,6] reference metrics")
    if (
        metrics.shape[1] < 2
        or not torch.isfinite(metrics).all()
        or not torch.isfinite(reference_metrics).all()
    ):
        raise ValueError("Need finite scores and multiple samples per mode")
    r = metrics[..., 0].float()
    base = reference_metrics[..., 0].float()[:, None]
    safe = (metrics[..., 1] == 1) & (metrics[..., 2] == 1)
    safe_ref = ((reference_metrics[..., 1] == 1) & (reference_metrics[..., 2] == 1))[
        :, None
    ]
    std = r.std(dim=1, unbiased=False, keepdim=True)
    relative = (r - r.mean(dim=1, keepdim=True)) / (std + 1e-4)
    positive = relative.clamp(0, 3) * (r >= base - cfg.reward_tolerance) * safe

    gain = (
        ((r - base) / cfg.gain_scale).clamp(0, 1)
        * (r > base + cfg.reward_tolerance)
        * safe
    )
    recovery = (~safe_ref & safe).float() * 0.5
    adv = positive + 0.5 * gain + recovery

    degradation = safe_ref & safe & (r < base - cfg.regression_margin)
    adv = torch.where(degradation, -((base - r) / cfg.gain_scale).clamp(0, 1), adv)
    adv = torch.where(~safe, torch.full_like(adv, -1.0), adv)
    result = adv.detach().clamp(-1, 4)
    diagnostics = dict(
        positive_adv_rate=float((result > 0).float().mean()),
        negative_adv_rate=float((result < 0).float().mean()),
        zero_adv_rate=float((result == 0).float().mean()),
        zero_variance_group_rate=float((std.squeeze(1) < 1e-5).float().mean()),
        sampled_safe_rate=float(safe.float().mean()),
        reference_safe_rate=float(safe_ref.float().mean()),
        new_unsafe_rate_among_safe_references=float(
            (~safe & safe_ref).sum() / (safe_ref.sum() * r.shape[1]).clamp_min(1)
        ),
        safe_sample_rate_among_unsafe_references=float(
            (safe & ~safe_ref).sum() / ((~safe_ref).sum() * r.shape[1]).clamp_min(1)
        ),
        improvement_found_rate=float(
            (safe & (r > base + cfg.reward_tolerance)).any(1).float().mean()
        ),
        recovery_found_rate=float(
            (safe.any(1) & ~safe_ref[:, 0]).sum()
            / ((~safe_ref[:, 0]).sum().clamp_min(1))
        ),
        exploration_mean_pdms=float(r.mean() * 100),
        exploration_best_per_mode_pdms=float(r.max(1).values.mean() * 100),
        exploration_oracle_per_scene_pdms=float(
            r.flatten(1).max(1).values.mean() * 100
        ),
    )
    return result, diagnostics


def covariance_factors(reference_xy, cfg):

    ref = (
        reference_xy.detach().float() / reference_xy.new_tensor([50.0, 20.0])
    ).flatten(-2)
    mask = torch.arange(16, device=ref.device) % 2 == 0
    longitudinal = ref * mask * cfg.structured_sigma
    lateral = ref * (~mask) * cfg.structured_sigma
    factor = torch.stack([longitudinal, lateral], -1)
    diagonal = torch.full_like(ref, cfg.independent_sigma**2)
    return factor, diagonal


def transition_distribution(mean, reference_xy, cfg):
    factor, diagonal = covariance_factors(reference_xy, cfg)
    return LowRankMultivariateNormal(mean.float().flatten(-2), factor, diagonal)


def ddim_mean(head, clean_xy, state, timestep):

    scheduler = head.diffusionrl_scheduler
    alpha = scheduler.alphas_cumprod[timestep].to(state.device).float()
    previous = (
        (
            scheduler.alphas_cumprod[timestep - 1]
            if timestep > 0
            else scheduler.final_alpha_cumprod
        )
        .to(state.device)
        .float()
    )
    clean = head.norm_odo(clean_xy.float())
    epsilon = (state.float() - alpha.sqrt() * clean) / (1 - alpha).sqrt()
    if scheduler.config.clip_sample:
        clean = clean.clamp(
            -scheduler.config.clip_sample_range, scheduler.config.clip_sample_range
        )
    return previous.sqrt() * clean + (1 - previous).clamp_min(0).sqrt() * epsilon


def ppo_objective(logp, old_logp, advantages, cfg):
    log_ratio = logp - old_logp
    ratio = log_ratio.clamp(-20, 20).exp()
    clipped = ratio.clamp(1 - cfg.clip_ratio, 1 + cfg.clip_ratio)
    loss = -torch.minimum(ratio * advantages, clipped * advantages).mean()
    return loss, dict(
        ratio_mean=ratio.detach().mean(),
        clip_fraction=((ratio - 1).abs() > cfg.clip_ratio).float().mean().detach(),
        log_ratio_abs_max=log_ratio.detach().abs().max(),
    )


class ProgressiveRLAgent(nn.Module):
    def __init__(self, checkpoint, backbone, anchors, config=None):
        super().__init__()
        self.g1 = FrozenG1(checkpoint, backbone, anchors)
        self.g2 = Stage2Refiner(self.g1.head)
        self.initial_g2 = copy.deepcopy(self.g2).requires_grad_(False).eval()
        self.config = config or ProgressiveRLConfig()
        self.train()

    def train(self, mode=True):
        super().train(mode)
        self.g1.eval()
        self.initial_g2.eval()

        for module in self.g2.modules():
            if isinstance(module, nn.Dropout):
                module.eval()
        return self

    @staticmethod
    def repeat_context(context, groups):
        return {
            k: v.repeat_interleave(groups, dim=0) if torch.is_tensor(v) else v
            for k, v in context.items()
        }

    @torch.no_grad()
    def prepare(self, features):
        context = self.g1.encode(features)
        reference = self.g1.references(context)
        return context, reference

    @torch.no_grad()
    def collect(self, context, reference):
        cfg = self.config
        batch, groups = reference.shape[0], cfg.groups
        ref = reference[..., :2].repeat_interleave(groups, dim=0)
        ctx = self.repeat_context(context, groups)
        times = torch.full((len(ref),), 8, device=ref.device, dtype=torch.long)
        state = self.g2.diffusion_scheduler.add_noise(
            self.g2.norm_odo(ref), torch.randn_like(ref), times
        )
        states, actions, means, logps = [], [], [], []
        for timestep in [10, 0]:
            times.fill_(timestep)
            clean = self.g2.predict_clean(state, times, ref, ctx)
            mean = ddim_mean(self.g2, clean, state, timestep)
            with torch.autocast(device_type=ref.device.type, enabled=False):
                dist = transition_distribution(mean, ref, cfg)
                action = dist.sample().reshape_as(state)
                logp = dist.log_prob(action.flatten(-2))
            states.append(state.detach())
            actions.append(action.detach())
            means.append(mean.detach())
            logps.append(logp.detach())
            state = action
        trajectory = self.g1.head.bezier_xyyaw(self.g2.denorm_odo(state))
        return dict(
            states=states,
            actions=actions,
            means=means,
            old_logps=logps,
            trajectories=trajectory.reshape(batch, groups, 20, 8, 3),
            reference_xy=ref,
            context=ctx,
        )

    def loss(
        self,
        rollout,
        advantages,
        expert_xy,
        expert_mode,
        expert_allowed,
        reference_metrics,
    ):
        cfg = self.config
        ctx, ref = rollout["context"], rollout["reference_xy"]
        adv = advantages.reshape(-1, 20)
        policy_terms, initial_kls, behavior_kls = [], [], []
        diagnostics = {}
        keep_terms, expert_terms = [], []
        batch = expert_xy.shape[0]
        groups = cfg.groups
        high_ref = (
            (reference_metrics[..., 0] >= cfg.keep_threshold)
            & (reference_metrics[..., 1] == 1)
            & (reference_metrics[..., 2] == 1)
        )
        high_ref = high_ref.repeat_interleave(groups, dim=0)
        modes = expert_mode.repeat_interleave(groups)
        allowed = expert_allowed.repeat_interleave(groups)
        expert = expert_xy.repeat_interleave(groups, dim=0)
        for index, timestep in enumerate([10, 0]):
            state, action = rollout["states"][index], rollout["actions"][index]
            times = torch.full(
                (len(ref),), timestep, dtype=torch.long, device=ref.device
            )
            clean = self.g2.predict_clean(state, times, ref, ctx)
            mean = ddim_mean(self.g2, clean, state, timestep)
            with torch.no_grad():
                initial_clean = self.initial_g2.predict_clean(state, times, ref, ctx)
                initial_mean = ddim_mean(
                    self.initial_g2, initial_clean, state, timestep
                )

            with torch.autocast(device_type=ref.device.type, enabled=False):
                dist = transition_distribution(mean, ref, cfg)
                logp = dist.log_prob(action.float().flatten(-2))
                term, cheap = ppo_objective(
                    logp,
                    rollout["old_logps"][index],
                    adv * cfg.discount ** (1 - index),
                    cfg,
                )
                initial_dist = transition_distribution(initial_mean, ref, cfg)
                behavior_dist = transition_distribution(
                    rollout["means"][index], ref, cfg
                )
                initial_kls.append(
                    kl_divergence(initial_dist, dist).mean().clamp_min(0)
                )
                behavior_kls.append(
                    kl_divergence(behavior_dist, dist).mean().clamp_min(0)
                )
            policy_terms.append(term)
            diagnostics.update({f"t{timestep}_{k}": v for k, v in cheap.items()})
            if high_ref.any():

                error = (clean.float() - ref.float()).abs().mean((-1, -2))
                keep_terms.append(
                    (error[high_ref] - cfg.keep_tolerance_m).clamp_min(0).mean()
                )
            else:
                keep_terms.append(clean.sum() * 0)
            selected = clean[torch.arange(len(ref), device=ref.device), modes]
            expert_terms.append(
                (selected[allowed].float() - expert[allowed].float()).abs().mean()
                if allowed.any()
                else clean.sum() * 0
            )
        losses = dict(
            policy=torch.stack(policy_terms).mean(),
            initial_policy_kl=torch.stack(initial_kls).mean(),
            behavior_kl=torch.stack(behavior_kls).mean(),
            keep=torch.stack(keep_terms).mean(),
            expert=torch.stack(expert_terms).mean(),
        )
        losses["total"] = (
            losses["policy"]
            + cfg.initial_kl_weight * losses["initial_policy_kl"]
            + cfg.keep_weight * losses["keep"]
            + cfg.expert_weight * losses["expert"]
        )
        return losses, diagnostics

    @torch.no_grad()
    def behavior_kl(self, rollout):
        terms = []
        ref, ctx = rollout["reference_xy"], rollout["context"]
        for index, timestep in enumerate([10, 0]):
            state = rollout["states"][index]
            times = torch.full(
                (len(ref),), timestep, device=ref.device, dtype=torch.long
            )
            clean = self.g2.predict_clean(state, times, ref, ctx)
            mean = ddim_mean(self.g2, clean, state, timestep)
            with torch.autocast(device_type=ref.device.type, enabled=False):
                old = transition_distribution(rollout["means"][index], ref, self.config)
                new = transition_distribution(mean, ref, self.config)
                terms.append(kl_divergence(old, new).mean())
        return torch.stack(terms).mean().clamp_min(0)

    @torch.no_grad()
    def generate(self, features):
        context, reference = self.prepare(features)
        return reference, self.g2.refine(reference[..., :2], context)
