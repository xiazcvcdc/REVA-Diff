import copy
import torch
from torch import nn
from navsim.agents.reva.scoring.training.scoring_objectives import (
    OvernightScorer,
    experiment_loss,
)
from navsim.agents.reva.scoring.candidates.training.world_bev_scorer_native import (
    NativeSceneAdapter,
    NativeFeatureSelector,
    sampling_grid,
)


class JointWorldScorer(nn.Module):
    def __init__(
        self, grid, config, view="native", attention_backend="sparse", conv_dilation=2
    ):
        super().__init__()
        self.adapter = NativeSceneAdapter(grid, view)
        self.scorer = OvernightScorer("joint", config["base_config"])

        base = NativeFeatureSelector(
            config["base_config"],
            sampling_grid(grid, view),
            attention_backend,
            conv_dilation,
            view == "matched",
        )
        self.scorer.base = base
        self.scorer.reference_base = copy.deepcopy(base)
        self.native_options = dict(
            view=view, attention_backend=attention_backend, conv_dilation=conv_dilation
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
        scene = self.adapter(features, status)
        scene = self.scorer.encode_scene(scene)
        pred = self.scorer.score(reference, execution, diagnostics, scene)
        pred["blend_factor"] = 0.5 * (
            pred["reference_factor"] + pred["execution_factor"]
        )
        return pred


def joint_training_loss(
    pred, metrics, margin, offroad, first, targets, progress, weights, tuning
):

    valid = torch.isfinite(metrics) & (metrics >= 0) & (metrics <= 1)
    losses = experiment_loss(pred, metrics, valid, progress / 3.0)
    losses["original_loss"] = losses["sub"]
    losses["score_loss"] = losses["sub"]
    return losses


def short_balanced_order(labels, seed, epoch, draws):

    import numpy as np

    labels = np.asarray(labels)
    rng = np.random.default_rng(seed + epoch)
    zero = np.flatnonzero(labels < 0)
    zero_draws = round(draws * len(zero) / len(labels))
    chunks = [rng.choice(zero, zero_draws, replace=True)] if zero_draws else []
    clusters = rng.permutation(np.unique(labels[labels >= 0]))
    budget = draws - zero_draws
    for i, cluster in enumerate(clusters):
        count = budget // len(clusters) + int(i < budget % len(clusters))
        chunks.append(
            rng.choice(np.flatnonzero(labels == cluster), count, replace=True)
        )
    result = np.concatenate(chunks)
    rng.shuffle(result)
    assert len(result) == draws
    return result
