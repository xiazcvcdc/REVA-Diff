import torch
import torch.nn.functional as F
from navsim.agents.reva.scoring.candidates.training.safety_features import (
    safety_scratch_loss,
)
from navsim.agents.reva.scoring.candidates.training.lqr_joint_temporal_model import (
    safe_ep_rank,
)


def full_loss(
    pred, metrics, margin, offroad, first, targets, progress, weights, tuning=None
):
    t = tuning or {}
    ref = t.get("reference_weight", 0.5)
    fatal = t.get("fatal_bce_weight", 1.0)
    comfort = t.get("comfort_bce_weight", 1.0)
    names = ["NC", "DAC", "EP", "TTC", "C"]
    scale = 5 / (2 * fatal + 2 + comfort)
    task_weights = dict(
        zip(names, [fatal * scale, fatal * scale, scale, scale, comfort * scale])
    )
    valid = torch.isfinite(metrics) & (metrics >= 0) & (metrics <= 1)
    rank_ramp = min(1.0, max(0.0, float(progress)))
    aux_ramp = min(1.0, max(0.0, float(progress) / t.get("aux_ramp_epochs", 1.0)))
    main = old_ep = safe_ep = safe_rank = metrics.new_zeros(())
    bce = {k: metrics.new_zeros(()) for k in names}
    for key, path_weight in [
        ("reference_sub_logits", ref),
        ("execution_sub_logits", 1 - ref),
    ]:
        p = safety_scratch_loss(
            dict(sub_logits=pred[key]), metrics, valid, safety_weight=0.3, margin=0.7
        )
        unweighted = sum(p[k] for k in names)
        weighted = sum(task_weights[k] * p[k] for k in names)
        objective = (
            p["total"]
            if fatal == 1.0 and comfort == 1.0
            else p["total"] - unweighted + weighted
        )
        main = main + path_weight * objective
        old_ep = old_ep + path_weight * p["EP_rank"]
        safe_ep = safe_ep + path_weight * safe_ep_rank(pred[key][..., 2], metrics)
        safe_rank = safe_rank + path_weight * p["safety_rank"]
        for k in names:
            bce[k] = bce[k] + path_weight * task_weights[k] * p[k]
    delta = (
        rank_ramp * (-2 * old_ep + t.get("ep_rank_weight", 0.2) * safe_ep)
        if weights["progress"]
        else old_ep * 0
    )
    score = main + delta
    boundary = pred["boundary"]
    temporal = pred["temporal"]
    clearance = F.smooth_l1_loss(
        boundary["margin_location"].float(), margin.float() / 5, beta=0.2
    )
    road = F.binary_cross_entropy_with_logits(
        boundary["offroad_logits"].float(), offroad.float()
    )
    boundary_loss = clearance + road
    ttc = F.binary_cross_entropy_with_logits(
        temporal["ttc_grid_logits"].float(), targets["ttc_grid"].float()
    )
    route = F.smooth_l1_loss(
        temporal["route_progress"].float(),
        targets["route_progress"].float() / 20,
        beta=0.1,
    )
    wb = score.new_tensor(weights["boundary"] * aux_ramp)
    wt = score.new_tensor(weights["ttc"] * aux_ramp)
    wp = score.new_tensor(weights["progress"] * aux_ramp)
    return dict(
        total=score + wb * boundary_loss + wt * ttc + wp * route,
        original_loss=score,
        score_loss=sum(bce.values()),
        boundary_loss=boundary_loss,
        ttc_loss=ttc,
        progress_loss=route,
        boundary_weighted=wb * boundary_loss,
        ttc_weighted=wt * ttc,
        progress_weighted=wp * route,
        clearance_huber=clearance,
        time_bce=road,
        original_EP_rank=old_ep,
        safe_EP_rank=safe_ep,
        EP_rank_delta=delta,
        safety_rank=safe_rank,
        aux_weight=wb,
        **bce,
    )
