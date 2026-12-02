from pathlib import Path
import numpy as np
import torch
from navsim.agents.reva.generation.training.refinement_data import (
    features_to_device,
    seed_for,
)
from navsim.agents.reva.generation.training.refinement_metrics import diversity
from navsim.agents.reva.generation.training.refinement_targets import safe
from navsim.evaluate.diagnostic_reporting import write_csv, write_json


def paired_interval(gains, seed=0, draws=2000, groups=None):

    gains = np.asarray(gains, dtype=np.float64)
    rng = np.random.default_rng(seed)
    if not len(gains) or not np.isfinite(gains).all():
        raise ValueError("Bootstrap requires nonempty finite gains")

    if groups is not None:
        groups = np.asarray(groups)
        if len(groups) != len(gains):
            raise ValueError("Bootstrap group count mismatch")
        names, inverse = np.unique(groups, return_inverse=True)
        sums = np.bincount(inverse, weights=gains)
        counts = np.bincount(inverse)
        means = []
        for start in range(0, draws, 100):
            take = rng.integers(len(names), size=(min(100, draws - start), len(names)))
            means.extend((sums[take].sum(1) / counts[take].sum(1)).tolist())
        return np.quantile(means, [0.025, 0.975]).tolist()

    means = np.concatenate(
        [
            gains[
                rng.integers(len(gains), size=(min(100, draws - start), len(gains)))
            ].mean(1)
            for start in range(0, draws, 100)
        ]
    )
    return np.quantile(means, [0.025, 0.975]).tolist()


def summarize_pairs(
    reference_metrics, generated_metrics, ref_xy, gen_xy, seed=0, log_names=None
):
    a, b = np.asarray(reference_metrics), np.asarray(generated_metrics)
    r1, r2 = a[..., 0], b[..., 0]
    safe1, safe2 = safe(a), safe(b)
    delta = r2 - r1
    scene_gain = delta.mean(1) * 100
    high = safe1 & (r1 >= 0.8)

    def ratio(numerator, denominator):
        return float(numerator / denominator) if denominator else None

    out = dict(
        samples=len(a),
        g1_mean_pdms=float(r1.mean() * 100),
        g2_mean_pdms=float(r2.mean() * 100),
        gain_mean_pdms=float(scene_gain.mean()),
        gain_block_bootstrap_95=paired_interval(scene_gain, seed, groups=log_names),
        bootstrap_unit="driving log" if log_names is not None else "sample",
        gain_oracle_pdms=float((r2.max(1) - r1.max(1)).mean() * 100),
        g1_oracle_pdms=float(r1.max(1).mean() * 100),
        g2_oracle_pdms=float(r2.max(1).mean() * 100),
        g1_safe_rate=float(safe1.mean()),
        g2_safe_rate=float(safe2.mean()),
        safe_to_unsafe_rate=ratio((safe1 & ~safe2).sum(), safe1.sum()),
        unsafe_to_safe_rate=ratio((~safe1 & safe2).sum(), (~safe1).sum()),
        high_reference_modes=int(high.sum()),
        high_reference_retention_rate=ratio(
            (high & safe2 & (delta >= -0.02)).sum(), high.sum()
        ),
        mode_improve_rate=float((delta > 0.005).mean()),
        mode_degrade_rate=float((delta < -0.005).mean()),
        g1_zero_scenes=int((r1.max(1) <= 1e-7).sum()),
        g2_zero_scenes=int((r2.max(1) <= 1e-7).sum()),
        g1_ge90_scenes=int((r1.max(1) >= 0.9 - 1e-7).sum()),
        g2_ge90_scenes=int((r2.max(1) >= 0.9 - 1e-7).sum()),
        g1_diversity_m=float(np.mean([diversity(x) for x in ref_xy])),
        g2_diversity_m=float(np.mean([diversity(x) for x in gen_xy])),
    )
    out["bootstrap_independent_units"] = (
        len(set(log_names)) if log_names is not None else len(a)
    )
    out["diversity_ratio"] = out["g2_diversity_m"] / max(out["g1_diversity_m"], 1e-8)
    out["reference_buckets"] = {}
    for lo, hi in [(0, 0.5), (0.5, 0.8), (0.8, 0.99), (0.99, 1.000001)]:
        mask = (r1 >= lo) & (r1 < hi)
        out["reference_buckets"][f"{lo:.2f}..{min(hi,1):.2f}"] = dict(
            modes=int(mask.sum()),
            gain_pdms=float(delta[mask].mean() * 100) if mask.any() else None,
        )
    for prefix, values in [("g1", a), ("g2", b)]:
        for index, name in enumerate(["NC", "DAC", "EP", "TTC", "C"], 1):
            out[prefix + "_" + name] = float(values[..., index].mean())
    return out


def assess_progress(summary):

    checks = dict(
        sufficient_driving_logs=summary["bootstrap_independent_units"] >= 10,
        diversity_retained=summary["diversity_ratio"] >= 0.5,
        positive_mean=summary["gain_mean_pdms"] > 0,
        positive_gain_lower_bound=summary["gain_block_bootstrap_95"][0] > 0,
        oracle_not_degraded=summary["gain_oracle_pdms"] >= -1.0,
        high_quality_retained=(
            summary["high_reference_retention_rate"] is not None
            and summary["high_reference_retention_rate"] >= 0.95
        ),
        safe_regression_controlled=(
            summary["safe_to_unsafe_rate"] is not None
            and summary["safe_to_unsafe_rate"] <= 0.05
        ),
        high_score_scene_coverage=summary["g2_ge90_scenes"]
        >= summary["g1_ge90_scenes"],
    )
    advice = []
    if not checks["sufficient_driving_logs"]:
        advice.append(
            "Too few independent driving logs for progressive qualification; smoke/probe scores alone do not establish improvement."
        )
    if not checks["oracle_not_degraded"] or not checks["high_score_scene_coverage"]:
        advice.append(
            "Upper-tail coverage lost: inspect per-mode changes; do not accept mean-only improvement."
        )
    if not checks["high_quality_retained"] or not checks["safe_regression_controlled"]:
        advice.append(
            "Good references damaged: lower LR/exploration or increase reference trust/keep regularization."
        )
    if summary["g2_diversity_m"] < 0.5 * summary["g1_diversity_m"]:
        advice.append(
            "Strong diversity contraction: inspect intent preservation and high-reference buckets."
        )
    if not checks["positive_mean"]:
        advice.append(
            "No deployed mean improvement: inspect exploration improvement_found_rate and stochastic-vs-deterministic gap."
        )
    if all(checks.values()):
        advice.append(
            "Development progressive gates passed. Confirm on untouched full/independent evaluation before claiming generalization."
        )
    return dict(passes=all(checks.values()), checks=checks, next_steps=advice)


@torch.no_grad()
def validate_progressive(agent, items, scorer, output, seed=0, precision="16"):
    agent.eval()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    scenes, modes, arrays = [], [], []
    for index, item in enumerate(items):
        features = features_to_device([item], "cuda")
        seed_for(item["token"], "progressive_rl_validation", seed)
        with torch.autocast("cuda", dtype=torch.float16, enabled=precision == "16"):
            g1, g2 = agent.generate(features)
        g1, g2 = g1[0].float().cpu().numpy(), g2[0].float().cpu().numpy()
        metrics = scorer.score(item["metric_path"], np.stack([g1, g2]))
        a, b = metrics
        row = dict(
            token=item["token"],
            log_name=item["log_name"],
            g1_mean_pdms=float(a[:, 0].mean() * 100),
            g2_mean_pdms=float(b[:, 0].mean() * 100),
            g1_oracle_pdms=float(a[:, 0].max() * 100),
            g2_oracle_pdms=float(b[:, 0].max() * 100),
            g1_diversity_m=float(diversity(g1[..., :2])),
            g2_diversity_m=float(diversity(g2[..., :2])),
        )
        row["gain_mean_pdms"] = row["g2_mean_pdms"] - row["g1_mean_pdms"]
        scenes.append(row)
        for mode in range(20):
            mr = dict(
                token=item["token"],
                log_name=item["log_name"],
                mode=mode,
                gain_pdms=float((b[mode, 0] - a[mode, 0]) * 100),
                correction_ADE_m=float(
                    np.linalg.norm(g2[mode, :, :2] - g1[mode, :, :2], axis=-1).mean()
                ),
                correction_FDE_m=float(
                    np.linalg.norm(g2[mode, -1, :2] - g1[mode, -1, :2])
                ),
            )
            for name, values in [("g1", a), ("g2", b)]:
                for col, key in enumerate(["reward", "NC", "DAC", "EP", "TTC", "C"]):
                    mr[name + "_" + key] = float(values[mode, col])
            modes.append(mr)
        np.savez_compressed(
            output / (item["token"] + ".npz"), g1=g1, g2=g2, metrics=metrics
        )
        arrays.append((metrics, g1[..., :2], g2[..., :2]))
        if (index + 1) % 25 == 0 or index + 1 == len(items):
            print(
                f"Validation {index+1}/{len(items)} G1_mean={np.mean([r['g1_mean_pdms'] for r in scenes]):.3f} "
                f"G1_oracle={np.mean([r['g1_oracle_pdms'] for r in scenes]):.3f} "
                f"G2_mean={np.mean([r['g2_mean_pdms'] for r in scenes]):.3f} "
                f"G2_oracle={np.mean([r['g2_oracle_pdms'] for r in scenes]):.3f}",
                flush=True,
            )
    scores = np.stack([x[0] for x in arrays])
    summary = summarize_pairs(
        scores[:, 0],
        scores[:, 1],
        np.stack([x[1] for x in arrays]),
        np.stack([x[2] for x in arrays]),
        seed,
        [item["log_name"] for item in items],
    )
    summary["progressive_gate"] = assess_progress(summary)
    summary.update(
        selection_metric="qualified G2 mean PDMS; mean/oracle-only checkpoints tracked separately",
        no_final_selector=True,
        protocol="frozen online G1 -> native two-step eta0 G2; paired per-mode metrics",
    )
    write_csv(output / "per_scene.csv", scenes)
    write_csv(output / "per_mode.csv", modes)
    anchor_rows = []
    for mode in range(20):
        chosen = [r for r in modes if r["mode"] == mode]
        anchor_rows.append(
            dict(
                mode=mode,
                gain_pdms=float(np.mean([r["gain_pdms"] for r in chosen])),
                g1_mean_pdms=float(scores[:, 0, mode, 0].mean() * 100),
                g2_mean_pdms=float(scores[:, 1, mode, 0].mean() * 100),
            )
        )
    write_csv(output / "per_anchor.csv", anchor_rows)
    write_json(output / "summary.json", summary)
    print("Progressive gate:", summary["progressive_gate"], flush=True)
    return summary
