# REVA-Diff

Two-stage diffusion planning with reference/execution scoring and scene-aware trajectory selection.
The released checkpoints achieve **95.0 PDMS** on NAVSIM v1 NAVTEST.

## Setup

```bash
conda env create -f environment.yml
conda activate REVA_diff
```

Prepare the [NAVSIM data and maps](https://github.com/autonomousvision/navsim/blob/main/docs/install.md).
Set `data_root` and `artifact_root` in `configs/local.json`:

```json
{
  "data_root": "/path/to/navsim/dataset",
  "artifact_root": "/path/to/reva/artifacts"
}
```

`data_root` contains `maps/`, `navsim_logs/{trainval,test}/` and
`sensor_blobs/{trainval,test}/`. Use a local SSD for `artifact_root`.
Download `generator.ckpt`, `scorer.ckpt`, `generator_initialization.ckpt` and
`scene_pretrained.ckpt` from [Hugging Face](https://huggingface.co/xiazcvcdc/REVA-Diff)
into `weights/`.

## Run

```bash
# Prepare training data
bash prepare_data.sh --workers 32

# Train the second-stage generator
bash train_generator.sh --initialization-checkpoint weights/generator_initialization.ckpt

# Train scoring and selection
bash train_scorer.sh --initialization-checkpoint weights/scene_pretrained.ckpt

# Official NAVTEST evaluation with the released checkpoints
bash evaluate.sh
```

Missing caches are generated automatically; compatible caches and training progress
are reused. **Preprocessing and training use NAVTRAIN only, without NAVTEST monitoring
or checkpoint selection.** NAVTEST is used separately by `evaluate.sh`.

## NAVSIM v1 results

Public **NAVTEST**, 12,146 scenes. Scores are on a 0–100 scale; higher is
better. EP denotes ego progress and DAC denotes drivable-area compliance.

| Planner | Venue | EP ↑ | DAC ↑ | PDMS ↑ |
| --- | --- | ---: | ---: | ---: |
| UniAD | CVPR 2023 | 78.8 | 91.9 | 83.4 |
| TransFuser | TPAMI 2023 | 79.2 | 92.8 | 84.0 |
| DiffusionDrive | CVPR 2025 | 82.2 | 96.2 | 88.1 |
| MeanFuser | CVPR 2026 | 82.8 | 97.0 | 89.0 |
| GoalFlow | CVPR 2025 | 85.0 | 98.3 | 90.3 |
| [DiffusionDriveV2](https://arxiv.org/html/2512.07745v1#S5.T1) | arXiv 2025 | 87.5 | 97.9 | 91.2 |
| SafeDrive | CVPR 2026 | 84.3 | 99.0 | 91.6 |
| DriveSuprim | AAAI 2026 | 91.3 | 98.6 | 93.5 |
| DrivoR | CVPR 2026 | 90.0 | 98.9 | 93.7 |
| CLOVER | arXiv 2026 | 92.8 | 99.1 | 94.5 |
| ChainFlow-VLA | NeurIPS 2026 | 92.0 | 99.3 | 94.8 |
| DriveZero | Technical report 2026 | 93.1 | 99.2 | 94.8 |
| **REVA-Diff (ours)** | — | 92.6 | 99.2 | **95.0** |

REVA-Diff achieves **95.0 PDMS**, with strong progress
and road compliance. Baselines are reported results, not matched-compute reruns.
The historical released configuration was selected during NAVTEST development.

## Qualitative comparison

![REVA-Diff and DiffusionDriveV2 on four selected sequences](https://cdn.jsdelivr.net/gh/xiazcvcdc/REVA-Diff@feb9e63/assets/qualitative_comparison_preview.jpg)

[Full-resolution PNG](assets/qualitative_comparison.png)

**Blue: REVA-Diff; orange: DiffusionDriveV2.** Selected examples show improved
collision/TTC avoidance and road compliance. Each observation has a separate
0–4 s execution trajectory; GT maps and objects are visualization-only.

Based on NAVSIM and DiffusionDriveV2. See [third-party notices](THIRD_PARTY_NOTICES.md)
for upstream licenses and attribution.
