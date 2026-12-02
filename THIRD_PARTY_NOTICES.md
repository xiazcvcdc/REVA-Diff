# Third-party components and attribution

REVA_diff includes derived components from DiffusionDrive / DiffusionDriveV2,
TransFuser and the NAVSIM development kit. The original copyright and license
notices are retained. The distributed root LICENSE is the MIT license carrying
Copyright (c) 2024 HUST Vision Lab. Dependencies and individual upstream assets
remain subject to their own licenses; reorganizing files does not transfer
ownership or change their license terms.

The reused generation implementations are organized by function in
`navsim/agents/reva/generation/`. REVA's training integration,
reference-conditioned refinement, auxiliary world representation, dual-view
scoring, finalist comparison and runtime integration are documented separately.
A renamed directory is not evidence that a reused architecture was invented here.

Historical import names and source paths are recorded under
`reva_diff/_internal/compatibility.json`. These tables keep existing checkpoints and candidate
labels readable; they are not alternative model implementations.
