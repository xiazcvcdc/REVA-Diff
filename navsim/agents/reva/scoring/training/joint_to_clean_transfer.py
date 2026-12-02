import torch


def initialize_from_joint(model, checkpoint, world_sha):

    from navsim.agents.reva.data.scoring.scorer_data import file_hash

    saved = torch.load(checkpoint, map_location="cpu")
    if saved["schema"] != "joint_world_original_recipe_control_v1":
        raise ValueError("Expected world-joint pretraining checkpoint")
    if saved["world_sha"] != world_sha or saved["grid"] != model.grid:
        raise ValueError("Frozen world/grid differ from pretraining")
    if (
        saved["scorer_config"] != model.config
        or saved["native_options"] != model.native_options
    ):
        raise ValueError("Scorer config or native geometry differs")
    source, target = saved["model"], model.state_dict()
    expected_new = {
        k
        for k in target
        if k.startswith(
            ("scorer.boundary.", "scorer.temporal_head.", "scorer.base.future_")
        )
    }
    retained = {k: source[k] for k in target if k in source}
    if set(target) - set(retained) != expected_new:
        raise ValueError("Unexpected missing transfer keys")
    for key, value in retained.items():
        if value.shape != target[key].shape:
            raise ValueError("Shape mismatch: " + key)
    result = model.load_state_dict(retained, strict=False)
    if set(result.missing_keys) != expected_new or result.unexpected_keys:
        raise ValueError("Unexpected partial load result")
    if any(not torch.equal(model.state_dict()[k], v) for k, v in retained.items()):
        raise ValueError("Retained weights changed during transfer")
    return dict(
        checkpoint=str(checkpoint),
        sha256=file_hash(checkpoint),
        epoch=saved["epoch"],
        kind=saved["kind"],
        loaded_keys=len(retained),
        new_keys=sorted(expected_new),
        discarded_keys=sorted(set(source) - set(retained)),
        strict_retained_paths=True,
        optimizer="New optimizer, not resumed from joint",
    )
