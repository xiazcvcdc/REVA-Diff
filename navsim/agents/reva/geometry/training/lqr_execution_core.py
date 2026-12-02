import hashlib, json, lzma, pickle
from pathlib import Path
import numpy as np
from navsim.agents.reva.data.candidates.joint_selector_cache import (
    load_array,
    digest,
    array_hash,
)
from navsim.agents.reva.data.candidates.joint_selector_evidence_data import (
    choices,
    pool_indices,
)

DIAGNOSTICS = [
    "mean_xy_error",
    "max_xy_error",
    "max_lateral_error",
    "max_longitudinal_error",
    "terminal_xy_error",
    "max_heading_error",
    "max_speed",
    "max_acceleration",
    "max_jerk",
    "max_steering_angle",
    "max_lateral_acceleration",
    "max_yaw_rate",
]


def candidates(record, split, train_pools=3, noise=None, pools=None, seed=20261024):
    values = {
        k: load_array(record["paths"][k], record["signatures"][k])
        for k in ["g1", "g2", "labels"]
    }
    if any(v is None for v in values.values()):
        raise ValueError("Invalid source cache: " + record["token"])
    tr = np.concatenate([values["g1"]["trajectories"], values["g2"]["trajectories"]])
    lab = values["labels"]
    if not lab["computed"].all():
        raise ValueError("Incomplete source labels")
    if not np.array_equal(
        lab["trajectory_hashes"], np.array([array_hash(t) for t in tr])
    ):
        raise ValueError("Source label/trajectory mismatch")
    metrics = lab["metrics"]
    if split == "train":
        g, a, b, c, d = [int(x) for x in choices(record["token"], seed, 0)]
        ids = np.stack(
            [pool_indices(g), pool_indices(g, a, b), pool_indices(g, c, d)][
                :train_pools
            ]
        )
    else:
        signatures = {k: record["signatures"][k] for k in ["g1", "g2", "labels"]}
        sources = []
        for directory, subdir, key in [
            (Path(noise), "noise_labels", None),
            (Path(pools), "new_noise_labels", 20),
        ]:
            sig = digest(json.loads((directory / "contract.json").read_text()))
            z = load_array(
                directory / subdir / (record["token"] + ".npz"),
                digest([sig, record["token"], signatures]),
            )
            if z is None:
                raise ValueError("Missing test noise cache")
            sources.append(z)
        tr = np.concatenate(
            [tr, sources[0]["trajectories"], sources[1]["trajectories"][:20]]
        )
        metrics = np.concatenate(
            [metrics, sources[0]["metrics"], sources[1]["metrics"][:20]]
        )
        if tr.shape != (80, 8, 3):
            raise ValueError("Expected fixed NAVTEST80")
        ids = np.arange(80)[None]
    if (
        not np.isfinite(metrics[ids]).all()
        or not ((metrics[ids] >= 0) & (metrics[ids] <= 1)).all()
    ):
        raise ValueError("Invalid inherited labels")
    return tr, metrics, ids.astype(np.uint16)


def initial_state(path):
    with lzma.open(path, "rb") as f:
        cache = pickle.load(f)

    ego = cache.ego_state
    del cache
    return ego


def payload_hash(execution, diagnostics, ids, reference_hash, initial):
    h = hashlib.sha256()
    for a in [
        execution,
        diagnostics,
        ids,
        np.asarray(reference_hash, dtype="S64"),
        initial,
    ]:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def execute(reference, ego, simulator=None):
    from nuplan.planning.simulation.trajectory.trajectory_sampling import (
        TrajectorySampling,
    )
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import transform_trajectory, get_trajectory_as_array
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import (
        PDMSimulator,
    )
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import (
        ego_state_to_state_array,
    )

    simulator = simulator or PDMSimulator(
        TrajectorySampling(num_poses=40, interval_length=0.1)
    )
    sampling = simulator.proposal_sampling
    if sampling.num_poses != 40 or abs(sampling.interval_length - 0.1) > 1e-12:
        raise ValueError("Expected evaluator40x0.1s")
    ref = np.asarray(reference, np.float32)
    if ref.ndim != 3 or ref.shape[1:] != (8, 3) or (not np.isfinite(ref).all()):
        raise ValueError("Expected physical[N,8,3]")
    state = np.stack(
        [
            get_trajectory_as_array(
                transform_trajectory(Trajectory(t), ego), sampling, ego.time_point
            )
            for t in ref
        ]
    )
    actual = simulator.simulate_proposals(state, ego)
    pose = ego.rear_axle
    (c, s) = (np.cos(pose.heading), np.sin(pose.heading))
    xy = actual[..., :2] - np.array([pose.x, pose.y])
    local = np.stack(
        [
            xy[..., 0] * c + xy[..., 1] * s,
            -xy[..., 0] * s + xy[..., 1] * c,
            np.arctan2(
                np.sin(actual[..., 2] - pose.heading),
                np.cos(actual[..., 2] - pose.heading),
            ),
        ],
        -1,
    )
    err = actual[..., :2] - state[..., :2]
    distance = np.linalg.norm(err, axis=-1)
    yaw = state[..., 2]
    lat = -err[..., 0] * np.sin(yaw) + err[..., 1] * np.cos(yaw)
    lon = err[..., 0] * np.cos(yaw) + err[..., 1] * np.sin(yaw)
    heading = np.abs(
        np.arctan2(np.sin(actual[..., 2] - yaw), np.cos(actual[..., 2] - yaw))
    )
    speed = np.linalg.norm(actual[..., 3:5], axis=-1)
    acc = actual[..., 5:7]
    jerk = np.diff(acc, axis=1) / 0.1
    diag = np.stack(
        [
            distance.mean(1),
            distance.max(1),
            np.abs(lat).max(1),
            np.abs(lon).max(1),
            distance[:, -1],
            heading.max(1),
            speed.max(1),
            np.linalg.norm(acc, axis=-1).max(1),
            np.linalg.norm(jerk, axis=-1).max(1),
            np.abs(actual[..., 7]).max(1),
            np.abs(speed * actual[..., 9]).max(1),
            np.abs(actual[..., 9]).max(1),
        ],
        -1,
    )
    sampled = local[:, np.arange(5, 41, 5)]
    if not np.isfinite(sampled).all() or not np.isfinite(diag).all():
        raise FloatingPointError("Nonfinite LQR replay")
    return (
        sampled.astype(np.float32),
        diag.astype(np.float32),
        ego_state_to_state_array(ego).astype(np.float64),
    )


def replay_record(task):
    (record, split, config) = task
    (tr, _, ids) = candidates(
        record,
        split,
        config["train_pools"],
        config["noise"],
        config["pools"],
        config["seed"],
    )
    metric = "train_pdm_cache" if split == "train" else "metric_cache"
    path = (
        Path(config["data_root"])
        / "preprocessed/diffusiondrivev2"
        / metric
        / record["log_name"]
        / "unknown"
        / record["token"]
        / "metric_cache.pkl"
    )
    reference = tr[ids]
    (execution, diag, initial) = execute(
        reference.reshape(-1, 8, 3), initial_state(path)
    )
    execution = execution.reshape(*ids.shape, 8, 3)
    diag = diag.reshape(*ids.shape, 12)
    rh = array_hash(reference)
    return (
        execution,
        diag,
        ids,
        rh,
        initial,
        payload_hash(execution, diag, ids, rh, initial),
    )
