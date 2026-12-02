import numpy as np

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
    if ref.ndim != 3 or ref.shape[1:] != (8, 3) or not np.isfinite(ref).all():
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
    c, s = np.cos(pose.heading), np.sin(pose.heading)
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
