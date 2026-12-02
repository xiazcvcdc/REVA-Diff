import numpy as np
from scipy.interpolate import interp1d


def prepare_states_exact(reference, ego, sampling):

    from nuplan.common.geometry.compute import principal_value
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import (
        StateIndex,
    )
    from nuplan.common.geometry.convert import matrix_from_pose
    from nuplan.planning.simulation.planner.ml_planner.transform_utils import (
        _get_fixed_timesteps,
    )

    ref = np.asarray(reference, dtype=np.float32).astype(np.float64)
    if (
        ref.ndim != 3
        or ref.shape[1:] != (8, 3)
        or not len(ref)
        or not np.isfinite(ref).all()
    ):
        raise ValueError("Expected nonempty finite [N,8,3]")
    mats = np.zeros((*ref.shape[:2], 3, 3), dtype=np.float64)
    c, sn = np.cos(ref[..., 2]), np.sin(ref[..., 2])
    mats[..., 0, 0] = c
    mats[..., 0, 1] = -sn
    mats[..., 1, 0] = sn
    mats[..., 1, 1] = c
    mats[..., :2, 2] = ref[..., :2]
    mats[..., 2, 2] = 1.0
    absolute = matrix_from_pose(ego.rear_axle) @ mats
    headings = np.arctan2(absolute[..., 1, 0], absolute[..., 0, 0])
    distance = ego.car_footprint.vehicle_parameters.rear_axle_to_center
    xy = absolute[..., :2, 2].copy()

    for dim, trig in enumerate((np.cos, np.sin)):
        xy[..., dim] = (xy[..., dim] + distance * trig(headings)) + (
            -distance * trig(headings)
        )
    times = [ego.time_us] + [int(t * 1e6) for t in _get_fixed_timesteps(ego, 4.0, 0.5)]
    linear = np.zeros((len(ref), 9, 8), dtype=np.float64)
    linear[..., 0] = times
    linear[:, 0] = ego.to_split_state().linear_states
    linear[:, 1:, 1:3] = xy
    angular = np.empty((len(ref), 9, 1), dtype=np.float64)
    angular[:, 0, 0] = ego.rear_axle.heading
    angular[:, 1:, 0] = headings
    query = np.arange(
        0.0, sampling.time_horizon + sampling.interval_length, sampling.interval_length
    )
    query += ego.time_point.time_s
    query = np.clip([int(t * 1e6) for t in query], times[0], times[-1])

    lin = interp1d(times, linear, axis=1)(query)
    yaw = principal_value(interp1d(times, np.unwrap(angular, axis=1), axis=1)(query))[
        ..., 0
    ]
    result = np.zeros((*lin.shape[:2], StateIndex.size()), dtype=np.float64)
    distance = ego.car_footprint.vehicle_parameters.rear_axle_to_center

    dx = distance * np.cos(yaw)
    dy = distance * np.sin(yaw)
    result[..., 0] = (lin[..., 1] + dx) + (-distance * np.cos(yaw))
    result[..., 1] = (lin[..., 2] + dy) + (-distance * np.sin(yaw))
    result[..., 2] = yaw
    result[..., 3:8] = lin[..., 3:8]

    return result


def execute_fast(reference, ego, simulator=None):
    from nuplan.planning.simulation.trajectory.trajectory_sampling import (
        TrajectorySampling,
    )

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
    state = prepare_states_exact(ref, ego, sampling)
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


def _simulation_worker_init():
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)

    global _blas_limit
    _blas_limit = threadpool_limits(1)


from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import (
    PDMSimulator,
)
