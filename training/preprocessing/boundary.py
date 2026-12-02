import lzma
import pickle
from pathlib import Path
import numpy as np


def boundary_targets(corners, drivable_map):
    import shapely
    import shapely.vectorized
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer

    allowed = [
        SemanticMapLayer.ROADBLOCK,
        SemanticMapLayer.INTERSECTION,
        SemanticMapLayer.DRIVABLE_AREA,
        SemanticMapLayer.CARPARK_AREA,
    ]
    indices = drivable_map.get_indices_of_map_type(allowed)
    if not indices:
        raise ValueError(
            "No allowed drivable polygons; cannot create finite clearance targets"
        )
    polygons = [
        drivable_map[token]
        for (i, token) in enumerate(drivable_map.tokens)
        if i in set(indices)
    ]
    if any((p.is_empty or not p.is_valid for p in polygons)):
        raise ValueError(
            "Empty/invalid source polygon; refusing automatic geometry repair"
        )
    corners = np.asarray(corners, dtype=np.float64)
    if corners.shape[-2:] != (4, 2) or not np.isfinite(corners).all():
        raise ValueError("Expected finite [...,4,2] corners")
    inside = np.zeros(corners.shape[:-1], dtype=bool)
    for polygon in polygons:
        inside |= shapely.vectorized.contains(polygon, corners[..., 0], corners[..., 1])
    union = shapely.union_all(polygons)
    if union.is_empty or not union.is_valid:
        raise ValueError("Invalid polygon union")
    distance = shapely.distance(shapely.points(corners), union.boundary)
    signed = np.where(inside, distance, -distance)
    margin = signed.min(axis=-1).astype(np.float32)
    offroad = ~inside.all(axis=-1)
    first = np.where(offroad.any(axis=-1), offroad.argmax(axis=-1), 255).astype(
        np.uint8
    )
    if not np.isfinite(margin).all():
        raise FloatingPointError("Nonfinite boundary clearance")
    return (margin, np.packbits(offroad, axis=-1, bitorder="little"), first)


_BANKS = {}


def process_record(task):
    (record, split, row, config) = task
    from nuplan.planning.simulation.trajectory.trajectory_sampling import (
        TrajectorySampling,
    )
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import transform_trajectory, get_trajectory_as_array
    from navsim.agents.reva.geometry.training.lqr_execution_core import candidates
    from navsim.agents.reva.data.candidates.joint_selector_cache import array_hash
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import (
        PDMSimulator,
    )
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import (
        state_array_to_coords_array,
    )

    (tr, metrics, ids) = candidates(
        record,
        split,
        config["train_pools"],
        config["noise"],
        config["pools"],
        config["seed"],
    )
    bank = _BANKS[split]
    reference = tr[ids]
    if (
        not bank["done"][row]
        or not np.array_equal(bank["ids"][row], ids)
        or bank["reference_hash"][row].decode() != array_hash(reference)
    ):
        raise ValueError("Execution bank identity mismatch: " + record["token"])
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
    with lzma.open(path, "rb") as f:
        cache = pickle.load(f)
    (ego, road) = (cache.ego_state, cache.drivable_area_map)
    del cache
    simulator = PDMSimulator(TrajectorySampling(num_poses=40, interval_length=0.1))
    states = np.stack(
        [
            get_trajectory_as_array(
                transform_trajectory(Trajectory(t), ego),
                simulator.proposal_sampling,
                ego.time_point,
            )
            for t in reference.reshape(-1, 8, 3)
        ]
    )
    actual = simulator.simulate_proposals(states, ego)
    corners = state_array_to_coords_array(actual, get_pacifica_parameters())[..., :4, :]
    (margin, packed, first) = boundary_targets(corners, road)
    dac = (first == 255).reshape(ids.shape)
    if not np.array_equal(dac, metrics[ids, 2] == 1):
        raise ValueError(
            f"Cached DAC mismatch {record['token']}: {np.count_nonzero(dac != (metrics[ids, 2] == 1))} candidates"
        )
    pose = ego.rear_axle
    xy = actual[:, 5::5, :2] - [pose.x, pose.y]
    (c, s) = (np.cos(pose.heading), np.sin(pose.heading))
    local = np.stack(
        [
            xy[..., 0] * c + xy[..., 1] * s,
            -xy[..., 0] * s + xy[..., 1] * c,
            np.arctan2(
                np.sin(actual[:, 5::5, 2] - pose.heading),
                np.cos(actual[:, 5::5, 2] - pose.heading),
            ),
        ],
        -1,
    ).astype(np.float32)
    stored = np.asarray(bank["execution"][row]).reshape(-1, 8, 3)
    xy_error = float(np.max(np.abs(local[..., :2] - stored[..., :2])))
    yaw_error = float(
        np.max(
            np.abs(
                np.arctan2(
                    np.sin(local[..., 2] - stored[..., 2]),
                    np.cos(local[..., 2] - stored[..., 2]),
                )
            )
        )
    )
    if xy_error > 0.0002 or yaw_error > 0.0002:
        raise ValueError(
            f"Execution replay mismatch {record['token']}: XY={xy_error}, yaw={yaw_error}"
        )
    return (
        margin.reshape(*ids.shape, 41),
        packed.reshape(*ids.shape, 6),
        first.reshape(ids.shape),
        np.array([xy_error, yaw_error], np.float32),
    )


def initialize(bank):
    import signal
    import torch
    from threadpoolctl import threadpool_limits

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    torch.set_num_threads(1)
    threadpool_limits(1)
    for split in ["train", "test"]:
        if not (Path(bank) / split / "manifest.json").exists():
            continue
        _BANKS[split] = {
            k: np.load(Path(bank) / split / (k + ".npy"), mmap_mode="r")
            for k in ["execution", "ids", "reference_hash", "done"]
        }
