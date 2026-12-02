import copy
import numpy as np
from shapely import creation
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.planning.simulation.observation.idm.utils import (
    is_agent_ahead,
    is_agent_behind,
)
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import (
    BBCoordsIndex,
    EgoAreaIndex,
    StateIndex,
    WeightedMetricIndex,
)


class TemporalTTCScorer(PDMScorer):

    def _calculate_ttc(self):
        ttc_scores = np.ones(self._num_proposals, dtype=np.float64)
        self.ttc_grid = np.zeros(
            (self._num_proposals, self.proposal_sampling.num_poses + 1, 4), dtype=bool
        )
        temp_collided_track_ids = {
            proposal_idx: copy.deepcopy(self._observation.collided_track_ids)
            for proposal_idx in range(self._num_proposals)
        }
        future_time_idcs = np.arange(0, 10, 3)
        n_future_steps = len(future_time_idcs)
        coords_exterior = self._ego_coords.copy()
        coords_exterior[:, :, BBCoordsIndex.CENTER, :] = coords_exterior[
            :, :, BBCoordsIndex.FRONT_LEFT, :
        ]
        coords_exterior_time_steps = np.repeat(
            coords_exterior[:, :, None], n_future_steps, axis=2
        )
        speeds = np.hypot(
            self._states[..., StateIndex.VELOCITY_X],
            self._states[..., StateIndex.VELOCITY_Y],
        )
        dxy_per_s = np.stack(
            [
                np.cos(self._states[..., StateIndex.HEADING]) * speeds,
                np.sin(self._states[..., StateIndex.HEADING]) * speeds,
            ],
            axis=-1,
        )
        for idx, future_time_idx in enumerate(future_time_idcs):
            delta_t = float(future_time_idx) * self.proposal_sampling.interval_length
            coords_exterior_time_steps[:, :, idx] = (
                coords_exterior_time_steps[:, :, idx] + dxy_per_s[:, :, None] * delta_t
            )
        polygons = creation.polygons(coords_exterior_time_steps)
        for time_idx in range(self.proposal_sampling.num_poses + 1):
            for step_idx, future_time_idx in enumerate(future_time_idcs):
                current_time_idx = time_idx + future_time_idx
                polygons_at_time_step = polygons[:, time_idx, step_idx]
                intersecting = self._observation[current_time_idx].query(
                    polygons_at_time_step, predicate="intersects"
                )
                if len(intersecting) == 0:
                    continue
                for proposal_idx, geometry_idx in zip(intersecting[0], intersecting[1]):
                    token = self._observation[current_time_idx].tokens[geometry_idx]
                    if (
                        self._observation.red_light_token in token
                        or token in temp_collided_track_ids[proposal_idx]
                        or speeds[proposal_idx, time_idx]
                        < self._config.stopped_speed_threshold
                    ):
                        continue
                    ego_in_multiple_lanes_or_nondrivable_area = (
                        self._ego_areas[
                            proposal_idx, time_idx, EgoAreaIndex.MULTIPLE_LANES
                        ]
                        or self._ego_areas[
                            proposal_idx, time_idx, EgoAreaIndex.NON_DRIVABLE_AREA
                        ]
                    )
                    ego_rear_axle: StateSE2 = StateSE2(
                        *self._states[proposal_idx, time_idx, StateIndex.STATE_SE2]
                    )
                    centroid = self._observation[current_time_idx][token].centroid
                    track_heading = self._observation.unique_objects[
                        token
                    ].box.center.heading
                    track_state = StateSE2(centroid.x, centroid.y, track_heading)
                    if is_agent_ahead(ego_rear_axle, track_state) or (
                        (
                            ego_in_multiple_lanes_or_nondrivable_area
                            or self._drivable_area_map.is_in_layer(
                                ego_rear_axle.point, layer=SemanticMapLayer.INTERSECTION
                            )
                        )
                        and (not is_agent_behind(ego_rear_axle, track_state))
                    ):
                        self.ttc_grid[proposal_idx, time_idx, step_idx] = True
                        ttc_scores[proposal_idx] = np.minimum(
                            ttc_scores[proposal_idx], 0.0
                        )
                        self._ttc_time_idcs[proposal_idx] = min(
                            time_idx, self._ttc_time_idcs[proposal_idx]
                        )
                    else:
                        temp_collided_track_ids[proposal_idx].append(token)
        self._weighted_metrics[WeightedMetricIndex.TTC] = ttc_scores


def reconstruct_ep(raw_progress, gate, reference_effective, threshold=5.0):
    effective = np.maximum(np.asarray(raw_progress, dtype=np.float64), 0) * gate
    denom = np.maximum(effective, reference_effective)
    return np.where(
        denom > threshold,
        effective / np.maximum(denom, 1e-30),
        np.where(np.asarray(gate) > 0, 1.0, 0.0),
    )


def pack_ttc(grid):
    if grid.shape[-2:] != (41, 4):
        raise ValueError("Expected41x4 TTC grid")
    hit = grid.any(-1)
    first = np.where(hit.any(-1), hit.argmax(-1), 255).astype(np.uint8)
    return (
        np.packbits(grid.reshape(*grid.shape[:-2], 164), axis=-1, bitorder="little"),
        first,
    )


_BANKS = {}


def process_record(task):
    import lzma, pickle
    from pathlib import Path
    from shapely import points
    from nuplan.planning.simulation.trajectory.trajectory_sampling import (
        TrajectorySampling,
    )
    from navsim.agents.reva.geometry.training.lqr_execution_core import candidates
    from navsim.agents.reva.data.candidates.joint_selector_cache import array_hash
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import transform_trajectory, get_trajectory_as_array
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import (
        PDMSimulator,
    )
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import (
        MultiMetricIndex,
    )

    (record, split, row, config) = task
    (tr, metrics, ids) = candidates(
        record,
        split,
        config["train_pools"],
        config["noise"],
        config["pools"],
        config["seed"],
    )
    reference = tr[ids]
    bank = _BANKS[split]
    if (
        not bank["done"][row]
        or not np.array_equal(ids, bank["ids"][row])
        or array_hash(reference) != bank["reference_hash"][row].decode()
    ):
        raise ValueError("Source execution identity mismatch " + record["token"])
    folder = "train_pdm_cache" if split == "train" else "metric_cache"
    path = (
        Path(config["data_root"])
        / "preprocessed/diffusiondrivev2"
        / folder
        / record["log_name"]
        / "unknown"
        / record["token"]
        / "metric_cache.pkl"
    )
    with lzma.open(path, "rb") as f:
        cache = pickle.load(f)
    sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
    simulator = PDMSimulator(sampling)
    ego = cache.ego_state
    states = [get_trajectory_as_array(cache.trajectory, sampling, ego.time_point)]
    states += [
        get_trajectory_as_array(
            transform_trajectory(Trajectory(t), ego), sampling, ego.time_point
        )
        for t in reference.reshape(-1, 8, 3)
    ]
    actual = simulator.simulate_proposals(np.stack(states), ego)
    scorer = TemporalTTCScorer(sampling)
    scorer._reset(
        actual,
        cache.observation,
        cache.centerline,
        cache.route_lane_ids,
        cache.drivable_area_map,
    )
    scorer._calculate_ego_area()
    scorer._calculate_ttc()
    scorer._calculate_drivable_area_compliance()
    scorer._calculate_progress()
    (packed, first) = pack_ttc(scorer.ttc_grid[1:])
    labels = metrics[ids].reshape(-1, 6)
    if not np.array_equal(first == 255, labels[:, 4] == 1):
        raise ValueError("Cached TTC mismatch " + record["token"])
    if not np.array_equal(
        scorer._multi_metrics[MultiMetricIndex.DRIVABLE_AREA, 1:], labels[:, 2]
    ):
        raise ValueError("Cached DAC mismatch " + record["token"])
    baseline = PDMScorer(sampling)
    baseline._reset(
        actual[:1],
        cache.observation,
        cache.centerline,
        cache.route_lane_ids,
        cache.drivable_area_map,
    )
    baseline._calculate_ego_area()
    baseline._calculate_no_at_fault_collision()
    baseline._calculate_drivable_area_compliance()
    ref_nc = baseline._multi_metrics[MultiMetricIndex.NO_COLLISION, 0]
    ref_dac = baseline._multi_metrics[MultiMetricIndex.DRIVABLE_AREA, 0]
    raw_ref = float(scorer._progress_raw[0])
    effective = raw_ref * ref_nc * ref_dac
    ep = reconstruct_ep(
        scorer._progress_raw[1:], labels[:, 1] * labels[:, 2], effective
    )
    ep_error = float(np.abs(ep - labels[:, 3]).max())
    if ep_error > 2e-05:
        raise ValueError(f"Cached EP mismatch {record['token']}: {ep_error}")
    centers = scorer._ego_coords[1:, :, BBCoordsIndex.CENTER]
    position = np.asarray(
        cache.centerline.project(points(centers[:, np.arange(5, 41, 5)])),
        dtype=np.float64,
    )
    start = np.asarray(
        cache.centerline.project(points(centers[:, 0])), dtype=np.float64
    )
    progress = (position - start[:, None]).astype(np.float32)
    speed = np.linalg.norm(actual[1:, 5::5, 3:5], axis=-1).astype(np.float32)
    pose = ego.rear_axle
    (c, s) = (np.cos(pose.heading), np.sin(pose.heading))
    xy = actual[1:, 5::5, :2] - [pose.x, pose.y]
    local = np.stack(
        [
            xy[..., 0] * c + xy[..., 1] * s,
            -xy[..., 0] * s + xy[..., 1] * c,
            np.arctan2(
                np.sin(actual[1:, 5::5, 2] - pose.heading),
                np.cos(actual[1:, 5::5, 2] - pose.heading),
            ),
        ],
        -1,
    ).astype(np.float32)
    stored = bank["execution"][row].reshape(-1, 8, 3)
    xy_error = float(np.abs(local[..., :2] - stored[..., :2]).max())
    yaw_error = float(
        np.abs(
            np.arctan2(
                np.sin(local[..., 2] - stored[..., 2]),
                np.cos(local[..., 2] - stored[..., 2]),
            )
        ).max()
    )
    if xy_error > 0.0002 or yaw_error > 0.0002:
        raise ValueError("Execution replay mismatch " + record["token"])
    if not np.isfinite(progress).all() or not np.isfinite(speed).all():
        raise FloatingPointError("Nonfinite progress/speed")
    return dict(
        ttc_bits=packed.reshape(*ids.shape, 21),
        first_ttc=first.reshape(ids.shape),
        route_progress=progress.reshape(*ids.shape, 8),
        execution_speed=speed.reshape(*ids.shape, 8),
        reference_progress=np.array([raw_ref, ref_nc, ref_dac, effective], np.float32),
        ep_high_distance=(
            np.maximum(
                np.maximum(scorer._progress_raw[1:], 0) * labels[:, 1] * labels[:, 2],
                effective,
            )
            > 5.0
        )
        .astype(np.uint8)
        .reshape(ids.shape),
        validation_error=np.array([xy_error, yaw_error, ep_error], np.float32),
    )


def initialize(bank):
    import signal
    from pathlib import Path
    import torch
    from threadpoolctl import threadpool_limits

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    torch.set_num_threads(1)
    threadpool_limits(1)
    for s in ["train", "test"]:
        if not (Path(bank) / s / "manifest.json").exists():
            continue
        _BANKS[s] = {
            k: np.load(Path(bank) / s / (k + ".npy"), mmap_mode="r")
            for k in ["execution", "ids", "reference_hash", "done"]
        }
