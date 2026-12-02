from types import SimpleNamespace
import numpy as np
from nuplan.common.actor_state.state_representation import TimeDuration, TimePoint
from navsim.planning.simulation.planner.pdm_planner.simulation.batch_lqr import (
    BatchLQRTracker,
)
from navsim.planning.simulation.planner.pdm_planner.simulation.batch_lqr_utils import (
    _generate_profile_from_initial_condition_and_derivatives,
)
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import (
    PDMSimulator,
)


class TableLQRTracker(BatchLQRTracker):
    def update(self, proposal_states):
        super().update(proposal_states)
        self._table = None

    def _build_table(self, initial_states):

        n = len(initial_states)
        steps = self._proposal_states.shape[1] - 1
        velocity = initial_states[:, 3].copy()
        acceleration = initial_states[:, 5].copy()
        dt = TimePoint(TimeDuration.from_s(self._discretization_time).time_us).time_s
        acceleration_tau = self._acceleration_tau
        velocities = []
        commands = []
        stops = []
        profiles = []
        curvatures = []
        for t in range(steps):
            reference, curvature = (
                self._compute_reference_velocity_and_curvature_profile(
                    SimpleNamespace(index=t)
                )
            )
            velocities.append(velocity.copy())
            stop = (reference <= self._stopping_velocity) & (
                velocity <= self._stopping_velocity
            )
            command = np.zeros(n, dtype=np.float64)
            command[stop] = self._stopping_controller(velocity[stop], reference[stop])[
                0
            ]
            command[~stop] = self._longitudinal_lqr_controller(
                velocity[~stop], reference[~stop]
            )
            profile = np.zeros((n, self._tracking_horizon), dtype=np.float64)
            profile[~stop] = _generate_profile_from_initial_condition_and_derivatives(
                initial_condition=velocity[~stop],
                derivatives=np.repeat(
                    command[~stop, None], self._tracking_horizon, axis=-1
                ),
                discretization_time=self._discretization_time,
            )[:, : self._tracking_horizon]
            commands.append(command)
            stops.append(stop)
            profiles.append(profile)
            curvatures.append(curvature)
            updated = (
                dt / (dt + acceleration_tau) * (command - acceleration) + acceleration
            )
            velocity = velocity + updated * dt
            acceleration = updated
        stop = np.stack(stops)
        active = ~stop
        v = np.stack(profiles)[active]
        curvature = np.stack(curvatures)[active]
        batch_dim = len(v)
        h = self._tracking_horizon
        I = np.eye(3, dtype=np.float64)
        in_matrix = np.zeros((3, 1), np.float64)
        in_matrix[2] = self._discretization_time
        matrices = np.tile(I[None, None, ...], [h, batch_dim, 1, 1])
        matrices[:, :, 0, 1] = v.T * self._discretization_time
        matrices[:, :, 1, 2] = v.T * self._discretization_time / self._wheel_base
        affine = np.zeros((h, batch_dim, 3), dtype=np.float64)
        affine[:, :, 1] = -v.T * curvature.T * self._discretization_time
        A = np.tile(I[None, ...], [batch_dim, 1, 1])
        B = np.zeros((batch_dim, 3, 1), np.float64)
        g = np.zeros((batch_dim, 3), np.float64)
        for matrix, term in zip(matrices, affine):
            A = np.einsum("bij, bjk -> bik", matrix, A)
            B = np.einsum("bij, bjk -> bik", matrix, B) + in_matrix
            g = np.einsum("bij, bj  -> bi", matrix, g) + term
        BT_x_Q = np.einsum("bij, jk -> bik", B.transpose(0, 2, 1), self._q_lateral)
        inverse = -1 / (np.einsum("bij, bji -> bi", BT_x_Q, B) + self._r_lateral)

        def expand(x):
            result = np.zeros((steps, n, *x.shape[1:]), dtype=np.float64)
            result[active] = x
            return result

        self._table = dict(
            velocity=np.stack(velocities),
            acceleration=np.stack(commands),
            stop=stop,
            A=expand(A),
            g=expand(g),
            BTQ=expand(BT_x_Q),
            inverse=expand(inverse),
        )

    def track_trajectory(self, current_iteration, next_iteration, initial_states):
        if self._table is None:
            self._build_table(initial_states)
        t = current_iteration.index
        table = self._table
        velocity, lateral = self._compute_initial_velocity_and_lateral_state(
            current_iteration, initial_states
        )

        if velocity.tobytes() != table["velocity"][t].tobytes():
            raise RuntimeError(
                f'Precomputed longitudinal dynamics diverged t={t} delta={np.max(np.abs(velocity-table["velocity"][t]))} actual={velocity[:3]} table={table["velocity"][t,:3]}'
            )
        active = ~table["stop"][t]
        error = (
            np.einsum("bij, bj -> bi", table["A"][t, active], lateral[active])
            + table["g"][t, active]
        )
        angle = error[..., [1, 2]]
        error[..., [1, 2]] = np.arctan2(np.sin(angle), np.cos(angle))
        tail = np.einsum("bij, bj -> bi", table["BTQ"][t, active], error)
        steering = np.squeeze(table["inverse"][t, active] * tail, axis=-1)
        command = np.zeros((len(velocity), 2), dtype=np.float64)
        command[:, 0] = table["acceleration"][t]
        command[active, 1] = steering
        return command


class TablePDMSimulator(PDMSimulator):
    def __init__(self, proposal_sampling):
        super().__init__(proposal_sampling)
        self._tracker = TableLQRTracker()
        self._tracker._acceleration_tau = self._motion_model._accel_time_constant


def _table_worker(task):
    sampling, states, ego = task
    return TablePDMSimulator(sampling).simulate_proposals(states, ego)


class ParallelTablePDMSimulator(PDMSimulator):
    def __init__(self, proposal_sampling, pool, workers=4):
        super().__init__(proposal_sampling)
        self.pool = pool
        self.workers = workers

    def simulate_proposals(self, states, initial_ego_state):
        chunks = [s for s in np.array_split(states, self.workers) if len(s)]
        return np.concatenate(
            list(
                self.pool.map(
                    _table_worker,
                    [(self.proposal_sampling, s, initial_ego_state) for s in chunks],
                )
            )
        )
