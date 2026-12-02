def ego_from_metadata(metadata):
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.state_representation import (
        StateSE2,
        StateVector2D,
        TimePoint,
    )
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters

    return EgoState.build_from_rear_axle(
        StateSE2(*metadata["pose"]),
        tire_steering_angle=0.0,
        vehicle_parameters=get_pacifica_parameters(),
        time_point=TimePoint(int(metadata["timestamp"])),
        rear_axle_velocity_2d=StateVector2D(*metadata["velocity"]),
        rear_axle_acceleration_2d=StateVector2D(*metadata["acceleration"]),
    )
