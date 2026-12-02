import os

for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[key] = "1"

import math

import numpy as np


def brake_trajectory(ego, max_decel=2.0, max_jerk=1.5):

    speed = float(ego.dynamic_car_state.speed)
    yawrate = float(ego.dynamic_car_state.angular_velocity)
    curvature = yawrate / speed if speed > 0.5 else 0.0
    times = np.arange(1, 9) * 0.5
    if speed < 1e-5:
        return np.zeros((8, 3), np.float32), dict(
            speed=speed, stop_time=0.0, curvature=curvature
        )
    peak = min(max_decel, math.sqrt(speed * max_jerk))
    ramp = peak / max_jerk
    hold = max(0.0, speed / peak - ramp)
    end = 2 * ramp + hold
    v1 = speed - 0.5 * max_jerk * ramp * ramp
    s1 = speed * ramp - max_jerk * ramp**3 / 6
    v2 = v1 - peak * hold
    s2 = s1 + v1 * hold - 0.5 * peak * hold**2
    stop = s2 + v2 * ramp - 0.5 * peak * ramp**2 + max_jerk * ramp**3 / 6
    distances = []
    for t in times:
        if t <= ramp:
            s = speed * t - max_jerk * t**3 / 6
        elif t <= ramp + hold:
            h = t - ramp
            s = s1 + v1 * h - 0.5 * peak * h * h
        elif t < end:
            h = t - ramp - hold
            s = s2 + v2 * h - 0.5 * peak * h * h + max_jerk * h**3 / 6
        else:
            s = stop
        distances.append(s)
    distance = np.asarray(distances)
    if abs(curvature) < 1e-6:
        x = distance
        y = np.zeros(8)
        heading = np.zeros(8)
    else:
        heading = curvature * distance
        x = np.sin(heading) / curvature
        y = (1 - np.cos(heading)) / curvature
        heading = np.arctan2(np.sin(heading), np.cos(heading))
    return np.stack([x, y, heading], -1).astype(np.float32), dict(
        speed=speed, stop_time=end, curvature=curvature
    )
