import numpy as np


def risk(paths, history, future, moving_yaw=False):
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters

    car = get_pacifica_parameters()
    N, T = paths.shape[:2]
    times = np.arange(T) * 0.1
    f = np.stack([np.cos(paths[..., 2]), np.sin(paths[..., 2])], -1)
    left = np.stack([-f[..., 1], f[..., 0]], -1)
    ego = paths[..., :2] + car.rear_axle_to_center * f
    speed = paths[..., 3]
    nc = np.full(N, np.inf)
    tc = nc.copy()
    corners = (
        ego[:, :, None]
        + np.array([1, 1, -1, -1])[None, None, :, None] * car.length / 2 * f[:, :, None]
        + np.array([1, -1, -1, 1])[None, None, :, None]
        * car.half_width
        * left[:, :, None]
    )
    support = (
        (corners[..., 0] >= -16)
        & (corners[..., 0] < 80)
        & (corners[..., 1] >= -32)
        & (corners[..., 1] < 32)
    ).all((1, 2)) & bool(len(history))
    if not len(history):
        return nc.astype("float32"), tc.astype("float32"), support
    timeline = np.concatenate([history[:, None, :2], future], 1)
    original = np.stack([history[:, 3], history[:, 2]], -1)
    for offset in [0.0, 0.3, 0.6, 0.9]:
        u = np.clip((times + offset) / 0.5, 0, 9.999999)
        lo = np.floor(u).astype(int)
        a = (u - lo)[None, :, None]
        actor = ((1 - a) * timeline[:, lo] + a * timeline[:, lo + 1]).transpose(1, 0, 2)
        if moving_yaw:
            displacement = (timeline[:, lo + 1] - timeline[:, lo]).transpose(1, 0, 2)
            length = np.linalg.norm(displacement, axis=-1)
            af = np.where(
                (length > 0.25)[..., None],
                displacement / length.clip(1e-6)[..., None],
                original[None],
            )
        else:
            af = np.broadcast_to(original[None], actor.shape)
        al = np.stack([-af[..., 1], af[..., 0]], -1)
        delta = actor[None] - (ego + f * speed[..., None] * offset)[:, :, None]
        seps = []
        for axis in [f[:, :, None], left[:, :, None], af[None], al[None]]:
            er = car.length / 2 * abs(
                (f[:, :, None] * axis).sum(-1)
            ) + car.half_width * abs((left[:, :, None] * axis).sum(-1))
            ar = history[None, None, :, 4] / 2 * abs(
                (af[None] * axis).sum(-1)
            ) + history[None, None, :, 5] / 2 * abs((al[None] * axis).sum(-1))
            seps.append(abs((delta * axis).sum(-1)) - er - ar)
        sep = np.maximum.reduce([np.broadcast_to(x, delta.shape[:-1]) for x in seps])
        if offset == 0:
            nc = sep.min((1, 2))
        relative = actor[None] - paths[:, :, None, :2]
        forward = (relative * f[:, :, None]).sum(-1)
        lateral = abs((relative * left[:, :, None]).sum(-1))
        relevant = (
            (speed[:, :, None] >= 0.1)
            & (forward > 0)
            & (lateral < forward * np.tan(np.pi / 6))
        )
        tc = np.minimum(tc, np.where(relevant, sep, np.inf).min((1, 2)))
    return nc.astype("float32"), tc.astype("float32"), support
