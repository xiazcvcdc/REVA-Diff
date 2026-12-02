import copy
import torch


def tracking_sequence(reference, execution):
    delta = execution[..., :2] - reference[..., :2]
    heading = reference[..., 2]
    longitudinal = delta[..., 0] * heading.cos() + delta[..., 1] * heading.sin()
    lateral = -delta[..., 0] * heading.sin() + delta[..., 1] * heading.cos()
    angle = execution[..., 2] - heading

    def speed(path):
        xy = path[..., :2]
        previous = torch.cat([torch.zeros_like(xy[..., :1, :]), xy[..., :-1, :]], -2)
        return torch.linalg.vector_norm(xy - previous, dim=-1) / 0.5

    time = (
        torch.arange(1, 9, device=reference.device, dtype=reference.dtype)
        .view(1, 1, 8)
        .expand_as(heading)
        / 8
    )
    result = torch.stack(
        [
            longitudinal / 5,
            lateral / 2,
            angle.sin(),
            angle.cos() - 1,
            speed(reference) / 20,
            speed(execution) / 20,
            time,
            (speed(execution) - speed(reference)) / 10,
        ],
        -1,
    )
    return result.clamp(-10, 10)
