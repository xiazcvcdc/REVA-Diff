import torch


def pillar_amax(out, indices, encoded):

    if not torch.isfinite(encoded).all():
        raise FloatingPointError(
            "Nonfinite pillar features: max compatibility is not valid"
        )
    enabled = torch.are_deterministic_algorithms_enabled()
    warn = getattr(
        torch, "is_deterministic_algorithms_warn_only_enabled", lambda: False
    )()
    scoped = enabled and encoded.is_cuda
    if scoped:
        torch.use_deterministic_algorithms(False)
    try:
        return out.scatter_reduce(
            0,
            indices[:, None].expand_as(encoded),
            encoded,
            reduce="amax",
            include_self=True,
        )
    finally:
        if scoped:
            torch.use_deterministic_algorithms(enabled, warn_only=warn)


def pillar_count(indices, minlength):

    counts = torch.zeros(minlength, device=indices.device, dtype=torch.int64)
    return counts.index_add_(0, indices, torch.ones_like(indices, dtype=torch.int64))


def lidar_bev_compat(self, batch):
    points = batch["points"].float()
    bi = batch["point_batch"].long()
    b = len(batch["image"])
    H, W = self.bev_shape
    g = self.grid
    ix = torch.floor((points[:, 0] - g["xmin"]) / g["bev_pixel"]).long()
    iy = torch.floor((points[:, 1] - g["ymin"]) / g["bev_pixel"]).long()
    keep = (ix >= 0) & (ix < H) & (iy >= 0) & (iy < W) & torch.isfinite(points).all(-1)
    points = points[keep]
    bi = bi[keep]
    ix = ix[keep]
    iy = iy[keep]
    indices = bi * H * W + ix * W + iy

    dx = points[:, 0] - (g["xmin"] + (ix + 0.5) * g["bev_pixel"])
    dy = points[:, 1] - (g["ymin"] + (iy + 0.5) * g["bev_pixel"])
    features = torch.cat(
        [
            points / points.new_tensor([80, 32, 6, 1]),
            dx[:, None],
            dy[:, None],
            points[:, :3] / points.new_tensor([20, 20, 3]),
        ],
        -1,
    )
    encoded = self.pillar(features).float()
    out = torch.zeros((b * H * W, 64), device=points.device)
    out = pillar_amax(out, indices, encoded)
    count = pillar_count(indices, b * H * W).float().reshape(b, 1, H, W)
    out = out.reshape(b, H, W, 64).permute(0, 3, 1, 2)
    return (
        self.lidar_stem(torch.cat([out, count.log1p().clamp_max(5) / 5], 1)),
        count > 0,
    )


def ordered_cumsum(value):

    parts = []
    acc = torch.zeros_like(value[..., :1])
    for j in range(value.shape[-1]):
        acc = acc + value[..., j : j + 1]
        parts.append(acc)
    return torch.cat(parts, -1) if parts else value.clone()


def project_compat(points, line, valid):

    points, line = points.float(), line.float()
    d = line[:, 1:] - line[:, :-1]
    length = d.square().sum(-1).sqrt()
    good = valid[:, 1:].bool() & valid[:, :-1].bool() & (length > 1e-4)
    delta = points[:, :, None] - line[:, None, :-1]
    t = ((delta * d[:, None]).sum(-1) / length.square()[:, None].clamp_min(1e-8)).clamp(
        0, 1
    )
    dist2 = (delta - t[..., None] * d[:, None]).square().sum(-1)
    nearest = dist2.masked_fill(~good[:, None], float("inf")).argmin(-1)
    start = torch.cat(
        [length.new_zeros(len(line), 1), ordered_cumsum(length)[:, :-1]], -1
    )
    arc = start[:, None] + t * length[:, None]
    s = arc.gather(-1, nearest[..., None])[..., 0]
    distance = dist2.gather(-1, nearest[..., None])[..., 0].clamp_min(0).sqrt()
    supported = good.any(-1)[:, None].expand_as(s)
    return (
        torch.where(supported, s, 0.0),
        torch.where(supported, distance, 0.0),
        supported,
    )
