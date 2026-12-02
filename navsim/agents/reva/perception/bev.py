

import torch
from torch import nn
import torch.nn.functional as F

DEFAULT_GRID = dict(
    xmin=-16.0, xmax=80.0, ymin=-32.0, ymax=32.0, pixel=0.25, bev_pixel=0.5
)


def block(a, b, stride=1):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, stride, padding=1, bias=False),
        nn.GroupNorm(8, b),
        nn.SiLU(),
        nn.Conv2d(b, b, 3, padding=1, bias=False),
        nn.GroupNorm(8, b),
        nn.SiLU(),
    )


def grid_shape(g, pixel):
    h = round((g["xmax"] - g["xmin"]) / pixel)
    w = round((g["ymax"] - g["ymin"]) / pixel)
    if (
        abs(h * pixel - (g["xmax"] - g["xmin"])) > 1e-6
        or abs(w * pixel - (g["ymax"] - g["ymin"])) > 1e-6
    ):
        raise ValueError("Grid must divide physical extent exactly")
    return h, w


def query_field(field, points, grid):

    x = (points[..., 0] - grid["xmin"]) / (grid["xmax"] - grid["xmin"]) * 2 - 1
    y = (points[..., 1] - grid["ymin"]) / (grid["ymax"] - grid["ymin"]) * 2 - 1
    shape = points.shape[1:-1]
    p = grid["pixel"] / 2
    valid = (
        (points[..., 0] >= grid["xmin"] + p)
        & (points[..., 0] <= grid["xmax"] - p)
        & (points[..., 1] >= grid["ymin"] + p)
        & (points[..., 1] <= grid["ymax"] - p)
    )
    value = F.grid_sample(
        field.float(),
        torch.stack([y, x], -1).reshape(len(field), -1, 1, 2).float(),
        align_corners=False,
    )
    return (
        value[..., 0].transpose(1, 2).reshape(len(field), *shape, field.shape[1]),
        valid,
    )


class SensorRoadMapper(nn.Module):
    def __init__(self, grid=None, image_init=None, depth_bins=80):
        super().__init__()
        self.grid = dict(DEFAULT_GRID if grid is None else grid)
        self.bev_shape = grid_shape(self.grid, self.grid["bev_pixel"])
        self.output_shape = grid_shape(self.grid, self.grid["pixel"])
        if any(a % 4 for a in self.bev_shape):
            raise ValueError("BEV dimensions must be divisible by4")
        from torchvision.models import resnet34

        self.image = resnet34(weights=None)
        if image_init is not None:
            self.image.load_state_dict(
                torch.load(image_init, map_location="cpu"), strict=True
            )
        self.image.fc = nn.Identity()
        self.image_lateral = nn.ModuleList(
            [nn.Conv2d(c, 64, 1) for c in (128, 256, 512)]
        )
        self.image_context = nn.Sequential(block(64, 64), nn.Conv2d(64, 32, 1))
        self.depth = nn.Conv2d(64, depth_bins, 1)
        self.register_buffer(
            "depth_centers",
            torch.linspace(1.0 + 40 / depth_bins, 81.0 - 40 / depth_bins, depth_bins),
        )
        self.register_buffer(
            "rgb_mean", torch.tensor([0.485, 0.456, 0.406])[None, None, :, None, None]
        )
        self.register_buffer(
            "rgb_std", torch.tensor([0.229, 0.224, 0.225])[None, None, :, None, None]
        )
        self.pillar = nn.Sequential(
            nn.Linear(9, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
        )
        self.lidar_stem = block(65, 64)
        self.fuse = block(100, 96)
        self.down1 = block(96, 128, 2)
        self.down2 = block(128, 192, 2)
        self.up1 = block(192 + 128, 128)
        self.up2 = block(128 + 96, 96)
        self.output = nn.Sequential(block(96, 48), nn.Conv2d(48, 4, 1))

    def train(self, mode=True):
        super().train(mode)

        for module in self.image.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
        return self

    def camera_bev(self, batch):
        image = batch["image"]
        b, v, _, ih, iw = image.shape
        x = ((image - self.rgb_mean) / self.rgb_std).reshape(b * v, 3, ih, iw)
        m = self.image
        x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        x = m.layer1(x)
        a = m.layer2(x)
        c = m.layer3(a)
        d = m.layer4(c)
        x = (
            self.image_lateral[0](a)
            + F.interpolate(
                self.image_lateral[1](c),
                a.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            + F.interpolate(
                self.image_lateral[2](d),
                a.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        )
        context = self.image_context(x)
        logits = self.depth(x)
        h, w = context.shape[-2:]
        D = len(self.depth_centers)
        H, W = self.bev_shape

        with torch.autocast(device_type=image.device.type, enabled=False):
            yy, xx = torch.meshgrid(
                (torch.arange(h, device=x.device) + 0.5) * ih / h - 0.5,
                (torch.arange(w, device=x.device) + 0.5) * iw / w - 0.5,
                indexing="ij",
            )
            pixel = torch.stack([xx, yy, torch.ones_like(xx)], -1).reshape(-1, 3)
            K = batch["intrinsics"].float().reshape(b * v, 3, 3)
            c2e = torch.linalg.inv(batch["ego_to_camera"].float().reshape(b * v, 4, 4))
            rays = torch.einsum("vij,pj->vpi", torch.linalg.inv(K), pixel)
            depth = self.depth_centers.float()
            prob = logits.float().softmax(1).reshape(b * v, D, -1)
            feat = context.float().reshape(b * v, 32, -1).transpose(1, 2)
            bev = torch.zeros(b * H * W, 32, device=x.device)
            mass = torch.zeros(b * H * W, 1, device=x.device)
            for view in range(b * v):
                xyz = rays[view][None] * depth[:, None, None]
                xyz = xyz @ c2e[view, :3, :3].T + c2e[view, :3, 3]
                ix = torch.floor(
                    (xyz[..., 0] - self.grid["xmin"]) / self.grid["bev_pixel"]
                ).long()
                iy = torch.floor(
                    (xyz[..., 1] - self.grid["ymin"]) / self.grid["bev_pixel"]
                ).long()
                valid = (
                    (ix >= 0)
                    & (ix < H)
                    & (iy >= 0)
                    & (iy < W)
                    & (xyz[..., 2] >= -3)
                    & (xyz[..., 2] <= 6)
                )
                indices = (view // v) * H * W + ix[valid] * W + iy[valid]
                weights = prob[view][valid].unsqueeze(-1)
                features = feat[view][None].expand(D, -1, -1)[valid] * weights
                bev.index_add_(0, indices, features)
                mass.index_add_(0, indices, weights)
            bev = (bev / mass.clamp_min(1)).reshape(b, H, W, 32).permute(0, 3, 1, 2)
            mass = mass.reshape(b, H, W, 1).permute(0, 3, 1, 2).log1p().clamp_max(5) / 5
        return bev, mass, logits.reshape(b, v, D, h, w)

    def lidar_bev(self, batch):
        points = batch["points"].float()
        bi = batch["point_batch"].long()
        b = len(batch["image"])
        H, W = self.bev_shape
        g = self.grid
        ix = torch.floor((points[:, 0] - g["xmin"]) / g["bev_pixel"]).long()
        iy = torch.floor((points[:, 1] - g["ymin"]) / g["bev_pixel"]).long()
        keep = (
            (ix >= 0) & (ix < H) & (iy >= 0) & (iy < W) & torch.isfinite(points).all(-1)
        )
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
        out = out.scatter_reduce(
            0,
            indices[:, None].expand(-1, 64),
            encoded,
            reduce="amax",
            include_self=True,
        )
        count = torch.bincount(indices, minlength=b * H * W).float().reshape(b, 1, H, W)
        out = out.reshape(b, H, W, 64).permute(0, 3, 1, 2)
        return (
            self.lidar_stem(torch.cat([out, count.log1p().clamp_max(5) / 5], 1)),
            count > 0,
        )

    def forward(self, batch):
        camera, mass, depth = self.camera_bev(batch)
        lidar, observed = self.lidar_bev(batch)
        H, W = self.bev_shape
        g = self.grid
        xx = torch.linspace(-1 + 1 / H, 1 - 1 / H, H, device=camera.device)
        yy = torch.linspace(-1 + 1 / W, 1 - 1 / W, W, device=camera.device)
        xx, yy = torch.meshgrid(xx, yy, indexing="ij")
        coords = torch.stack([xx, yy])[None].expand(len(camera), -1, -1, -1)
        e = self.fuse(torch.cat([camera, lidar, mass, observed.float(), coords], 1))
        a = self.down1(e)
        z = self.down2(a)
        z = self.up1(
            torch.cat(
                [
                    F.interpolate(
                        z, a.shape[-2:], mode="bilinear", align_corners=False
                    ),
                    a,
                ],
                1,
            )
        )
        z = self.up2(
            torch.cat(
                [
                    F.interpolate(
                        z, e.shape[-2:], mode="bilinear", align_corners=False
                    ),
                    e,
                ],
                1,
            )
        )
        raw = self.output(
            F.interpolate(z, self.output_shape, mode="bilinear", align_corners=False)
        ).float()
        median = 16 * torch.tanh(raw[:, 1] / 16)
        return dict(
            road_logits=raw[:, 0],
            sdf=median,
            lower=median - F.softplus(raw[:, 2]) - 0.01,
            upper=median + F.softplus(raw[:, 3]) + 0.01,
            depth_logits=depth,
            camera_mass=mass.detach(),
            lidar_observed=observed.detach(),
        )
