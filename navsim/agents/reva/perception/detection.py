import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from navsim.agents.reva.data.detection import CLASSES
from navsim.agents.reva.perception.detection_geometry import rotated_nms

INPUTS = ("image", "intrinsics", "ego_to_camera", "points", "point_batch")


def conv(a, b, k=3):
    return nn.Sequential(
        nn.Conv2d(a, b, k, padding=k // 2, bias=False),
        nn.GroupNorm(8, b),
        nn.ReLU(inplace=True),
    )


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.body = nn.Sequential(
            conv(width, width),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.GroupNorm(8, width),
        )

    def forward(self, x):
        return F.relu(x + self.body(x))


class RoadDetectionHead(nn.Module):
    def __init__(self, width=192, num_classes=None):
        super().__init__()
        lateral = 64
        self.classes = len(CLASSES) if num_classes is None else int(num_classes)
        if self.classes < 3:
            raise ValueError(
                "Expected vehicle/pedestrian/bicycle and optional additional classes"
            )
        self.adapters = nn.ModuleDict(
            {
                k: conv(c, lateral, 1)
                for k, c in [
                    ("lidar", 64),
                    ("fusion", 96),
                    ("down1", 128),
                    ("down2", 192),
                    ("decoded", 96),
                ]
            }
        )
        self.neck = nn.Sequential(
            conv(lateral * 5, width), Residual(width), Residual(width)
        )

        def branch(channels):
            return nn.Sequential(conv(width, 64), nn.Conv2d(64, channels, 1))

        self.heatmap = branch(self.classes)
        self.regression = branch(self.classes * 8)
        self.quality = branch(self.classes)
        self.error_bound = branch(self.classes * 4)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
        for branch in [self.heatmap, self.regression, self.quality, self.error_bound]:
            nn.init.normal_(branch[-1].weight, std=0.001)
            nn.init.zeros_(branch[-1].bias)
        nn.init.constant_(self.heatmap[-1].bias, -2.19)
        prior = torch.tensor(
            [[4.5, 1.8, 1.6], [0.7, 0.7, 1.7], [1.8, 0.6, 1.5]]
            + [[1.0, 1.0, 1.0]] * (self.classes - 3)
        )
        with torch.no_grad():
            bias = self.regression[-1].bias.reshape(self.classes, 8)
            bias[:, :2] = 0.5
            bias[:, 3:6] = prior.log()
            bias[:, 7] = 1.0

    def forward(self, features):
        shape = features["fusion"].shape[-2:]
        parts = []
        for k, adapter in self.adapters.items():
            x = adapter(features[k])
            parts.append(
                F.interpolate(x, shape, mode="bilinear", align_corners=False)
                if x.shape[-2:] != shape
                else x
            )
        z = self.neck(torch.cat(parts, 1))
        B, _, H, W = z.shape
        return dict(
            heatmap=self.heatmap(z).float(),
            regression=self.regression(z).reshape(B, self.classes, 8, H, W).float(),
            quality=self.quality(z).float(),
            error_bound=F.softplus(
                self.error_bound(z).reshape(B, self.classes, 4, H, W).float()
            )
            + 0.01,
        )


def decode_reg(values, index, grid, shape):
    H, W = shape
    spatial = index % (H * W)
    ix = spatial // W
    iy = spatial % W
    return torch.stack(
        [
            (ix + values[:, 0]) * grid["bev_pixel"] + grid["xmin"],
            (iy + values[:, 1]) * grid["bev_pixel"] + grid["ymin"],
            values[:, 2],
            values[:, 3].clamp(-5, 5).exp(),
            values[:, 4].clamp(-5, 5).exp(),
            values[:, 5].clamp(-5, 5).exp(),
            torch.atan2(values[:, 6], values[:, 7]),
        ],
        -1,
    )


@torch.no_grad()
def decode(out, grid, max_detections=300, score_floor=0.01, nms_iou=0.2):
    hm = out["heatmap"].sigmoid()
    peaks = hm.eq(F.max_pool2d(hm, 3, 1, 1))
    hm = hm * peaks
    B, C, H, W = hm.shape
    count = min(max_detections * 2, C * H * W)
    score, index = hm.reshape(B, -1).topk(count, dim=1)
    reg = out["regression"].permute(0, 1, 3, 4, 2).reshape(B, -1, 8)
    bounds = out["error_bound"].permute(0, 1, 3, 4, 2).reshape(B, -1, 4)
    quality = out["quality"].sigmoid().reshape(B, -1)
    rows = []
    for b in range(B):
        active = score[b] >= score_floor
        ix = index[b, active]
        values = reg[b, ix]
        s = score[b, active].cpu().numpy()
        cls = (ix // (H * W)).cpu().numpy().astype(np.int8)
        boxes = decode_reg(values, ix, grid, (H, W)).cpu().numpy()
        q = quality[b, ix].cpu().numpy()
        err = bounds[b, ix].cpu().numpy()
        valid = (
            np.isfinite(boxes).all(1)
            & (boxes[:, 0] >= grid["xmin"])
            & (boxes[:, 0] < grid["xmax"])
            & (boxes[:, 1] >= grid["ymin"])
            & (boxes[:, 1] < grid["ymax"])
        )
        boxes, s, cls, q, err = [x[valid] for x in [boxes, s, cls, q, err]]
        keep = rotated_nms(boxes, s, cls, nms_iou, max_detections)
        rows.append(
            dict(
                boxes=boxes[keep],
                scores=s[keep],
                classes=cls[keep],
                quality=q[keep],
                error_bound=err[keep],
            )
        )
    return rows
