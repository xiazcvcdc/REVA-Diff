import torch
from torch import nn
import torch.nn.functional as F
from navsim.agents.reva.perception.bev import SensorRoadMapper
from navsim.agents.reva.perception.training.road_detection_model import (
    RoadDetectionHead,
)
from navsim.agents.reva.perception.training.sensor_route_from_map import (
    OrderedRouteDecoder,
)
from navsim.agents.reva.prediction.network import TrackerMotionPredictor
from navsim.agents.reva.prediction.mode_ranking import ConditionalModeRanker
from navsim.agents.reva.perception.local_boundary import LocalDistanceHead

SENSOR_KEYS = ("image", "intrinsics", "ego_to_camera", "points", "point_batch")
SHARED_NAMES = ("fuse", "down1", "down2", "up1", "up2")


def stem(road, sensors):
    camera, mass, depth = road.camera_bev(sensors)
    lidar, observed = road.lidar_bev(sensors)
    h, w = road.bev_shape
    x, y = torch.meshgrid(
        torch.linspace(-1 + 1 / h, 1 - 1 / h, h, device=camera.device),
        torch.linspace(-1 + 1 / w, 1 - 1 / w, w, device=camera.device),
        indexing="ij",
    )
    coords = torch.stack([x, y])[None].expand(len(camera), -1, -1, -1)
    return dict(
        lidar=lidar,
        input=torch.cat([camera, lidar, mass, observed.float(), coords], 1),
        depth=depth,
    )


def decode_features(road, encoded):
    e = road.fuse(encoded["input"])
    a = road.down1(e)
    z = road.down2(a)
    u = road.up1(
        torch.cat(
            [F.interpolate(z, a.shape[-2:], mode="bilinear", align_corners=False), a], 1
        )
    )
    u = road.up2(
        torch.cat(
            [F.interpolate(u, e.shape[-2:], mode="bilinear", align_corners=False), e], 1
        )
    )
    return dict(lidar=encoded["lidar"], fusion=e, down1=a, down2=z, decoded=u)


def road_output(road, features):
    raw = road.output(
        F.interpolate(
            features["decoded"], road.output_shape, mode="bilinear", align_corners=False
        )
    ).float()
    sdf = 16 * torch.tanh(raw[:, 1] / 16)
    return dict(
        road_logits=raw[:, 0],
        sdf=sdf,
        lower=sdf - F.softplus(raw[:, 2]) - 0.01,
        upper=sdf + F.softplus(raw[:, 3]) + 0.01,
    )


def forecast_with_features(network, bev, history, history_valid, actor_valid):

    capture = {}

    def decoded(_, args):
        capture["decoded"] = args[0]

    def context(_, args):
        capture["context"] = args[0][..., : network.width]

    handles = [
        network.probability.register_forward_pre_hook(decoded),
        network.improvement.register_forward_pre_hook(context),
    ]
    try:
        out = network(bev, history, history_valid, actor_valid)
    finally:
        for handle in handles:
            handle.remove()
    b, n = actor_valid.shape
    out["context"] = capture["context"]
    out["decoded"] = capture["decoded"].reshape(b, n, 6, network.width)
    return out


class UnifiedWorldModel(nn.Module):
    def __init__(self, grid, detector_width=192, motion_width=128):
        super().__init__()
        self.grid = dict(grid)
        self.road = SensorRoadMapper(grid)
        self.detection = RoadDetectionHead(detector_width)
        self.route = OrderedRouteDecoder(grid)
        self.motion = TrackerMotionPredictor(grid, motion_width, 6)

        self.motion.social.enable_nested_tensor = False
        self.ranker = ConditionalModeRanker(motion_width)
        self.local_road = LocalDistanceHead(grid)
        self.configure_stage(False)

    def configure_stage(self, shared):
        self.requires_grad_(True)

        self.road.requires_grad_(False)
        self.road.output.requires_grad_(True)
        for name in SHARED_NAMES:
            getattr(self.road, name).requires_grad_(shared)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        for name in (
            "image",
            "image_lateral",
            "image_context",
            "depth",
            "pillar",
            "lidar_stem",
        ):
            getattr(self.road, name).eval()
        return self

    def shared_parameters(self):
        return [
            p
            for name in SHARED_NAMES
            for p in getattr(self.road, name).parameters()
            if p.requires_grad
        ]

    def encode(self, sensors):
        sensors = {k: sensors[k] for k in SENSOR_KEYS}
        with torch.no_grad():
            encoded = stem(self.road, sensors)
        return decode_features(self.road, encoded), encoded

    def from_features(self, features, status, history, history_valid, actor_valid):
        forecast = forecast_with_features(
            self.motion,
            torch.cat([features["fusion"], features["decoded"]], 1),
            history,
            history_valid,
            actor_valid,
        )
        rank_inputs = dict(
            history=history,
            trajectory=forecast["trajectory"],
            scale=forecast["scale"],
            probabilities=forecast["mode_logits"].softmax(-1),
            context=forecast["context"],
            decoded=forecast["decoded"],
        )
        ranked = self.ranker(rank_inputs)
        return dict(
            road=road_output(self.road, features),
            detection=self.detection(features),
            route=self.route(features["decoded"], status),
            motion=forecast,
            ranking=ranked,
        )

    def forward(self, sensors, status, history, history_valid, actor_valid):
        features, _ = self.encode(sensors)
        return self.from_features(features, status, history, history_valid, actor_valid)

    def query_local(self, features, road, points, chunk=256):
        fields = torch.stack(
            [road["road_logits"].sigmoid(), road["sdf"], road["lower"], road["upper"]],
            1,
        )
        parts = {}
        for start in range(0, points.shape[1], chunk):
            out = self.local_road(
                features["decoded"], fields, points[:, start : start + chunk]
            )
            for k, v in out.items():
                parts.setdefault(k, []).append(v)
        return {k: torch.cat(v, 1) for k, v in parts.items()}

    @classmethod
    def initialize(cls, road, detector, motion, ranker, route, local_road=None):
        r, d, m, k, t = [
            torch.load(p, map_location="cpu")
            for p in (road, detector, motion, ranker, route)
        ]
        if not (r["grid"] == d["grid"] == m["grid"] == t["grid"]):
            raise ValueError("Incompatible grids")
        model = cls(r["grid"], d["head_width"], m["width"])
        model.road.load_state_dict(r["model"], strict=True)
        model.detection.load_state_dict(d["head"], strict=True)
        model.motion.load_state_dict(m["model"], strict=True)
        model.ranker.load_state_dict(k["head"], strict=True)
        model.route.load_state_dict(t["decoder"], strict=True)
        if local_road is not None:
            model.local_road.load_state_dict(
                torch.load(local_road, map_location="cpu")["head"], strict=True
            )
        return model


def load_unified(path, device="cpu"):
    from training.resources import resolve_artifact

    path = resolve_artifact(path)
    saved = torch.load(path, map_location="cpu")
    if saved.get("schema") != "unified_world_v1":
        raise ValueError("Expected unified export")
    model = UnifiedWorldModel(
        saved["grid"], saved["detector_width"], saved["motion_width"]
    )
    model.load_state_dict(saved["model"], strict=True)
    return model.to(device).eval(), saved
