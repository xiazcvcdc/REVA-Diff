

import time, pickle
from pathlib import Path
import numpy as np
import torch


class HistoricalDetectionStream:
    def __init__(self, agent, reader, fallback_root):
        self.agent = agent
        self.reader = reader
        self.fallback_root = Path(fallback_root)
        self.log = None
        self.previous = None
        self.frames = None
        self.rows = []

    def prepare(self, item):
        from navsim.agents.reva.tracking.histories import frame_metadata
        from navsim.agents.reva.data.detection import DetectionSensors
        from navsim.agents.reva.runtime.kernels import decode_fast
        from navsim.agents.reva.perception.detection import decode

        start = time.perf_counter()
        log = self.reader.log
        anchor = item["anchor"]
        cold = self.log != log
        if cold:
            self.agent.reset()
            self.log = log
            self.previous = None
            with (self.reader.root / "navsim_logs/test" / (log + ".pkl")).open(
                "rb"
            ) as f:
                raw = pickle.load(f)

            self.frames = [dict(frame_metadata(fr), token=fr["token"]) for fr in raw]
            del raw
        jobs = list(
            range(
                max(0, anchor - 3) if self.previous is None else self.previous + 1,
                anchor,
            )
        )

        jobs = sorted(
            set(jobs)
            | {
                k
                for k in item["frame_tokens"]
                if k < anchor
                and (item["frame_tokens"][k], item["frame_seed"][k])
                not in self.agent.detection_cache
            }
        )
        if any(k >= anchor for k in jobs):
            raise ValueError("Future/current frame in past stream")
        count = miss = missing = 0
        read_s = compute_s = 0.0
        for k in jobs:
            meta = self.frames[k]
            token = meta.get("token", self.reader.frame_tokens.get(k))

            if token is None:
                raise ValueError("Missing past-frame token")
            seed = self.reader.sensor_index.get(k, k)
            key = (token, seed)
            if key in self.agent.detection_cache:
                continue
            begin = time.perf_counter()
            if k in item["auxiliary_futures"]:
                sensor = item["auxiliary_futures"][k].result()
            else:
                rd = DetectionSensors(
                    self.reader.meta_root, "test", False, (256, 512), 80000
                )
                relative = [meta["lidar_path"]] + [c["path"] for c in meta["cameras"]]
                root = (
                    self.reader.root
                    if all(
                        (self.reader.root / "sensor_blobs/test" / q).is_file()
                        for q in relative
                    )
                    else self.fallback_root
                )
                if not all(
                    (root / "sensor_blobs/test" / q).is_file() for q in relative
                ):
                    missing += 1
                    continue
                rd.data_root = root
                rd.tokens = {seed: token}
                rd.logs = {seed: "stream"}
                rd.frames["stream"] = {token: meta}
                sensor = rd[seed]
            read_s += time.perf_counter() - begin
            begin = time.perf_counter()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                ft, _ = self.agent.world.encode(
                    {name: v.cuda() for name, v in sensor.items()}
                )
                det = self.agent.world.detection(ft)
            pred = (decode_fast if self.agent.optimized else decode)(
                det,
                self.agent.world.grid,
                score_floor=0.1 if self.agent.optimized else 0.01,
            )[0]
            self.agent.detection_cache[key] = {
                name: pred[name] for name in ["boxes", "scores", "classes"]
            }
            while len(self.agent.detection_cache) > 32:
                self.agent.detection_cache.popitem(last=False)
            torch.cuda.synchronize()
            compute_s += time.perf_counter() - begin
            count += 1
        self.previous = anchor
        wall = time.perf_counter() - start
        row = dict(
            token=item["token"],
            log=log,
            cold_start=cold,
            processed_past_frames=count,
            missing_sensor_frames=missing,
            past_read_s=read_s,
            past_detection_s=compute_s,
            past_total_s=wall,
        )
        self.rows.append(row)
        return row
