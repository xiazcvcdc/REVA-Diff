"""从原始传感器输入执行连续规划与官方评分。"""

import argparse
import json
import os
import pickle
import signal
import subprocess
import time
from pathlib import Path

import numpy as np

from .common import PACKAGE, EXP, bootstrap, config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "benchmark", "evaluate"])
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--metric-cache", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenes", type=int, default=0)
    parser.add_argument("--cpu-workers", type=int, default=32)
    parser.add_argument("--sensor-workers", type=int, default=6)
    parser.add_argument("--score-workers", type=int, default=32)
    parser.add_argument("--live-score-every", type=int, default=25)
    parser.add_argument(
        "--timing", action="store_true", help="显式启用模块耗时采集；正式评测默认关闭"
    )
    parser.add_argument(
        "--async-scoring",
        action="store_true",
        help="官方评分与逐帧推理重叠；用于吞吐量评测，不作为独占资源延迟基准",
    )
    parser.add_argument("--team-name", default="REVA_diff")
    parser.add_argument("--allow-shared-gpu", action="store_true")
    args = parser.parse_args(argv)
    timing_enabled = args.timing or args.mode == "benchmark"
    os.environ.setdefault("OPENSCENE_DATA_ROOT", str(args.data_root))
    os.environ.setdefault("NUPLAN_MAPS_ROOT", str(args.data_root / "maps"))
    bootstrap()
    import torch

    if not args.allow_shared_gpu:
        result = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
        )
        busy = [
            int(pid)
            for pid in result.stdout.split()
            if pid.isdigit() and int(pid) != os.getpid()
        ]
        if busy:
            raise RuntimeError(
                f"Other CUDA jobs are running: {busy}. No process was stopped; run evaluation after training."
            )
    from threadpoolctl import threadpool_limits
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from navsim.common.dataclasses import SensorConfig, Trajectory
    from navsim.common.dataloader import SceneLoader
    from navsim.agents.reva.runtime.planner import NativeSensors
    from navsim.agents.reva.runtime.streaming import (
        HistoricalDetectionStream,
    )
    from navsim.planning.script.official_scoring import LiveV1
    from .model import REVA_diff

    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(
            "Choose an empty output directory; no old results are mixed."
        )
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    threadpool_limits(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

    torch.backends.cudnn.deterministic = False
    cfg = OmegaConf.load(
        PACKAGE
        / "navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml"
    )
    loader = SceneLoader(
        data_path=args.data_root / "navsim_logs/test",
        sensor_blobs_path=None,
        scene_filter=instantiate(cfg),
        sensor_config=SensorConfig.build_no_sensors(),
    )
    official_tokens = set(loader.tokens)
    del loader
    index = json.loads((EXP / "generator_metadata/index.json").read_text())
    records = index["records"]
    if {r["token"] for r in records} != official_tokens:
        raise ValueError("Bundled record token set differs from official NAVTEST.")
    stamps = {}
    for log in {r["log_name"] for r in records}:
        with (args.data_root / "navsim_logs/test" / (log + ".pkl")).open(
            "rb"
        ) as stream:
            stamps[log] = {r["token"]: int(r["timestamp"]) for r in pickle.load(stream)}
    records = sorted(
        records, key=lambda r: (r["log_name"], stamps[r["log_name"]][r["token"]])
    )
    if args.mode != "evaluate":
        count = args.scenes or (1 if args.mode == "smoke" else 1000)
        selected_logs = set()
        total = 0
        for record in records:
            if total >= count and record["log_name"] not in selected_logs:
                break
            selected_logs.add(record["log_name"])
            total += 1
        records = [r for r in records if r["log_name"] in selected_logs]
    if args.mode == "evaluate":
        from training.preprocessing.metric_cache import prepare_metric_records

        prepare_metric_records(
            args.data_root,
            records,
            args.metric_cache
            or args.data_root / "preprocessed/diffusiondrivev2/metric_cache",
            args.cpu_workers,
        )
    stopped = [False]

    def stop(*unused):
        stopped[0] = True
        print(
            "Stop requested: finish current frame, then retain partial predictions.",
            flush=True,
        )

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    reader = NativeSensors(records, args.data_root, args.sensor_workers)
    agent = REVA_diff(args.cpu_workers)
    agent.timing_enabled = timing_enabled
    live = None
    predictions = {}
    rows = []
    started = time.perf_counter() if timing_enabled else None
    try:
        agent.initialize()
        startup = time.perf_counter() - started if timing_enabled else None
        history = HistoricalDetectionStream(agent, reader, args.data_root)
        if args.mode == "evaluate":
            cache = (
                args.metric_cache
                or args.data_root / "preprocessed/diffusiondrivev2/metric_cache"
            )
            live = LiveV1(
                args.output,
                cache,
                args.score_workers,
                args.live_score_every,
                asynchronous=args.async_scoring,
            )
        for i, record in enumerate(records):
            item = reader[i]
            past = history.prepare(item)
            begin = time.perf_counter() if timing_enabled else None
            poses, value = agent.plan(item)
            elapsed = time.perf_counter() - begin if timing_enabled else None
            poses = np.asarray(poses, np.float32)
            if poses.shape != (8, 3) or not np.isfinite(poses).all():
                raise ValueError(f"Invalid output trajectory for {record['token']}")
            predictions[record["token"]] = Trajectory(poses)
            row = dict(
                token=record["token"],
                log=record["log_name"],
                selected=int(value["selected"]),
                planner_wall_s=elapsed,
                timing=value["timing"],
                history=past,
            )
            if not timing_enabled:
                row.pop("planner_wall_s")
                row.pop("timing")
                row["history"] = {
                    key: value for key, value in past.items() if not key.endswith("_s")
                }
            rows.append(row)
            row_file = "timing.jsonl" if timing_enabled else "prediction_index.jsonl"
            with (args.output / row_file).open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            if live is not None:
                live.add(record["token"], poses)
            if (i + 1) % 10 == 0 or i + 1 == len(records):
                print(
                    f"REVA_diff {i+1}/{len(records)}"
                    + (f" planner={elapsed*1000:.1f}ms" if timing_enabled else ""),
                    flush=True,
                )
            if stopped[0]:
                break
        if live is not None:
            live.flush()
        complete = set(predictions) == official_tokens
        if args.mode == "evaluate" and complete:
            submission = dict(
                team_name=args.team_name,
                authors=[],
                email="",
                institution="",
                predictions=[predictions],
                **{"country / region": "China"},
            )
            with (args.output / "submission.pkl").open("wb") as stream:
                pickle.dump(submission, stream, protocol=4)
        else:
            with (args.output / "partial_predictions.pkl").open("wb") as stream:
                pickle.dump(predictions, stream, protocol=4)
        values = [r["planner_wall_s"] for r in rows[5:]] if timing_enabled else []
        summary = dict(
            timing_enabled=timing_enabled,
            frames=len(rows),
            expected=len(records),
            complete=len(rows) == len(records),
            official_submission_created=args.mode == "evaluate" and complete,
            startup_s=startup,
            warmup_frames_excluded=min(5, len(rows)),
            planner_mean_ms=float(np.mean(values) * 1000) if values else None,
            planner_p95_ms=float(np.percentile(values, 95) * 1000) if values else None,
            official_scoring_overlapped=args.async_scoring,
            historical_PDMS=config()["result"]["PDMS"],
            historical_score_reproduced=False,
            checkpoint_files={
                name: os.environ.get(
                    "REVA_" + name.upper() + "_CHECKPOINT",
                    str(PACKAGE / "weights" / (name + ".ckpt")),
                )
                for name in ["generator", "scorer"]
            },
            note="New portable entry; official output score is measured, not assumed from history.",
        )
        if not timing_enabled:
            for key in [
                "startup_s",
                "warmup_frames_excluded",
                "planner_mean_ms",
                "planner_p95_ms",
            ]:
                summary.pop(key)
        if live is not None and live.known:
            summary["official_PDMS"] = 100 * np.mean(
                [r["score"] for r in live.known.values()]
            )
        if "official_PDMS" in summary:
            summary["historical_score_reproduced"] = bool(
                complete
                and len(live.known) == len(official_tokens)
                and abs(summary["official_PDMS"] - summary["historical_PDMS"]) <= 1e-6
            )
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        if live is not None:
            live.close()
        reader.close()
        agent.close()


if __name__ == "__main__":
    main()
