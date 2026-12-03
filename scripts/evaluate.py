import argparse
from pathlib import Path
import sys
from training.runner import settings


def main():
    if "--help" in sys.argv:
        print("加载发布权重，执行完整NAVSIM v1 NAVTEST官方PDMS评测")
        return
    import os

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--generator-checkpoint", type=Path)
    parser.add_argument("--scorer-checkpoint", type=Path)
    parser.add_argument("--smoke-scenes", type=int, default=0)
    args, remaining = parser.parse_known_args()
    if args.smoke_scenes < 0:
        parser.error("小样本数量不能为负数")
    for name in ["generator", "scorer"]:
        value = getattr(args, name + "_checkpoint")
        if value is not None:
            os.environ["REVA_" + name.upper() + "_CHECKPOINT"] = str(value.resolve())
    sys.argv = [sys.argv[0], *remaining]
    from reva_diff.cli import main as evaluate

    c = settings()
    e = c["evaluation"]
    sys.argv = [
        sys.argv[0],
        "smoke" if args.smoke_scenes else "evaluate",
        "--data-root",
        c["data_root"],
        "--output",
        e["output"],
        "--cpu-workers",
        str(e["cpu_workers"]),
        "--sensor-workers",
        str(e["sensor_workers"]),
        "--score-workers",
        str(e["score_workers"]),
        *(["--scenes", str(args.smoke_scenes)] if args.smoke_scenes else []),
        *sys.argv[1:],
    ]
    evaluate()


if __name__ == "__main__":
    main()
