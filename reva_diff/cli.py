import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from reva_diff.common import PACKAGE, REPO, bootstrap, config, sha


def check(load_heads=False):
    settings = config()
    missing, changed = [], []
    hashes = dict(
        settings["official_hashes"], **settings.get("source_runtime_hashes", {})
    )
    for name, expected in hashes.items():
        path = Path(name)
        if not path.is_file():
            missing.append(name)
        elif sha(path) != expected:
            changed.append(name)
    for name in settings["runtime_metadata"]:
        if not Path(name).is_file():
            missing.append(name)
    if missing or changed:
        raise RuntimeError(json.dumps(dict(missing=missing, changed=changed), indent=2))
    if load_heads:
        bootstrap()
        import torch
        from navsim.agents.reva.scoring.finalists.comparison import (
            StructureScorer,
        )
        from navsim.agents.reva.scoring.finalists.zero_risk import RiskHead

        pair = torch.load(settings["weights"]["pair"], map_location="cpu")
        model = StructureScorer(
            pair["model"]["mean"], pair["model"]["std"], pair["config"]
        )
        model.load_state_dict(pair["model"], strict=True)
        zero = torch.load(settings["weights"]["zero"], map_location="cpu")
        model = RiskHead(
            zero["model"]["mean"], zero["model"]["std"], zero["config"], zero["prior"]
        )
        model.load_state_dict(zero["model"], strict=True)
    print(
        json.dumps(
            dict(
                verified_files=len(hashes),
                missing=[],
                changed=[],
                code_root=str(REPO),
                weights_root=str(PACKAGE / "weights"),
                strict_heads_loaded=load_heads,
                historical_PDMS=settings["result"]["PDMS"],
                new_portable_full_evaluation_completed=False,
            ),
            indent=2,
        ),
        flush=True,
    )


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("Usage: python run.py check [--load-heads]")
        print(
            "       python run.py {smoke,benchmark,evaluate} --data-root DATA --output OUTPUT"
        )
        return
    if sys.argv[1] == "check":
        parser = argparse.ArgumentParser()
        parser.add_argument("mode", choices=["check"])
        parser.add_argument("--load-heads", action="store_true")
        args = parser.parse_args()
        check(args.load_heads)
        return
    if sys.argv[1] not in {"smoke", "benchmark", "evaluate"}:
        raise SystemExit("Unknown mode; use --help")
    check()
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join([str(PACKAGE), str(REPO)])
    environment["HF_HUB_OFFLINE"] = "1"
    subprocess.run(
        [sys.executable, "-u", "-m", "reva_diff.run_pipeline", *sys.argv[1:]],
        cwd=REPO,
        env=environment,
        check=True,
    )


if __name__ == "__main__":
    main()
