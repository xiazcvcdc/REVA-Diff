import os

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

from pathlib import Path


def cpu_order():
    groups = {}
    for cpu in os.sched_getaffinity(0):
        base = Path(f"/sys/devices/system/cpu/cpu{cpu}")
        core = int((base / "topology/core_id").read_text())
        f = base / "cpufreq/cpuinfo_max_freq"
        frequency = int(f.read_text()) if f.exists() else 0
        groups.setdefault(core, []).append((cpu, frequency))
    cores = sorted(
        groups.values(),
        key=lambda row: (-max(f for _, f in row), min(c for c, _ in row)),
    )
    return [min(c for c, _ in row) for row in cores] + [
        c for row in cores for c, _ in sorted(row)[1:]
    ]
