import time, io, cProfile, pstats, os
import numpy as np
import torch


def profiled_call(fn, arg):
    pr = cProfile.Profile()
    start = time.perf_counter()
    cpu = time.process_time()
    pr.enable()
    try:
        value = fn(arg)
    finally:
        pr.disable()
    wall = time.perf_counter() - start
    cpu_elapsed = time.process_time() - cpu
    structured = pstats.Stats(pr)
    functions = [
        dict(
            file=k[0],
            line=k[1],
            function=k[2],
            calls=v[1],
            self_s=v[2],
            cumulative_s=v[3],
        )
        for k, v in sorted(structured.stats.items(), key=lambda kv: -kv[1][3])[:30]
    ]
    stream = io.StringIO()
    pstats.Stats(pr, stream=stream).strip_dirs().sort_stats("cumulative").print_stats(
        24
    )
    return value, dict(
        pid=os.getpid(),
        wall_s=wall,
        cpu_s=cpu_elapsed,
        functions=stream.getvalue(),
        top_functions=functions,
    )


def table_task(task):
    from navsim.agents.reva.geometry.lookup_simulator import _table_worker

    submitted = task[-1]
    started = time.perf_counter()
    value, stats = profiled_call(_table_worker, task[:-1])
    stats.update(queue_and_ipc_s=started - submitted, candidates=len(task[1]))
    return value, stats


def tracker_task(task):
    from navsim.agents.reva.tracking.dispatch import track_one

    submitted = task[-1]
    started = time.perf_counter()
    value, stats = profiled_call(track_one, task[:-1])
    stats.update(
        queue_and_ipc_s=started - submitted, actor_class=task[4], actors=len(value[0])
    )
    return value, stats
