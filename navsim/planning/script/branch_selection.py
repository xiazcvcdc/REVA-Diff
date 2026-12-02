import os

for k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[k] = "1"
import argparse, json, time, random, hashlib, signal, fcntl


import multiprocessing as mp
import numpy as np
from navsim.planning.script import physical_score_correction as rules


VALID = []
GUARDS = []
BASE = None
LOGS = None


def corrected(c, branch):
    s = rules.S
    w = s["world"]
    p = s["source"][branch + "_subscores"].copy()
    original = p.copy()
    raw = s["source"][branch + "_factor"]
    support = w["risks"][:, 2].astype(bool)
    road = 1 - w["local_risk"]
    if c["exactC"]:
        p[..., 4] = s["comfort"]
    mode = c["road"]
    if mode != "keep":
        if mode == "interval":
            proposal = np.where(
                w["upper"] < 0, 0.0, np.where(w["lower"] > 0, 1.0, p[..., 1])
            )
        elif mode == "corroborated":
            proposal = np.where(
                (w["local_risk"] >= 0.5) & (w["margin"] < 0),
                np.minimum(p[..., 1], road),
                np.where(
                    (w["local_risk"] <= 0.1) & (w["lower"] > 0),
                    np.maximum(p[..., 1], road),
                    p[..., 1],
                ),
            )
        elif mode == "cap":
            proposal = np.minimum(p[..., 1], road)
        elif mode == "consensus":
            proposal = 0.5 * (
                road + 1 / (1 + np.exp(np.clip(-w["margin"] / c["scale"], -40, 40)))
            )
        elif mode == "replace":
            proposal = road
        else:
            alpha = c.get("road_alpha", 0.5)
            proposal = (1 - alpha) * p[..., 1] + alpha * road
        p[..., 1] = np.where(w["supported"], proposal, p[..., 1])
    for col, k, i in [(0, "NC", 0), (3, "TTC", 1)]:
        gap = w["risks"][:, i]
        mode = c[k]
        if mode == "keep":
            continue
        if mode == "veto":
            proposal = np.where(gap <= 0, 0.0, p[..., col])
        elif mode == "ramp":
            proposal = np.minimum(
                p[..., col], np.clip((gap + c["scale"]) / (2 * c["scale"]), 0, 1)
            )
        elif mode == "replace":
            proposal = (gap > 0).astype(np.float32)
        else:
            alpha = c.get(k + "_alpha", 0.25 if mode == "quarter" else 0.5)
            proposal = (1 - alpha) * p[..., col] + alpha * (gap > 0).astype(np.float32)
        p[..., col] = np.where(support, proposal, p[..., col])
    return raw + (rules.factor(p) - rules.factor(original)), raw


def choose(score, raw, guard_id):
    g = GUARDS[guard_id]
    s = rules.S
    w = s["world"]
    r = s["r"]
    soft = score.argmax(1)
    if g["flow"] == "soft":
        return soft
    current = raw.argmax(1) if g["flow"] == "repair_raw" else soft
    valid = VALID[guard_id] & (s["comfort"] >= s["comfort"][r, current, None])
    if g["band"] is not None:
        valid &= raw >= raw[r, current, None] - g["band"]
    support = w["risks"][:, 2].astype(bool)
    alarm = (
        support[r, current]
        & (
            (w["risks"][r, 0, current] <= g["alarm_NC"])
            | (w["risks"][r, 1, current] <= g["alarm_TTC"])
        )
    ) | (w["supported"][r, current] & (w["local_risk"][r, current] >= g["alarm_road"]))
    fire = valid.any(1)
    if g["flow"] != "filter_all":
        fire &= alarm
    return np.where(fire, np.where(valid, score, -np.inf).argmax(1), current)
