import json

import numpy as np

from reva_diff.common import PACKAGE


def fixed_rules():
    return {
        b: json.loads((PACKAGE / "configs" / (b + "_rules.json")).read_text())
        for b in ["reference", "execution"]
    }


def select_pair(source, world, comfort, configs):
    from navsim.planning.script import branch_selection_rules as engine

    previous = engine.rules.S
    guards = engine.GUARDS
    valid = engine.VALID
    try:
        n = len(comfort)
        engine.rules.S = dict(
            source=source, world=world, comfort=comfort, r=np.arange(n)
        )
        picks = []
        for branch in ["reference", "execution"]:
            c = configs[branch]["root"][branch + "_rule"]
            g = configs[branch]["guard"]
            if c.get("style", "score") != "score":
                raise ValueError("This cache pins score-ranked independent bests")
            engine.GUARDS = [g]
            mask = (
                world["risks"][:, 2].astype(bool)
                & world["supported"]
                & (world["risks"][:, 0] > g["NC"])
                & (world["risks"][:, 1] > g["TTC"])
                & (world["local_risk"] <= g["road"])
            )
            if g["lower"] is not None:
                mask &= world["lower"] > g["lower"]
            engine.VALID = [mask]
            score, raw = engine.corrected(c, branch)
            picks.append(engine.choose(score, raw, 0))
        return np.stack(picks, 1)
    finally:
        engine.rules.S = previous
        engine.GUARDS = guards
        engine.VALID = valid
