

import itertools, json, math
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from navsim.agents.reva.data.scoring.scorer_data import EXP
from navsim.agents.reva.data.scoring.diverse_cache_mmap import load_mapped


class Data:
    def __init__(self, cache, smoke=0, train_only=False):
        self.cache = Path(cache)
        self.d = {}
        self.tokens = {}
        self.logs = {}
        self.source = {}
        self.actor = {}
        self.actor_ids = {}
        self.rows = {}
        if not (self.cache / "complete.json").exists():
            raise RuntimeError(
                "Tail cache is not complete; preparation is not interrupted. Start training after complete.json exists."
            )
        source_index = json.load(open(EXP / "local_scorer_cache_20261111/index.json"))
        lookup = {r["token"]: r for r in source_index}
        self.arrays = {}
        for split in ["train"] if train_only else ["train", "test"]:
            d, t, l = load_mapped(cache, split)
            if smoke:
                d = {k: v[:smoke] for k, v in d.items()}
                t = t[:smoke]
                l = l[:smoke]
            self.d[split] = d
            self.tokens[split] = t
            self.logs[split] = l
            self.rows[split] = [lookup[str(x)] for x in t]
            if not smoke and len(t) != {"train": 103288, "test": 12146}[split]:
                raise ValueError("Full train/test counts required")
            if (d["choices"][:, :2] < 0).any():
                raise ValueError("Missing original recommendation")
            if split == "test" and d["hard_masks"].any():
                raise ValueError("Test GT mining detected")
            if not torch.equal(d["choices"][:, :2], d["final_choices"]):
                raise ValueError("Original pair identity differs")
            valid = d["choices"] >= 0
            y = d["labels"]
            expected = (y[..., 1] == 0) | (y[..., 2] == 0)
            if ((expected & (y[..., 0] != 0)) & valid).any():
                raise ValueError("NC/DAC zero inconsistent with total score")
            formula = (
                y[..., 1]
                * y[..., 2]
                * (5 * y[..., 3] + 5 * y[..., 4] + 2 * y[..., 5])
                / 12
            )
            if (((formula - y[..., 0]).abs() > 1e-5) & valid).any():
                raise ValueError("PDMS component formula mismatch")
        d = self.d["train"]
        N = len(d["labels"])
        self.N = N
        haszero = (d["labels"][:, :2, 0] == 0).any(1)
        self.A = torch.where(~haszero)[0]
        self.C = torch.where(haszero)[0]
        self.eligible = torch.zeros(N, 2, 2, 8, dtype=torch.bool)
        for b, k in itertools.product(range(2), range(2)):
            ids = d["choices"].long().clamp_min(0)
            mask = d["hard_masks"][:, b, k].gather(1, ids)
            mask[:, :2] = False
            self.eligible[:, b, k] = mask & d["origin"][:, :, b] & (d["choices"] >= 0)
        self.B = torch.where(self.eligible.flatten(1).any(1))[0]
        self.pools = [self.A, self.B, self.C]
        self.mean = d["numeric"][:, :2].float().mean((0, 1))
        self.std = d["numeric"][:, :2].float().std((0, 1)).clamp_min(0.01)
        target = self.target(d["labels"][:, :2])
        self.prior = torch.bincount(target.flatten(), minlength=5).float().clamp_min(1)
        self.prior /= self.prior.sum()

    def target(self, y):
        nc = y[..., 1] == 0
        dac = y[..., 2] == 0
        ordinary = nc.long() + 2 * dac.long()
        return torch.where((y[..., 0] == 0) & ~nc & ~dac, 4, ordinary)

    def sample(self, c, epoch):
        rng = torch.Generator().manual_seed(c["seed"] + epoch)
        N = self.N
        mix = torch.tensor(
            [len(self.A) / N, 0.0, len(self.C) / N]
            if c["mode"] == "natural_original"
            else c["mix"]
        )
        present = torch.tensor([len(p) > 0 for p in self.pools])
        mix = mix * present
        mix /= mix.sum()
        allocation = (
            torch.Generator().manual_seed(c["seed"]) if c["mode"] == "rotate" else rng
        )
        groups = torch.multinomial(mix, N, replacement=True, generator=allocation)
        scene = torch.empty(N, dtype=torch.long)
        for g, pool in enumerate(self.pools):
            loc = torch.where(groups == g)[0]
            count = len(loc)
            if not count:
                continue
            if c["mode"] == "rotate":
                fixed = torch.Generator().manual_seed(c["seed"] + 17 + g)
                p = pool[torch.randperm(len(pool), generator=fixed)]
                start = (epoch * count) % len(p)
                scene[loc] = p[(torch.arange(count) + start) % len(p)]
            else:
                scene[loc] = pool[torch.randint(len(pool), (count,), generator=rng)]
        if c["mode"] in ["fullpass_mix", "natural_original"]:

            scene = torch.randperm(N, generator=rng)
            groups = torch.where(
                (self.d["train"]["labels"][scene, :2, 0] == 0).any(1), 2, 0
            )
            use = (torch.rand(N, generator=rng) < float(mix[1])) & self.eligible[
                scene
            ].flatten(1).any(1)
            groups[use] = 1
        slots = torch.tensor([0, 1]).expand(N, -1).clone()
        tail = torch.where(groups == 1)[0]
        kinds = (torch.rand((len(tail), 2), generator=rng) >= c["miss"]).long()
        for b, k in itertools.product(range(2), range(2)):
            loc = tail[kinds[:, b] == k]
            valid = self.eligible[scene[loc], b, k]
            fallback = self.eligible[scene[loc], b, 1 - k]
            no = ~valid.any(1)
            valid[no] = fallback[no]
            ok = valid.any(1)
            if ok.any():
                selected = valid[ok].float()
                picked = torch.multinomial(selected, 1, generator=rng)[:, 0]
                slots[loc[ok], b] = picked

        missing = tail[(slots[tail] < 2).all(1)]
        for b in [0, 1]:
            valid = self.eligible[scene[missing], b].any(1)
            ok = valid.any(1)
            if ok.any():
                slots[missing[ok], b] = torch.multinomial(
                    valid[ok].float(), 1, generator=rng
                )[:, 0]
            missing = missing[~ok]
        y = self.d["train"]["labels"][scene[:, None], slots]
        target = self.target(y)
        hist = torch.bincount(target.flatten(), minlength=5).float().clamp_min(1)
        hist /= hist.sum()
        return (
            scene,
            slots,
            target,
            hist,
            dict(
                source_counts=torch.bincount(groups, minlength=3).tolist(),
                unique_scenes=int(scene.unique().numel()),
                sampled_zero_fraction=float((target > 0).float().mean()),
                actual_tail_pairs=int((slots >= 2).any(1).sum()),
                same_candidate_pairs=int(
                    (
                        self.d["train"]["choices"][scene, slots[:, 0]]
                        == self.d["train"]["choices"][scene, slots[:, 1]]
                    ).sum()
                ),
            ),
        )

    def source_fields(self, split, scene, slots, keys):
        d = self.d[split]
        out = {}
        ids = d["choices"][scene[:, None], slots].numpy()
        ss = scene.numpy()
        rows = self.rows[split]
        for key in keys:
            values = []
            for i, (s, cc) in enumerate(zip(ss, ids)):
                r = rows[s]
                name = (r["shard"], key)
                if name not in self.arrays:
                    self.arrays[name] = np.load(
                        EXP
                        / "local_scorer_cache_20261111/shards"
                        / r["shard"]
                        / (key + ".npy"),
                        mmap_mode="r",
                    )
                v = self.arrays[name][r["row"]]
                values.append(np.array(v if key == "scene_tokens" else v[cc]))
                while len(self.arrays) > 16:
                    self.arrays.pop(next(iter(self.arrays)))
            out[key] = torch.from_numpy(np.stack(values))
        return out

    def object_fields(self, split, scene, slots):
        if split not in self.actor:
            root = EXP / "diverse_actor_scorer_20261113/cache/mapped_v1" / split
            needed = [
                "actor_tokens",
                "actor_xy",
                "actor_weights",
                "actor_valid",
                "actor_meta",
                "actor_scale",
            ]
            if not (root / "complete.json").exists():
                raise RuntimeError(
                    "Existing actor mmap absent; do not regenerate silently"
                )
            self.actor[split] = {
                k: torch.from_numpy(np.load(root / (k + ".npy"), mmap_mode="c"))
                for k in needed
            }
            index = json.load(
                open(EXP / "diverse_actor_scorer_20261113/cache/index.json")
            )[split]
            ix = {r["token"]: i for i, r in enumerate(index)}
            self.actor_ids[split] = torch.tensor(
                [ix[str(t)] for t in self.tokens[split]]
            )
        a = self.actor[split]
        ix = self.actor_ids[split][scene]
        xy = a["actor_xy"][ix, :, :, :8]
        v = a["actor_valid"][ix, :, :, :8]
        meta = a["actor_meta"][ix]
        ego = self.d[split]["paths"][scene[:, None], slots][:, :, 1, :, :2]
        distance = (xy[:, None] - ego[:, :, None, None]).norm(dim=-1) - meta[
            :, None, :, 8, None, None
        ] * 5
        distance = distance.masked_fill(~v[:, None], float("inf"))
        indices = distance.flatten(2).topk(8, largest=False).indices
        A = indices // 48
        M = indices % 48 // 8
        T = indices % 8
        B, N, K = indices.shape
        rr = torch.arange(B)[:, None, None].expand_as(A)
        src = ix[:, None, None].expand_as(A)
        tokens = a["actor_tokens"][src, A, M, T]
        valid = torch.isfinite(distance.flatten(2).gather(2, indices))
        rel = xy[rr, A, M, T] - ego[rr, torch.arange(2)[None, :, None], T]
        aux = torch.cat(
            [
                meta[rr, A],
                a["actor_scale"][src, A, M, T],
                rel / rel.new_tensor([50, 20]),
                ((T + 1) * 0.5 / 4)[..., None],
                a["actor_weights"][src, A, M][..., None],
            ],
            -1,
        )
        return dict(object_tokens=tokens, object_aux=aux, object_valid=valid)

    def gather(self, split, scene, slots, c, device):
        d = self.d[split]
        out = {k: d[k][scene[:, None], slots] for k in ["numeric", "paths"]}
        f = c["features"]
        if f != "numeric":
            out.update(
                {k: d[k][scene[:, None], slots] for k in ["old", "new", "visible"]}
            )
        keys = []
        if f in ["dual_global", "all"]:
            keys += ["generator", "scene_tokens"]
        if f in ["dual_latent", "all"]:
            keys += ["latent"]
        out.update(self.source_fields(split, scene, slots, keys))
        if f in ["dual_object", "all"]:
            out.update(self.object_fields(split, scene, slots))
        return {k: v.to(device) for k, v in out.items()}


class RiskHead(nn.Module):
    def __init__(self, mean, std, c, prior):
        super().__init__()
        self.c = c
        w = c["width"]
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.num = nn.Sequential(nn.Linear(262, w), nn.LayerNorm(w), nn.GELU())
        self.local = nn.ModuleDict({k: nn.Linear(64, w) for k in ["old", "new"]})
        self.position = nn.Linear(4, w)
        self.road = nn.Linear(5, w)
        self.scene = nn.Linear(256, w)
        self.generator = nn.Linear(256, w)
        self.latent = nn.Linear(1024, w)
        self.object = nn.Linear(144, w)
        self.seq = nn.GRU(w, w, batch_first=True)
        self.transformer = nn.TransformerEncoderLayer(
            w, 4, w * 2, c["dropout"], batch_first=True, norm_first=True
        )
        self.attn = nn.MultiheadAttention(w, 4, batch_first=True)
        self.gates = nn.Linear(w, 5)
        self.queries = nn.Parameter(torch.randn(2, w) * 0.01)
        self.cause = nn.Linear(w, 1)
        self.out = nn.Sequential(
            nn.LayerNorm(w),
            nn.Linear(w, w),
            nn.GELU(),
            nn.Dropout(c["dropout"]),
            nn.Linear(w, 5),
        )
        nn.init.zeros_(self.out[-1].weight)
        self.out[-1].bias.data.copy_(prior.clamp_min(1e-6).log())

    def forward(self, x):
        allowed = {
            "numeric",
            "paths",
            "old",
            "new",
            "visible",
            "generator",
            "scene_tokens",
            "latent",
            "object_tokens",
            "object_aux",
            "object_valid",
        }
        if not set(x) <= allowed:
            raise ValueError("Training label/input whitelist violation")
        c = self.c
        B, N = x["numeric"].shape[:2]
        w = c["width"]
        q = self.num(((x["numeric"].float() - self.mean) / self.std).clamp(-10, 10))
        memory = []
        masks = []
        groups = []
        feature = c["features"]
        arch = c["architecture"]
        if feature != "numeric":
            sources = (
                ["old"]
                if feature == "old"
                else ["new"] if feature == "new" else ["old", "new"]
            )
            for k in sources:
                z = self.local[k](x[k].float())
                p = x["paths"].float()
                pos = torch.cat(
                    [
                        p / p.new_tensor([50, 20, 3.14159265]),
                        torch.linspace(0.125, 1, 8, device=q.device)[
                            None, None, None, :, None
                        ].expand(B, N, 2, -1, -1),
                    ],
                    -1,
                )
                z = z + self.position(pos)[..., None, :]
                valid = x["visible"][..., 0 if k == "old" else 1] > 0
                z = z.reshape(B * N * 2, 8, 2, w)
                vv = valid.reshape(B * N * 2, 8, 2)
                time = (z * vv[..., None]).sum(-2) / vv.sum(-1).clamp_min(1)[..., None]
                if arch in ["gru", "gated_fusion"]:
                    z = self.seq(time)[0].reshape(B, N, 16, w)
                    valid = valid.any(-1).reshape(B, N, 16)
                elif arch == "temporal_attention":
                    z = self.transformer(time).reshape(B, N, 16, w)
                    valid = valid.any(-1).reshape(B, N, 16)
                else:
                    z = z.reshape(B, N, 32, w)
                    valid = valid.reshape(B, N, 32)
                memory.append(z)
                masks.append(~valid)
                groups.append(
                    (z * valid[..., None]).sum(-2)
                    / valid.sum(-1).clamp_min(1)[..., None]
                )
        r = x["numeric"][..., 34:198].float().reshape(B, N, 41, 4)
        tt = torch.linspace(0, 1, 41, device=q.device)[None, None, :, None].expand(
            B, N, -1, -1
        )
        road = self.road(torch.cat([r / r.new_tensor([8, 8, 8, 4]), tt], -1))
        support = x["numeric"][..., 14:15] > 0
        rv = support.expand(B, N, 41)
        if feature == "numeric" and arch in ["gru", "temporal_attention"]:
            z = road.reshape(B * N, 41, w)
            z = self.seq(z)[0] if arch == "gru" else self.transformer(z)
            z = z.reshape(B, N, 41, w)
            memory.append(z)
            masks.append(~rv)
            groups.append(
                (z * rv[..., None]).sum(-2) / rv.sum(-1).clamp_min(1)[..., None]
            )
        if arch in ["road_query", "cause_queries", "gated_fusion"]:
            ids = torch.cat(
                [
                    r[..., 1].topk(4, largest=False).indices,
                    r[..., 3].topk(4, largest=False).indices,
                ],
                -1,
            )
            road = road.gather(-2, ids[..., None].expand(-1, -1, -1, w))
            rv = rv[..., :8]
            memory.append(road)
            masks.append(~rv)
            groups.append(road.mean(-2) * support)
        if "generator" in x:
            q = q + self.generator(x["generator"].float())
            z = self.scene(x["scene_tokens"].float())[:, None].expand(-1, N, -1, -1)
            memory.append(z)
            masks.append(torch.zeros(z.shape[:-1], dtype=torch.bool, device=q.device))
            groups.append(z.mean(-2))
        if "latent" in x:
            q = q + self.latent(x["latent"].float())
        if "object_tokens" in x:
            z = self.object(
                torch.cat([x["object_tokens"].float(), x["object_aux"].float()], -1)
            )
            v = x["object_valid"].bool()
            memory.append(z)
            masks.append(~v)
            groups.append(
                (z * v[..., None]).sum(-2) / v.sum(-1).clamp_min(1)[..., None]
            )
        if memory:
            if arch == "mlp":
                q = q + sum(groups) / len(groups)
            elif arch == "gated_fusion":
                weights = self.gates(q)[..., : len(groups)].softmax(-1)
                q = q + (torch.stack(groups, -2) * weights[..., None]).sum(-2)
            else:
                z = torch.cat(memory, -2).reshape(B * N, -1, w)
                mask = torch.cat(masks, -1).reshape(B * N, -1)
                valid = (~mask).any(-1)
                z = torch.cat([z, z.new_zeros(B * N, 1, w)], 1)
                mask = torch.cat(
                    [mask, torch.zeros(B * N, 1, dtype=torch.bool, device=q.device)], 1
                )
                query = q.reshape(B * N, 1, w)
                if arch == "cause_queries":
                    query = query + self.queries[None]
                read = (
                    self.attn(query, z, z, key_padding_mask=mask, need_weights=False)[0]
                    * valid[:, None, None]
                )
                q = q + read.mean(1).reshape(B, N, w)
                if arch == "cause_queries":
                    cause = self.cause(read).reshape(B, N, 2)
        logits = self.out(q)
        if arch == "cause_queries" and memory:

            nc, dac = cause.unbind(-1)
            logits = logits + torch.stack([nc * 0, nc, dac, nc + dac, nc * 0], -1)
        return logits
