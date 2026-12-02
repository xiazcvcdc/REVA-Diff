import torch

from torch import nn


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
