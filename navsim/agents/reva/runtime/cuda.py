

import ast

import time, types
import torch


def motion_device(agent, current_ft, h, hv, classes, tm):
    import numpy as np
    from navsim.agents.reva.perception.world import forecast_with_features

    names = [
        "decoded",
        "context",
        "trajectory",
        "scale",
        "probabilities",
        "match_logit",
    ]
    pieces = {k: [] for k in names}
    with tm.block("motion.six_mode_backbone", True):
        bev = torch.cat([current_ft["fusion"], current_ft["decoded"]], 1)
        outputs = []
        for mask in [classes == 0, classes > 0]:
            ii = np.flatnonzero(mask)
            if not len(ii):
                continue
            ht = torch.tensor(h[ii][None], device="cuda")
            vt = torch.tensor(hv[ii][None], device="cuda")
            av = torch.ones((1, len(ii)), dtype=torch.bool, device="cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                out = forecast_with_features(agent.world.motion, bev, ht, vt, av)
            outputs.append(out)
        for out in outputs:
            for key in names:
                pieces[key].append(
                    (
                        out["mode_logits"].float().softmax(-1)
                        if key == "probabilities"
                        else out[key]
                    )[0]
                )
    with tm.block("motion.pack_on_device", True):
        n = len(h)
        N = max(n, 1)
        mb = dict(
            history=torch.zeros((1, N, 4, 14), device="cuda"),
            actor_class=torch.zeros((1, N), device="cuda", dtype=torch.long),
        )
        mb["history"][0, :n] = torch.tensor(h, device="cuda")
        mb["actor_class"][0, :n] = torch.tensor(classes, device="cuda")
        shapes = dict(
            decoded=(6, 128),
            context=(128,),
            trajectory=(6, 10, 2),
            scale=(6, 10, 2),
            probabilities=(6,),
            match_logit=(),
        )
        for key, shape in shapes.items():
            val = (
                torch.cat(pieces[key], 0)
                if pieces[key]
                else torch.zeros((0, *shape), device="cuda", dtype=torch.float32)
            )
            mb[key] = torch.zeros((1, N, *shape), device="cuda", dtype=val.dtype)
            mb[key][0, :n] = val
    with tm.block("motion.typed_ranker", True):
        with torch.autocast("cuda", dtype=torch.float16):
            out = agent.motion(mb, agent.ranker)
        match = out["match_logit"][0, :n].float().sigmoid().cpu().numpy()
        modes = out["mode"][0, :n]
        xy = (
            out["trajectory"][0, torch.arange(n, device="cuda"), modes]
            .float()
            .cpu()
            .numpy()
        )
    return (match, xy)


def _map(value, fn):
    if torch.is_tensor(value):
        return fn(value)
    if isinstance(value, dict):
        return {k: _map(v, fn) for (k, v) in value.items()}
    if isinstance(value, tuple):
        return tuple((_map(v, fn) for v in value))
    if isinstance(value, list):
        return [_map(v, fn) for v in value]
    return value


def _signature(value):
    if torch.is_tensor(value):
        return (
            "tensor",
            tuple(value.shape),
            str(value.dtype),
            str(value.device),
            value.stride(),
        )
    if isinstance(value, dict):
        return tuple(((k, _signature(v)) for (k, v) in value.items()))
    if isinstance(value, (tuple, list)):
        return tuple((_signature(v) for v in value))
    return value


def _copy(dst, src):
    if torch.is_tensor(src):
        dst.copy_(src)
    elif isinstance(src, dict):
        for k, v in src.items():
            _copy(dst[k], v)
    elif isinstance(src, (tuple, list)):
        for a, b in zip(dst, src):
            _copy(a, b)


class GraphCall:

    def __init__(self, fn, label):
        self.fn = fn
        self.label = label
        self.graph = None
        self.replays = 0
        self.capture_s = 0.0
        self.error = None

    def prepare(self, args):
        signature = _signature(args)
        if self.graph is not None:
            if signature != self.signature:
                raise ValueError(
                    self.label
                    + ": graph shape/dtype/stride changed; no silent recapture"
                )
            return
        start = time.perf_counter()
        torch.cuda.synchronize()
        self.signature = signature
        self.static = _map(args, lambda v: v.clone())
        parent = torch.cuda.current_stream()
        stream = torch.cuda.Stream()
        stream.wait_stream(parent)
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.fn(*self.static)
        parent.wait_stream(stream)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(self.graph, stream=stream):
                self.output = self.fn(*self.static)
            torch.cuda.synchronize()
        except Exception as exc:
            self.error = str(exc)
            self.graph = None
            raise RuntimeError(
                self.label
                + " graph capture failed; opt-in experiment rejected: "
                + str(exc)
            ) from exc
        self.capture_s = time.perf_counter() - start

    def __call__(self, *args):
        self.prepare(args)
        _copy(self.static, args)
        self.graph.replay()
        self.replays += 1
        return self.output

    def stats(self):
        return dict(
            label=self.label,
            captured=self.graph is not None,
            capture_s=self.capture_s,
            replays=self.replays,
            error=self.error,
        )


def prepare_encoders(agent, features, tm):
    if agent.encoder_launch != "graph":
        return
    with tm.block("setup.encoder_graphs"):
        with torch.backends.cudnn.flags(
            enabled=True, benchmark=False, deterministic=False, allow_tf32=True
        ):
            for graph in agent.encoder_graphs.values():
                graph.prepare((features,))


def transform(source, options):
    from navsim.agents.reva.runtime.plan_ast import assigned, one_index, statements

    tree = ast.parse(source)
    plan = next((node for node in tree.body if isinstance(node, ast.FunctionDef)))
    body = plan.body
    if options.get("motion_device_resident"):
        begin = one_index(
            body, lambda node: assigned(node, "gathered"), "motion gather"
        )
        end = one_index(
            body, lambda node: assigned(node, "current"), "current histories"
        )
        if end <= begin:
            raise RuntimeError("运动预测节点顺序发生变化")
        optimized = statements(
            "\nif self.optimized:\n    match, xy = motion_device(self, current_ft, h, hv, classes, tm)\n"
        )[0]
        optimized.orelse = body[begin:end]
        body[begin:end] = [optimized]
    index = one_index(body, lambda node: assigned(node, "early"), "early scheduling")
    body[index:index] = statements(
        "if self.optimized:\n    prepare_encoders(self, features, tm)"
    )

    class Encoders(ast.NodeTransformer):

        def __init__(self):
            self.counts = {"g1": 0, "g2": 0}

        def visit_Call(self, node):
            name = ast.unparse(node.func)
            if name == "self.generator.rl.encode":
                self.counts["g2"] += 1
                return ast.parse(
                    "self.encoder_graphs['g2'](features)", mode="eval"
                ).body
            if name == "self.generator.scene":
                self.counts["g1"] += 1
                return ast.IfExp(
                    test=ast.parse("self.optimized", mode="eval").body,
                    body=ast.parse(
                        "self.encoder_graphs['g1'](features)", mode="eval"
                    ).body,
                    orelse=node,
                )
            return self.generic_visit(node)

    rewrite = Encoders()
    tree = rewrite.visit(tree)
    if rewrite.counts != {"g1": 1, "g2": 1}:
        raise RuntimeError("编码器调用节点数量发生变化：" + str(rewrite.counts))
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


def cache_scorer_constants(agent):
    import ast, inspect, textwrap

    cache = {}

    def constant_like(like, data):
        key = (str(like.device), like.dtype, repr(data))
        if key not in cache:
            if like.is_cuda and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Unexpected unwarmed literal constant in CUDA capture"
                )
            cache[key] = like.new_tensor(data)
        return cache[key]

    class Hoist(ast.NodeTransformer):

        def visit_Call(self, node):
            node = self.generic_visit(node)
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "new_tensor"
                and (len(node.args) == 1)
                and (not node.keywords)
            ):
                try:
                    ast.literal_eval(node.args[0])
                except (ValueError, TypeError):
                    return node
                return ast.copy_location(
                    ast.Call(
                        func=ast.Name(id="_constant_like", ctx=ast.Load()),
                        args=[node.func.value, node.args[0]],
                        keywords=[],
                    ),
                    node,
                )
            return node

    def clone(fn, extras=None):
        tree = Hoist().visit(ast.parse(textwrap.dedent(inspect.getsource(fn))))
        ast.fix_missing_locations(tree)
        env = dict(fn.__globals__, _constant_like=constant_like)
        env.update(extras or {})
        space = {}
        exec(
            compile(tree, inspect.getsourcefile(fn) + "[literal_constants]", "exec"),
            env,
            space,
        )
        return space[fn.__name__]

    def sine_dims(like, size, kind):
        key = ("sine", str(like.device), size, kind)
        if key not in cache:
            if like.is_cuda and torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Unwarmed sine frequencies")
            dim = (
                torch.arange(size, dtype=torch.float32, device=like.device)
                if kind == "xy"
                else torch.arange(size, device=like.device).float()
            )
            cache[key] = 10000 ** (2 * (dim // 2) / size)
        return cache[key]

    from navsim.agents.reva.generation.proposal.layers.attention import (
        gen_sineembed_for_position,
        gen_sineembed_for_position_1d,
    )

    def sine_clone(fn, kind):
        source = textwrap.dedent(inspect.getsource(fn))
        lines = source.splitlines()
        out = []
        for line in lines:
            if "dim_t = torch.arange" in line:
                out.append(
                    "    dim_t = _sine_dims("
                    + (
                        "pos_tensor, half_hidden_dim"
                        if kind == "xy"
                        else "theta, hidden_dim"
                    )
                    + ", "
                    + repr(kind)
                    + ")"
                )
            elif "dim_t = 10000 **" not in line:
                out.append(line)
        env = dict(fn.__globals__, _sine_dims=sine_dims)
        space = {}
        exec(
            compile("\n".join(out), inspect.getsourcefile(fn) + "[sine_cache]", "exec"),
            env,
            space,
        )
        return space[fn.__name__]

    from navsim.agents.reva.scoring.candidates.native_bev import kinematics_and_points

    kin = clone(kinematics_and_points)
    extras = dict(
        kinematics_and_points=kin,
        gen_sineembed_for_position=sine_clone(gen_sineembed_for_position, "xy"),
        gen_sineembed_for_position_1d=sine_clone(
            gen_sineembed_for_position_1d, "theta"
        ),
    )
    for model in [agent.native.scorer.reference_base, agent.native.scorer.base]:
        for attribute in ["representation", "temporal_features"]:
            original = getattr(model, attribute)
            fn = clone(original.__func__, extras)
            setattr(model, attribute, types.MethodType(fn, model))
    agent.scorer_constant_cache = cache


def install(agent, options):
    if (
        options.get("encoder_launch") != "graph"
        or options.get("scorer_launch") != "graph"
    ):
        raise ValueError("发布流程使用固定的编码器和评分器 Graph 配方")
    agent.encoder_launch = options.get("encoder_launch", "stream")
    agent.scorer_launch = options.get("scorer_launch", "stream")
    agent.gpu_options = dict(options)
    agent.encoder_graphs = {
        k: GraphCall(fn, k + "_encoder")
        for (k, fn) in [
            ("g1", agent.generator.scene),
            ("g2", agent.generator.rl.encode),
        ]
    }
    agent.scorer_graph = None
    original_forward = agent.native.forward
    cache_scorer_constants(agent)

    def graph_core(
        features, status, reference, execution, diagnostics, speed, with_boundary
    ):
        if with_boundary:
            raise ValueError("Only deployed no-boundary scorer is captured")
        state = agent.native.scorer.encode_scene(agent.native.adapter(features, status))
        return agent.native.scorer.score(
            reference, execution, diagnostics, dict(state, execution_speed=speed), False
        )

    agent.scorer_graph = GraphCall(graph_core, "native80_scorer")

    def forward(module, *args, **kw):
        if kw:
            raise ValueError(
                "Graph scorer expects the fixed positional online interface"
            )
        if not agent.optimized or args[-1]:
            return original_forward(*args)
        (execution, speed) = (args[3], args[5])
        if (
            speed.shape != execution.shape[:-1]
            or not torch.isfinite(speed).all()
            or (speed < 0).any()
        ):
            raise ValueError("Expected known LQR ego speeds[B,N,8]")
        return agent.scorer_graph(*args)

    agent.native.forward = types.MethodType(forward, agent.native)
