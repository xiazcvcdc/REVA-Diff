import ast
import copy
import inspect, textwrap, types, hashlib
import torch
from concurrent.futures import Future


def early_perception(agent, item, tm, gpu_sensors):
    with tm.block("data.auxiliary_wait"):
        if "history_sensors" not in item:
            item["history_sensors"] = {
                k: f.result() for k, f in item["auxiliary_futures"].items()
            }
            item["aux_sensor"] = item["global_sensor_future"].result()
    parent = torch.cuda.current_stream()
    agent.perception_stream.wait_stream(parent)
    prepared = {}
    with torch.cuda.stream(agent.perception_stream):
        with tm.block("schedule.perception_submit"):
            for k, sensor in item["history_sensors"].items():
                key = (item["frame_tokens"][k], item["frame_seed"][k])
                if key in agent.detection_cache:
                    continue
                with tm.block("perception.history_encode", True):
                    with torch.autocast("cuda", dtype=torch.float16):
                        ft, _ = agent.world.encode(
                            gpu_sensors(sensor, "perception.sensor_to_gpu")
                        )
                with tm.block("perception.detection_head", True):
                    with torch.autocast("cuda", dtype=torch.float16):
                        det = agent.world.detection(ft)
                prepared[k] = (ft, det)
        done = torch.cuda.Event()
        done.record()
    decoded = Future()
    tm.early_decoded = decoded

    def decode_and_track():
        predictions = {}
        details = []
        try:

            with (
                torch.inference_mode(),
                torch.cuda.stream(agent.perception_decode_stream),
            ):
                torch.cuda.current_stream().wait_event(done)
                from navsim.agents.reva.runtime.kernels import decode_fast

                for k in item["history_sensors"]:
                    key = (item["frame_tokens"][k], item["frame_seed"][k])
                    if k in prepared:
                        with tm.block("perception.decode_nms"):
                            if getattr(agent, "diagnostic", False):
                                from navsim.agents.reva.runtime.profiling import (
                                    profiled_call,
                                )

                                pred, stats = profiled_call(
                                    lambda _: decode_fast(
                                        prepared[k][1],
                                        agent.world.grid,
                                        score_floor=0.1,
                                    )[0],
                                    None,
                                )
                                details.append(stats)
                            else:
                                pred = decode_fast(
                                    prepared[k][1], agent.world.grid, score_floor=0.1
                                )[0]
                        pred = {
                            name: pred[name] for name in ["boxes", "scores", "classes"]
                        }
                    else:
                        pred = agent.detection_cache[key]
                    predictions[k - item["start_index"]] = pred
            decoded.set_result(predictions)
            if details:
                agent.diagnostic_workers["decode_nms"] = details
            return agent._track(item, predictions)
        except BaseException as exc:
            if not decoded.done():
                decoded.set_exception(exc)
            raise

    tm.early_tracking = agent.coordinator.submit(decode_and_track)
    return prepared, done


def build_plan(cls, gpu_options=None):
    from navsim.agents.reva.runtime.plan_ast import (
        assigned,
        block_name,
        one_index,
        statements,
    )

    function = inspect.unwrap(cls.plan)
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    plan = next(node for node in tree.body if isinstance(node, ast.FunctionDef))
    body = plan.body

    # 在生成器编码前提交感知分支；算法内容不变。
    index = one_index(
        body,
        lambda node: isinstance(node, ast.With)
        and any(
            isinstance(item.context_expr, ast.Call)
            and isinstance(item.context_expr.func, ast.Attribute)
            and ast.unparse(item.context_expr.func) == "torch.backends.cudnn.flags"
            for item in node.items
        ),
        "generator backend",
    )
    body[index:index] = statements(
        """
early = self.optimized and getattr(self, 'early_branches', False)
prepared, perception_done = early_perception(self, item, tm, gpu_sensors) if early else ({}, None)
"""
    )
    loop_index = one_index(
        body,
        lambda node: isinstance(node, ast.For)
        and ast.unparse(node.iter) == "item['history_sensors'].items()",
        "history loop",
    )
    loop = body[loop_index]
    branch = loop.body[
        one_index(
            loop.body,
            lambda node: isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "hit",
            "cache hit",
        )
    ]
    encode_index = one_index(
        branch.orelse,
        lambda node: block_name(node) == "perception.history_encode",
        "history encoder",
    )
    detection_index = one_index(
        branch.orelse,
        lambda node: block_name(node) == "perception.detection_head",
        "detection head",
    )
    if detection_index != encode_index + 1:
        raise RuntimeError("感知编码与检测节点顺序发生变化")
    original_encode = branch.orelse[encode_index : detection_index + 1]
    reuse = statements(
        """
if early:
    with tm.block('perception.result_wait', True):
        torch.cuda.current_stream().wait_event(perception_done)
    ft, det = prepared[k]
"""
    )[0]
    reuse.orelse = original_encode
    branch.orelse[encode_index : detection_index + 1] = [reuse]
    decode_index = one_index(
        branch.orelse,
        lambda node: block_name(node) == "perception.decode_nms",
        "detection decoding",
    )
    reuse_decode = statements(
        "if early:\n    pred = early_predictions[k-item['start_index']]\n"
    )[0]
    reuse_decode.orelse = [branch.orelse[decode_index]]
    branch.orelse[decode_index] = reuse_decode
    predictions_index = one_index(
        body, lambda node: assigned(node, "predictions"), "predictions"
    )
    body[predictions_index:predictions_index] = statements(
        """
if early:
    with tm.block('perception.decode_join'):
        early_predictions = tm.early_decoded.result()
"""
    )
    tracking_index = one_index(
        body, lambda node: assigned(node, "tracking_future"), "tracking future"
    )
    original_tracking = body[tracking_index].value
    body[tracking_index].value = ast.IfExp(
        test=ast.Name(id="early", ctx=ast.Load()),
        body=ast.parse("tm.early_tracking", mode="eval").body,
        orelse=original_tracking,
    )

    # 只有 LQR 已完成而 tracker 尚未完成时，提前处理独立的候选评分。
    score_index = one_index(
        body,
        lambda node: block_name(node) == "scorer.native80_input_prepare",
        "scorer input",
    )
    if block_name(body[score_index + 1]) != "scorer.native80":
        raise RuntimeError("评分输入与评分节点顺序发生变化")
    independent = body[score_index : score_index + 2]
    body[score_index : score_index + 2] = [
        ast.If(
            test=ast.UnaryOp(
                op=ast.Not(), operand=ast.Name(id="score_early", ctx=ast.Load())
            ),
            body=independent,
            orelse=[],
        )
    ]
    lqr_index = one_index(body, lambda node: block_name(node) == "lqr.wait", "LQR wait")
    lqr = body[lqr_index : lqr_index + 2]
    if (
        not isinstance(lqr[1], ast.Expr)
        or not isinstance(lqr[1].value, ast.Call)
        or ast.unparse(lqr[1].value.func) != "tm.update"
    ):
        raise RuntimeError("LQR 耗时记录节点发生变化")
    body[lqr_index : lqr_index + 2] = [
        ast.If(
            test=ast.UnaryOp(
                op=ast.Not(), operand=ast.Name(id="score_early", ctx=ast.Load())
            ),
            body=lqr,
            orelse=[],
        )
    ]
    tracker_index = one_index(
        body, lambda node: block_name(node) == "tracker.wait", "tracker wait"
    )
    early_score = statements(
        """
score_early = early and not tracking_future.done() and future.done()
if score_early:
    pass
"""
    )
    early_score[1].body = copy.deepcopy(lqr + independent)
    body[tracker_index:tracker_index] = early_score
    ast.fix_missing_locations(tree)
    source = ast.unparse(tree)
    environment = dict(function.__globals__, early_perception=early_perception)
    if gpu_options:
        from navsim.agents.reva.runtime.cuda import (
            transform,
            motion_device,
            prepare_encoders,
        )

        source = transform(source, gpu_options)
        environment.update(
            motion_device=motion_device,
            prepare_encoders=prepare_encoders,
        )
    namespace = {}
    exec(
        compile(
            source, inspect.getsourcefile(function) + "[dependency_schedule]", "exec"
        ),
        environment,
        namespace,
    )
    return namespace["plan"], hashlib.sha256(source.encode()).hexdigest()


def install(agent, gpu_options=None):
    plan, sha = build_plan(type(agent), gpu_options)
    agent.plan = types.MethodType(plan, agent)
    agent.perception_stream = torch.cuda.Stream()
    agent.perception_decode_stream = torch.cuda.Stream()
    agent.early_branches = True
    return sha
