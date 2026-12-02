import ast


def statements(source):
    return ast.parse(source).body


def assigned(statement, name):
    return isinstance(statement, ast.Assign) and any(
        isinstance(target, ast.Name) and target.id == name
        for target in statement.targets
    )


def block_name(statement):
    if not isinstance(statement, ast.With):
        return None
    for item in statement.items:
        call = item.context_expr
        if (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "block"
            and call.args
            and isinstance(call.args[0], ast.Constant)
        ):
            return call.args[0].value
    return None


def one_index(body, predicate, label):
    matches = [index for index, statement in enumerate(body) if predicate(statement)]
    if len(matches) != 1:
        raise RuntimeError(f"调度节点不唯一：{label}，匹配数={len(matches)}")
    return matches[0]
