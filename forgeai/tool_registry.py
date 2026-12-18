from datetime import datetime, timezone
from urllib.request import urlopen


def csv_lookup(csv_text: str, query: str) -> str:
    lines = csv_text.lower().splitlines()
    matches = [line for line in lines if query.lower() in line]
    return "\n".join(matches[:10]) if matches else "No matching CSV record found."


def calculator(expression: str) -> str:
    import ast
    import operator
    allowed = {
        ast.Add: operator.add, ast.Sub: operator.sub,
        ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow,
    }
    def eval_node(node):
        if isinstance(node, ast.Expression):
            return eval_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in allowed:
            return allowed[type(node.op)](eval_node(node.left), eval_node(node.right))
        raise ValueError("Unsupported calculation")
    return str(eval_node(ast.parse(expression, mode="eval")))


def current_date() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def public_http(url: str, timeout: int = 10) -> str:
    with urlopen(url, timeout=timeout) as response:
        return response.read().decode("utf-8")
