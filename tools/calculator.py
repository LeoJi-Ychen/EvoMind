from __future__ import annotations

import ast
import math
import operator
from typing import Any, Callable

from agent.types import ToolResult
from tools.base import BaseTool, ToolContext


class CalculatorTool(BaseTool):
    name = "calculator"
    description = "使用 AST 白名单进行安全的基础数学计算，不执行用户代码"

    BINARY_OPERATORS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
        ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod, ast.Pow: operator.pow,
    }
    UNARY_OPERATORS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
        ast.UAdd: operator.pos, ast.USub: operator.neg,
    }
    FUNCTIONS: dict[str, Callable[..., Any]] = {
        "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan,
        "log": math.log, "log10": math.log10, "abs": abs, "round": round,
        "min": min, "max": max,
    }
    CONSTANTS = {"pi": math.pi, "e": math.e}

    def validate(self, arguments: dict[str, Any]) -> None:
        super().validate(arguments)
        expression = self.required_string(arguments, "expression")
        if len(expression) > 500:
            raise ValueError("数学表达式过长")

    def execute(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        expression = arguments["expression"].strip()
        try:
            tree = ast.parse(expression, mode="eval")
        except SyntaxError as exc:
            return ToolResult.fail(f"数学表达式语法错误：{exc.msg}", "INVALID_EXPRESSION")
        if sum(1 for _ in ast.walk(tree)) > 100:
            return ToolResult.fail("数学表达式过于复杂", "INVALID_EXPRESSION")
        try:
            value = self._evaluate(tree.body)
            if isinstance(value, complex) or not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError("计算结果必须是实数")
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("计算结果不是有限实数")
            if isinstance(value, int) and value.bit_length() > 4096:
                raise ValueError("计算结果过大")
            formatted_value: int | float = int(value) if isinstance(value, float) and value.is_integer() else value
            return ToolResult.ok({
                "expression": expression, "value": formatted_value,
                "formatted": f"计算结果：{formatted_value}",
            })
        except (ArithmeticError, ValueError, TypeError, OverflowError) as exc:
            return ToolResult.fail(f"无法计算：{exc}", "INVALID_EXPRESSION")

    def _evaluate(self, node: ast.AST) -> int | float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            if isinstance(node.value, int) and node.value.bit_length() > 4096:
                raise ValueError("数值字面量过大")
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in self.BINARY_OPERATORS:
            left, right = self._evaluate(node.left), self._evaluate(node.right)
            if isinstance(node.op, ast.Pow) and (abs(right) > 100 or abs(left) > 1e100):
                raise ValueError("幂运算超出安全范围")
            return self.BINARY_OPERATORS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in self.UNARY_OPERATORS:
            return self.UNARY_OPERATORS[type(node.op)](self._evaluate(node.operand))
        if isinstance(node, ast.Name) and node.id in self.CONSTANTS:
            return self.CONSTANTS[node.id]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in self.FUNCTIONS:
            if node.keywords:
                raise ValueError("不支持关键字参数")
            return self.FUNCTIONS[node.func.id](*[self._evaluate(argument) for argument in node.args])
        raise ValueError(f"不允许的数学表达式节点：{type(node).__name__}")
