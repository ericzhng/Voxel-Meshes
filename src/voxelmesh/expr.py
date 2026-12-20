r"""Module: voxelmesh.expr

Description: Safe arithmetic expressions (AST whitelist, never eval).

Example:
    >>> from voxelmesh.expr import compile_expression
    >>> compile_expression("1 + s**2", ["s"])(0.5)
    array(1.25)

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import ast
import math
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

_BINARY: dict[type[ast.operator], np.ufunc] = {
    ast.Add: np.add,
    ast.Sub: np.subtract,
    ast.Mult: np.multiply,
    ast.Div: np.divide,
    ast.Pow: np.power,
}
_FUNCTIONS: dict[str, np.ufunc] = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "exp": np.exp,
    "log": np.log,
    "sqrt": np.sqrt,
    "tanh": np.tanh,
    "sinh": np.sinh,
    "cosh": np.cosh,
    "abs": np.abs,
    "min": np.minimum,
    "max": np.maximum,
}
_CONSTANTS = {"pi": math.pi, "e": math.e}
_MAX_LENGTH = 500

Expression = Callable[..., NDArray[np.float64]]


def _check(node: ast.expr, variables: frozenset[str]) -> None:
    match node:
        case ast.Constant(value=value) if type(value) in (int, float):
            return
        case ast.Name(id=name) if name in variables or name in _CONSTANTS:
            return
        case ast.UnaryOp(op=ast.UAdd() | ast.USub(), operand=operand):
            _check(operand, variables)
        case ast.BinOp(left=left, op=op, right=right) if type(op) in _BINARY:
            _check(left, variables)
            _check(right, variables)
        case ast.Call(func=ast.Name(id=name), args=args, keywords=[]) if name in _FUNCTIONS:
            if len(args) != _FUNCTIONS[name].nin:
                raise ValueError(f"{name}() takes {_FUNCTIONS[name].nin} argument(s)")
            for arg in args:
                _check(arg, variables)
        case _:
            raise ValueError(f"not allowed in an expression: {ast.dump(node)[:80]}")


def _evaluate(node: ast.expr, values: dict[str, NDArray[np.float64]]) -> NDArray[np.float64]:
    result: NDArray[np.float64]
    match node:
        case ast.Constant(value=value):
            assert isinstance(value, int | float)
            result = np.asarray(float(value))
        case ast.Name(id=name):
            result = values[name] if name in values else np.asarray(_CONSTANTS[name])
        case ast.UnaryOp(op=op, operand=operand):
            result = _evaluate(operand, values)
            if isinstance(op, ast.USub):
                result = np.negative(result)
        case ast.BinOp(left=left, op=op, right=right):
            result = _BINARY[type(op)](_evaluate(left, values), _evaluate(right, values))
        case ast.Call(func=ast.Name(id=name), args=args):
            result = _FUNCTIONS[name](*(_evaluate(a, values) for a in args))
        case _:  # pragma: no cover - rejected by _check
            raise ValueError("unsupported expression")
    return result


def compile_expression(text: str, variables: Sequence[str]) -> Expression:
    """Parse an arithmetic expression into a vectorized function.

    Args:
        text: Expression using ``+ - * / **``, numbers, ``pi``, ``e``, the listed variables and
            ``sin cos tan exp log sqrt tanh sinh cosh abs min max``.
        variables: Variable names, in the positional order of the returned function.

    Returns:
        A function of one array (or scalar) per variable returning a float64 array of the
        broadcast shape. Overflow and domain errors give ``inf``/``nan`` without warnings.

    Raises:
        ValueError: If the text is too long, not an expression or uses anything not listed.
    """
    if len(text) > _MAX_LENGTH:
        raise ValueError(f"invalid expression: longer than {_MAX_LENGTH} characters")
    names = tuple(variables)
    try:
        tree = ast.parse(text.strip(), mode="eval").body
        _check(tree, frozenset(names))
    except (SyntaxError, RecursionError, MemoryError) as exc:
        raise ValueError(f"invalid expression {text!r}") from exc

    def function(*args: object) -> NDArray[np.float64]:
        if len(args) != len(names):
            raise TypeError(f"expected arguments {names}")
        arrays = [np.asarray(a, dtype=np.float64) for a in args]
        with np.errstate(all="ignore"):
            result = _evaluate(tree, dict(zip(names, arrays, strict=True)))
        shape = np.broadcast_shapes(*(a.shape for a in arrays))
        return np.array(np.broadcast_to(result, shape), dtype=np.float64)

    return function
