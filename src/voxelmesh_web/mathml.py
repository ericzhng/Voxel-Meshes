r"""Module: voxelmesh_web.mathml

Description: Typeset a formula such as ``x**2/200**2 + y**2/100**2 - 1`` as MathML.
    Browsers draw MathML natively, so no script or font package is needed. The text is only
    parsed, never evaluated.

Example:
    >>> to_mathml("x**2/4 - 1")[:6]
    '<math '

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-20
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from __future__ import annotations

import ast
from html import escape

_PI = "\u03c0"
_TIMES = "\u00d7"
_MINUS = "\u2212"
_INVISIBLE_TIMES = "\u2062"
_ADD, _MUL, _UNARY, _POW, _ATOM = 1, 2, 3, 4, 5


def _num(value: float) -> str:
    text = f"{value:g}"
    if "e" in text:
        mantissa, exponent = text.split("e")
        return (
            f"<mrow><mn>{mantissa}</mn><mo>{_TIMES}</mo>"
            f"<msup><mn>10</mn><mn>{int(exponent)}</mn></msup></mrow>"
        )
    return f"<mn>{text}</mn>"


def _paren(body: str) -> str:
    return f"<mrow><mo>(</mo>{body}<mo>)</mo></mrow>"


def _render(node: ast.expr, parent: int = 0) -> tuple[str, int]:
    """Return ``(markup, precedence)`` for an expression node.

    Raises:
        ValueError: For syntax that the formula language does not allow.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        return _num(float(node.value)), _ATOM
    if isinstance(node, ast.Name):
        if node.id == "pi":
            return f"<mi>{_PI}</mi>", _ATOM
        return f"<mi>{escape(node.id)}</mi>", _ATOM
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd):
        sign = _MINUS if isinstance(node.op, ast.USub) else "+"
        body = _wrap(node.operand, _UNARY)
        return f"<mrow><mo>{sign}</mo>{body}</mrow>", _UNARY
    if isinstance(node, ast.BinOp):
        return _binop(node)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        return _call(node.func.id, node.args), _ATOM
    raise ValueError("unsupported formula syntax")


def _wrap(node: ast.expr, needed: int) -> str:
    """Render ``node``, in brackets when it binds looser than ``needed``."""
    body, level = _render(node)
    return body if level >= needed else _paren(body)


def _binop(node: ast.BinOp) -> tuple[str, int]:
    op = node.op
    if isinstance(op, ast.Add | ast.Sub):
        sign = "+" if isinstance(op, ast.Add) else _MINUS
        left = _wrap(node.left, _ADD)
        right = _wrap(node.right, _MUL if isinstance(op, ast.Sub) else _ADD)
        return f"<mrow>{left}<mo>{sign}</mo>{right}</mrow>", _ADD
    if isinstance(op, ast.Mult):
        left = _wrap(node.left, _MUL)
        right = _wrap(node.right, _MUL + 1)
        visible = isinstance(node.right, ast.Constant)
        sign = _TIMES if visible else _INVISIBLE_TIMES
        return f"<mrow>{left}<mo>{sign}</mo>{right}</mrow>", _MUL
    if isinstance(op, ast.Div):
        top, _ = _render(node.left)
        bottom, _ = _render(node.right)
        return f"<mfrac><mrow>{top}</mrow><mrow>{bottom}</mrow></mfrac>", _MUL
    if isinstance(op, ast.Pow):
        base = _wrap(node.left, _ATOM)
        power, _ = _render(node.right)
        return f"<msup>{base}<mrow>{power}</mrow></msup>", _POW
    raise ValueError("unsupported formula operator")


def _call(name: str, args: list[ast.expr]) -> str:
    if name == "sqrt" and len(args) == 1:
        return f"<msqrt>{_render(args[0])[0]}</msqrt>"
    if name == "abs" and len(args) == 1:
        return f"<mrow><mo>|</mo>{_render(args[0])[0]}<mo>|</mo></mrow>"
    inner = "<mo>,</mo>".join(_render(arg)[0] for arg in args)
    return f"<mrow><mi>{escape(name)}</mi><mo>\u2061</mo>{_paren(inner)}</mrow>"


def to_mathml(text: str) -> str:
    """Typeset ``f(x, y) = text`` as MathML.

    Args:
        text: Formula in the Python-like syntax of the formula input (variables ``x`` and
            ``y``).

    Returns:
        A ``<math>`` element, or an empty string when ``text`` is blank or not a formula
        the typesetter understands (the caller then falls back to plain text).
    """
    try:
        tree = ast.parse(text.strip(), mode="eval")
        body, _ = _render(tree.body)
    except (SyntaxError, ValueError, RecursionError):
        return ""
    head = f"<mi>f</mi>{_paren('<mi>x</mi><mo>,</mo><mi>y</mi>')}"
    return (
        f'<math display="block" style="font-size:1.15em"><mrow>{head}<mo>=</mo>{body}</mrow></math>'
    )
