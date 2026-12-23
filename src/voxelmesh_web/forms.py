r"""Module: voxelmesh_web.forms

Description: The fields of the set rule and refinement forms, and the rules they stand for.

Set rules take global coordinates, refinement zones take grid coordinates; both in millimetres,
like every length of the page. An empty coordinate means the end of the model on that side.

Example:
    >>> from voxelmesh_web.forms import form_state, set_rule
    >>> set_rule({**form_state(), "set_type": "side"})
    {'side': 'e3_max'}

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from collections.abc import Mapping, Sequence
from typing import Any

XYZ = "xyz"
_SET_COMBINATIONS = ("union", "intersection", "difference")

# Each entry may name the only kind of set it selects, or need a model with several materials.
RULES: tuple[dict[str, str], ...] = (
    {"title": "Faces pointing along", "value": "normal", "only": "face"},
    {"title": "Side of the grid", "value": "side"},
    {"title": "Inside a box", "value": "box"},
    {"title": "Inside a sphere", "value": "sphere"},
    {"title": "One side of a plane", "value": "half_space"},
    {"title": "On CAD faces", "value": "cad_faces"},
    {"title": "Cells of a material", "value": "material", "needs": "material"},
    {"title": "Where materials meet", "value": "interface", "only": "node", "needs": "material"},
    {"title": "Edges or nodes of a set", "value": "from"},
    {"title": "Between two sets", "value": "between", "only": "edge"},
    {"title": "Union of sets", "value": "union"},
    {"title": "Intersection of sets", "value": "intersection"},
    {"title": "Difference of sets", "value": "difference"},
)


def form_state() -> dict[str, Any]:
    """Initial values of the fields of both forms."""
    return {
        "set_type": "normal",
        "set_type_items": [dict(item) for item in RULES],
        "rule_direction": "+e3",
        "rule_angle": "10",
        "rule_side": "e3_max",
        **{f"rule_{axis}{end}": "" for axis in XYZ for end in (0, 1)},
        **{f"rule_c{axis}": "" for axis in XYZ},
        "rule_radius": "",
        "rule_normal": "+x",
        "rule_faces": [],
        "rule_material": "",
        "rule_material_2": "",
        "rule_set": "",
        "rule_sets": [],
        "rule_first": "",
        "rule_second": "",
        "zone_kind": "plane",
        "zone_axis": "e1",
        "zone_at": "",
        **{f"zone_{axis}{end}": "" for axis in XYZ for end in (0, 1)},
        "zone_faces": [],
        "zone_h_min": "",
        "zone_d_min": "0",
        "zone_d_max": "",
        "model_box": [],  # [low x, y, z, high x, y, z] of the model, mm
        "grid_box": [],  # the same along the grid axes
        "face_items": [],  # the CAD faces to choose from
    }


def _number(text: Any, label: str) -> float:
    """A number typed into a field.

    Raises:
        ValueError: If it is empty or not a number.
    """
    try:
        return float(str(text).strip())
    except ValueError:
        raise ValueError(f"{label}: enter a number") from None


def _coordinate(text: Any, fallback: float | None, label: str) -> float:
    """A typed coordinate, or ``fallback`` for an empty field."""
    if str(text).strip() == "" and fallback is not None:
        return float(f"{fallback:.9g}")
    return _number(text, label)


def _box_end(box: Sequence[float], axis: int, end: int) -> float | None:
    """One side of ``[low..., high...]``; ``None`` without a model."""
    return box[end * len(box) // 2 + axis] if box else None


def _chosen(values: Any, what: str) -> list[Any]:
    """The entries of a multiple choice.

    Raises:
        ValueError: If nothing is chosen.
    """
    if not values:
        raise ValueError(f"choose {what}")
    return list(values)


def _one(value: Any, what: str) -> Any:
    if value is None or str(value).strip() == "":
        raise ValueError(f"choose {what}")
    return value


def set_rule(state: Mapping[str, Any]) -> dict[str, Any]:
    """The selection rule of the set form.

    Args:
        state: The fields of :func:`form_state`.

    Returns:
        The ``select`` mapping of a set, lengths in mm.

    Raises:
        ValueError: If a field the rule needs is missing or not a number.
    """
    kind = str(state["set_type"])
    box = state["model_box"]

    def point() -> list[float]:
        centre = [(box[a] + box[a + 3]) / 2 for a in range(3)] if box else [None] * 3
        return [
            _coordinate(state[f"rule_c{axis}"], centre[a], f"point {axis.upper()}")
            for a, axis in enumerate(XYZ)
        ]

    if kind == "normal":
        rule: dict[str, Any] = {"normal": state["rule_direction"]}
        angle = _number(state["rule_angle"], "angle")
        if angle != 10.0:
            rule["angle_deg"] = angle
        return rule
    if kind == "side":
        return {"side": state["rule_side"]}
    if kind == "box":
        low, high = (
            [
                _coordinate(
                    state[f"rule_{axis}{end}"],
                    _box_end(box, a, end),
                    f"{axis.upper()} {'from' if end == 0 else 'to'}",
                )
                for a, axis in enumerate(XYZ)
            ]
            for end in (0, 1)
        )
        return {"box": [low, high]}
    if kind == "sphere":
        radius = _number(state["rule_radius"], "radius")
        return {"sphere": {"center": point(), "radius": radius}}
    if kind == "half_space":
        normal = str(state["rule_normal"])
        direction = [0.0, 0.0, 0.0]
        direction[XYZ.index(normal[1])] = -1.0 if normal[0] == "-" else 1.0
        return {"half_space": {"point": point(), "normal": direction}}
    if kind == "cad_faces":
        return {"cad_faces": _chosen(state["rule_faces"], "one or more CAD faces")}
    if kind == "material":
        return {"material": _one(state["rule_material"], "a material")}
    if kind == "interface":
        first = _one(state["rule_material"], "a material")
        second = state["rule_material_2"]
        return {"interface": [first, second] if second else first}
    if kind == "from":
        return {"from": _one(state["rule_set"], "a set")}
    if kind == "between":
        return {
            "between": [
                _one(state["rule_first"], "the first face set"),
                _one(state["rule_second"], "the second face set"),
            ]
        }
    if kind in _SET_COMBINATIONS:
        return {kind: _chosen(state["rule_sets"], "one or more sets")}
    raise ValueError(f"unknown rule {kind!r}")


def refinement_zone(state: Mapping[str, Any]) -> dict[str, Any]:
    """The refinement zone of the form.

    Args:
        state: The fields of :func:`form_state` and ``dimension``.

    Returns:
        A zone of ``grid.refinement``, lengths in mm.

    Raises:
        ValueError: If a field the zone needs is missing or not a number.
    """
    kind = str(state["zone_kind"])
    near: Any
    if kind == "plane":
        near = {"axis": state["zone_axis"], "coordinate": _number(state["zone_at"], "position")}
    elif kind == "box":
        box = state["grid_box"]
        dimension = int(state["dimension"])
        near = [
            [
                _coordinate(
                    state[f"zone_{XYZ[a]}{end}"],
                    _box_end(box, a, end),
                    f"e{a + 1} {'from' if end == 0 else 'to'}",
                )
                for a in range(dimension)
            ]
            for end in (0, 1)
        ]
    else:
        near = _chosen(state["zone_faces"], "one or more CAD faces")
    return {
        "near": {kind: near},
        "h_min": _number(state["zone_h_min"], "smallest cell size"),
        "d_min": _number(state["zone_d_min"] or 0, "keep up to"),
        "d_max": _number(state["zone_d_max"] or 0, "normal from"),
    }


def allowed_rule(rule: str, kind: str) -> str:
    """``rule`` if it selects sets of ``kind`` (``face``, ``edge`` or ``node``), else ``side``."""
    only = next((item.get("only") for item in RULES if item["value"] == rule), None)
    return rule if only in (None, kind) else "side"
