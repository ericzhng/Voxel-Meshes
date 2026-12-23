r"""Module: voxelmesh_web.state

Description: UI state (flat, form friendly) <-> MeshJob mapping.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import ast
import math
from collections.abc import Mapping
from decimal import Decimal
from typing import Any

import numpy as np
from numpy.typing import NDArray

from voxelmesh import api
from voxelmesh.units import unit_scale

AXES = ("e1", "e2", "e3")


def default_state() -> dict[str, Any]:
    """Initial values of every job-related UI state key. Numbers are form strings."""
    return {
        "source": "file",
        "model_dim": 0,
        "file_path": "",
        "dimension": 3,
        "cad_face": "",
        "chord_tolerance": "",
        "scale_x": "1",
        "scale_y": "1",
        "scale_z": "1",
        "slice_enabled": False,
        "slice_point": "0, 0, 0",
        "slice_normal": "0, 0, 1",
        "slice_axis": "z",
        "slice_pos": 50,
        "slice_info": "",
        "formula_shape": "ellipse",
        "formula_units": "mm",
        "length_units": "mm",
        "set_units": "mm",
        "fc_x": "0",
        "fc_y": "0",
        "fp_rot": "0",
        "fp_r": "100",
        "fp_ri": "50",
        "fp_a": "200",
        "fp_b": "100",
        "fp_w": "400",
        "fp_h": "200",
        "fp_c": "40",
        "fp_l": "400",
        "implicit_f": "x**2/200**2 + y**2/100**2 - 1",
        "fw_x0": "-250",
        "fw_x1": "250",
        "fw_y0": "-150",
        "fw_y1": "150",
        "ref_plane": "xy",
        "ref_tilt_axis": "x",
        "ref_tilt": "0",
        "ref_line": "x",
        "ref_spin": "0",
        "h": "",
        "n": "40",
        "auto_snap": True,
        "spacing": "fitted",  # or "exact": equal cells, the grid reaching past the model
        "multiple_of": "",  # exact spacing: round cell counts up to a multiple
        "bp_e1": "",
        "bp_e2": "",
        "bp_e3": "",
        "segments": [],
        "refinement": [],
        "threshold": 0.5,
        "samples": 4,
        "pinch": "fill",
        "min_component": 0,
        "layout": "structured",
        "ghost_layers": 0,
        "auto_patches": False,
        "compress": False,  # gzip in the CGNS file
        "distances": False,  # to the true surface, in a compact file
        "sets": [],
        "materials": [],  # as in the job; empty = one material per body
    }


def mesh_dimension(source: str, model_dim: int, slice_enabled: bool) -> int:
    """Dimension of the mesh to build.

    Args:
        source: ``"file"`` or ``"implicit"``.
        model_dim: Detected dimension of the uploaded model, 0 if there is none yet.
        slice_enabled: Whether a 3D model is cut by a plane.

    Returns:
        2 for a formula, a flat model or a plane cut of a 3D model, otherwise 3.
    """
    if source == "implicit" or model_dim == 2 or (model_dim == 3 and slice_enabled):
        return 2
    return 3


WINDOW_KEYS = ("fw_x0", "fw_x1", "fw_y0", "fw_y1")
# Every state key that defines the formula region.
FORMULA_KEYS = (
    "formula_shape",
    "fc_x",
    "fc_y",
    "fp_rot",
    "fp_r",
    "fp_ri",
    "fp_a",
    "fp_b",
    "fp_w",
    "fp_h",
    "fp_c",
    "fp_l",
    "implicit_f",
    *WINDOW_KEYS,
)
FORMULA_SHAPES = (
    ("Ellipse", "ellipse"),
    ("Circle", "circle"),
    ("Rectangle", "rectangle"),
    ("Rounded rectangle", "rounded"),
    ("Ring (annulus)", "ring"),
    ("Slot (stadium)", "slot"),
    ("Custom formula", "custom"),
)


def _positive(state: Mapping[str, Any], key: str, label: str) -> float:
    (value,) = parse_numbers(state[key], 1, label)
    if not value > 0:
        raise ValueError(f"{label} must be greater than zero")
    return value


# Base planes of the reference: (first in-plane axis u, second v, normal n = u x v), by name.
_REFERENCE_PLANES = {"xy": ("x", "y", "z"), "yz": ("y", "z", "x"), "zx": ("z", "x", "y")}
# Settings of the reference plane, reset together by the Default button.
REFERENCE_KEYS = ("ref_plane", "ref_tilt_axis", "ref_tilt", "ref_line", "ref_spin")

# Select items for the axes a reference plane can be tilted about (those lying in it).
REFERENCE_TILT_ITEMS = {
    plane: [{"title": f"{k} axis", "value": k} for k in axes[:2]]
    for plane, axes in _REFERENCE_PLANES.items()
}
# Select items for the axis the meshing direction starts along: the plane's axis 1 or 2.
REFERENCE_LINE_ITEMS = {
    plane: [{"title": f"{n} ({k} axis)", "value": k} for n, k in enumerate(axes[:2], 1)]
    for plane, axes in _REFERENCE_PLANES.items()
}
_UNIT = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}


def base_reference(state: Mapping[str, Any]) -> tuple[list[float], list[float]]:
    """Normal and first axis of the reference plane before any tilt or spin.

    The view of a 2D mesh draws its coordinate guides (axes gizmo, measuring grid, bounding box)
    in this frame, so they stay put while the reference moves.

    Args:
        state: Mapping with ``ref_plane``.

    Returns:
        ``(normal, direction)``: unit vectors, as 3-lists.
    """
    plane = state["ref_plane"]
    first = plane[:1]
    return reference_frame(
        {
            "ref_plane": plane,
            "ref_tilt_axis": first,
            "ref_line": first,
            "ref_tilt": "0",
            "ref_spin": "0",
        }
    )


def fit_reference(plane: str, tilt_axis: str, line: str) -> dict[str, str]:
    """Reference keys for ``plane`` that keep the tilt axis and line start if they fit in it."""
    inside = _REFERENCE_PLANES[plane][:2]
    return {
        "ref_plane": plane,
        "ref_tilt_axis": tilt_axis if tilt_axis in inside else inside[0],
        "ref_line": line if line in inside else inside[0],
    }


def _turn(vector: NDArray[np.float64], axis: NDArray[np.float64], degrees: float) -> Any:
    """``vector`` turned counter-clockwise about the unit ``axis`` (Rodrigues)."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return vector * c + np.cross(axis, vector) * s + axis * (axis @ vector) * (1.0 - c)


def reference_frame(
    state: Mapping[str, Any], tilted: bool = True
) -> tuple[list[float], list[float]]:
    """Normal and direction ``e1`` of the reference line (2D) or plane (3D).

    The reference starts as one of the global planes (xy, yz or zx). It is tilted out of that
    plane by turning it about one of its own axes, then ``e1`` is spun about the new normal.
    The meshing direction ``e1`` is a line in that plane. It starts along one of the plane's
    own axes (tilted with it) and is then spun by an angle from there about the normal. The
    model itself is never turned.

    Args:
        state: Mapping with ``ref_plane``, ``ref_tilt_axis`` and ``ref_line`` (axes lying in the
            plane), ``ref_tilt`` and ``ref_spin`` (deg, counter-clockwise by the right-hand rule).
        tilted: Whether to apply the tilt; a 2D reference stays in its plane and only spins.

    Returns:
        ``(normal, direction)``: unit vectors, as 3-lists.

    Raises:
        ValueError: For an unknown plane, a tilt axis not in the plane, or an unparsable angle.
    """
    _, _, normal, direction = _reference_vectors(state, tilted)
    return normal, direction


def reference_guides(
    state: Mapping[str, Any], tilted: bool = True
) -> tuple[list[float] | None, list[float]]:
    """The two axes that define the reference, for drawing them.

    Args:
        state: As for :func:`reference_frame`.
        tilted: As for :func:`reference_frame`.

    Returns:
        ``(tilt_axis, start)``: the global axis the plane is tilted about (``None`` without a
        tilt) and the axis the meshing direction starts along, already tilted with the plane.
        Unit vectors, as 3-lists.

    Raises:
        ValueError: As :func:`reference_frame`.
    """
    axis, start, _, _ = _reference_vectors(state, tilted)
    return (list(map(float, axis)) if tilted else None), [float(x) + 0.0 for x in start]


def _reference_vectors(
    state: Mapping[str, Any], tilted: bool
) -> tuple[NDArray[np.float64], NDArray[np.float64], list[float], list[float]]:
    """Tilt axis, tilted start axis, normal and direction of the reference (see above)."""
    plane = state["ref_plane"]
    if plane not in _REFERENCE_PLANES:
        raise ValueError("choose the plane of the reference")
    in_plane = _REFERENCE_PLANES[plane][:2]
    first, third = np.array(_UNIT[in_plane[0]]), np.array(_UNIT[_REFERENCE_PLANES[plane][2]])
    line = state["ref_line"]
    if line not in in_plane:
        raise ValueError(f"the direction starts along an axis in the {plane} plane")
    (spin,) = parse_numbers(state["ref_spin"], 1, "angle")
    tilt = 0.0
    axis = first
    if tilted:
        (tilt,) = parse_numbers(state["ref_tilt"], 1, "tilt")
        name = state["ref_tilt_axis"]
        if name not in in_plane:
            raise ValueError(f"tilt about an axis in the {plane} plane")
        axis = np.array(_UNIT[name])
    normal = _turn(third, axis, tilt)
    start = _turn(np.array(_UNIT[line]), axis, tilt)
    direction = _turn(start, normal, spin)
    for v in (normal, direction, start):
        v[np.abs(v) < 1e-15] = 0.0
    return (
        axis,
        start,
        [float(x) + 0.0 for x in normal],
        [float(x) + 0.0 for x in direction],
    )


def _frame_xy(state: Mapping[str, Any]) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """The xy parts of ``e1`` and ``e2`` of the reference, or None if they do not turn the shape.

    None for no turn, or when the reference is not perpendicular to z (the formula lives in the
    xy plane).
    """
    normal, direction = reference_frame(state, tilted=False)
    axes = api.Frame.from_line(direction, normal).axes
    if abs(axes[2][2]) < 1.0 - 1e-9 or np.allclose(axes[:2, :2], np.eye(2), atol=1e-12):
        return None
    return (float(axes[0][0]), float(axes[0][1])), (float(axes[1][0]), float(axes[1][1]))


def formula_region(state: Mapping[str, Any], in_frame: bool = False) -> tuple[str, list[float]]:
    """Expression ``f(x, y)`` and drawing window of the formula inputs.

    The region is where ``f <= 0``. A shape preset gives an exact distance-like function and a
    window that fits it with a margin; ``custom`` uses the typed formula and window.

    The core reads ``x, y`` as coordinates of the frame, so they would turn with the reference
    angle. A preset shape is kept fixed in the global xy plane instead: with ``in_frame`` the
    reference is folded into the expression and the window, so the angle only turns the grid.
    A custom formula stays in the frame. The shape's own rotation turns it about its centre.

    Args:
        state: Mapping with the formula keys of :func:`default_state`, and the reference keys
            (``ref_plane``, ``ref_spin``) if ``in_frame``.
        in_frame: Whether to give ``f`` and the window in the coordinates of the frame, as the
            core reads them; otherwise they are global, which reads best on screen.

    Returns:
        The expression in ``x, y`` (mm) and ``[xmin, xmax, ymin, ymax]`` (mm).

    Raises:
        ValueError: For unparsable or inconsistent numbers.
    """
    shape = state["formula_shape"]
    if shape == "custom":
        window = parse_numbers(" ".join(str(state[k]) for k in WINDOW_KEYS), 4, "drawing area")
        if not (window[0] < window[1] and window[2] < window[3]):
            raise ValueError("drawing area: each 'from' must be smaller than its 'to'")
        return str(state["implicit_f"]), window
    (cx,) = parse_numbers(state["fc_x"], 1, "centre x")
    (cy,) = parse_numbers(state["fc_y"], 1, "centre y")
    (rot,) = parse_numbers(state["fp_rot"], 1, "rotation")
    turn = _frame_xy(state) if in_frame else None
    if turn is None:
        gx, gy = "x", "y"
    else:  # global coordinates of a point given by its frame coordinates x, y
        (e1x, e1y), (e2x, e2y) = turn
        gx, gy = f"({e1x:.12g}*x + {e2x:.12g}*y)", f"({e1y:.12g}*x + {e2y:.12g}*y)"
    dx, dy = f"({gx} - {cx:.9g})", f"({gy} - {cy:.9g})"
    if rot % 360.0 == 0.0:
        x, y = dx, dy
    else:
        # Coordinates in the frame of the shape, turned by ``rot`` degrees about its centre.
        c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))
        x = f"({c:.12g}*{dx} + {s:.12g}*{dy})"
        y = f"({-s:.12g}*{dx} + {c:.12g}*{dy})"
    pos = {
        k: _positive(state, f"fp_{k}", label) for k, label in _LABELS.items() if shape in _USES[k]
    }
    half: tuple[float, float]
    match shape:
        case "circle":
            r = pos["r"]
            f, half = f"sqrt({x}**2 + {y}**2) - {r:.9g}", (r, r)
        case "ellipse":
            a, b = pos["a"], pos["b"]
            f, half = f"({x}/{a:.9g})**2 + ({y}/{b:.9g})**2 - 1", (a, b)
        case "rectangle":
            w, h = pos["w"], pos["h"]
            f, half = f"max(abs({x}) - {w / 2:.9g}, abs({y}) - {h / 2:.9g})", (w / 2, h / 2)
        case "rounded":
            w, h, c = pos["w"], pos["h"], pos["c"]
            if 2 * c > min(w, h):
                raise ValueError("corner radius must not exceed half the smaller side")
            f = (
                f"sqrt(max(abs({x}) - {w / 2 - c:.9g}, 0)**2 "
                f"+ max(abs({y}) - {h / 2 - c:.9g}, 0)**2) - {c:.9g}"
            )
            half = (w / 2, h / 2)
        case "ring":
            r, ri = pos["r"], pos["ri"]
            if ri >= r:
                raise ValueError("the inner radius must be smaller than the outer radius")
            d = f"sqrt({x}**2 + {y}**2)"
            f, half = f"max({d} - {r:.9g}, {ri:.9g} - {d})", (r, r)
        case "slot":
            length, w = pos["l"], pos["w"]
            if w > length:
                raise ValueError("the slot width must not exceed its length")
            f = f"sqrt(max(abs({x}) - {(length - w) / 2:.9g}, 0)**2 + {y}**2) - {w / 2:.9g}"
            half = (length / 2, w / 2)
        case _:
            raise ValueError(f"unknown shape {shape!r}")
    margin = 0.1 * max(half)
    c, s = abs(math.cos(math.radians(rot))), abs(math.sin(math.radians(rot)))
    hx, hy = half[0] * c + half[1] * s, half[0] * s + half[1] * c
    box = [cx - hx - margin, cx + hx + margin, cy - hy - margin, cy + hy + margin]
    if turn is not None:  # bounding box, in the frame, of the window around the shape
        corners = np.array([[X, Y] for X in box[:2] for Y in box[2:]])
        local = corners @ np.array(turn).T
        box = [float(local[:, 0].min()), float(local[:, 0].max())]
        box += [float(local[:, 1].min()), float(local[:, 1].max())]
    return f, box


_LABELS = {
    "r": "radius",
    "ri": "inner radius",
    "a": "semi-axis a",
    "b": "semi-axis b",
    "w": "width",
    "h": "height",
    "c": "corner radius",
    "l": "length",
}
_USES = {
    "r": ("circle", "ring"),
    "ri": ("ring",),
    "a": ("ellipse",),
    "b": ("ellipse",),
    "w": ("rectangle", "rounded", "slot"),
    "h": ("rectangle", "rounded"),
    "c": ("rounded",),
    "l": ("slot",),
}


def rescale_variables(text: str, factor: float) -> str:
    """Rewrite an expression of ``x, y`` so that it takes the variables times ``factor``.

    ``f(x, y)`` becomes ``f(x * factor, y * factor)``, which converts a formula between length
    units. A factor of 1 returns the text unchanged.

    Raises:
        ValueError: If the text is not an expression.
    """
    if factor == 1.0:
        return text

    class Scale(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            if node.id in ("x", "y"):
                return ast.BinOp(node, ast.Mult(), ast.Constant(factor))
            return node

    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"f(x, y): {exc.msg}") from None
    return ast.unparse(ast.fix_missing_locations(Scale().visit(tree)))


def parse_numbers(text: Any, count: int | None = None, label: str = "value") -> list[float]:
    """Parse ``"1, 2e-3 3"`` into floats.

    Raises:
        ValueError: If an item is not a number or the count differs.
    """
    try:
        values = [float(x) for x in str(text).replace(",", " ").split()]
    except ValueError:
        raise ValueError(f"{label}: expected numbers, got {text!r}") from None
    if count is not None and len(values) != count:
        raise ValueError(f"{label}: expected {count} numbers, got {text!r}")
    return values


def to_metres(value: Any) -> float:
    """Millimetres, as typed or stored, to metres without binary rounding noise."""
    return float(Decimal(str(value).strip()).scaleb(-3))


def to_mm(value: float) -> str:
    """Metres to millimetres as short text, e.g. ``0.0101`` -> ``"10.1"``."""
    return format(Decimal(repr(float(value))).scaleb(3), "f")


def _lengths_to_metres(text: Any, count: int | None, label: str) -> list[float]:
    return [to_metres(v) for v in parse_numbers(text, count, label)]


_SEGMENT_LENGTHS = ("start", "end", "h_max", "h_ref")


def _segment_lengths(spec: dict[str, Any], convert: Any) -> dict[str, Any]:
    """Copy of a segment with its length entries converted (``h`` is a length unless a formula)."""
    out = dict(spec)
    keys = _SEGMENT_LENGTHS if out.get("type") == "size_function" else ("h", *_SEGMENT_LENGTHS)
    for key in keys:
        if key in out and _optional(out[key]) is not None:
            out[key] = convert(out[key])
    if out.get("between"):
        out["between"] = [convert(v) for v in out["between"]]
    return out


def _zone_lengths(zone: dict[str, Any], convert: Any) -> dict[str, Any]:
    """Copy of a refinement zone with all its lengths converted."""
    out = dict(zone)
    for key in ("h_min", "d_min", "d_max"):
        if key in out and _optional(out[key]) is not None:
            out[key] = convert(out[key])
    near = dict(out["near"])
    if "box" in near:
        near["box"] = [[convert(v) for v in row] for row in near["box"]]
    if "plane" in near:
        near["plane"] = {**near["plane"], "coordinate": convert(near["plane"]["coordinate"])}
    out["near"] = near
    return out


_SET_COMBINERS = ("union", "intersection", "difference", "between", "from")


def select_lengths(select: Mapping[str, Any], convert: Any) -> dict[str, Any]:
    """Copy of a set rule with the lengths of its selectors converted.

    Boxes, spheres, half spaces and point lists carry lengths; directions, angles, ids and set
    names do not. Rules nested in ``union``, ``between`` and the like are converted too.
    """

    def point(p: Any) -> list[Any]:
        return [convert(v) for v in p]

    out: dict[str, Any] = {}
    for key, value in select.items():
        if key == "box":
            out[key] = [point(row) for row in value]
        elif key == "sphere":
            out[key] = {
                **value,
                "center": point(value["center"]),
                "radius": convert(value["radius"]),
            }
        elif key == "half_space":
            out[key] = {**value, "point": point(value["point"])}
        elif key == "points":
            out[key] = [point(p) for p in value]
        elif key in _SET_COMBINERS:
            items = value if isinstance(value, list) else [value]
            converted = [select_lengths(v, convert) if isinstance(v, dict) else v for v in items]
            out[key] = converted if isinstance(value, list) else converted[0]
        else:
            out[key] = value
    return out


def sets_to_mm(sets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Set rules of the UI state converted from metres to millimetres."""
    return [
        {**s, "select": select_lengths(s["select"], lambda v: float(to_mm(float(v))))} for s in sets
    ]


def segments_to_mm(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Segments of the UI state converted from metres to millimetres."""
    return [_segment_lengths(s, lambda v: to_mm(float(v))) for s in segments]


def refinement_to_mm(zones: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Refinement zones converted from metres to millimetres."""
    return [_zone_lengths(z, lambda v: float(to_mm(float(v)))) for z in zones]


def _scale_factor(text: Any, axis: str) -> float:
    """One model scale factor from its form text.

    Raises:
        ValueError: If it is not a positive number.
    """
    try:
        value = float(str(text).strip())
    except ValueError:
        raise ValueError(f"scale {axis.upper()} must be a number, got {str(text)!r}") from None
    if not value > 0 or value == float("inf"):
        raise ValueError(f"scale {axis.upper()} must be a positive number")
    return value


def _optional(value: Any) -> Any:
    return None if value is None or str(value).strip() == "" else value


def _compact(data: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in data.items() if _optional(v) is not None}


def job_from_state(state: Mapping[str, Any]) -> api.MeshJob:
    """Build a validated job from the UI state.

    Args:
        state: Mapping with the keys of :func:`default_state`.

    Returns:
        The job.

    Raises:
        ValueError: For unparsable or invalid fields.
    """
    dimension = int(state["dimension"])
    source: dict[str, Any] = {"dimension": dimension, "units": "mm"}
    if state["source"] == "implicit":
        f, window = formula_region(state, in_frame=True)
        source["implicit"] = {
            "f": f,
            "window": window,
            "units": "mm",
        }
    else:
        source["path"] = _optional(state["file_path"])
        factors = [_scale_factor(state[f"scale_{axis}"], axis) for axis in "xyz"]
        if factors != [1.0, 1.0, 1.0]:
            source["scale"] = factors
        if _optional(state["chord_tolerance"]):
            source["chord_tolerance"] = to_metres(state["chord_tolerance"])
        if dimension == 2 and _optional(state["cad_face"]) not in (None, "all"):
            source["cad_face"] = int(state["cad_face"])
        if dimension == 2 and state["slice_enabled"]:
            source["slice"] = {
                "point": _lengths_to_metres(state["slice_point"], 3, "slice point"),
                "normal": parse_numbers(state["slice_normal"], 3, "slice normal"),
            }
    names = AXES[:dimension]
    normal, direction = reference_frame(state, tilted=dimension == 3)
    breakpoints = {a: _lengths_to_metres(state[f"bp_{a}"], None, f"fixed lines {a}") for a in names}
    axes: dict[str, Any] = {}
    for item in state["segments"]:
        axis = item["axis"]
        if axis in names:
            spec = _compact({k: v for k, v in item.items() if k != "axis"})
            if "n" in spec:
                spec["n"] = int(spec["n"])
            spec = _segment_lengths(spec, to_metres)
            axes.setdefault(axis, {"segments": []})["segments"].append(spec)
    grid = _compact(
        {
            "h": None if _optional(state["h"]) is None else to_metres(state["h"]),
            "n": None if _optional(state["h"]) else _optional(state["n"]),
            "auto_snap": bool(state["auto_snap"]),
            "spacing": state["spacing"],
            "multiple_of": int(state["multiple_of"])
            if state["spacing"] == "exact" and _optional(state["multiple_of"])
            else None,
            "breakpoints": {a: v for a, v in breakpoints.items() if v},
            "axes": axes,
            "refinement": [_zone_lengths(_compact(z), to_metres) for z in state["refinement"]],
        }
    )
    if "n" in grid:
        grid["n"] = int(grid["n"])
    return api.job_from_dict(
        {
            "input": source,
            "frame": {
                "normal": normal,
                "direction": direction,
            },
            "grid": grid,
            "voxelize": {
                "threshold": float(state["threshold"]),
                "samples_per_axis": int(state["samples"]),
                "pinch": state["pinch"],
                "min_component_cells": int(state["min_component"] or 0),
            },
            "materials": [dict(m) for m in state["materials"]],
            "sets": [
                {
                    "name": s["name"],
                    "kind": s["kind"],
                    "select": select_lengths(s["select"], to_metres),
                }
                for s in state["sets"]
            ],
            "output": {
                "layout": state["layout"],
                "ghost_layers": int(state["ghost_layers"] or 0),
                "auto_patches": bool(state["auto_patches"]),
                "compression": "gzip" if state["compress"] else "none",
                "distances": bool(state["distances"]),
            },
        }
    )


def _join(values: Any) -> str:
    return ", ".join(f"{v:g}" for v in values)


def _reference_of(frame: Mapping[str, Any]) -> dict[str, str]:
    """Reference keys of the nearest plane, tilt and spin that give a job's frame.

    A tilt about one in-plane axis and a spin reach only some orientations; any other frame is
    mapped to the closest of those.
    """
    normal = np.asarray(frame["normal"], dtype=np.float64)
    direction = np.asarray(frame["direction"], dtype=np.float64)
    plane = ("yz", "zx", "xy")[int(np.argmax(np.abs(normal)))]
    names = _REFERENCE_PLANES[plane]
    u, v, n = (np.array(_UNIT[k]) for k in names)
    # Turning n about u gives n cos - v sin; about v gives n cos + u sin.
    use_u = abs(normal @ u) <= abs(normal @ v)
    axis = u if use_u else v
    angle = math.atan2(-(normal @ v), normal @ n) if use_u else math.atan2(normal @ u, normal @ n)
    tilt = math.degrees(angle)
    base = _turn(u, axis, tilt)
    spin = math.degrees(math.atan2(direction @ np.cross(normal, base), direction @ base))
    return {
        "ref_plane": plane,
        "ref_tilt_axis": names[0 if use_u else 1],
        "ref_line": names[0],
        "ref_tilt": f"{tilt + 0.0:.9g}",
        "ref_spin": f"{spin + 0.0:.9g}",
    }


def state_from_job(job: api.MeshJob) -> dict[str, Any]:
    """UI state that reproduces a job."""
    state = default_state()
    data = api.job_to_dict(job)
    source, grid, voxel = data["input"], data["grid"], data["voxelize"]
    state.update(
        dimension=source["dimension"],
        file_path=source["path"] or "",
        cad_face=str(source["cad_face"])
        if source["cad_face"] is not None
        else ("all" if source["dimension"] == 2 else ""),
        chord_tolerance=""
        if source["chord_tolerance"] is None
        else to_mm(source["chord_tolerance"]),
        scale_x=f"{source['scale'][0]:g}",
        scale_y=f"{source['scale'][1]:g}",
        scale_z=f"{source['scale'][2]:g}",
        **_reference_of(data["frame"]),
        h="" if grid["h"] is None else to_mm(grid["h"]),
        n="" if grid["n"] is None else str(grid["n"]),
        auto_snap=grid["auto_snap"],
        spacing=grid["spacing"],
        multiple_of="" if grid["multiple_of"] is None else str(grid["multiple_of"]),
        threshold=voxel["threshold"],
        samples=voxel["samples_per_axis"],
        pinch=voxel["pinch"],
        min_component=voxel["min_component_cells"],
        layout=data["output"]["layout"],
        ghost_layers=data["output"]["ghost_layers"],
        auto_patches=data["output"]["auto_patches"],
        distances=data["output"]["distances"],
        compress=data["output"]["compression"] == "gzip",
        refinement=refinement_to_mm(grid["refinement"]),
        sets=[{**s, "count": 0} for s in sets_to_mm(data["sets"])],
        materials=data["materials"],
    )
    state["model_dim"] = 3 if source["dimension"] == 3 or source["slice"] else 2
    if source["implicit"]:
        implicit = source["implicit"]
        scale = unit_scale(implicit["units"])
        window = (repr(float(v * scale / 1e-3)) for v in implicit["window"])
        state.update(
            source="implicit",
            formula_shape="custom",
            implicit_f=rescale_variables(implicit["f"], 1e-3 / scale),
            **dict(zip(WINDOW_KEYS, window, strict=True)),
        )
    if source["slice"]:
        state.update(
            slice_enabled=True,
            slice_point=", ".join(to_mm(v) for v in source["slice"]["point"]),
            slice_normal=_join(source["slice"]["normal"]),
        )
    for axis, values in grid["breakpoints"].items():
        state[f"bp_{axis}"] = ", ".join(to_mm(v) for v in values)
    state["segments"] = [
        {"axis": axis, **_segment_lengths(_compact(segment), lambda v: to_mm(float(v)))}
        for axis, spec in grid["axes"].items()
        for segment in spec["segments"]
    ]
    return state
