r"""Module: voxelmesh_web.state

Description: UI state (flat, form friendly) <-> MeshJob mapping.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from collections.abc import Mapping
from typing import Any

from voxelmesh import api

AXES = ("e1", "e2", "e3")


def default_state() -> dict[str, Any]:
    """Initial values of every job-related UI state key. Numbers are form strings."""
    return {
        "source": "file",
        "model_dim": 0,
        "file_path": "",
        "units": "mm",
        "dimension": 3,
        "cad_face": "",
        "chord_tolerance": "",
        "slice_enabled": False,
        "slice_point": "0, 0, 0",
        "slice_normal": "0, 0, 1",
        "implicit_f": "x**2/0.04 + y**2/0.01 - 1",
        "implicit_window": "-0.25, 0.25, -0.15, 0.15",
        "normal": "0, 0, 1",
        "direction": "1, 0, 0",
        "h": "",
        "n": "40",
        "auto_snap": True,
        "bp_e1": "",
        "bp_e2": "",
        "bp_e3": "",
        "segments": [],
        "refinement": [],
        "threshold": 0.5,
        "samples": 4,
        "pinch": "fill",
        "min_component": 0,
        "leaky": "error",
        "layout": "structured",
        "ghost_layers": 0,
        "auto_patches": False,
        "sets": [],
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
    source: dict[str, Any] = {"dimension": dimension, "units": state["units"]}
    if state["source"] == "implicit":
        source["implicit"] = {
            "f": state["implicit_f"],
            "window": parse_numbers(state["implicit_window"], 4, "window"),
        }
    else:
        source["path"] = _optional(state["file_path"])
        if _optional(state["chord_tolerance"]):
            source["chord_tolerance"] = float(state["chord_tolerance"])
        if dimension == 2 and _optional(state["cad_face"]):
            source["cad_face"] = int(state["cad_face"])
        if dimension == 2 and state["slice_enabled"]:
            source["slice"] = {
                "point": parse_numbers(state["slice_point"], 3, "slice point"),
                "normal": parse_numbers(state["slice_normal"], 3, "slice normal"),
            }
    names = AXES[:dimension]
    breakpoints = {a: parse_numbers(state[f"bp_{a}"], label=f"partitions {a}") for a in names}
    axes: dict[str, Any] = {}
    for item in state["segments"]:
        axis = item["axis"]
        if axis in names:
            spec = _compact({k: v for k, v in item.items() if k != "axis"})
            if "n" in spec:
                spec["n"] = int(spec["n"])
            if spec.get("type") != "size_function" and "h" in spec:
                spec["h"] = float(spec["h"])
            axes.setdefault(axis, {"segments": []})["segments"].append(spec)
    grid = _compact(
        {
            "h": state["h"],
            "n": None if _optional(state["h"]) else _optional(state["n"]),
            "auto_snap": bool(state["auto_snap"]),
            "breakpoints": {a: v for a, v in breakpoints.items() if v},
            "axes": axes,
            "refinement": [_compact(z) for z in state["refinement"]],
        }
    )
    if "n" in grid:
        grid["n"] = int(grid["n"])
    return api.job_from_dict(
        {
            "input": source,
            "frame": {
                "normal": parse_numbers(state["normal"], 3, "normal"),
                "direction": parse_numbers(state["direction"], 3, "direction"),
            },
            "grid": grid,
            "voxelize": {
                "threshold": float(state["threshold"]),
                "samples_per_axis": int(state["samples"]),
                "pinch": state["pinch"],
                "min_component_cells": int(state["min_component"] or 0),
                "leaky": state["leaky"],
            },
            "sets": [
                {"name": s["name"], "kind": s["kind"], "select": s["select"]} for s in state["sets"]
            ],
            "output": {
                "layout": state["layout"],
                "ghost_layers": int(state["ghost_layers"] or 0),
                "auto_patches": bool(state["auto_patches"]),
            },
        }
    )


def _join(values: Any) -> str:
    return ", ".join(f"{v:g}" for v in values)


def state_from_job(job: api.MeshJob) -> dict[str, Any]:
    """UI state that reproduces a job."""
    state = default_state()
    data = api.job_to_dict(job)
    source, grid, voxel = data["input"], data["grid"], data["voxelize"]
    state.update(
        dimension=source["dimension"],
        units=source["units"],
        file_path=source["path"] or "",
        cad_face="" if source["cad_face"] is None else str(source["cad_face"]),
        chord_tolerance="" if source["chord_tolerance"] is None else source["chord_tolerance"],
        normal=_join(data["frame"]["normal"]),
        direction=_join(data["frame"]["direction"]),
        h="" if grid["h"] is None else grid["h"],
        n="" if grid["n"] is None else str(grid["n"]),
        auto_snap=grid["auto_snap"],
        threshold=voxel["threshold"],
        samples=voxel["samples_per_axis"],
        pinch=voxel["pinch"],
        min_component=voxel["min_component_cells"],
        leaky=voxel["leaky"],
        layout=data["output"]["layout"],
        ghost_layers=data["output"]["ghost_layers"],
        auto_patches=data["output"]["auto_patches"],
        refinement=grid["refinement"],
        sets=[{**s, "count": 0} for s in data["sets"]],
    )
    state["model_dim"] = 3 if source["dimension"] == 3 or source["slice"] else 2
    if source["implicit"]:
        state.update(
            source="implicit",
            implicit_f=source["implicit"]["f"],
            implicit_window=_join(source["implicit"]["window"]),
        )
    if source["slice"]:
        state.update(
            slice_enabled=True,
            slice_point=_join(source["slice"]["point"]),
            slice_normal=_join(source["slice"]["normal"]),
        )
    for axis, values in grid["breakpoints"].items():
        state[f"bp_{axis}"] = _join(values)
    state["segments"] = [
        {"axis": axis, **_compact(segment)}
        for axis, spec in grid["axes"].items()
        for segment in spec["segments"]
    ]
    return state
