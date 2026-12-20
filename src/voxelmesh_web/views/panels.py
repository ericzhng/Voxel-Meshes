r"""Module: voxelmesh_web.views.panels

Description: Model tree and the property form of the selected node.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from trame.widgets import html
from trame.widgets import vuetify3 as v3

_DENSE: dict[str, Any] = {"density": "compact", "hide_details": True, "classes": "mb-2"}


def _field(key: str, label: str, **extra: Any) -> None:
    v3.VTextField(v_model=(key,), label=label, **_DENSE, **extra)


def _select(key: str, label: str, items: list[Any], **extra: Any) -> None:
    v3.VSelect(v_model=(key,), label=label, items=(f"{key}_items", items), **_DENSE, **extra)


def _button(label: str, click: Any, **extra: Any) -> None:
    v3.VBtn(label, click=click, size="small", classes="mr-2 mb-2", **extra)


def _pick(label: str, mode: str) -> None:
    _button(
        label,
        f"pick_mode = pick_mode === '{mode}' ? '' : '{mode}'",
        color=(f"pick_mode === '{mode}' ? 'primary' : undefined",),
    )


def _import_panel(actions: dict[str, Callable[..., Any]]) -> None:
    _select("source", "source", ["file", "implicit"])
    _select("dimension", "dimension", [2, 3])
    with html.Div(v_if="source === 'file'"):
        v3.VFileInput(v_model=("upload", None), label="upload a model", **_DENSE)
        _field("file_path", "file path")
        _select("units", "units (STL, OBJ, BREP)", ["mm", "m", "cm", "um", "inch", "ft"])
        _field("chord_tolerance", "CAD chord tolerance (m)")
        _select("leaky", "surfaces with holes", ["error", "winding"], v_if="dimension == 3")
        with html.Div(v_if="dimension == 2"):
            _field("cad_face", "planar CAD face id")
            v3.VCheckbox(v_model=("slice_enabled",), label="slice a 3D body", **_DENSE)
            with html.Div(v_if="slice_enabled"):
                _field("slice_point", "slice point (m)")
                _field("slice_normal", "slice normal")
    with html.Div(v_if="source === 'implicit'"):
        _field("implicit_f", "f(x, y) <= 0")
        _field("implicit_window", "window: xmin, xmax, ymin, ymax (m)")
    _button("Load", actions["load"], color="primary")
    html.Div("{{ model_info }}", classes="text-body-2")
    v3.VChip(
        "{{ watertight }}",
        v_if="watertight",
        size="small",
        color=("watertight === 'not watertight' ? 'red' : 'green'",),
    )


def _frame_panel(actions: dict[str, Callable[..., Any]]) -> None:
    for name in ("XY", "YZ", "ZX"):
        _button(name, (actions["preset"], f"['{name}']"), v_if="dimension == 3")
    _field("normal", "normal e3 (global)")
    _field("direction", "direction e1 (global)")
    _pick("Pick planar face", "normal")
    _pick("Pick edge", "direction")


def _grid_panel(actions: dict[str, Callable[..., Any]]) -> None:
    _field("h", "global cell size h (m)")
    _field("n", "or cells along the longest axis")
    v3.VCheckbox(v_model=("auto_snap",), label="auto-snap to CAD faces", **_DENSE)
    for axis in ("e1", "e2", "e3"):
        _field(f"bp_{axis}", f"partitions on {axis} (local m)", v_if=f"dimension >= {axis[1]}")
    _pick("Snap partition to face", "partition")
    html.Div("{{ estimate }}", classes="text-body-2")
    html.Div(v_html=("plot_svg",))


def _segment_panel(actions: dict[str, Callable[..., Any]]) -> None:
    html.Div("Segments are applied in order along each axis.", classes="text-body-2 mb-2")
    _select("seg_axis", "axis", ["e1", "e2", "e3"])
    _select("seg_type", "type", ["uniform", "end_spacing", "size_function"])
    _field("seg_n", "cells n")
    _field("seg_h", "cell size h (m)", v_if="seg_type === 'uniform'")
    _field("seg_start", "first size (m)", v_if="seg_type === 'end_spacing'")
    _field("seg_end", "last size (m)", v_if="seg_type === 'end_spacing'")
    _field("seg_expr", "relative size h(s)", v_if="seg_type === 'size_function'")
    _field("seg_href", "reference size (m)", v_if="seg_type === 'size_function'")
    _button("Add segment", actions["add_segment"])


def _zone_panel(actions: dict[str, Callable[..., Any]]) -> None:
    _select("zone_kind", "near", ["plane", "box", "cad_faces"])
    _field("zone_value", "YAML, e.g. {axis: e1, coordinate: 0} or [3, 4]")
    _field("zone_h_min", "h_min (m)")
    _field("zone_d_min", "d_min (m)")
    _field("zone_d_max", "d_max (m)")
    _button("Add zone", actions["add_zone"])


def _apply_panel(actions: dict[str, Callable[..., Any]]) -> None:
    _field("threshold", "keep threshold", type="number", step="0.05")
    _field("samples", "rays per cell and axis", type="number")
    _select("pinch", "pinch cells", ["fill", "remove", "report"])
    _field("min_component", "drop components smaller than", type="number")
    _button("Apply", actions["apply"], color="primary", disabled=("busy",))
    v3.VProgressLinear(v_model=("progress",), v_if="busy", height=8)


def _result_panel(actions: dict[str, Callable[..., Any]]) -> None:
    v3.VCheckbox(v_model=("show_overlay",), label="overlay geometry", **_DENSE)
    v3.VCheckbox(v_model=("show_pinch",), label="highlight pinch-filled cells", **_DENSE)
    v3.VCheckbox(v_model=("clip_enabled",), label="clip plane", **_DENSE)
    with html.Div(v_if="clip_enabled"):
        v3.VSelect(
            v_model=("clip_axis",),
            label="clip axis",
            items=("clip_items", [{"title": f"e{i + 1}", "value": i} for i in range(3)]),
            **_DENSE,
        )
        v3.VSlider(v_model=("clip_position",), min=0, max=1, step=0.02, **_DENSE)
    with (
        v3.VTable(density="compact", v_if="stats.length"),
        html.Tbody(),
        html.Tr(v_for="row in stats", key="row.name"),
    ):
        html.Td("{{ row.name }}")
        html.Td("{{ row.value }}")


def _sets_panel(actions: dict[str, Callable[..., Any]]) -> None:
    _field("set_name", "set name")
    _select("set_kind", "kind", ["face", "edge", "node"])
    kinds = ["normal", "side", "box", "sphere", "half_space", "cad_faces", "from", "between"]
    _select("set_type", "selector", [*kinds, "union", "intersection", "difference"])
    _field("set_value", "value (YAML), e.g. +e3, e1_min, [1, 2]")
    _button("Add rule set", actions["add_rule"])
    _pick("Pick (click or drag)", "set")
    html.Div("{{ picked_count }} picked", classes="text-body-2", v_if="picked_count")
    _button("Add picked set", actions["add_picked"], v_if="picked_count")
    _button("Clear picks", actions["clear_picked"], v_if="picked_count")
    v3.VCheckbox(v_model=("auto_patches",), label="one patch per CAD face", **_DENSE)
    with html.Div(v_for="(s, i) in sets", key="s.name", classes="d-flex align-center"):
        v3.VIcon("mdi-square", color=("s.color",))
        v3.VTextField(
            model_value=("s.name",),
            change=(actions["rename"], "[i, $event.target.value]"),
            suffix=("s.kind + ' ' + s.count",),
            density="compact",
            hide_details=True,
        )
        v3.VBtn(
            icon="mdi-delete",
            size="x-small",
            variant="text",
            click=(actions["remove"], "['sets', i]"),
        )


def _save_panel(actions: dict[str, Callable[..., Any]]) -> None:
    _select("layout", "CGNS layout", ["structured", "unstructured", "both"])
    _field("ghost_layers", "ghost layers", type="number")
    _field("save_path", "save to (on the server)")
    _button("Save", actions["save"], color="primary")
    _button(
        "Download CGNS",
        "utils.download('mesh.cgns', trigger('download_cgns'), 'application/octet-stream')",
    )
    _button(
        "Download project",
        "utils.download('project.yaml', trigger('download_project'), 'text/yaml')",
    )
    _field("project_path", "project file to open")
    _button("Open project", actions["open_project"])


def _leaf(title: str, node: str, icon: str) -> None:
    v3.VListItem(
        title=title,
        prepend_icon=icon,
        click=f"node = '{node}'",
        active=(f"node === '{node}'",),
    )


@contextmanager
def _branch(title: str, value: str, icon: str, node: str | None = None) -> Iterator[None]:
    """A collapsible tree node; clicking it also shows the form of ``node``."""
    with v3.VListGroup(value=value):
        with v3.Template(v_slot_activator="{ props }"):
            v3.VListItem(
                title=title,
                prepend_icon=icon,
                v_bind="props",
                click=f"node = '{node}'" if node else "",
            )
        yield


def _removable(key: str, node: str, text: str, actions: dict[str, Callable[..., Any]]) -> None:
    """One leaf per entry of the list state ``key``, with a delete button."""
    with (
        v3.VListItem(
            v_for=f"(x, i) in {key}",
            key=f"'{key}' + i",
            title=(text,),
            click=f"node = '{node}'",
        ),
        v3.Template(v_slot_append=True),
    ):
        v3.VBtn(
            icon="mdi-close",
            size="x-small",
            variant="text",
            click_stop=(actions["remove"], f"['{key}', i]"),
        )


def _tree(actions: dict[str, Callable[..., Any]]) -> None:
    with (
        v3.VList(v_model_opened=("tree_open",), density="compact", nav=True),
        _branch("Model", "model", "mdi-cube-outline"),
    ):
        _leaf("Geometry", "geometry", "mdi-file-import-outline")
        _leaf("Frame", "frame", "mdi-axis-arrow")
        with _branch("Grid", "grid", "mdi-grid", node="grid"):
            _leaf("Cell size and partitions", "grid", "mdi-ruler")
            with _branch("Segments", "segments", "mdi-format-line-spacing", node="segments"):
                _removable(
                    "segments",
                    "segments",
                    "x.axis + ': ' + x.type + ' ' + (x.n ? 'n=' + x.n : (x.h || x.start || ''))",
                    actions,
                )
            with _branch("Refinement zones", "zones", "mdi-magnify-plus-outline", node="zones"):
                _removable(
                    "refinement",
                    "zones",
                    "Object.keys(x.near)[0] + ', h_min ' + x.h_min",
                    actions,
                )
        _leaf("Meshing", "apply", "mdi-play-circle-outline")
        _leaf("Results", "results", "mdi-chart-box-outline")
        with (
            _branch("Sets", "sets", "mdi-select-group", node="sets"),
            v3.VListItem(v_for="s in sets", key="s.name", click="node = 'sets'"),
        ):
            with v3.Template(v_slot_prepend=True):
                v3.VIcon("mdi-square", color=("s.color",))
            v3.VListItemTitle("{{ s.name }} ({{ s.kind }}, {{ s.count }})")
        _leaf("Save and open", "save", "mdi-content-save-outline")


def build_drawer(actions: dict[str, Callable[..., Any]]) -> None:
    """Create the model tree and, below it, the form of the selected node.

    Args:
        actions: Server callbacks by name.
    """
    v3.VAlert("{{ error }}", v_if="error", type="error", density="compact", classes="ma-2")
    v3.VAlert("{{ message }}", v_if="message", type="success", density="compact", classes="ma-2")
    _tree(actions)
    v3.VDivider()
    forms = (
        ("geometry", "Geometry", _import_panel),
        ("frame", "Frame", _frame_panel),
        ("grid", "Cell size and partitions", _grid_panel),
        ("segments", "Segment distributions", _segment_panel),
        ("zones", "Refinement zones", _zone_panel),
        ("apply", "Meshing", _apply_panel),
        ("results", "Results", _result_panel),
        ("sets", "Sets", _sets_panel),
        ("save", "Save and open", _save_panel),
    )
    for node, title, build in forms:
        with html.Div(v_show=f"node === '{node}'", classes="pa-3"):
            html.Div(title, classes="text-subtitle-1 font-weight-medium mb-2")
            build(actions)
