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

from trame.widgets import client, html
from trame.widgets import vuetify3 as v3

from voxelmesh_web.controller import DRAWER_WIDTH
from voxelmesh_web.render import LINE_COLORS, REFERENCE_COLORS
from voxelmesh_web.state import FORMULA_SHAPES, REFERENCE_LINE_ITEMS, REFERENCE_TILT_ITEMS
from voxelmesh_web.views.shell import ACCEPT, DOWNLOAD_MESH, DOWNLOAD_PROJECT

_DENSE: dict[str, Any] = {"density": "compact", "variant": "outlined", "classes": "mb-3"}
_AXES = ("e1", "e2", "e3")


def _options(*pairs: tuple[str, Any]) -> list[dict[str, Any]]:
    return [{"title": title, "value": value} for title, value in pairs]


def _field(key: str, label: str, hint: str = "", **extra: Any) -> None:
    v3.VTextField(
        v_model=(key,),
        label=label,
        hint=hint,
        persistent_hint=bool(hint),
        hide_details=not hint,
        **_DENSE,
        **extra,
    )


def _select(key: str, label: str, items: list[Any], **extra: Any) -> None:
    v3.VSelect(
        v_model=(key,),
        label=label,
        items=(f"{key}_items", items),
        hide_details=True,
        **_DENSE,
        **extra,
    )


def _check(key: str, label: str, **extra: Any) -> None:
    v3.VCheckbox(v_model=(key,), label=label, density="compact", hide_details=True, **extra)


def _button(label: str, click: Any, primary: bool = False, **extra: Any) -> None:
    v3.VBtn(
        label,
        click=click,
        size="small",
        variant="flat" if primary else "tonal",
        color="primary" if primary else None,
        classes="mr-2 mb-2",
        **extra,
    )


def _link(label: str, address: str, file_name: str, **extra: Any) -> None:
    """A button that downloads what is at ``address``; both are page expressions.

    The ``download`` attribute keeps the page where it is when the server refuses: without it
    the browser would show the error instead of the app. trame drops it unless passed raw.
    """
    v3.VBtn(
        label,
        href=(address,),
        raw_attrs=[f':download="{file_name}"'],
        size="small",
        variant="tonal",
        classes="mr-2 mb-2",
        **extra,
    )


def _heading(text: str, **extra: Any) -> None:
    html.Div(text, classes="text-overline text-medium-emphasis mt-2", **extra)


def _note(text: str, **extra: Any) -> None:
    html.Div(text, classes="text-body-2 text-medium-emphasis mb-3", **extra)


def _pick(label: str, mode: str, **extra: Any) -> None:
    v3.VBtn(
        label,
        click=f"pick_mode = pick_mode === '{mode}' ? '' : '{mode}'",
        size="small",
        prepend_icon="mdi-cursor-default-click-outline",
        variant=(f"pick_mode === '{mode}' ? 'flat' : 'tonal'",),
        color=(f"pick_mode === '{mode}' ? 'primary' : undefined",),
        classes="mr-2 mb-2",
        **extra,
    )


@contextmanager
def _row(**extra: Any) -> Iterator[None]:
    """Controls side by side; wrap each in :func:`_cell`."""
    with html.Div(classes="d-flex align-start", style="gap:8px", **extra):
        yield


@contextmanager
def _cell(**extra: Any) -> Iterator[None]:
    with html.Div(style="flex:1;min-width:0", **extra):
        yield


@contextmanager
def _section(value: str, title: str, summary: str = "", **extra: Any) -> Iterator[None]:
    """A foldable part of a form; ``summary`` is a JavaScript expression shown when folded."""
    with v3.VExpansionPanel(value=value, **extra):
        with v3.VExpansionPanelTitle(classes="px-3 py-2", style="min-height:40px"):
            html.Span(title, classes="text-body-2 font-weight-medium")
            v3.VSpacer()
            if summary:
                html.Span("{{ " + summary + " }}", classes="text-caption text-medium-emphasis mr-2")
        with v3.VExpansionPanelText():
            yield


@contextmanager
def _advanced(title: str = "Advanced") -> Iterator[None]:
    with (
        v3.VExpansionPanels(variant="accordion", flat=True, classes="mb-3 border rounded"),
        v3.VExpansionPanel(),
    ):
        v3.VExpansionPanelTitle(title)
        with v3.VExpansionPanelText():
            yield


def _model_card() -> None:
    """The loaded model: icon by dimension, name once, type chip and a size/extent grid."""
    with v3.VCard(v_if="file_path", variant="tonal", classes="pa-3 mb-3"):
        with html.Div(classes="d-flex align-center mb-2", style="gap:12px"):
            v3.VIcon(
                icon=("model_dim === 3 ? 'mdi-cube-outline' : 'mdi-vector-square'",),
                size="32",
                color="primary",
            )
            with html.Div(style="min-width:0;flex:1"):
                html.Div(
                    "{{ file_path.split(/[\\\\/]/).pop() }}",
                    classes="font-weight-medium text-truncate",
                    title=("file_path.split(/[\\\\/]/).pop()",),
                )
                v3.VChip(
                    "{{ model_dim === 3 ? '3D solid' : '2D shape' }}",
                    v_if="model_info",
                    size="x-small",
                    color="primary",
                    variant="flat",
                    classes="mt-1",
                )
        v3.VDivider(v_if="model_info", classes="mb-2")
        with html.Div(
            v_if="model_info",
            classes="text-caption",
            style="display:grid;grid-template-columns:auto 1fr;gap:2px 12px",
        ):
            html.Span("Size", classes="text-medium-emphasis")
            html.Span("{{ model_count }}")
            html.Span("Extent", classes="text-medium-emphasis")
            html.Span("{{ model_extent }}")
        html.Div("Loading...", v_else=True, classes="text-caption text-medium-emphasis")


def _import_panel(actions: dict[str, Callable[..., Any]]) -> None:
    _select(
        "source",
        "Geometry from",
        _options(("Model file (CAD or mesh)", "file"), ("Formula (2D)", "implicit")),
    )
    with html.Div(v_if="source === 'file'"):
        _model_card()
        # The input clears itself after each upload, so the name is shown only by the card.
        # A full-width button face with the real (invisible) file input laid over it, so a click
        # or a dropped file anywhere on the button reaches the input.
        with html.Div(
            classes="mb-3", style="position:relative;height:40px;cursor:pointer;overflow:hidden"
        ):
            v3.VBtn(
                "{{ file_path ? 'Replace model file' : 'Choose a model file' }}",
                block=True,
                height="40",
                variant=("file_path ? 'outlined' : 'flat'",),
                color="primary",
                prepend_icon=("file_path ? 'mdi-swap-horizontal' : 'mdi-folder-open-outline'",),
                style="pointer-events:none;letter-spacing:0.02em;text-transform:none",
            )
            v3.VFileInput(
                classes="vm-upload",
                accept=ACCEPT,
                clearable=False,
                prepend_icon="",
                hide_details=True,
                density="compact",
                title=("file_path ? 'Replace model file' : 'Choose a model file'",),
                style="position:absolute;inset:0;opacity:0;cursor:pointer",
            )
        with html.Div(v_if="file_path"):
            _heading("Import options")
            _note(
                "STL, OBJ and BREP files have no units: their numbers are read as millimetres. "
                "STEP, IGES and 3MF files carry their own.",
                v_if="/\\.(stl|obj|brep)$/i.test(file_path)",
            )
            _field(
                "chord_tolerance",
                "CAD chord tolerance (mm)",
                "Smaller = finer curves (try 0.01 to 0.5). Empty = automatic. "
                "Only curved CAD faces change.",
                v_if="/\\.(step|stp|iges|igs|brep)$/i.test(file_path)",
            )
        with html.Div(v_if="file_path && model_info"):
            with html.Div(v_if="model_dim === 3"):
                _heading("Checks")
                _button("Check watertight", actions["check"], primary=True)
                _note(
                    "A solid must have no holes before it can be meshed. "
                    "Generating the mesh also checks this.",
                    v_if="watertight === 'not checked'",
                )
                v3.VAlert(
                    "{{ watertight === 'watertight' ? 'The model is watertight.' : "
                    "'The model is not watertight. Repair it or upload a different model.' }}",
                    v_if="watertight === 'watertight' || watertight === 'not watertight'",
                    type=("watertight === 'watertight' ? 'success' : 'error'",),
                    density="compact",
                    variant="tonal",
                    classes="mb-3",
                )
                _heading("Plane cut")
                _check("slice_enabled", "Mesh a plane cut of this model (2D)")
                with html.Div(v_if="slice_enabled", classes="mt-2"):
                    _select(
                        "slice_axis",
                        "Cut plane",
                        _options(
                            ("YZ plane (normal x)", "x"),
                            ("ZX plane (normal y)", "y"),
                            ("XY plane (normal z)", "z"),
                            ("Custom normal", "custom"),
                        ),
                    )
                    _field("slice_normal", "Plane normal", v_if="slice_axis === 'custom'")
                    html.Div("Position along the normal", classes="text-body-2 mt-3")
                    v3.VSlider(
                        v_model=("slice_pos",),
                        min=1,
                        max=99,
                        step=1,
                        density="compact",
                        hide_details=True,
                        thumb_label=True,
                    )
                    _note("{{ slice_info }}", v_if="slice_info")
                    _field("slice_point", "Point on the plane (mm)", v_if="slice_axis === 'custom'")
            with html.Div(v_if="model_dim === 2 && cad_faces.length"):
                _heading("Face")
                v3.VSelect(
                    v_model=("cad_face",),
                    label="CAD face",
                    items=("cad_faces",),
                    disabled=("cad_faces.length < 2",),
                    hint=(
                        "cad_faces.length > 1 ? 'The file has several faces: take one, or all "
                        "of them as materials' : 'The file has a single face'",
                    ),
                    persistent_hint=True,
                    **_DENSE,
                )
    with html.Div(v_if="source === 'implicit'"):
        _formula_inputs()


def _pair(*fields: tuple[str, str]) -> None:
    """Fields side by side."""
    with html.Div(classes="d-flex", style="gap:8px"):
        for key, label in fields:
            with html.Div(style="flex:1;min-width:0"):
                _field(key, label)


def _formula_math(caption: str) -> None:
    """The current formula typeset as maths, or its error text when it cannot be."""
    _note(caption)
    html.Div(v_if="formula_math", v_html=("formula_math",), classes="formula-math mb-2")
    _note("{{ formula_preview }}", v_if="!formula_math")


def _formula_inputs() -> None:
    _select("formula_shape", "Shape", _options(*FORMULA_SHAPES))
    with html.Div(v_if="formula_shape !== 'custom'"):
        with html.Div(v_if="formula_shape === 'circle'"):
            _field("fp_r", "Radius (mm)")
        with html.Div(v_if="formula_shape === 'ellipse'"):
            _pair(("fp_a", "Semi-axis along x (mm)"), ("fp_b", "Semi-axis along y (mm)"))
        with html.Div(v_if="['rectangle', 'rounded'].includes(formula_shape)"):
            _pair(("fp_w", "Width, along x (mm)"), ("fp_h", "Height, along y (mm)"))
        _field("fp_c", "Corner radius (mm)", v_if="formula_shape === 'rounded'")
        with html.Div(v_if="formula_shape === 'ring'"):
            _pair(("fp_r", "Outer radius (mm)"), ("fp_ri", "Inner radius (mm)"))
        with html.Div(v_if="formula_shape === 'slot'"):
            _pair(("fp_l", "Length, along x (mm)"), ("fp_w", "Width (mm)"))
        _pair(("fc_x", "Centre x (mm)"), ("fc_y", "Centre y (mm)"))
        _field(
            "fp_rot",
            "Rotation (deg, counter-clockwise)",
            "Turns the shape itself about its centre",
            v_if="!['circle', 'ring'].includes(formula_shape)",
        )
        _formula_math("Shape formula: cells where f \u2264 0 are inside")
    with html.Div(v_if="formula_shape === 'custom'"):
        _field("implicit_f", "f(x, y)", "Cells where f <= 0 are kept")
        _formula_math("As typeset")
        _note(
            "Use x, y, + - * / **, pi, and sqrt, abs, min, max, sin, cos, tan, exp, log. "
            "Example, a disc of radius 100 mm: x**2 + y**2 - 100**2",
        )
        _heading("Drawing area (mm)")
        _note("The formula is only evaluated inside this box, so make it enclose the shape.")
        _pair(("fw_x0", "x from"), ("fw_x1", "x to"))
        _pair(("fw_y0", "y from"), ("fw_y1", "y to"))


def _key(kind: str, color: str, title: str, text: str, **extra: Any) -> None:
    """One row of a colour key: a swatch like the drawn item, its name and what it means."""
    swatch = {
        "plane": f"width:22px;height:14px;background:{color};opacity:0.45;border:1px solid {color}",
        "line": f"width:22px;height:0;border-top:3px solid {color}",
        "dotted": f"width:22px;height:0;border-top:3px dotted {color}",
    }[kind]
    with html.Div(classes="d-flex align-start mb-2", style="gap:10px", **extra):
        html.Div(style=f"flex:none;margin-top:5px;{swatch}")
        with html.Div(classes="text-body-2"):
            html.Span(title, classes="font-weight-medium", style=f"color:{color}")
            html.Span(" " + text, classes="text-medium-emphasis")


def _reference_key() -> None:
    """What the colours of the reference in the view mean."""
    _heading("Colours in the view")
    colors = REFERENCE_COLORS
    _key(
        "plane",
        colors["plane"],
        "Reference plane",
        "(orange): the plane you tilt. The mesh is built parallel to it.",
        v_if="dimension >= 3",
    )
    _key(
        "line",
        colors["tilt"],
        "Tilt axis",
        "(magenta): the line the plane is turned about.",
        v_if="dimension >= 3",
    )
    _key(
        "line",
        colors["start"],
        "Start axis",
        "(teal): axis 1 or 2 that the angle is measured from.",
    )
    _key(
        "dotted",
        colors["direction"],
        "Meshing direction",
        "(violet, dotted): the start axis turned by the angle. It is e₁ of the grid.",
    )


def _materials_panel(actions: dict[str, Callable[..., Any]]) -> None:
    _note(
        "Each body gets a material number in the mesh. Give bodies the same name to make them "
        "one material. Where bodies overlap, the smaller one keeps the space."
    )
    with html.Div(v_for="(s, i) in solid_rows", key="s.id", classes="d-flex align-center mb-3"):
        v3.VIcon("mdi-square", color=("s.color",), classes="mr-2")
        v3.VTextField(
            model_value=("s.material",),
            label=("'Material of ' + s.solid",),
            change=(actions["set_material"], "[i, $event.target.value]"),
            density="compact",
            variant="outlined",
            hide_details=True,
        )


def _frame_panel(actions: dict[str, Callable[..., Any]]) -> None:
    _note(
        "The reference gives the direction of the voxel mesh. The model is not turned; the grid "
        "follows the reference."
    )
    with html.Div(classes="d-flex align-center", style="gap:8px"):
        with html.Div(style="flex:1"):
            _check("show_reference", "Show the reference in the view")
        _button("Default", actions["reference_default"])
    _reference_key()
    with html.Div(v_if="dimension >= 3"):
        _heading("Reference plane")
        _select(
            "ref_plane",
            "Start from the plane",
            _options(("xy plane", "xy"), ("yz plane", "yz"), ("xz plane", "zx")),
        )
        _select("ref_tilt_axis", "Tilt about", REFERENCE_TILT_ITEMS["xy"])
        _field(
            "ref_tilt",
            "Tilt (deg)",
            "Turns the plane out of itself about that axis (right-hand rule), so it cuts "
            "through the model.",
        )
    _heading("Meshing direction", v_if="dimension >= 3")
    _heading("Reference line", v_if="dimension < 3")
    _select("ref_line", "Starts along axis", REFERENCE_LINE_ITEMS["xy"])
    _field(
        "ref_spin",
        "Angle (deg)",
        "Deviation of the dotted line from the start axis, counter-clockwise. In 3D the line "
        "lies in the tilted plane.",
    )


# What a click can mean; in 2D "face" covers holes and edges of the flat shape. Written as
# JavaScript with single quotes, so that it can sit in an HTML attribute.
_PICK_KINDS_3D = (
    "[{title:'Hole or flat face',value:'face'},{title:'Edge',value:'edge'},"
    "{title:'Point',value:'point'}]"
)
_PICK_KINDS_2D = "[{title:'Hole or edge',value:'face'},{title:'Point',value:'point'}]"


# Written as JavaScript with single quotes, so that they can sit in an HTML attribute.
_FIXED_COUNT = "line_rows.reduce((n, row) => n + row.lines.length, 0) + ' of your own'"


def _fixed_lines(actions: dict[str, Callable[..., Any]]) -> None:
    """The grid planes (lines in 2D) that cell faces must lie on, and how to add one."""
    html.Div(
        "Cells end exactly on these. Positions are from the model's start.",
        classes="text-caption text-medium-emphasis mb-2",
    )
    _note("Load a model first.", v_if="!line_rows.length")
    with html.Div(v_if="line_rows.length", classes="mb-3"):
        with v3.VBtnToggle(
            v_model=("line_how",),
            mandatory=True,
            density="compact",
            variant="outlined",
            color="primary",
            divided=True,
            classes="d-flex mb-3",
            update_modelValue="pick_mode = ''",
        ):
            v3.VBtn("Type a position", value="value", size="small", style="flex:1")
            v3.VBtn("Pick on model", value="pick", size="small", style="flex:1")
        with html.Div(v_if="line_how === 'value'"):
            with _row():
                with html.Div(style="width:92px"):
                    v3.VSelect(
                        v_model=("line_axis",),
                        label="Axis",
                        items=("line_rows.map((row) => row.axis)",),
                        hide_details=True,
                        **_DENSE,
                    )
                with _cell():
                    _select(
                        "line_mode",
                        "Place",
                        _options(
                            ("Distance", "distance"),
                            ("Percent", "percent"),
                            ("Middle", "middle"),
                            ("Divide", "divide"),
                        ),
                    )
            with _row():
                with _cell(v_if="line_mode !== 'middle'"):
                    _field("line_value", "Distance", v_if="line_mode === 'distance'", suffix="mm")
                    _field("line_value", "Percentage", v_if="line_mode === 'percent'", suffix="%")
                    _field("line_value", "Number of parts", v_if="line_mode === 'divide'")
                _button("Add", actions["add_line"], primary=True, style="margin-top:6px")
        with html.Div(v_if="line_how === 'pick'"):
            v3.VSelect(
                v_model=("line_pick_kind",),
                label="What to pick",
                items=(f"dimension >= 3 ? {_PICK_KINDS_3D} : {_PICK_KINDS_2D}",),
                hide_details=True,
                **_DENSE,
            )
            _select(
                "line_pick_parts",
                "For a round feature, fix",
                _options(
                    ("Centre and edges", "both"),
                    ("Centre only", "centre"),
                    ("Edges only", "edges"),
                ),
                v_if="line_pick_kind !== 'point'",
            )
            _pick("Pick in the view", "partition")
    with html.Div(v_for="row in line_rows", key="row.axis", classes="mb-2"):
        html.Div("{{ row.title }}", classes="text-caption font-weight-bold")
        with html.Div(v_if="row.lines.length", classes="d-flex flex-wrap", style="gap:4px"):
            v3.VChip(
                "{{ line.text }}",
                v_for="line in row.lines",
                key="line.index",
                size="small",
                variant="tonal",
                color=(f"line.warning ? 'warning' : '{LINE_COLORS['user']}'",),
                closable=True,
                click_close=(actions["remove_line"], "[row.axis, line.index]"),
            )
        html.Div(
            "{{ line.text }}: {{ line.warning }}",
            v_for="line in row.lines.filter((item) => item.warning)",
            key="'w' + line.index",
            classes="text-caption text-warning",
        )
        html.Div("{{ row.auto }}", v_if="row.auto", classes="text-caption text-medium-emphasis")


def _grid_panel(actions: dict[str, Callable[..., Any]]) -> None:
    _select(
        "spacing",
        "Cells",
        _options(("Fit to the model", "fitted"), ("Exactly equal", "exact")),
    )
    with _row():
        with _cell():
            _field("h", "Cell size", suffix="mm")
        with _cell():
            _field("n", "or cell count", title="Cells along the longest side, if no size is given")
    _check("auto_snap", "Align grid lines with flat CAD faces", v_if="spacing !== 'exact'")
    with html.Div(v_if="spacing === 'exact'"):
        _note("Every cell has this size; the grid reaches past the model to whole cells.")
        _field(
            "multiple_of",
            "Cell counts as multiples of",
            "For example 8 for multigrid; empty for any",
            type="number",
        )
        _button(
            "Use {{ suggested_h }} mm",
            actions["use_suggested"],
            v_if="suggested_h",
            title="Puts every flat face on a grid line",
        )
    with v3.VExpansionPanels(
        v_model=("grid_section",), variant="accordion", flat=True, classes="mt-2 border rounded"
    ):
        with _section("preview", "Cell sizes", "estimate.split(' in ')[0]"):
            html.Div(
                "{{ estimate }}",
                v_if="estimate.includes('above')",
                classes="text-caption text-warning mb-1",
            )
            html.Div(v_html=("plot_svg",))
        with _section("lines", "Fixed planes and lines", _FIXED_COUNT, v_if="spacing !== 'exact'"):
            _fixed_lines(actions)


def _segment_panel(actions: dict[str, Callable[..., Any]]) -> None:
    html.Div(
        "{{ row.text }} ({{ row.warning }})",
        v_for="(row, i) in segment_rows.filter((item) => item.warning)",
        key="i",
        classes="text-caption text-warning mb-2",
    )
    html.Div(
        "Give a region its own spacing. Its ends become grid lines.",
        classes="text-caption text-medium-emphasis mb-3",
    )
    with _row():
        with html.Div(style="width:92px"):
            _select("seg_axis", "Axis", list(_AXES))
        with _cell():
            v3.VSelect(
                v_model=("seg_region",),
                label="Between lines",
                items=(
                    "(line_rows.find((row) => row.axis === seg_axis) || {regions: []}).regions",
                ),
                hide_details=True,
                **_DENSE,
            )
    with _row():
        with _cell():
            _field("seg_from", "From", suffix="mm", placeholder="start")
        with _cell():
            _field("seg_to", "To", suffix="mm", placeholder="end")
    _pick("Pick in the view", "region", disabled=("!line_rows.length",))
    html.Div(classes="mb-2")
    _select(
        "seg_type",
        "Spacing",
        _options(
            ("Uniform", "uniform"),
            ("Graded from both ends", "end_spacing"),
            ("Size formula h(s)", "size_function"),
        ),
    )
    with _row(v_if="seg_type === 'uniform'"):
        with _cell():
            _field("seg_h", "Cell size", suffix="mm")
        with _cell():
            _field("seg_n", "or cell count")
    with _row(v_if="seg_type === 'end_spacing'"):
        with _cell():
            _field("seg_start", "First cell", suffix="mm")
        with _cell():
            _field("seg_end", "Last cell", suffix="mm")
    with html.Div(v_if="seg_type === 'size_function'"):
        _field("seg_expr", "h(s), s from 0 to 1")
        with _row():
            with _cell():
                _field("seg_href", "Size at h = 1", suffix="mm")
            with _cell():
                _field("seg_n", "or cell count")
    _field("seg_n", "Number of cells (optional)", v_if="seg_type === 'end_spacing'")
    _button("Add region", actions["add_segment"], primary=True)


def _choose(key: str, label: str, items: str, **extra: Any) -> None:
    """A selection whose entries are the page expression ``items``."""
    v3.VSelect(v_model=(key,), label=label, items=(items,), hide_details=True, **_DENSE, **extra)


def _many(key: str, label: str, items: str, **extra: Any) -> None:
    """A selection of several entries, shown as removable chips."""
    _choose(key, label, items, multiple=True, chips=True, closable_chips=True, **extra)


def _coordinates(
    keys: tuple[str, ...], labels: tuple[str, ...], fallbacks: tuple[str, ...]
) -> None:
    """Number fields side by side; an empty one shows the page expression it stands for."""
    with _row():
        for key, label, fallback in zip(keys, labels, fallbacks, strict=True):
            with _cell(v_if=f"dimension === 3 || !'{key}'.startsWith('zone_z')"):
                _field(
                    key,
                    label,
                    placeholder=(fallback,),
                    persistent_placeholder=True,
                )


def _end(box: str, axis: int, end: int) -> str:
    """One side of the box ``[low..., high...]`` in the page, as short text."""
    index = f"{end} * {box}.length / 2 + {axis}"
    return f"{box}.length ? String(+{box}[{index}].toPrecision(6)) : ''"


def _box_fields(prefix: str, box: str, names: tuple[str, ...]) -> None:
    for axis, (letter, name) in enumerate(zip("xyz", names, strict=True)):
        _coordinates(
            (f"{prefix}_{letter}0", f"{prefix}_{letter}1"),
            (f"{name} from", f"{name} to"),
            (_end(box, axis, 0), _end(box, axis, 1)),
        )


def _zone_panel(actions: dict[str, Callable[..., Any]]) -> None:
    _note("Use smaller cells near a plane, a box or CAD faces.")
    _select(
        "zone_kind",
        "Refine near",
        _options(("A plane", "plane"), ("A box", "box"), ("CAD faces", "cad_faces")),
    )
    with html.Div(v_if="zone_kind === 'plane'"), _row():
        with _cell():
            _choose("zone_axis", "Across axis", "['e1', 'e2', 'e3'].slice(0, dimension)")
        with _cell():
            _field("zone_at", "At", suffix="mm")
    html.Div(
        "The model spans {{ +grid_box[Number(zone_axis.slice(1)) - 1].toPrecision(6) }} to "
        "{{ +grid_box[Number(zone_axis.slice(1)) - 1 + grid_box.length / 2].toPrecision(6) }} "
        "mm along {{ zone_axis }}",
        v_if="zone_kind === 'plane' && grid_box.length",
        classes="text-caption text-medium-emphasis mb-2",
    )
    with html.Div(v_if="zone_kind === 'box'"):
        _note("Along the grid axes, mm. An empty field reaches the end of the model.")
        _box_fields("zone", "grid_box", ("e1", "e2", "e3"))
    with html.Div(v_if="zone_kind === 'cad_faces'"):
        _many("zone_faces", "CAD faces", "face_items")
        _note("The chosen faces are shown in orange.")
    _field("zone_h_min", "Smallest cell size", suffix="mm")
    with _row():
        with _cell():
            _field("zone_d_min", "Keep up to", suffix="mm")
        with _cell():
            _field("zone_d_max", "Normal from", suffix="mm")
    _button("Add zone", actions["add_zone"], primary=True)


_SET_NAMES = "sets.map(s => s.name)"
_FACE_SET_NAMES = "sets.filter(s => s.kind === 'face').map(s => s.name)"
_MATERIAL_NAMES = "material_legend.map(m => m.name)"
_DIRECTIONS = "['+e1', '-e1', '+e2', '-e2', '+e3', '-e3'].slice(0, 2 * dimension)"
_SIDES = "['e1_min', 'e1_max', 'e2_min', 'e2_max', 'e3_min', 'e3_max'].slice(0, 2 * dimension)"


def _rule_fields() -> None:
    """The fields of the chosen rule."""
    with html.Div(v_if="set_type === 'normal'"), _row():
        with _cell():
            _choose("rule_direction", "Direction", _DIRECTIONS)
        with _cell():
            _field("rule_angle", "Within", suffix="deg")
    with html.Div(v_if="set_type === 'side'"):
        _choose("rule_side", "Side", _SIDES)
    with html.Div(v_if="set_type === 'box'"):
        _note("Global coordinates, mm. An empty field reaches the end of the model.")
        _box_fields("rule", "model_box", ("X", "Y", "Z"))
    with html.Div(v_if="set_type === 'sphere' || set_type === 'half_space'"):
        _note("{{ set_type === 'sphere' ? 'Centre' : 'A point of the plane' }}, global mm.")
        with _row():
            for axis, letter in enumerate("xyz"):
                with _cell():
                    _field(
                        f"rule_c{letter}",
                        letter.upper(),
                        placeholder=(
                            f"model_box.length ? String(+((model_box[{axis}] + "
                            f"model_box[{axis} + 3]) / 2).toPrecision(6)) : ''",
                        ),
                        persistent_placeholder=True,
                    )
    with html.Div(v_if="set_type === 'sphere'"):
        _field("rule_radius", "Radius", suffix="mm")
    with html.Div(v_if="set_type === 'half_space'"):
        _choose("rule_normal", "Keep the side towards", "['+x', '-x', '+y', '-y', '+z', '-z']")
    with html.Div(v_if="set_type === 'cad_faces'"):
        _many("rule_faces", "CAD faces", "face_items")
        _note("The chosen faces are shown in orange.")
    with html.Div(v_if="set_type === 'material' || set_type === 'interface'"):
        _choose("rule_material", "Material", _MATERIAL_NAMES)
    with html.Div(v_if="set_type === 'interface'"):
        _choose("rule_material_2", "Meeting (empty = any other)", _MATERIAL_NAMES, clearable=True)
    with html.Div(v_if="set_type === 'from'"):
        _choose("rule_set", "Set", _SET_NAMES)
    with html.Div(v_if="set_type === 'between'"):
        _choose("rule_first", "First face set", _FACE_SET_NAMES)
        _choose("rule_second", "Second face set", _FACE_SET_NAMES)
    with html.Div(v_if="['union', 'intersection', 'difference'].includes(set_type)"):
        _many("rule_sets", "Sets, in order", _SET_NAMES)


def _apply_panel(actions: dict[str, Callable[..., Any]]) -> None:
    _field(
        "threshold",
        "Keep threshold",
        "A cell is kept if this fraction of it is inside",
        type="number",
        step="0.05",
    )
    _select(
        "pinch",
        "Cells touching only at an edge or corner",
        _options(("Fill the gap", "fill"), ("Remove", "remove"), ("Report only", "report")),
    )
    with _advanced():
        _field("samples", "Rays per cell and axis", type="number")
        _field("min_component", "Drop pieces smaller than (cells)", type="number")
    with (
        v3.VTable(density="compact", v_if="estimate_rows.length", classes="mb-3"),
        html.Tbody(),
        html.Tr(v_for="row in estimate_rows", key="row.name"),
    ):
        html.Td("{{ row.name }}", classes="text-medium-emphasis")
        html.Td("{{ row.value }}", classes="text-right")
    v3.VAlert(
        v_if="thin_note",
        text=("thin_note",),
        type="warning",
        variant="tonal",
        density="compact",
        classes="text-body-2 mb-3",
    )
    _button("Generate mesh", actions["apply"], primary=True, disabled=("busy || !model_info",))


def _result_panel(actions: dict[str, Callable[..., Any]]) -> None:
    _note("Generate a mesh to see its statistics.", v_if="!stats.length")
    v3.VAlert(
        v_if="overlap_note",
        text=("overlap_note",),
        type="warning",
        variant="tonal",
        density="compact",
        classes="text-body-2 mb-3",
    )
    _select(
        "color_by",
        "Colour the mesh by",
        _options(("Material", "material"), ("Inside fraction", "fraction")),
        v_if="solid_rows.length",
    )
    _check("show_pinch", "Highlight gap-filled cells")
    _check("show_thin", "Highlight walls under 3 cells thick")
    with (
        v3.VTable(density="compact", v_if="stats.length", classes="mt-2"),
        html.Tbody(),
        html.Tr(v_for="row in stats", key="row.name"),
    ):
        html.Td("{{ row.name }}", classes="text-medium-emphasis")
        html.Td("{{ row.value }}", classes="text-right")


def _sets_panel(actions: dict[str, Callable[..., Any]]) -> None:
    _note("Named faces, edges or nodes become boundary patches in the CGNS file.")
    _field("set_name", "Name", "Empty = numbered automatically")
    _select(
        "set_kind",
        "Contains",
        _options(("Faces", "face"), ("Edges", "edge"), ("Nodes", "node")),
    )
    _heading("Select in the view")
    _pick("Select", "set")
    html.Span("{{ picked_count }} selected", classes="text-body-2", v_if="picked_count")
    with html.Div(v_if="picked_count"):
        _button("Create set", actions["add_picked"], primary=True)
        _button("Clear", actions["clear_picked"])
    _heading("Or select by rule")
    _choose(
        "set_type",
        "Rule",
        "set_type_items.filter(i => (!i.only || i.only === set_kind) "
        "&& (!i.needs || material_legend.length))",
    )
    _rule_fields()
    _button("Create from rule", actions["add_rule"])
    _check("auto_patches", "One patch per CAD face")
    with html.Div(v_for="(s, i) in sets", key="s.name", classes="d-flex align-center mt-2"):
        v3.VIcon("mdi-square", color=("s.color",), classes="mr-2")
        v3.VTextField(
            model_value=("s.name",),
            change=(actions["rename"], "[i, $event.target.value]"),
            suffix=("s.count",),
            density="compact",
            variant="underlined",
            hide_details=True,
        )
        v3.VBtn(
            icon="mdi-delete-outline",
            title="Delete set",
            size="x-small",
            variant="text",
            click=(actions["remove"], "['sets', i]"),
        )


def _how_to_read() -> None:
    """An example of reading the chosen format, with a button that copies it."""
    with (
        v3.VExpansionPanels(variant="accordion", flat=True, classes="mt-1 mb-2 border rounded"),
        v3.VExpansionPanel(),
    ):
        v3.VExpansionPanelTitle("How to read this file")
        with v3.VExpansionPanelText():
            _choose("read_language", "With", "Object.keys(read_examples[export_format])")
            html.Pre(
                "{{ read_examples[export_format][read_language] }}",
                id="vm-snippet",
                classes="my-2 pa-2 bg-grey-lighten-4 rounded",
                style="overflow-x:auto;font-size:11px;line-height:1.5",
            )
            v3.VBtn(
                "Copy",
                size="small",
                variant="tonal",
                prepend_icon="mdi-content-copy",
                classes="vm-copy-vm-snippet",
            )


def _save_panel(actions: dict[str, Callable[..., Any]]) -> None:
    _select(
        "export_format",
        "File format",
        _options(
            ("CGNS: ParaView and mesh tools", "cgns"),
            ("HDF5 arrays: your own solver", "h5"),
            ("NumPy archive (.npz)", "npz"),
        ),
    )
    with html.Div(v_if="export_format === 'cgns'"):
        _select(
            "layout",
            "CGNS layout",
            _options(
                ("Structured", "structured"), ("Unstructured", "unstructured"), ("Both", "both")
            ),
        )
        _field("ghost_layers", "Ghost layers", type="number")
        _check("compress", "Compress (smaller file, slower to open in ParaView)")
    with html.Div(v_else=True):
        _check("distances", "Add distances to the true surface")
        _note("For second-order boundary conditions in finite differences.")
    _heading("Download")
    _note("{{ size_note }}", v_if="size_note && export_format === 'cgns'")
    _link("Download mesh", DOWNLOAD_MESH, "'mesh.' + export_format", disabled=("!stats.length",))
    _button("Project settings", DOWNLOAD_PROJECT, disabled=("!stats.length",))
    _how_to_read()
    with html.Div(v_if="!hosted"):
        _heading("Save on this computer")
        _field("save_path", "Mesh file")
        _button("Save", actions["save"], primary=True, disabled=("!stats.length",))
        _heading("Read settings from a file")
        _field("project_path", "Settings file (.yaml)")
        _button("Read settings", actions["open_project"])
    with html.Div(v_if="hosted"):
        _heading("Read settings from a file")
        _note("Open the model first, then choose a settings file (.yaml) saved for it.")
        v3.VFileInput(
            v_model=("settings_upload", None),
            label="Settings file",
            accept=".yaml,.yml",
            density="compact",
            hide_details=True,
        )


def _leaf(title: str, node: str, icon: str, done: str = "", **extra: Any) -> None:
    with v3.VListItem(
        title=title,
        prepend_icon=icon,
        click=f"node = '{node}'",
        active=(f"node === '{node}'",),
        color="primary",
        **extra,
    ):
        if done:
            with v3.Template(v_slot_append=True):
                v3.VIcon("mdi-check-circle", color="green", size="small", v_if=done)


@contextmanager
def _branch(title: str, value: str, icon: str) -> Iterator[None]:
    """A tree node with children: the row shows its form, the arrow expands and collapses."""
    with v3.VListGroup(value=value):
        with (
            v3.Template(v_slot_activator="{ props, isOpen }"),
            v3.VListItem(
                title=title,
                prepend_icon=icon,
                click=f"node = '{value}'",
                active=(f"node === '{value}'",),
                color="primary",
            ),
            v3.Template(v_slot_append=True),
        ):
            v3.VBtn(
                icon=("isOpen ? 'mdi-chevron-up' : 'mdi-chevron-down'",),
                v_bind="props",
                size="x-small",
                density="compact",
                variant="text",
            )
        yield


def _removable(
    key: str,
    node: str,
    text: str,
    actions: dict[str, Callable[..., Any]],
    target: str | None = None,
) -> None:
    """One leaf per entry of the list state ``key``; its button deletes from ``target``."""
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
            click_stop=(actions["remove"], f"['{target or key}', i]"),
        )


# The name of each tree node's form, as JavaScript that can sit in an HTML attribute.
_NODE_TITLES = (
    "({geometry:'Geometry',frame:'Reference plane',grid:'Grid',segments:'Segments',"
    "zones:'Refinement',apply:'Meshing',results:'Results',sets:'Sets',save:'Export'})"
)


def _tree_fold() -> None:
    """A bar that hides the tree; while hidden it says which form is shown."""
    v3.VBtn(
        "{{ tree_folded ? 'Steps: ' + " + _NODE_TITLES + "[node] : 'Steps' }}",
        click="tree_folded = !tree_folded",
        title="Show or hide the tree",
        append_icon=("tree_folded ? 'mdi-chevron-down' : 'mdi-chevron-up'",),
        variant="text",
        size="small",
        block=True,
        classes="justify-space-between px-4",
    )


def _tree(actions: dict[str, Callable[..., Any]]) -> None:
    with v3.VList(
        v_model_opened=("tree_open",), density="compact", nav=True, classes="vm-tree py-1"
    ):
        _leaf("Geometry", "geometry", "mdi-file-import-outline", done="model_info")
        _leaf("Materials", "materials", "mdi-palette-outline", v_if="solid_rows.length")
        _leaf("Reference plane", "frame", "mdi-vector-line")
        with _branch("Grid", "grid", "mdi-grid"):
            with _branch("Segments", "segments", "mdi-format-line-spacing"):
                _removable("segment_rows", "segments", "x.text", actions, target="segments")
            with _branch("Refinement", "zones", "mdi-magnify-plus-outline"):
                _removable(
                    "refinement",
                    "zones",
                    "({plane: 'Plane', box: 'Box', cad_faces: 'CAD faces'})"
                    "[Object.keys(x.near)[0]] + ', ' + x.h_min + ' mm'",
                    actions,
                )
        _leaf("Meshing", "apply", "mdi-play-circle-outline", done="stats.length")
        _leaf("Results", "results", "mdi-chart-box-outline")
        with (
            _branch("Sets", "sets", "mdi-select-group"),
            v3.VListItem(v_for="s in sets", key="s.name", click="node = 'sets'"),
        ):
            with v3.Template(v_slot_prepend=True):
                v3.VIcon("mdi-square", color=("s.color",))
            v3.VListItemTitle("{{ s.name }} ({{ s.kind }}, {{ s.count }})")
        _leaf("Export", "save", "mdi-content-save-outline")


# Drag the strip at the right edge of the drawer to change its width (state ``drawer_width``);
# a double click puts it back. While dragging only a guide line moves: the 3D canvas is cleared
# every time it is resized, so it is resized once, when the strip is let go.
_RESIZE_SCRIPT = """
(() => {
  const least = 240, start = __START__;
  let drag = false, width = start;
  const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
  const unit = (a) => { const n = Math.hypot(...a) || 1; return a.map((v) => v / n); };
  const guide = () => document.getElementById("drawer-guide");
  const limit = (x) => Math.min(Math.max(x, least), window.innerWidth * 0.6);
  // Resizing clears the canvas, and the view draws it again a moment later. A snapshot of the view
  // is laid over it until then, so that nothing blinks. The view area grows or shrinks at its
  // left edge by `delta` px, so the snapshot moves back by `delta` to stay where it was on screen.
  const freeze = async (view, delta) => {
    const canvas = document.querySelector("#view-area canvas");
    if (!canvas || !view || !view.captureImage) return null;
    try {
      const blob = await view.captureImage();
      const rect = canvas.getBoundingClientRect();
      const host = canvas.parentElement.getBoundingClientRect();
      const img = document.createElement("img");
      img.src = URL.createObjectURL(blob);
      await img.decode();  // ready to paint in the very next frame
      img.style.cssText = "position:absolute;pointer-events:none;z-index:0;max-width:none;" +
        "left:" + (rect.left - host.left - delta) + "px;top:" + (rect.top - host.top) + "px;" +
        "width:" + rect.width + "px;height:" + rect.height + "px;" +
        "clip-path:inset(0 0 0 " + Math.max(delta, 0) + "px)";
      canvas.parentElement.appendChild(img);
      return img;
    } catch (err) {
      return null;
    }
  };
  // The centre of the view area moves by delta / 2 px. Moving the camera sideways by as much
  // keeps the model where it is on screen, instead of following the centre.
  const keepInPlace = (view, delta) => {
    const canvas = document.querySelector("#view-area canvas");
    if (!canvas || !view || !view.getCamera || !view.setCamera) return;
    const cam = view.getCamera();
    const sub = (p, q) => p.map((v, i) => v - q[i]);
    const forward = sub(cam.focalPoint, cam.position);
    const dist = Math.hypot(...forward);
    const right = unit(cross(unit(forward), cam.viewUp));
    const height = canvas.getBoundingClientRect().height;
    const perPixel = cam.parallelProjection
      ? 2 * cam.parallelScale / height
      : 2 * dist * Math.tan(cam.viewAngle * Math.PI / 360) / height;
    const move = right.map((v) => v * perPixel * delta / 2);
    const shift = (p) => p.map((v, i) => v + move[i]);
    cam.position = shift(cam.position);
    cam.focalPoint = shift(cam.focalPoint);
    if (cam.centerOfRotation) cam.centerOfRotation = shift(cam.centerOfRotation);
    view.setCamera(cam);
  };
  const apply = async (w) => {
    const t = window.trame;
    const view = t && t.refs && t.refs.view;
    const drawer = document.querySelector(".v-navigation-drawer");
    const target = Math.round(w);
    const delta = drawer ? target - drawer.getBoundingClientRect().width : 0;
    if (!t || !t.state || !delta) return;
    const img = await freeze(view, delta);
    keepInPlace(view, delta);
    t.state.set("drawer_width", target);
    if (!img) return;
    // The view watches its own size and draws again right after; then drop the snapshot.
    setTimeout(() => { URL.revokeObjectURL(img.src); img.remove(); }, 400);
  };
  document.addEventListener("mousedown", (e) => {
    if (!e.target || e.target.id !== "drawer-handle") return;
    drag = true;
    document.body.style.userSelect = "none";
    document.body.style.cursor = "col-resize";
    const g = guide();
    if (g) { g.style.left = e.clientX + "px"; g.style.display = "block"; }
    e.preventDefault();
  });
  document.addEventListener("dblclick", (e) => {
    if (e.target && e.target.id === "drawer-handle") apply(start);
  });
  window.addEventListener("mousemove", (e) => {
    if (!drag) return;
    width = limit(e.clientX);
    const g = guide();
    if (g) g.style.left = width + "px";
  });
  window.addEventListener("mouseup", () => {
    if (!drag) return;
    drag = false;
    document.body.style.userSelect = "";
    document.body.style.cursor = "";
    const g = guide();
    if (g) g.style.display = "none";
    apply(width);
  });
})();
"""


def build_drawer(actions: dict[str, Callable[..., Any]]) -> None:
    """Create the model tree and, below it, the form of the selected node.

    Args:
        actions: Server callbacks by name.
    """
    forms = (
        ("geometry", "Geometry", _import_panel),
        ("materials", "Materials", _materials_panel),
        ("frame", "Reference plane", _frame_panel),
        ("grid", "Grid", _grid_panel),
        ("segments", "Segments", _segment_panel),
        ("zones", "Refinement", _zone_panel),
        ("apply", "Meshing", _apply_panel),
        ("results", "Results", _result_panel),
        ("sets", "Sets", _sets_panel),
        ("save", "Export", _save_panel),
    )
    client.Script(_RESIZE_SCRIPT.replace("__START__", str(DRAWER_WIDTH)))
    html.Div(
        id="drawer-guide",
        style=(
            "display:none;position:fixed;top:0;bottom:0;width:2px;margin-left:-1px;z-index:2000;"
            "background:rgb(var(--v-theme-primary));pointer-events:none"
        ),
    )
    html.Div(
        id="drawer-handle",
        title="Drag to change the width; double click to reset",
        style="position:absolute;top:0;right:0;bottom:0;width:6px;cursor:col-resize;z-index:10",
    )
    with html.Div(classes="d-flex flex-column", style="height:100%"):
        with html.Div(classes="py-1", style="flex:0 0 auto"):
            _tree_fold()
        with html.Div(v_show="!tree_folded", style="flex:0 0 auto;max-height:55%;overflow-y:auto"):
            _tree(actions)
        v3.VDivider()
        with html.Div(style="flex:1 1 0;overflow-y:auto"):
            for node, title, build in forms:
                with html.Div(v_show=f"node === '{node}'", classes="pa-4"):
                    html.Div(title, classes="text-subtitle-1 font-weight-bold mb-3")
                    build(actions)
