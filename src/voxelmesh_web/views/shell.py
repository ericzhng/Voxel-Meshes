r"""Module: voxelmesh_web.views.shell

Description: Window frame around the panels: toolbar, view controls and status bar.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-20
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from collections.abc import Callable
from typing import Any

from trame.widgets import client, html
from trame.widgets import vuetify3 as v3

ACCEPT = ".step,.stp,.iges,.igs,.brep,.stl,.obj,.3mf"
DOWNLOAD_CGNS = "utils.download('mesh.cgns', trigger('download_cgns'), 'application/octet-stream')"
DOWNLOAD_PROJECT = "utils.download('project.yaml', trigger('download_project'), 'text/yaml')"
# The browser reports its camera, so that a project reopens with the same view.
CAMERA = "(trame.refs.view ? trame.refs.view.getCamera() : null)"
_VIEWS = (
    ("iso", "Isometric view"),
    ("front", "Front: along +e2"),
    ("back", "Back: along -e2"),
    ("left", "Left: along +e1"),
    ("right", "Right: along -e1"),
    ("top", "Top: along -e3"),
    ("bottom", "Bottom: along +e3"),
)
_PICK_HINTS = (
    "({set: 'Click or drag to select', normal: 'Click a planar face', "
    "direction: 'Click near an edge', partition: 'Click a planar face'})[pick_mode]"
)


def build_toolbar(actions: dict[str, Callable[..., Any]]) -> None:
    """Title, file, meshing and export actions.

    Args:
        actions: Server callbacks by name.
    """
    with v3.VAppBar(density="compact", color="blue-grey-darken-4", flat=True):
        v3.VIcon("mdi-cube-scan", classes="ml-4 mr-2")
        html.Span("Voxel Meshes", classes="text-subtitle-1 font-weight-medium mr-4")
        _project_menu(actions)
        html.Span(
            "{{ project_name || 'Untitled project' }}{{ unsaved ? ' (unsaved)' : '' }}",
            classes="text-body-2 mr-4",
        )
        html.Span("{{ model_name }}", classes="text-body-2", style="opacity:0.75")
        v3.VSpacer()
        v3.VFileInput(
            v_model=("upload", None),
            accept=ACCEPT,
            hide_input=True,
            prepend_icon="mdi-folder-open-outline",
            hide_details=True,
            density="compact",
            classes="flex-grow-0 mr-3",
            title="Open a model file",
        )
        v3.VBtn(
            "Generate mesh",
            prepend_icon="mdi-play",
            variant="flat",
            color="light-blue-darken-2",
            click=actions["apply"],
            disabled=("busy || !model_info",),
            loading=("busy",),
            classes="mr-2",
        )
        with v3.VMenu():
            with v3.Template(v_slot_activator="{ props }"):
                v3.VBtn(
                    "Export",
                    prepend_icon="mdi-download",
                    v_bind="props",
                    disabled=("!stats.length",),
                    classes="mr-2",
                )
            with v3.VList(density="compact"):
                v3.VListItem(title="Mesh (CGNS)", click=DOWNLOAD_CGNS)
                v3.VListItem(title="Project settings (YAML)", click=DOWNLOAD_PROJECT)
                v3.VListItem(title="Save mesh on this computer...", click="node = 'save'")


def _project_menu(actions: dict[str, Callable[..., Any]]) -> None:
    with v3.VMenu():
        with v3.Template(v_slot_activator="{ props }"):
            v3.VBtn(
                "Project",
                prepend_icon="mdi-folder-cog-outline",
                v_bind="props",
                disabled=("busy",),
                classes="mr-3",
            )
        with v3.VList(density="compact"):
            v3.VListItem(
                title="New",
                prepend_icon="mdi-file-plus-outline",
                click="unsaved ? (pending = '', dialog = 'discard') : trigger('project_new')",
            )
            v3.VListItem(
                title="Open...",
                prepend_icon="mdi-folder-open-outline",
                click=actions["project_list"],
            )
            v3.VListItem(
                title="Save",
                prepend_icon="mdi-content-save-outline",
                v_if="project_name",
                click=(actions["project_save"], f"[project_name, {CAMERA}, true]"),
            )
            v3.VListItem(
                title="Save as...",
                prepend_icon="mdi-content-save-edit-outline",
                click="new_name = project_name; existing_name = ''; dialog = 'saveas'",
            )


def build_project_dialogs(actions: dict[str, Callable[..., Any]]) -> None:
    """Dialogs to open, name and discard projects.

    Args:
        actions: Server callbacks by name.
    """
    with (
        v3.VDialog(model_value=("dialog === 'open'",), update_modelValue="dialog = ''", width=460),
        v3.VCard(title="Open project", subtitle=("projects_dir",)),
    ):
        with v3.VCardText():
            html.Div("No saved projects yet.", v_if="!project_list.length")
            with v3.VList(density="compact", max_height=360):
                v3.VListItem(
                    v_for="p in project_list",
                    key="p.name",
                    title=("p.name",),
                    subtitle=("p.modified + (p.model ? ', ' + p.model : '')",),
                    prepend_icon="mdi-folder-outline",
                    click=(
                        "unsaved ? (pending = p.name, dialog = 'discard') "
                        ": trigger('project_open', [p.name])"
                    ),
                )
        with v3.VCardActions():
            v3.VSpacer()
            v3.VBtn("Cancel", click="dialog = ''")
    with (
        v3.VDialog(
            model_value=("dialog === 'saveas'",), update_modelValue="dialog = ''", width=460
        ),
        v3.VCard(title="Save project as", subtitle=("projects_dir",)),
    ):
        save = (actions["project_save"], f"[new_name, {CAMERA}, existing_name === new_name]")
        with v3.VCardText():
            v3.VTextField(
                v_model=("new_name",),
                label="Project name",
                autofocus=True,
                density="compact",
                variant="outlined",
                hide_details=True,
                keyup_enter=save,
            )
            html.Div(
                "A project with this name exists. Save again to replace it.",
                v_if="existing_name && existing_name === new_name",
                classes="text-body-2 text-error mt-2",
            )
        with v3.VCardActions():
            v3.VSpacer()
            v3.VBtn("Cancel", click="dialog = ''")
            v3.VBtn(
                "{{ existing_name && existing_name === new_name ? 'Replace' : 'Save' }}",
                color="primary",
                disabled=("!new_name || !new_name.trim()",),
                click=save,
            )
    with (
        v3.VDialog(
            model_value=("dialog === 'discard'",), update_modelValue="dialog = ''", width=420
        ),
        v3.VCard(title="Discard unsaved changes?"),
    ):
        v3.VCardText("The current settings have not been saved to a project.")
        with v3.VCardActions():
            v3.VSpacer()
            v3.VBtn("Cancel", click="dialog = ''")
            v3.VBtn(
                "Discard",
                color="error",
                click=(
                    "dialog = ''; pending ? trigger('project_open', [pending]) "
                    ": trigger('project_new')"
                ),
            )


_GIZMO_COLORS = ("#e5484d", "#46a758", "#3e63dd")  # e1, e2, e3: red, green, blue
_GIZMO_SIZE = 64


def _gizmo_svg() -> str:
    half = _GIZMO_SIZE // 2
    box = f"{-half} {-half} {_GIZMO_SIZE} {_GIZMO_SIZE}"
    parts = [f'<svg width="{_GIZMO_SIZE}" height="{_GIZMO_SIZE}" viewBox="{box}">']
    parts.append('<circle r="30" fill="#ffffff" fill-opacity="0.35"/>')
    for i, color in enumerate(_GIZMO_COLORS):
        parts.append(
            f'<g id="gizmo-{i}"><line stroke="{color}" stroke-width="2.5" stroke-linecap="round"/>'
            f'<circle r="7" fill="{color}"/>'
            '<text text-anchor="middle" dy="3.5" font-size="10" font-weight="700" fill="#fff" '
            f'font-family="sans-serif">{i + 1}</text></g>'
        )
    parts.append("</svg>")
    return "".join(parts)


# Draws the frame axes (state ``frame_axes``) as seen by the browser camera, like Blender's
# navigation gizmo. The browser renders the scene itself, so it is done here and not by VTK.
_GIZMO_SCRIPT = """
(() => {
  const reach = 22;
  let last = "";
  const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
  const dot = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
  const unit = (a) => { const n = Math.hypot(...a) || 1; return a.map((v) => v / n); };
  const tick = () => {
    requestAnimationFrame(tick);
    const t = window.trame;
    const view = t && t.refs && t.refs.view;
    const camera = view && view.getCamera ? view.getCamera() : null;
    const axes = t && t.state ? t.state.get("frame_axes") : null;
    if (!camera || !axes || !document.getElementById("gizmo-0")) return;
    const key = JSON.stringify([camera.position, camera.focalPoint, camera.viewUp, axes]);
    if (key === last) return;
    last = key;
    const forward = unit(camera.focalPoint.map((v, i) => v - camera.position[i]));
    const right = unit(cross(forward, camera.viewUp));
    const up = cross(right, forward);
    const items = [0, 1, 2].map((i) => {
      const a = axes.slice(3 * i, 3 * i + 3);
      return { i, x: dot(a, right) * reach, y: -dot(a, up) * reach, depth: dot(a, forward) };
    });
    items.sort((p, q) => q.depth - p.depth);  // far axes first, so near ones are drawn on top
    for (const { i, x, y, depth } of items) {
      const g = document.getElementById("gizmo-" + i);
      g.parentNode.appendChild(g);
      g.setAttribute("opacity", depth > 0.05 ? "0.55" : "1");
      const line = g.querySelector("line");
      line.setAttribute("x2", x); line.setAttribute("y2", y);
      g.querySelector("circle").setAttribute("transform", `translate(${x} ${y})`);
      g.querySelector("text").setAttribute("transform", `translate(${x} ${y})`);
    }
  };
  tick();
})();
"""


def build_axes_gizmo() -> None:
    """Small frame axes at the bottom left of the 3D view; they turn with the camera."""
    client.Script(_GIZMO_SCRIPT)
    html.Div(
        v_html=("gizmo_svg", _gizmo_svg()),
        v_if="model_info",
        title="Frame axes 1, 2, 3 = e1, e2, e3",
        style="position:absolute;left:10px;bottom:10px;z-index:2;pointer-events:none",
    )
    html.Div(
        "{{ grid_step }}",
        v_if="model_info && grid_step",
        classes="text-caption text-medium-emphasis",
        style="position:absolute;left:80px;bottom:12px;z-index:2;pointer-events:none",
    )


def _tool(icon: str, tip: str, **extra: Any) -> None:
    v3.VBtn(icon=icon, title=tip, size="small", variant="text", **extra)


def build_view_tools(actions: dict[str, Callable[..., Any]]) -> None:
    """Floating buttons, clip controls, pick hint and empty state over the 3D view.

    Args:
        actions: Server callbacks by name.
    """
    with (
        html.Div(style="position:absolute;top:12px;left:12px;z-index:2", v_if="model_info"),
        v3.VCard(elevation=2, classes="d-flex align-center pa-1"),
    ):
        for name, tip in _VIEWS:
            v3.VBtn(
                name,
                title=tip,
                size="small",
                variant="text",
                min_width=40,
                classes="px-2",
                v_if="dimension == 3",
                click=(actions["view"], f"['{name}']"),
            )
        _tool(
            "mdi-fit-to-screen-outline",
            "Fit the model in the window",
            v_if="dimension == 2",
            click=(actions["view"], "['top']"),
        )
        v3.VDivider(vertical=True, classes="mx-1")
        _tool(
            "mdi-axis-arrow-lock",
            "Align the coordinate frame and grid with the model",
            click=actions["align"],
        )
        _tool(
            "mdi-grid",
            "Show grid lines",
            click="show_grid = !show_grid",
            color=("show_grid ? 'primary' : undefined",),
        )
        _tool(
            "mdi-vector-polyline",
            "Show the CAD outline over the mesh",
            click="show_overlay = !show_overlay",
            color=("show_overlay ? 'primary' : undefined",),
        )
        _tool(
            "mdi-content-cut",
            "Cut the mesh open",
            v_if="dimension == 3",
            disabled=("!stats.length",),
            click="clip_enabled = !clip_enabled",
            color=("clip_enabled ? 'primary' : undefined",),
        )
    with (
        html.Div(
            style="position:absolute;top:66px;left:12px;z-index:2;width:240px",
            v_if="clip_enabled && stats.length && dimension == 3",
        ),
        v3.VCard(elevation=2, classes="pa-3"),
    ):
        with v3.VBtnToggle(
            v_model=("clip_axis",), mandatory=True, density="compact", color="primary"
        ):
            for index, name in enumerate(("e1", "e2", "e3")):
                v3.VBtn(name, value=(str(index),), size="small")
        v3.VSlider(
            v_model=("clip_position",),
            min=0,
            max=1,
            step=0.02,
            density="compact",
            hide_details=True,
        )
    with html.Div(
        style="position:absolute;top:12px;left:50%;transform:translateX(-50%);z-index:2",
        v_if="pick_mode",
    ):
        v3.VChip(
            "{{ " + _PICK_HINTS + " }}",
            color="primary",
            variant="flat",
            closable=True,
            click_close="pick_mode = ''",
        )
    with html.Div(
        v_if="!model_info",
        style="position:absolute;inset:0;z-index:1;pointer-events:none",
        classes="d-flex flex-column align-center justify-center text-medium-emphasis",
    ):
        v3.VIcon("mdi-cube-outline", size=64, classes="mb-3")
        html.Div("Open a model to start", classes="text-h6")
        html.Div("STEP, IGES, BREP, STL, OBJ or 3MF", classes="text-body-2")
    _build_legend()


def _build_legend() -> None:
    """Colour scale of the inside fraction.

    Drawn by the page: the VTK colour bar is not redrawn reliably in the browser view.
    """
    # Samples of the viridis map used by the mesh, top (1) to bottom (0).
    colors = "#fde725, #5ec962, #21918c, #3b528b, #440154"
    with (
        html.Div(style="position:absolute;right:12px;bottom:12px;z-index:2", v_if="stats.length"),
        v3.VCard(elevation=2, classes="pa-3 text-caption"),
    ):
        html.Div("Inside fraction", classes="mb-2")
        with html.Div(classes="d-flex justify-center", style="height:140px"):
            html.Div(style=f"width:14px;background:linear-gradient({colors})")
            with html.Div(classes="d-flex flex-column justify-space-between ml-2"):
                for text in ("1.0", "0.5", "0.0"):
                    html.Span(text)


def build_status_bar() -> None:
    """Latest message, mesh size, surface check and progress; errors pop up above it."""
    with v3.VFooter(app=True, height=30, classes="px-4 text-caption border-t"):
        html.Span("{{ message || (model_info ? 'Ready' : 'No model loaded') }}")
        v3.VProgressLinear(
            v_model=("progress",),
            v_if="busy",
            color="primary",
            style="max-width:200px",
            classes="ml-4",
        )
        v3.VSpacer()
        html.Span("{{ model_info }}", classes="mr-4")
        v3.VChip(
            "{{ watertight }}",
            v_if="watertight",
            size="x-small",
            color=("watertight === 'not watertight' ? 'red' : 'green'",),
        )
    with v3.VSnackbar(
        model_value=("error !== ''",),
        color="red-darken-2",
        timeout=-1,
        location="bottom",
        multi_line=True,
    ):
        html.Span("{{ error }}")
        with v3.Template(v_slot_actions=True):
            v3.VBtn("Close", click="error = ''", variant="text")
