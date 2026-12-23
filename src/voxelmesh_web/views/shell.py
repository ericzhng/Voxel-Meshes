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
# Addresses relative to the page, so that they work behind a proxy.
DOWNLOAD_CGNS = "`files/mesh.cgns?token=${transfer_token}`"
DOWNLOAD_H5 = "`files/mesh.h5?token=${transfer_token}`"
DOWNLOAD_MESH = "`files/mesh.${export_format}?token=${transfer_token}`"  # the chosen format
DOWNLOAD_PROJECT = "utils.download('project.yaml', trigger('download_project'), 'text/yaml')"
# The browser reports its camera, so that a project reopens with the same view.
CAMERA = "(trame.refs.view ? trame.refs.view.getCamera() : null)"
_VIEWS = (
    ("iso", "Isometric view"),
    ("front", "Front: along +e₂"),
    ("back", "Back: along \u2212e₂"),
    ("left", "Left: along +e₁"),
    ("right", "Right: along \u2212e₁"),
    ("top", "Top: along \u2212e₃"),
    ("bottom", "Bottom: along +e₃"),
)
# Corners of the hexagon outline of an isometric cube in a 24 x 24 box, and the faces by name.
# The visible faces meet at O; the hidden ones are the parallelograms opposite them.
_CUBE = {
    "A": (12, 2.5),
    "B": (20.2, 7.25),
    "C": (20.2, 16.75),
    "D": (12, 21.5),
    "E": (3.8, 16.75),
    "F": (3.8, 7.25),
    "O": (12, 12),
}
_CUBE_FACES = {
    "top": "ABOF",
    "front": "FODE",
    "right": "OBCD",
    "back": "ABCO",
    "left": "AFEO",
    "bottom": "DEOC",
}


def _view_icon(name: str) -> str:
    """Small isometric cube icon (SVG) with the face seen in a standard view highlighted."""

    def points(corners: str) -> str:
        return " ".join(f"{_CUBE[c][0]},{_CUBE[c][1]}" for c in corners)

    parts = ['<svg width="24" height="24" viewBox="0 0 24 24" fill="none" aria-hidden="true">']
    if name == "iso":
        for corners, opacity in (("ABOF", 0.15), ("FODE", 0.4), ("OBCD", 0.7)):
            parts.append(
                f'<polygon points="{points(corners)}" fill="currentColor" '
                f'fill-opacity="{opacity}"/>'
            )
    else:
        hidden = name in ("back", "left", "bottom")
        parts.append(
            f'<polygon points="{points(_CUBE_FACES[name])}" fill="currentColor" '
            f'fill-opacity="{0.35 if hidden else 0.85}"/>'
        )
    stroke = 'stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"'
    parts.append(f'<polygon points="{points("ABCDEF")}" {stroke}/>')
    parts.append(f'<polyline points="{points("FOB")}" {stroke}/>')
    parts.append(f'<line x1="12" y1="12" x2="12" y2="21.5" {stroke}/>')
    parts.append("</svg>")
    return "".join(parts)


_PICK_HINTS = (
    "({set: 'Click or drag to select', region: 'Click the model inside the region', partition: "
    "{face: 'Click a hole or a face', edge: 'Click an edge', point: 'Click a point'}"
    "[line_pick_kind]})[pick_mode]"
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
        v3.VSpacer()
        v3.VFileInput(
            accept=ACCEPT,
            hide_input=True,
            prepend_icon="mdi-folder-open-outline",
            hide_details=True,
            density="compact",
            classes="flex-grow-0 mr-3 vm-upload",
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
                v3.VListItem(
                    title="Mesh (CGNS)", href=(DOWNLOAD_CGNS,), raw_attrs=['download="mesh.cgns"']
                )
                v3.VListItem(
                    title="Mesh, compact (HDF5)",
                    href=(DOWNLOAD_H5,),
                    raw_attrs=['download="mesh.h5"'],
                )
                v3.VListItem(title="Project settings (YAML)", click=DOWNLOAD_PROJECT)
                v3.VListItem(
                    title="Save mesh on this computer...",
                    click="node = 'save'",
                    v_if="!hosted",
                )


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


# Blender's axis colours: X red, Y green, Z blue.
_GIZMO_COLORS = ("#ff3352", "#8bdc00", "#2890ff")
_GIZMO_LABELS = ("X", "Y", "Z")
_GIZMO_SIZE = 96


def _axis_math(index: int) -> str:
    """MathML for the frame axis name e with subscript ``index + 1``."""
    return f"<math><msub><mi>e</mi><mn>{index + 1}</mn></msub></math>"


def _gizmo_svg() -> str:
    """Navigation gizmo in Blender's style.

    Ids 0-2 are the positive axes (line, lettered ball) and 3-5 the negative ones (small ring).
    """
    half = _GIZMO_SIZE // 2
    box = f"{-half} {-half} {_GIZMO_SIZE} {_GIZMO_SIZE}"
    parts = [f'<svg width="{_GIZMO_SIZE}" height="{_GIZMO_SIZE}" viewBox="{box}">']
    parts.append('<circle r="45" fill="#ffffff" fill-opacity="0.35"/>')
    for i, (color, label) in enumerate(zip(_GIZMO_COLORS, _GIZMO_LABELS, strict=True)):
        parts.append(
            f'<g id="gizmo-{i}"><line stroke="{color}" stroke-width="3" stroke-linecap="round"/>'
            f'<circle r="9" fill="{color}"/>'
            '<text text-anchor="middle" dy="4.5" font-size="12.5" font-weight="700" '
            f'fill="#1f2328" font-family="Arial,Helvetica,sans-serif">{label}</text></g>'
        )
        parts.append(
            f'<g id="gizmo-{i + 3}"><circle r="6" fill="{color}" fill-opacity="0.35" '
            f'stroke="{color}" stroke-width="1.5"/></g>'
        )
    parts.append("</svg>")
    return "".join(parts)


# Draws, as the browser camera sees the scene, the frame axes (state ``frame_axes``) like
# Blender's navigation gizmo and the tick labels of the grid (state ``grid_ticks``). The browser
# renders the scene itself, so this is done here and not by VTK.
_OVERLAY_SCRIPT = """
(() => {
  const reach = __REACH__;
  const colors = ["#c8353b", "#2f8a45", "#2f50c8"];
  let last = "", built = "", labels = [];
  const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
  const dot = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
  const unit = (a) => { const n = Math.hypot(...a) || 1; return a.map((v) => v / n); };
  const gizmo = (camera, axes, forward, right, up) => {
    if (!document.getElementById("gizmo-0")) return;
    const items = [];
    for (let i = 0; i < 3; i++) {
      const a = axes.slice(3 * i, 3 * i + 3);
      for (const sign of [1, -1]) {
        items.push({ id: sign > 0 ? i : i + 3, x: sign * dot(a, right) * reach,
                     y: -sign * dot(a, up) * reach, depth: sign * dot(a, forward) });
      }
    }
    items.sort((p, q) => q.depth - p.depth);  // far balls first, so near ones are drawn on top
    for (const { id, x, y, depth } of items) {
      const g = document.getElementById("gizmo-" + id);
      g.parentNode.appendChild(g);
      g.setAttribute("opacity", depth > 0.05 ? "0.6" : "1");
      const line = g.querySelector("line"), text = g.querySelector("text");
      if (line) { line.setAttribute("x2", x); line.setAttribute("y2", y); }
      g.querySelector("circle").setAttribute("transform", `translate(${x} ${y})`);
      if (text) text.setAttribute("transform", `translate(${x} ${y})`);
    }
  };
  // A tick such as "-2.5e-05" as MathML: a true minus sign and "-2.5 x 10^-5".
  const math = (text) => {
    const m = /^(-?)(\\d+(?:\\.\\d+)?)(?:e([+-]?)(\\d+))?(?: ([A-Za-z]+))?$/.exec(text);
    if (!m) return "";
    const sign = m[1] ? "<mo>\\u2212</mo>" : "";
    let body = sign + "<mn>" + m[2] + "</mn>";
    if (m[4] !== undefined) {
      const power = (m[3] === "-" ? "\\u2212" : "") + String(parseInt(m[4], 10));
      body += "<mo>\\u00d7</mo><msup><mn>10</mn><mn>" + power + "</mn></msup>";
    }
    if (m[5]) body += "<mtext>\\u2009" + m[5] + "</mtext>";
    return "<math><mrow>" + body + "</mrow></math>";
  };
  const ticks = (camera, list, forward, right, up, axes, center) => {
    const layer = document.getElementById("tick-layer");
    if (!layer) return;
    const key = JSON.stringify(list);
    if (key !== built || labels.length !== layer.children.length) {
      built = key;
      layer.replaceChildren();
      labels = list.map((tick) => {
        const el = document.createElement("span");
        el.innerHTML = math(tick.t);
        el.style.cssText = "position:absolute;font:13px 'Cambria Math','STIX Two Math',serif;" +
          "white-space:nowrap;" +
          "transform:translate(-50%,-50%);text-shadow:0 0 3px #fff,0 0 3px #fff,0 0 3px #fff;" +
          "color:" + colors[tick.a];
        layer.appendChild(el);
        return el;
      });
    }
    const w = layer.clientWidth, h = layer.clientHeight;
    const tangent = Math.tan(camera.viewAngle * Math.PI / 360);
    list.forEach((tick, i) => {
      const v = tick.p.map((c, k) => c - camera.position[k]);
      const depth = dot(v, forward);
      const half = camera.parallelProjection ? camera.parallelScale : depth * tangent;
      const el = labels[i];
      const visible = half > 0 && (depth > 0 || camera.parallelProjection);
      if (!visible) { el.style.display = "none"; return; }
      // Move the label off its grid line, away from the model, so that the labels of the
      // different axes do not pile up where the lines meet.
      const a = axes.slice(3 * tick.a, 3 * tick.a + 3);
      const dx = dot(a, right), dy = -dot(a, up), n = Math.hypot(dx, dy);
      if (n < 0.2) { el.style.display = "none"; return; }  // axis seen end on: labels coincide
      const c = tick.p.map((q, k) => q - center[k]);
      let nx = -dy / n, ny = dx / n;
      if (nx * dot(c, right) - ny * dot(c, up) < 0) { nx = -nx; ny = -ny; }
      el.style.display = "";
      el.style.left = ((dot(v, right) / (half * w / h) + 1) / 2 * w + 14 * nx) + "px";
      el.style.top = ((1 - dot(v, up) / half) / 2 * h + 14 * ny) + "px";
    });
  };
  const tick = () => {
    requestAnimationFrame(tick);
    const t = window.trame;
    const view = t && t.refs && t.refs.view;
    const camera = view && view.getCamera ? view.getCamera() : null;
    if (!camera || !t.state) return;
    const axes = t.state.get("frame_axes"), list = t.state.get("grid_ticks") || [];
    const center = t.state.get("grid_center") || [0, 0, 0];
    const layer = document.getElementById("tick-layer");
    const key = JSON.stringify([camera, axes, center, list, layer && layer.clientWidth,
                                layer && layer.clientHeight]);
    if (key === last) return;
    last = key;
    const forward = unit(camera.focalPoint.map((v, i) => v - camera.position[i]));
    const right = unit(cross(forward, camera.viewUp));
    const up = cross(right, forward);
    gizmo(camera, axes, forward, right, up);
    ticks(camera, list, forward, right, up, axes, center);
  };
  tick();
})();
"""


# The view reports a selection only once the pointer has moved, so a still click would be lost.
# This sends such a click to the server while something is being picked.
_STILL_CLICK_SCRIPT = """
(() => {
  let down = null;
  document.addEventListener("pointerdown", (e) => {
    const onCanvas = e.target && e.target.tagName === "CANVAS" && e.target.closest("#view-area");
    down = e.button === 0 && onCanvas ? [e.clientX, e.clientY, e.target] : null;
  }, true);
  // The release lands on the layer the view puts over its canvas, not on the canvas itself.
  document.addEventListener("pointerup", (e) => {
    const t = window.trame, start = down;
    down = null;
    if (!start || !t || !t.state || !t.state.get("pick_mode")) return;
    if (Math.hypot(e.clientX - start[0], e.clientY - start[1]) >= 1) return;
    const canvas = start[2];
    const view = t.refs && t.refs.view;
    if (!view || !view.getCamera) return;
    const box = canvas.getBoundingClientRect();
    const x = (e.clientX - box.left) * canvas.width / box.width;
    const y = (box.bottom - e.clientY) * canvas.height / box.height;
    t.trigger("pick_click", [[x, x, y, y], view.getCamera(), [canvas.width, canvas.height]]);
  }, true);
})();
"""


def build_view_overlays() -> None:
    """Frame axes gizmo at the bottom left of the 3D view and the grid tick labels."""
    client.Script(_OVERLAY_SCRIPT.replace("__REACH__", str(_GIZMO_SIZE * 11 // 32)))
    client.Script(_STILL_CLICK_SCRIPT)
    html.Div(
        v_if="model_info",
        id="tick-layer",
        style="position:absolute;inset:0;overflow:hidden;z-index:1;pointer-events:none",
    )
    html.Div(
        v_html=("gizmo_svg", _gizmo_svg()),
        v_if="model_info",
        title="Coordinate axes X, Y, Z",
        style="position:absolute;left:10px;bottom:10px;z-index:2;pointer-events:none",
    )
    html.Div(
        "{{ [grid_step, bbox_size].filter(Boolean).join('   ') }}",
        v_if="model_info && (grid_step || bbox_size)",
        classes="text-caption text-medium-emphasis",
        style="position:absolute;left:112px;bottom:14px;z-index:2;pointer-events:none",
    )


def _scale_menu() -> None:
    """Button with a small form that stretches the model along global X, Y and Z."""
    with v3.VMenu(close_on_content_click=False, v_if="source === 'file'"):
        with v3.Template(v_slot_activator="{ props }"):
            v3.VBtn(
                icon="mdi-resize",
                title="Scale the model along X, Y and Z",
                size="small",
                variant="text",
                v_bind="props",
                color=("scale_x != 1 || scale_y != 1 || scale_z != 1 ? 'primary' : undefined",),
            )
        with v3.VCard(width=240, classes="pa-3"):
            with html.Div(classes="d-flex align-center mb-2"):
                html.Span("Scale model", classes="text-subtitle-2")
                v3.VSpacer()
                v3.VBtn(
                    icon=("scale_lock ? 'mdi-link-variant' : 'mdi-link-variant-off'",),
                    title="Keep the three factors equal",
                    size="x-small",
                    variant="text",
                    color=("scale_lock ? 'primary' : undefined",),
                    click="scale_lock = !scale_lock",
                )
            for axis in "xyz":
                v3.VTextField(
                    v_model=(f"scale_{axis}",),
                    label=f"Along global {axis.upper()}",
                    type="number",
                    min=0,
                    step=0.1,
                    density="compact",
                    variant="outlined",
                    hide_details=True,
                    classes="mb-2",
                )
            html.Div(
                "About the origin, applied after unit conversion.",
                classes="text-caption text-medium-emphasis mb-2",
            )
            v3.VBtn(
                "Reset to 1",
                size="small",
                variant="tonal",
                block=True,
                disabled=("scale_x == 1 && scale_y == 1 && scale_z == 1",),
                click="scale_x = scale_y = scale_z = '1'",
            )


# ParaView's representation menu: labels and order.
_GEOM_ITEMS = [
    {"title": "Feature Edges", "value": "feature"},
    {"title": "Points", "value": "points"},
    {"title": "Surface", "value": "surface"},
    {"title": "Surface With Edges", "value": "edges"},
    {"title": "Wireframe", "value": "wire"},
]
_NO_VOLUME = _GEOM_ITEMS
_MESH_ITEMS = [*_GEOM_ITEMS[:4], {"title": "Volume", "value": "volume"}, _GEOM_ITEMS[4]]


def _js(items: list[dict[str, str]]) -> str:
    """JavaScript array literal with single quotes, so that it can sit in an HTML attribute."""
    body = ",".join(f"{{title:'{i['title']}',value:'{i['value']}'}}" for i in items)
    return f"[{body}]"


def _representation(model: str, items: str, **extra: Any) -> None:
    """ParaView-style Representation drop-down bound to the state key ``model``.

    ``items`` is a JavaScript expression, so that Volume can be left out in 2D.
    """
    v3.VSelect(
        v_model=(model,),
        items=(items,),
        density="compact",
        variant="outlined",
        hide_details=True,
        prepend_inner_icon="mdi-shape-outline",
        title="Representation",
        style="width:200px;flex:none",
        classes="mr-1",
        **extra,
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
        _representation(
            "mesh_mode",
            f"dimension == 3 ? {_js(_MESH_ITEMS)} : {_js(_NO_VOLUME)}",
            v_if="mesh_view",
        )
        _representation(
            "geom_mode",
            _js(_GEOM_ITEMS),
            v_if="!mesh_view && source == 'file' && !slice_enabled",
        )
        v3.VDivider(
            vertical=True,
            classes="mx-1",
            v_if="mesh_view || (source == 'file' && !slice_enabled)",
        )
        v3.VBtn(
            icon=("ortho ? 'mdi-perspective-less' : 'mdi-perspective-more'",),
            title=(
                "ortho ? 'Orthographic view: switch to perspective' "
                ": 'Perspective view: switch to orthographic'",
            ),
            size="small",
            variant="text",
            color=("ortho ? 'primary' : undefined",),
            v_if="dimension == 3 || (slice_enabled && !mesh_view)",
            click=(actions["projection"], f"[{CAMERA}]"),
        )
        _tool(
            "mdi-fit-to-screen-outline",
            "Fit the model in the window",
            v_if="dimension == 3 || (slice_enabled && !mesh_view)",
            click=(actions["fit"], f"[{CAMERA}]"),
        )
        v3.VDivider(
            vertical=True, classes="mx-1", v_if="dimension == 3 || (slice_enabled && !mesh_view)"
        )
        for name, tip in _VIEWS:
            with v3.VBtn(
                title=tip,
                size="small",
                variant="text",
                icon=True,
                v_if="dimension == 3 || (slice_enabled && !mesh_view)",
                click=(actions["view"], f"['{name}', {CAMERA}]"),
            ):
                html.Span(v_html=(f"view_icon_{name}", _view_icon(name)), style="display:flex")
        _tool(
            "mdi-fit-to-screen-outline",
            "Fit the model in the window",
            v_if="dimension == 2 && !(dimension == 3 || (slice_enabled && !mesh_view))",
            click=(actions["view"], f"['top', {CAMERA}]"),
        )
        v3.VDivider(vertical=True, classes="mx-1")
        _scale_menu()
        _tool(
            "mdi-grid",
            "Show grid lines",
            click="show_grid = !show_grid",
            color=("show_grid ? 'primary' : undefined",),
        )
        _tool(
            "mdi-cube-outline",
            "Show the bounding box of the model",
            click="show_bbox = !show_bbox",
            color=("show_bbox ? 'primary' : undefined",),
        )
        _tool(
            "mdi-vector-polyline",
            "Show the CAD edges of the model over the mesh",
            disabled=("!mesh_view",),
            click="show_overlay = !show_overlay",
            color=("show_overlay ? 'primary' : undefined",),
        )
        _tool(
            "mdi-layers-outline",
            "Show the cut plane and a ghost of the body",
            v_if="slice_enabled && !mesh_view",
            click="slice_preview = !slice_preview",
            color=("slice_preview ? 'primary' : undefined",),
        )
        v3.VDivider(vertical=True, classes="mx-1", v_if="dimension == 3")
        _tool(
            "mdi-content-cut",
            "Cut the mesh open",
            v_if="dimension == 3",
            disabled=("!mesh_view",),
            click="clip_enabled = !clip_enabled",
            color=("clip_enabled ? 'primary' : undefined",),
        )
    with (
        html.Div(
            style="position:absolute;top:66px;left:12px;z-index:2;width:240px",
            v_if="clip_enabled && mesh_view && dimension == 3",
        ),
        v3.VCard(elevation=2, classes="pa-3"),
    ):
        with v3.VBtnToggle(
            v_model=("clip_axis",), mandatory=True, density="compact", color="primary"
        ):
            for index in range(3):
                with v3.VBtn(value=(str(index),), size="small"):
                    html.Span(v_html=(f"'{_axis_math(index)}'",))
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
    with html.Div(
        v_if="mesh_view && mesh_note",
        style="position:absolute;left:12px;bottom:12px;z-index:2;pointer-events:none",
    ):
        v3.VChip("{{ mesh_note }}", size="small", variant="flat", color="surface")
    _build_legend()


def _build_legend() -> None:
    """Colour scale of the inside fraction.

    Drawn by the page: the VTK colour bar is not redrawn reliably in the browser view.
    """
    # Samples of the viridis map used by the mesh, top (1) to bottom (0).
    colors = "#fde725, #5ec962, #21918c, #3b528b, #440154"
    corner = "position:absolute;right:12px;bottom:12px;z-index:2"
    by_material = "material_legend.length && color_by === 'material'"
    with (
        html.Div(style=corner, v_if=f"mesh_view && {by_material}"),
        v3.VCard(elevation=2, classes="pa-3 text-caption", max_height=240),
    ):
        html.Div("Material", classes="mb-2")
        with html.Div(v_for="m in material_legend", key="m.name", classes="d-flex align-center"):
            v3.VIcon("mdi-square", color=("m.color",), size="small", classes="mr-1")
            html.Span("{{ m.name }}")
    with (
        html.Div(style=corner, v_if=f"mesh_view && !({by_material})"),
        v3.VCard(elevation=2, classes="pa-3 text-caption"),
    ):
        html.Div("Inside fraction", classes="mb-2")
        with html.Div(classes="d-flex justify-center", style="height:140px"):
            html.Div(style=f"width:14px;background:linear-gradient({colors})")
            with html.Div(classes="d-flex flex-column justify-space-between ml-2"):
                for text in ("1.0", "0.5", "0.0"):
                    html.Span(text)


def build_status_bar(actions: dict[str, Callable[..., Any]]) -> None:
    """Latest message, mesh size, surface check and progress; errors pop up above it."""
    with v3.VFooter(app=True, height=30, classes="px-4 text-caption border-t"):
        html.Span(
            "{{ message || (model_info ? 'Ready' : 'No model loaded') }}", classes="text-no-wrap"
        )
        v3.VProgressLinear(
            v_model=("progress",),
            v_if="busy",
            color="primary",
            style="max-width:200px",
            classes="ml-4",
        )
        v3.VBtn(
            "Cancel",
            v_if="busy",
            click=actions["cancel"],
            size="x-small",
            variant="tonal",
            classes="ml-3",
        )
        v3.VSpacer()
        v3.VChip(
            "{{ ortho ? 'Orthographic' : 'Perspective' }}",
            v_if="model_info",
            size="x-small",
            variant="tonal",
            prepend_icon=("ortho ? 'mdi-perspective-less' : 'mdi-perspective-more'",),
            title="Camera projection of the 3D view",
            classes="mr-3",
        )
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
