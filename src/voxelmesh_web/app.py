r"""Module: voxelmesh_web.app

Description: trame server: layout, callbacks and the meshing thread.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import asyncio
import logging
import threading
from collections.abc import Callable
from typing import Any

from trame.app import get_server
from trame.app.file_upload import ClientFile
from trame.ui.vuetify3 import VAppLayout
from trame.widgets import client, html
from trame.widgets import vtk as vtk_widgets
from trame.widgets import vuetify3 as v3
from trame_server.utils import asynchronous

from voxelmesh import api
from voxelmesh_web import picking
from voxelmesh_web.controller import (
    DRAWER_WIDTH,
    GEOMETRY_KEYS,
    GRID_NODES,
    MESH_NODES,
    VIEW_KEYS,
    Controller,
)
from voxelmesh_web.jobs import CancelledError, ProcessRunner, Runner
from voxelmesh_web.mathml import to_mathml
from voxelmesh_web.render import CameraState, Scene
from voxelmesh_web.state import (
    FORMULA_KEYS,
    REFERENCE_LINE_ITEMS,
    REFERENCE_TILT_ITEMS,
    WINDOW_KEYS,
    default_state,
    fit_reference,
    formula_region,
    mesh_dimension,
)
from voxelmesh_web.views import (
    build_drawer,
    build_project_dialogs,
    build_status_bar,
    build_toolbar,
    build_view_overlays,
    build_view_tools,
)

_log = logging.getLogger(__name__)

# Mouse bindings of the browser view: wheel zooms and middle button pans in both.
_COMMON_CONTROLS = [
    {"button": 2, "action": "Pan"},
    {"button": 3, "action": "Zoom", "scrollEnabled": True},
]
_MOVE_CONTROLS = [
    {"button": 1, "action": "Rotate"},
    {"button": 1, "action": "Pan", "shift": True},
    {"button": 1, "action": "Zoom", "control": True},
    {"button": 1, "action": "Roll", "alt": True},
    *_COMMON_CONTROLS,
]
_SELECT_CONTROLS = [{"button": 1, "action": "Select"}, *_COMMON_CONTROLS]
# Vuetify indents tree levels far more than a narrow panel can afford.
_STYLE = """
.vm-tree .v-list-group__items .v-list-item { padding-inline-start: 28px !important; }
.vm-tree .v-list-item__spacer { width: 12px !important; }
.vm-tree .v-list-item {
  min-height: 28px !important; margin-bottom: 0 !important;
  padding-top: 0 !important; padding-bottom: 0 !important;
}
.vm-tree .v-list-item .v-icon { font-size: 20px; }
/* The 3D canvas is cleared whenever it is resized, so the panel must not animate its width. */
.v-navigation-drawer, .v-main { transition: none !important; }
"""
_FRAME_SECONDS = 0.025  # pause between the poses of a view change (about 40 per second)
_DISPLAY_KEYS = (
    "clip_enabled",
    "clip_axis",
    "clip_position",
    "show_overlay",
    "slice_preview",
    "geom_mode",
    "mesh_mode",
    "show_pinch",
    "show_thin",
    "color_by",
    "show_grid",
    "show_bbox",
    "show_reference",
)
_FORM_KEYS = (
    "ref_plane",
    "ref_tilt_axis",
    "ref_tilt",
    "ref_line",
    "ref_spin",
    "h",
    "n",
    "auto_snap",
    "spacing",
    "multiple_of",
    "bp_e1",
    "bp_e2",
    "bp_e3",
    "segments",
    "refinement",
    "materials",
)


def create_server(
    name: str = "voxelmesh", runner: Runner | None = None, mesher: Runner | None = None
) -> tuple[Any, Controller]:
    """Build the trame server with its layout; does not start it.

    Args:
        name: trame server name.
        runner: Imports geometry; this process by default.
        mesher: Meshes; this process by default.

    Returns:
        The server and the session controller behind it.
    """
    server: Any = get_server(name, client_type="vue3")
    state, ctrl = server.state, server.controller
    scene = Scene()
    view: dict[str, Any] = {}

    def refresh() -> None:
        if "view" not in view:
            return
        view["view"].update()
        if scene.camera_moved:
            view["view"].push_camera()
            scene.camera_moved = False

    session = Controller(state, scene, refresh, runner=runner, mesher=mesher)
    state.update(
        {
            "move_controls": _MOVE_CONTROLS,
            "select_controls": _SELECT_CONTROLS,
            "scale_lock": False,
            "tree_folded": False,  # the model tree hidden, to give the form its height
            "grid_section": "preview",  # the open section of the Grid form
            "line_how": "value",  # fix lines by typing a position or by picking
            "seg_type": "uniform",
            "seg_n": "",
            "seg_h": "",
            "seg_start": "",
            "seg_end": "",
            "seg_expr": "1 + 4*(s - 0.5)**2",
            "seg_href": "",
            "zone_kind": "plane",
            "zone_value": "{axis: e1, coordinate: 0}",
            "zone_h_min": "",
            "zone_d_min": "0",
            "zone_d_max": "",
            "project_path": "",
            "settings_upload": None,
            "formula_preview": formula_region(default_state())[0],
            "formula_math": to_mathml(formula_region(default_state())[0]),
        }
    )

    def add_segment() -> None:
        kind = state.seg_type
        fields = {"n": state.seg_n}
        if kind == "uniform":
            fields["h"] = state.seg_h
        elif kind == "end_spacing":
            fields.update(start=state.seg_start, end=state.seg_end)
        else:
            fields.update(h=state.seg_expr, h_ref=state.seg_href)
        segment = {"axis": state.seg_axis, "type": kind}
        segment.update({k: v for k, v in fields.items() if str(v).strip()})
        session.add_segment(segment, state.seg_from, state.seg_to)

    def project_new() -> None:
        if state.busy:
            return
        session.guard(session.new_project)
        state.upload = None
        state.dialog = ""

    def project_list() -> None:
        session.guard(session.refresh_projects)
        state.dialog = "open"

    def project_save(name: str, camera: Any = None, overwrite: bool = False) -> None:
        def save() -> None:
            if session.save_project(name, camera, overwrite):
                state.dialog = state.existing_name = ""
            else:
                state.existing_name = name
                state.dialog = "saveas"

        if not state.busy:
            session.guard(save)

    def project_open(name: str) -> None:
        if state.busy:
            return
        opened: list[Any] = []
        with state:
            state.dialog, state.upload = "", None
            session.guard(lambda: opened.append(session.load_saved(name)))
        # Run the change handlers of the restored settings before meshing: they drop the mesh.
        state.flush()
        if not opened or state.error:
            return
        saved = opened[0]

        async def restore() -> None:
            if saved.meshed:
                await mesh()
            with state:
                session.restore_camera(saved.camera)
                session.check_unsaved()

        asynchronous.create_task(restore())

    def apply() -> None:
        # A task, so that the server keeps answering: Cancel would otherwise wait for the mesh.
        if not state.busy:
            state.busy = True
            asynchronous.create_task(mesh())

    async def mesh() -> None:
        loop = asyncio.get_running_loop()

        def show(value: float, stage: str) -> None:
            with state:
                state.progress = 100 * value
                state.message = stage

        def progress(value: float, stage: str) -> None:
            loop.call_soon_threadsafe(show, value, stage)

        with state:
            state.busy, state.error, state.progress = True, "", 0
            state.message = "Generating the mesh..."
        try:
            job = session.prepare()
            geometry = session.geometry
            result = await loop.run_in_executor(
                None,
                lambda: session.mesher.call(api.run, job, geometry=geometry, progress=progress),
            )
            with state:
                if session.is_current(job, geometry):
                    session.finish(result)
                    state.message = f"Mesh ready: {result.mesh.n_cells:,} cells"
                    state.node = "results"
                else:
                    state.message = "Settings changed while meshing: generate the mesh again"
        except CancelledError:
            with state:
                state.message = "Meshing cancelled"
        except (OSError, ValueError) as exc:
            _log.warning("%s", exc)
            with state:
                state.error = str(exc)
                state.message = "Meshing failed"
        finally:
            with state:
                state.busy = False

    def guarded(action: Any) -> Any:
        def call(*args: Any) -> None:
            session.guard(lambda: action(*args))

        return call

    animation: list[asyncio.Task[None]] = []

    async def play(poses: list[CameraState]) -> None:
        for pose in poses:
            scene.apply_camera(pose)
            refresh()
            await asyncio.sleep(_FRAME_SECONDS)

    def animate(make_poses: Callable[[], list[CameraState]]) -> None:
        """Play the camera poses of ``make_poses``, replacing a running animation."""
        while animation:
            animation.pop().cancel()
        state.error = ""
        try:
            poses = make_poses()
        except (OSError, ValueError) as exc:
            state.error = str(exc)
            return
        if len(poses) > 1:
            animation.append(asynchronous.create_task(play(poses)))
        else:
            refresh()

    def animate_view(name: str, camera: dict[str, Any] | None = None) -> None:
        """Turn the camera to a standard view, from where the browser view is now."""
        animate(lambda: session.view_frames(name, camera))

    def animate_fit(camera: dict[str, Any] | None = None) -> None:
        """Move the camera to see the whole model, keeping the direction."""
        animate(lambda: session.fit_frames(camera))

    actions = {
        "add_segment": guarded(add_segment),
        "add_zone": guarded(
            lambda: session.add_refinement(
                state.zone_kind,
                state.zone_value,
                state.zone_h_min,
                state.zone_d_min,
                state.zone_d_max,
            )
        ),
        "remove": guarded(session.remove),
        "use_suggested": guarded(session.use_suggested_size),
        "set_material": guarded(session.set_material),
        "add_line": guarded(session.add_line),
        "remove_line": guarded(session.remove_line),
        "apply": apply,
        "cancel": lambda: session.mesher.cancel(),
        "check": guarded(session.check_watertight),
        "add_rule": guarded(session.add_rule_set),
        "add_picked": guarded(session.add_picked_set),
        "clear_picked": guarded(session.clear_picked),
        "rename": guarded(session.rename_set),
        "save": guarded(session.save),
        "open_project": guarded(lambda: session.open_project(state.project_path)),
        "view": animate_view,
        "fit": animate_fit,
        "projection": guarded(session.toggle_projection),
        "reference_default": guarded(session.reset_reference),
    }

    server.trigger("project_new")(project_new)
    server.trigger("project_open")(project_open)
    actions.update(project_list=project_list, project_save=project_save)

    @state.change(*default_state(), *VIEW_KEYS)
    def on_settings(**_: Any) -> None:
        session.check_unsaved()

    @state.change("slice_axis")
    def on_slice_axis(**_: Any) -> None:
        session.guard(session.set_slice_axis)

    @state.change("slice_pos")
    def on_slice_position(**_: Any) -> None:
        session.guard(session.set_slice_position)

    @state.change("slice_enabled")
    def on_slice_enabled(**_: Any) -> None:
        session.guard(session.centre_slice)

    @state.change("ref_plane")
    def on_reference_plane(ref_plane: str, **_: Any) -> None:
        # The tilt axis must lie in the plane.
        if ref_plane not in REFERENCE_TILT_ITEMS:
            return
        state.ref_tilt_axis_items = REFERENCE_TILT_ITEMS[ref_plane]
        state.ref_line_items = REFERENCE_LINE_ITEMS[ref_plane]
        for key, value in fit_reference(ref_plane, state.ref_tilt_axis, state.ref_line).items():
            state[key] = value

    @state.change("seg_region")
    def on_region(seg_region: str, **_: Any) -> None:
        if seg_region:
            state.seg_from, state.seg_to = seg_region.split(",")

    @state.change("seg_axis")
    def on_segment_axis(**_: Any) -> None:
        state.seg_region = state.seg_from = state.seg_to = ""

    @state.change("source", "model_dim", "slice_enabled")
    def on_model_kind(**_: Any) -> None:
        state.dimension = mesh_dimension(state.source, state.model_dim, state.slice_enabled)

    shape = state.formula_shape

    @state.change(*FORMULA_KEYS)
    def on_formula(**_: Any) -> None:
        nonlocal shape
        values = {key: state[key] for key in FORMULA_KEYS}
        try:
            f_text = formula_region(values)[0]
            state.formula_preview = f_text
            state.formula_math = to_mathml(f_text)
            if state.formula_shape == "custom" and shape != "custom":
                # Start the custom formula from the shape that was shown.
                keep = {
                    "formula_shape": shape,
                    "ref_plane": state.ref_plane,
                    "ref_spin": state.ref_spin,
                }
                f, box = formula_region({**values, **keep}, in_frame=True)
                state.implicit_f = f
                for key, value in zip(WINDOW_KEYS, box, strict=True):
                    state[key] = f"{value:.6g}"
        except ValueError as exc:
            state.formula_preview = str(exc)
            state.formula_math = ""
        shape = state.formula_shape

    @state.change("upload")
    def on_upload(upload: Any = None, **_: Any) -> None:
        if upload:
            file = ClientFile(upload)
            file_name, content = file.name, file.content
            if file_name is None or content is None:
                state.error = "The uploaded file could not be read"
                return
            session.guard(lambda: session.upload(file_name, bytes(content)))
            # Clear the input so the name is not repeated and the same file can be sent again.
            state.upload = None

    @state.change("settings_upload")
    def on_settings_upload(settings_upload: Any = None, **_: Any) -> None:
        if settings_upload:
            content = ClientFile(settings_upload).content
            if content is None:
                state.error = "The settings file could not be read"
                return
            session.guard(lambda: session.upload_settings(bytes(content)))
            state.settings_upload = None

    scales = {"scale_x": "1", "scale_y": "1", "scale_z": "1"}

    @state.change("scale_x", "scale_y", "scale_z")
    def on_scale(**_: Any) -> None:
        # With the lock on, the factor that was just edited sets the other two.
        current = {key: str(state[key]) for key in scales}
        changed = [key for key in scales if current[key] != scales[key]]
        scales.update(current)
        if state.scale_lock and len(changed) == 1:
            value = current[changed[0]]
            for key in scales:
                if current[key] != value:
                    scales[key] = value
                    state[key] = value

    @state.change(*_FORM_KEYS)
    def on_form(**_: Any) -> None:
        if session.geometry is None:
            return

        def update() -> None:
            if session.result is not None:
                state.message = "Settings changed: generate the mesh again"
            session.result = None
            state.stats = []
            session.preview_grid()
            session.redraw()

        session.guard(update)

    reload_ticket = 0

    @state.change(*GEOMETRY_KEYS)
    async def on_input(**_: Any) -> None:
        # Reload the model once the user pauses; typed fields fire on every keystroke.
        nonlocal reload_ticket
        reload_ticket += 1
        ticket = reload_ticket
        await asyncio.sleep(0.5)
        if ticket == reload_ticket and session.needs_load():
            with state:
                session.guard(session.load)

    @state.change(*_DISPLAY_KEYS)
    def on_display(**_: Any) -> None:
        session.guard(session.redraw)

    @state.change("seg_from", "seg_to")
    def on_region_ends(**_: Any) -> None:
        if state.node == "segments":
            session.guard(session.redraw)  # the region of the form is highlighted

    shown_node = state.node

    @state.change("node")
    def on_node(node: str, **_: Any) -> None:
        nonlocal shown_node
        state.pick_mode = ""  # picking belongs to the form that started it

        def step(name: str) -> str:
            return "grid" if name in GRID_NODES else name

        # The reference and the fixed grid lines are each drawn in their own step only.
        changed = step(node) != step(shown_node)
        # The region of the segment form and the bodies of the materials form are drawn there.
        region = bool({"segments", "materials"} & {node, shown_node})
        # Going back to a step before meshing shows the model again, and forward the mesh.
        swap = session.result is not None and (node in MESH_NODES) != (shown_node in MESH_NODES)
        if swap or region or (changed and {step(node), step(shown_node)} & {"frame", "grid"}):
            session.guard(session.redraw)
        shown_node = node

    @state.change("auto_patches")
    def on_patches(**_: Any) -> None:
        session.guard(session.refresh_sets)

    def on_box(event: dict[str, Any]) -> None:
        def select() -> None:
            camera = picking.client_camera(event["camera"])
            session.box_selection(event["selection"], camera, event["size"])

        session.guard(select)

    @server.trigger("pick_click")
    def on_click(selection: list[float], camera: dict[str, Any], size: list[int]) -> None:
        with state:
            on_box({"selection": selection, "camera": camera, "size": size})

    @server.trigger("download_cgns")
    def download_cgns() -> Any:
        try:
            return server.protocol.addAttachment(session.cgns_bytes())
        except (OSError, ValueError) as exc:
            with state:
                state.error = str(exc)
            return None

    @server.trigger("download_h5")
    def download_h5() -> Any:
        try:
            return server.protocol.addAttachment(session.compact_bytes())
        except (OSError, ValueError) as exc:
            with state:
                state.error = str(exc)
            return None

    @server.trigger("download_project")
    def download_project() -> Any:
        try:
            return session.project_text()
        except (OSError, ValueError) as exc:
            with state:
                state.error = str(exc)
            return None

    with VAppLayout(server) as page, page.root:
        client.Style(_STYLE)
        build_toolbar(actions)
        build_project_dialogs(actions)
        with v3.VNavigationDrawer(permanent=True, width=("drawer_width", DRAWER_WIDTH)):
            build_drawer(actions)
        with (
            v3.VMain(),
            html.Div(
                id="view-area", style="position:relative;width:100%;height:calc(100vh - 78px)"
            ),
        ):
            build_view_tools(actions)
            build_view_overlays()
            view["view"] = vtk_widgets.VtkLocalView(
                scene.plotter.render_window,
                ref="view",
                interactor_settings=("pick_mode ? select_controls : move_controls",),
                box_selection=("pick_mode !== ''",),
                box_selection_change=(on_box, "[$event]"),
            )
            ctrl.view_reset_camera = view["view"].reset_camera
            ctrl.view_update = view["view"].update
        build_status_bar(actions)

    return server, session


def main(**kwargs: Any) -> None:
    """Start the web UI; accepts trame command line options such as ``--port``."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    for package in ("voxelmesh", "voxelmesh_web"):
        logging.getLogger(package).setLevel(logging.INFO)
    runner, mesher = ProcessRunner(), ProcessRunner()
    for worker in (runner, mesher):
        threading.Thread(target=worker.start, daemon=True).start()
    server, _ = create_server(runner=runner, mesher=mesher)
    server.start(**kwargs)


__all__ = ["create_server", "default_state", "main"]
