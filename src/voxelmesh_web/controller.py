r"""Module: voxelmesh_web.controller

Description: UI actions: everything the panels do, without widgets.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import contextlib
import copy
import dataclasses
import logging
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray

from voxelmesh import api
from voxelmesh_web import picking, project, snapping
from voxelmesh_web.estimate import CGNS_BYTES_PER_CELL, estimate_rows, thin_note
from voxelmesh_web.forms import form_state, refinement_zone, set_rule
from voxelmesh_web.gridlines import (
    line_warnings,
    new_positions,
    region_choices,
    segment_text,
)
from voxelmesh_web.jobs import Runner
from voxelmesh_web.plots import spacing_svg
from voxelmesh_web.render import (
    CameraState,
    Scene,
    camera_path,
    format_length,
    nice_step,
    reference_grid,
    set_color,
)
from voxelmesh_web.snippets import READ_EXAMPLES
from voxelmesh_web.state import (
    FORMULA_KEYS,
    REFERENCE_KEYS,
    base_reference,
    default_state,
    fit_reference,
    job_from_state,
    mesh_dimension,
    parse_numbers,
    reference_frame,
    reference_guides,
    state_from_job,
    to_metres,
    to_mm,
)
from voxelmesh_web.workspace import Workspace

_log = logging.getLogger(__name__)

GEOMETRY_KEYS = (
    "model_dim",
    "source",
    "file_path",
    "dimension",
    "cad_face",
    "chord_tolerance",
    "scale_x",
    "scale_y",
    "scale_z",
    "slice_enabled",
    "slice_point",
    "slice_normal",
    *FORMULA_KEYS,
)
# Tree nodes of the steps from meshing on: the view shows the mesh there, and the model before.
MESH_NODES = ("apply", "results", "sets", "save")
# What opening a model file changes before the file is known to load.
_UPLOAD_KEYS = (
    "source",
    "file_path",
    "materials",
    "model_dim",
    "dimension",
    "slice_enabled",
    "cad_faces",
    "cad_face",
)
GRID_NODES = ("grid", "segments", "zones")  # tree nodes of the Grid step
_PICK_PIXELS = 20.0  # how near a click must be to an edge or a point
DRAWER_WIDTH = 340  # px, the default width of the tree and form panel at the left
# Display options that belong to a project, besides the job settings.
VIEW_KEYS = (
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
    "save_path",
)


# Statistics in SI units that the table shows in millimetres: name -> (power of the length, suffix).
_MAX_SETTINGS_BYTES = 1 << 20
_STAT_UNITS = {
    "cell_size_min": (1, "mm"),
    "cell_size_max": (1, "mm"),
    "volume": (0, ""),
    "geometry_volume": (0, ""),
}


def statistics_rows(statistics: dict[str, Any], dimension: int) -> list[dict[str, str]]:
    """Table rows of the mesh statistics, with lengths, areas and volumes in mm, mm^2, mm^3.

    Args:
        statistics: ``MeshResult.statistics``, in SI units.
        dimension: 2 or 3; volumes are areas in 2D.

    Returns:
        Rows with a ``name`` and a ``value`` text.
    """
    rows = []
    for key, value in statistics.items():
        if key == "overlapped_solids":  # a warning of its own: overlap_note
            continue
        if key == "materials":
            for row in value:
                size = f"{row['volume'] / 1e-3**dimension:.5g} mm^{dimension}"
                text = f"{row['cells']:,} cells, {size}"
                if "volume_error_percent" in row:
                    text += f", {round(row['volume_error_percent'], 2) + 0.0:+.3g} %"
                rows.append({"name": f"material {row['name']}", "value": text})
            continue
        name = key.replace("_", " ")
        if key in _STAT_UNITS:
            power = _STAT_UNITS[key][0] or dimension
            unit = "mm" + {1: "", 2: "^2", 3: "^3"}[power]
            factor = 1e-3**power
            value = [v / factor for v in value] if isinstance(value, list) else value / factor
            if key.startswith("volume") or key.startswith("geometry"):
                name = name.replace("volume", "area" if dimension == 2 else "volume")
            name = f"{name} ({unit})"
        if isinstance(value, float):
            value = f"{value:.5g}"
        elif isinstance(value, list):
            value = " x ".join(f"{v:.4g}" if isinstance(v, float) else str(v) for v in value)
        elif isinstance(value, dict):
            value = ", ".join(f"{k}: {v}" for k, v in value.items())
        rows.append({"name": name, "value": str(value)})
    return rows


def _renamed_material(select: Any, old: str, new: str) -> Any:
    """Copy of a set rule with a material name replaced, in nested rules too."""
    if isinstance(select, dict):
        out = {}
        for key, value in select.items():
            if key in ("material", "interface"):
                if isinstance(value, list):
                    value = [new if v == old else v for v in value]
                elif value == old:
                    value = new
            else:
                value = _renamed_material(value, old, new)
            out[key] = value
        return out
    if isinstance(select, list):
        return [_renamed_material(v, old, new) for v in select]
    return select


def _hole_around(
    region: api.PolyRegion,
    frame: api.Frame,
    local: NDArray[np.float64],
    edges: NDArray[np.int64],
    groups: NDArray[np.int64],
    camera: Any,
    size: Sequence[int],
    click: NDArray[np.float64],
    parts: str,
) -> snapping.Positions | None:
    """The smallest circle of a 2D outline that the click is inside, as positions; or None."""
    start, stop = picking.view_ray(camera, size, click)
    ray = stop - start
    hit = start + ray * ((region.vertices[0] - start) @ region.normal) / (ray @ region.normal)
    point = frame.to_local(hit[None])[0]
    best: tuple[float, int] | None = None
    for group in np.unique(groups):
        members = np.flatnonzero(groups == group)
        circle = snapping.fit_circle(local[np.unique(edges[members])])
        if circle is None:
            continue
        centre, radius = circle
        if np.linalg.norm(point - centre) < radius and (best is None or radius < best[0]):
            best = (radius, int(members[0]))
    if best is None:
        return None
    return snapping.edge_positions(local, edges, groups, best[1], parts)


def size_note(cells: int) -> str:
    """Advice for a grid box whose CGNS file is large; empty below about 1 GB."""
    size = cells * CGNS_BYTES_PER_CELL / 1e9
    if size < 1.0:
        return ""
    return (
        f"A CGNS file of this grid is about {size:.0f} GB without compression. The compact file "
        "(.h5) holds the same mesh in far less, for your own solver."
    )


def overlap_note(statistics: dict[str, Any]) -> str:
    """The warning for solids that overlap; empty without them."""
    names = statistics.get("overlapped_solids")
    if not names:
        return ""
    return (
        "Solids overlap; the smaller one keeps the shared space. "
        f"Partly given away: {', '.join(names)}."
    )


def view_state() -> dict[str, Any]:
    """State keys that only concern the display."""
    return {
        "node": "geometry",
        "drawer_width": DRAWER_WIDTH,
        "tree_open": ["grid", "segments", "zones", "sets"],
        "model_name": "",
        "message": "",
        "error": "",
        "model_info": "",
        "model_count": "",
        "ortho": False,
        "model_extent": "",
        "frame_axes": [1, 0, 0, 0, 1, 0, 0, 0, 1],
        "watertight": "",
        "face_ids": [],
        "cad_faces": [],
        "plot_svg": "",
        "estimate": "",
        "line_rows": [],  # the list of fixed grid lines, per axis
        "segment_rows": [],  # one description per entry of ``segments``
        "seg_axis": "e1",  # the axis of the segment form
        "seg_region": "",  # the stretch between grid lines chosen in the segment form
        "seg_from": "",  # mm from the start of the model
        "seg_to": "",
        "line_axis": "e1",
        "line_mode": "distance",
        "line_value": "",
        "line_pick_kind": "face",  # a hole or face, an edge, or a point
        "line_pick_parts": "both",  # of a round feature: its centre, its edges or both
        "busy": False,
        "progress": 0,
        "stats": [],
        "overlap_note": "",  # a warning of solids that overlap
        "size_note": "",  # about the CGNS file of a large grid
        "clip_enabled": False,
        "clip_axis": 0,
        "clip_position": 0.5,
        "show_overlay": True,  # the model's CAD edges over the mesh
        "mesh_view": False,  # whether the view shows the mesh rather than the model
        "slice_preview": True,
        "geom_mode": "surface",
        "mesh_mode": "edges",
        "show_pinch": True,
        "show_thin": False,  # outline the cells in runs shorter than three
        "suggested_h": "",  # mm; a size that puts the flat faces on grid lines
        "estimate_rows": [],  # what meshing the grid will cost
        "thin_note": "",  # a warning of walls under three cells thick
        "solid_rows": [],  # the bodies of a model with several, and their materials
        "material_legend": [],  # name and colour of each material
        "color_by": "material",  # of the mesh, where it has materials
        "mesh_note": "",  # how the view simplifies a large mesh
        "show_grid": False,
        "show_bbox": False,
        "show_reference": True,
        "grid_step": "",
        "bbox_size": "",
        "grid_ticks": [],
        "grid_center": [0.0, 0.0, 0.0],
        "pick_mode": "",
        "picked_count": 0,
        "set_name": "",
        "set_kind": "face",
        **form_state(),
        "save_path": "results/mesh.cgns",
        "export_format": "cgns",  # of the download: "cgns", "h5" or "npz"
        "read_language": next(iter(READ_EXAMPLES["cgns"])),
        "read_examples": READ_EXAMPLES,
        "project_name": "",
        "unsaved": False,
        "project_list": [],
        "projects_dir": "",
        "dialog": "",
        "new_name": "",
        "existing_name": "",
        "pending": "",
    }


class Controller:
    """Holds the geometry and mesh of one session and updates state and scene."""

    def __init__(
        self,
        state: MutableMapping[str, Any],
        scene: Scene | None = None,
        refresh: Callable[[], None] | None = None,
        workspace: Workspace | None = None,
        runner: Runner | None = None,
        mesher: Runner | None = None,
    ) -> None:
        """Bind to a state mapping; ``scene`` and ``refresh`` are omitted in headless use.

        ``runner`` imports geometry and ``mesher`` meshes; both default to this process.
        """
        self.state = state
        self.scene = scene
        self._refresh = refresh or (lambda: None)
        for key, value in {**default_state(), **view_state()}.items():
            state[key] = value
        self.geometry: api.Geometry | None = None
        self.result: api.MeshResult | None = None
        self._picked = np.empty((0, 3))
        self._loaded: tuple[Any, ...] = ()
        self._tessellation: tuple[tuple[Any, ...], api.TriSurface] | None = None
        self._face_ids: tuple[str, list[int]] | None = None
        self.workspace = workspace or Workspace.create()
        self.runner = runner or Runner()
        self.mesher = mesher or Runner()
        self.upload_dir = self.workspace.uploads
        self.projects = self.workspace.projects
        state["projects_dir"] = str(self.projects)
        state["hosted"] = self.workspace.hosted
        self._saved = self._snapshot()

    # -- helpers ---------------------------------------------------------------------------
    def guard(self, action: Callable[[], None]) -> None:
        """Run an action, showing expected errors in the UI instead of failing silently."""
        self.state["error"] = ""
        try:
            action()
        except (OSError, ValueError, yaml.YAMLError) as exc:
            _log.warning("%s", exc)
            self.state["error"] = str(exc)

    def _job(self) -> api.MeshJob:
        """The job of the page's settings, with a model the session may open."""
        job = job_from_state(self.state)
        if job.input.path is not None:
            self.workspace.check(job.input.path)
        return job

    def _model_path(self) -> str:
        """The model file of the page's settings, checked; empty without one."""
        path = str(self.state["file_path"]).strip()
        return self.workspace.check(path) if path else ""

    def _geometry_key(self) -> tuple[Any, ...]:
        return tuple(self.state[k] for k in GEOMETRY_KEYS)

    def needs_load(self) -> bool:
        """Whether the input settings call for (re)loading the geometry.

        Nothing is loaded for a file source until a file is chosen.
        """
        if self.state["source"] == "file" and not str(self.state["file_path"]).strip():
            return False
        return self.geometry is None or self._loaded != self._geometry_key()

    def redraw(self, reset_camera: bool = False) -> None:
        """Rebuild the scene from the current geometry, mesh and options."""
        if self.scene is None:
            return
        self.scene.clear()
        frame = None
        mesh = self.result.mesh if self.result and self.state["node"] in MESH_NODES else None
        self.state["mesh_view"] = mesh is not None
        if self.geometry is not None:
            colors = [str(row["color"]) for row in self.state["solid_rows"]]
            if mesh is None and self.state["node"] == "materials" and colors:
                self.scene.show_solids(self.geometry, colors)
            elif mesh is None or self.state["show_overlay"]:
                self.scene.show_geometry(
                    self.geometry,
                    overlay=mesh is not None,
                    mode=str(self.state["geom_mode"]),
                    surface=self._tessellated(),
                )
            try:
                job = self._job()
                frame = api.make_frame(job.frame, self.geometry)
                # The guides stay in the untilted plane: the reference moves, the frame does not.
                view = self._view_frame(job, frame)
                self.state["frame_axes"] = [float(v) for v in view.axes.ravel()]
                self._show_guides(view)
                grid = api.make_grid(job, self.geometry, frame, cell_budget=None)
                if mesh is None:
                    # The reference is drawn in its own step only, and can be switched off.
                    shown = self.state["node"] == "frame" and bool(self.state["show_reference"])
                    # Fixed grid lines are drawn in the Grid step and the ones below it.
                    lines = self._lines(job, frame) if self.state["node"] in GRID_NODES else []
                    # The ends of the regions with their own spacing are grid lines too.
                    for (user, _), ends in zip(lines, self._region_ends(job, frame), strict=False):
                        user.extend(v for v in ends if v not in user)
                    self.scene.show_frame(
                        frame,
                        grid,
                        lines,
                        self._reference_guides(frame) if shown else None,
                        self.geometry.vertices,
                        self._plane_axis(frame),
                        show_reference=shown,
                    )
                    region = self._form_region(frame)
                    if self.state["node"] == "segments" and region is not None:
                        self.scene.show_region(frame, grid, *region)
            except ValueError as exc:  # incomplete form while typing
                _log.debug("no grid preview: %s", exc)
        if self._slice_preview() and self.state["slice_preview"]:
            self._draw_slice_preview()
        if mesh is not None and self.result is not None:
            clip = None
            if self.state["clip_enabled"] and mesh.dimension == 3:
                clip = (int(self.state["clip_axis"]), float(self.state["clip_position"]))
            self.scene.show_mesh(
                mesh,
                clip,
                bool(self.state["show_pinch"]),
                str(self.state["mesh_mode"]),
                thin=bool(self.state["show_thin"]),
                colors=[set_color(i) for i in range(len(mesh.material_names))]
                if self.state["color_by"] == "material"
                else None,
            )
            self.scene.show_sets(mesh, self.result.sets, clip)
        chosen = self._chosen_faces()
        if self.geometry is not None and chosen:
            self.scene.show_faces(self.geometry, chosen)
        self.state["mesh_note"] = (
            "Large mesh: flat faces are joined and cell edges hidden in this view."
            if mesh is not None and self.scene.merged
            else ""
        )
        if mesh is not None:
            self.scene.show_points(self._picked)
        if reset_camera:
            # A plane cut opens in 3D so that the plane can be seen against the body.
            self.scene.look_at(None if self._slice_preview() else frame)
            self.state["ortho"] = self.scene.parallel
        self._refresh()

    def _body(self) -> api.TriSurface | None:
        """Triangles the importer makes of a model file, or ``None`` for a formula.

        A 2D file or a plane cut is reduced to its outline on load, so the surface is read again;
        the result is kept until the file, tolerance or scale changes.
        """
        if isinstance(self.geometry, api.TriSurface):
            return self.geometry
        if self.state["source"] != "file" or not str(self.state["file_path"]).strip():
            return None
        s = self.state
        key = (s["file_path"], s["chord_tolerance"], s["scale_x"], s["scale_y"], s["scale_z"])
        if self._tessellation is None or self._tessellation[0] != key:
            spec = self._job().input
            assert spec.path is not None
            surface = self.runner.call(
                api.load_surface, spec.path, spec.units, spec.chord_tolerance
            )
            factors = np.asarray(spec.scale, dtype=np.float64)
            if np.any(factors != 1.0):
                surface = surface.scaled(factors)
            self._tessellation = (key, surface)
        return self._tessellation[1]

    def _tessellated(self) -> api.TriSurface | None:
        """Triangles to show as the model: none for a plane cut, which is shown as its section."""
        return None if self.state["slice_enabled"] else self._body()

    def _slice_preview(self) -> bool:
        """Whether a plane cut is being set up: the view is 3D and shows the plane if asked."""
        return bool(
            self.state["slice_enabled"]
            and self.state["source"] == "file"
            and not (self.result and self.state["node"] in MESH_NODES)
        )

    def _draw_slice_preview(self) -> None:
        """Ghost of the body and the cutting plane, to see where the section is taken."""
        assert self.scene is not None
        try:
            body = self._body()
            normal = self._slice_normal()
            point = np.array(parse_numbers(self.state["slice_point"], 3, "slice point")) * 1e-3
        except (OSError, ValueError):
            return  # half-typed values
        if body is not None:
            self.scene.show_slice_plane(body, normal, float(point @ normal))

    def _view_frame(self, job: api.MeshJob, frame: api.Frame) -> api.Frame:
        """The frame the view draws its guides in; it does not follow the reference.

        In 3D that is the global x, y, z. A 2D mesh lies in the plane of its geometry, so it uses
        that plane's first axis, without start axis or angle.
        """
        assert self.geometry is not None
        if frame.dimension == 3:
            normal, direction = [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]
        else:
            normal, direction = base_reference(self.state)
        spec = dataclasses.replace(job.frame, normal=normal, direction=direction)
        try:
            return api.make_frame(spec, self.geometry)
        except ValueError:  # e.g. a 2D plane that does not contain the base axis
            return frame

    def _plane_axis(self, frame: api.Frame) -> NDArray[np.float64] | None:
        """First axis of the tilted reference plane, whatever the start axis and angle are."""
        if frame.dimension != 3:
            return None
        first = str(self.state["ref_plane"])[:1]
        _, direction = reference_frame(
            {
                "ref_plane": self.state["ref_plane"],
                "ref_tilt_axis": self.state["ref_tilt_axis"],
                "ref_line": first,
                "ref_tilt": self.state["ref_tilt"],
                "ref_spin": "0",
            }
        )
        return np.array(direction)

    def _reference_guides(
        self, frame: api.Frame
    ) -> tuple[NDArray[np.float64] | None, NDArray[np.float64]] | None:
        """The tilt and start axes of the reference."""
        tilt, start = reference_guides(self.state, tilted=frame.dimension == 3)
        return (None if tilt is None else np.array(tilt)), np.array(start)

    def _show_guides(self, frame: api.Frame) -> None:
        """Measuring grid with tick labels and the bounding box of the model."""
        assert self.scene is not None
        assert self.geometry is not None
        local = frame.to_local(self.geometry.vertices)
        low, high = local.min(axis=0), local.max(axis=0)
        size = high - low
        step = nice_step(float(np.max(size)))
        scale, name = (1e-3, "mm")
        ticks: list[dict[str, Any]] = []
        self.state["grid_step"] = ""
        if self.state["show_grid"]:
            segments = reference_grid(low, high, step)
            self.scene.show_reference_grid(frame, segments)
            self.state["grid_step"] = f"Grid {format_length(step, scale, name)}"
            first, last = np.floor(low / step + 1e-9), np.ceil(high / step - 1e-9)
            for axis in range(len(low)):
                for number in np.arange(first[axis], last[axis] + 1):
                    at = low.copy()
                    at[axis] = number * step
                    point = frame.to_global(at[None])[0]
                    ticks.append(
                        {
                            "p": [float(v) for v in point],
                            "t": format_length(number * step, scale),
                            "a": axis,
                        }
                    )
        self.state["grid_ticks"] = ticks
        self.state["grid_center"] = [float(v) for v in frame.to_global(((low + high) / 2)[None])[0]]
        self.state["bbox_size"] = ""
        if self.state["show_bbox"]:
            self.scene.show_bbox(frame, low, high)
            text = " x ".join(format_length(float(v), scale) for v in size)
            self.state["bbox_size"] = f"Box {text} {name}".strip()

    # -- import ----------------------------------------------------------------------------
    def upload(self, name: str, content: bytes) -> None:
        """Store an uploaded file in the session directory and load it."""
        target = self.upload_dir / Path(name).name
        arrived = target.with_name(target.name + ".part")
        arrived.write_bytes(content)
        self.use_upload(target, arrived)

    def use_upload(self, target: Path, arrived: Path | None = None) -> None:
        """Load a model of the upload folder.

        If it cannot be loaded, the model that was open stays: its settings, and its file where
        the new one has the same name. A new body that only the plane cut misses replaces it all
        the same, so that the plane can be moved onto it.

        Args:
            target: Where the model is, or is to be.
            arrived: A new file still to be moved to ``target``.
        """
        before = {key: self.state[key] for key in _UPLOAD_KEYS}
        replaced = None
        if arrived is not None:
            if target.is_file():
                replaced = target.replace(target.with_name(target.name + ".old"))
            arrived.replace(target)
        self._forget_file_contents()
        try:
            self._switch_model(target)
        except (OSError, ValueError):
            if not self._sound_body_to_cut(target):
                for key, value in before.items():
                    self.state[key] = value
                if replaced is not None:
                    replaced.replace(target)
                self._forget_file_contents()
            raise
        finally:
            if replaced is not None:
                replaced.unlink(missing_ok=True)

    def _forget_file_contents(self) -> None:
        """Drop what was read from a model file: it is kept by path, and the file may change."""
        self._tessellation = self._face_ids = None

    def _switch_model(self, target: Path) -> None:
        self.state["materials"] = []  # they named the bodies of the previous file
        self.state["file_path"] = str(target)
        self.state["source"] = "file"
        tolerance = self.state["chord_tolerance"]
        dimension = self.runner.call(
            api.detect_dimension, target, "mm", float(tolerance) if tolerance else None
        )
        self.state["model_dim"] = dimension
        if dimension == 2:
            self.state["slice_enabled"] = False
        self.state["dimension"] = mesh_dimension(
            "file", dimension, bool(self.state["slice_enabled"])
        )
        self.load()

    def _sound_body_to_cut(self, path: Path) -> bool:
        """Whether the plane cut is on and ``path`` reads as a closed body."""
        if not (self.state["slice_enabled"] and self.state["model_dim"] == 3):
            return False
        tolerance = self.state["chord_tolerance"]
        try:
            surface = self.runner.call(
                api.load_surface, path, "mm", float(tolerance) if tolerance else None
            )
        except (OSError, ValueError):
            return False
        report = api.check_surface(surface)
        return report.watertight and report.oriented

    def open_example(self, name: str) -> None:
        """Write an example model into the upload folder and open it."""
        self.use_upload(Path(self.runner.call(api.write_example, str(name), self.upload_dir)))

    def load(self) -> None:
        """Load and check the geometry of the current input settings."""
        self._update_cad_faces()
        job = self._job()
        try:
            geometry = self.runner.call(api.load_geometry, job, check=False)
        except ValueError:
            self.sync_slice()  # show where the plane is, so it can be moved onto the body
            raise
        self.geometry, self.result = geometry, None
        self.sync_slice()
        self._loaded = self._geometry_key()
        self._picked = np.empty((0, 3))
        points = geometry.vertices
        extent = " x ".join(f"{v / 1e-3:.4g}" for v in np.ptp(points, axis=0))
        if isinstance(geometry, api.TriSurface):
            self.state["watertight"] = "not checked"
            count = f"{len(geometry.triangles)} triangles"
            tags = geometry.face_tag
        else:
            self.state["watertight"] = "closed region"
            count = f"{len(geometry.segments)} segments"
            tags = geometry.edge_tag
        self.state["model_info"] = f"{count}, extent {extent} mm"
        self.state["model_count"] = count
        self.state["model_extent"] = f"{extent} mm"
        name = Path(str(self.state["file_path"])).name
        self.state["model_name"] = "formula" if self.state["source"] == "implicit" else name
        self.state["message"] = f"Loaded {self.state['model_name']}"
        self.state["face_ids"] = [int(t) for t in np.unique(tags)]
        self._list_faces(geometry)
        self.state["stats"] = []
        self.state["overlap_note"] = ""
        self._list_solids()
        self.preview_grid()
        self.redraw(reset_camera=True)

    def _chosen_faces(self) -> list[int]:
        """The CAD faces picked in the form that is open."""
        node = self.state["node"]
        if node == "zones" and self.state["zone_kind"] == "cad_faces":
            return [int(t) for t in self.state["zone_faces"]]
        if node == "sets" and self.state["set_type"] == "cad_faces":
            return [int(t) for t in self.state["rule_faces"]]
        return []

    def _list_faces(self, geometry: api.Geometry) -> None:
        """The CAD faces (2D: edges) and the extent, for the rule and zone forms."""
        word = "Face" if isinstance(geometry, api.TriSurface) else "Edge"
        names = geometry.tag_names
        items = [{"title": names.get(t, f"{word} {t}"), "value": t} for t in self.state["face_ids"]]
        self.state["face_items"] = items
        self.state["rule_faces"] = self.state["zone_faces"] = []
        low, high = geometry.vertices.min(axis=0), geometry.vertices.max(axis=0)
        self.state["model_box"] = [float(v) / 1e-3 for v in (*low, *high)]

    # -- plane cut -------------------------------------------------------------------------
    def _slice_normal(self) -> NDArray[np.float64]:
        normal = np.array(parse_numbers(self.state["slice_normal"], 3, "slice normal"))
        length = float(np.linalg.norm(normal))
        if not np.isfinite(length) or length == 0.0:
            raise ValueError("slice normal: expected a non-zero vector")
        return np.asarray(normal / length, dtype=np.float64)

    def _slice_span(self, normal: NDArray[np.float64]) -> tuple[float, float] | None:
        """Range (m) of the model along ``normal``; ``None`` without a model file."""
        surface = self._body()
        if surface is None:
            return None
        along = surface.vertices @ normal
        return float(np.min(along)), float(np.max(along))

    def _put_slice_plane(self, normal: NDArray[np.float64], offset: float) -> None:
        point = normal * offset
        self.state["slice_normal"] = ", ".join(f"{v:.9g}" for v in normal.round(12) + 0.0)
        self.state["slice_point"] = ", ".join(to_mm(v) for v in point.round(12) + 0.0)
        # The reference must be perpendicular to the plane, or its direction would lie across it.
        axis = next(
            (k for k, v in zip("xyz", np.eye(3), strict=True) if np.allclose(np.abs(normal), v)),
            None,
        )
        if axis is not None:
            fit = fit_reference(
                {"x": "yz", "y": "zx", "z": "xy"}[axis],
                self.state["ref_tilt_axis"],
                self.state["ref_line"],
            )
            for key, value in fit.items():
                self.state[key] = value

    def sync_slice(self) -> None:
        """Show the plane cut as a position along its normal within the model's extent."""
        if not self.state["slice_enabled"] or self.state["source"] != "file":
            return
        try:
            normal = self._slice_normal()
            point = np.array(parse_numbers(self.state["slice_point"], 3, "slice point")) * 1e-3
            span = self._slice_span(normal)
        except (OSError, ValueError):
            return  # half-typed values; the next valid edit syncs
        if span is None:
            return
        low, high = span
        offset = float(point @ normal)
        axes = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}
        axis = next(
            (k for k, v in axes.items() if np.allclose(np.abs(normal), v, atol=1e-9)), "custom"
        )
        self.state["slice_axis"] = axis
        fraction = (offset - low) / (high - low) if high > low else 0.5
        self.state["slice_pos"] = round(100.0 * min(max(fraction, 0.0), 1.0), 1)
        self.state["slice_info"] = (
            f"Plane at {offset * 1e3:.4g} mm; the model spans {low * 1e3:.4g} to "
            f"{high * 1e3:.4g} mm along the normal."
        )

    def set_slice_axis(self) -> None:
        """Turn the cutting plane to a coordinate plane, keeping its relative position."""
        axis = str(self.state["slice_axis"])
        unit = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}.get(axis)
        if unit is None:
            return
        old = self._slice_normal()
        target = np.array(unit)
        if np.allclose(old, target, atol=1e-9):
            return
        before = self._slice_span(old)
        point = np.array(parse_numbers(self.state["slice_point"], 3, "slice point")) * 1e-3
        fraction = 0.5
        if before is not None and before[1] > before[0]:
            fraction = (float(point @ old) - before[0]) / (before[1] - before[0])
        self._move_slice(target, min(max(fraction, 0.0), 1.0))

    def _move_slice(self, normal: NDArray[np.float64], fraction: float) -> None:
        span = self._slice_span(normal)
        if span is None:
            return
        self._put_slice_plane(normal, span[0] + fraction * (span[1] - span[0]))
        self.sync_slice()
        self.redraw()  # the plane follows at once; the section follows after the reload

    def set_slice_position(self) -> None:
        """Move the cutting plane along its normal to the slider position (percent)."""
        normal = self._slice_normal()
        wanted = float(self.state["slice_pos"]) / 100.0
        point = np.array(parse_numbers(self.state["slice_point"], 3, "slice point")) * 1e-3
        span = self._slice_span(normal)
        if span is None or span[1] <= span[0]:
            return
        shown = min(max((float(point @ normal) - span[0]) / (span[1] - span[0]), 0.0), 1.0)
        if abs(shown - wanted) < 2e-3:
            return  # the slider only shows the plane that is already set
        self._move_slice(normal, wanted)

    def centre_slice(self) -> None:
        """Put a freshly enabled cut through the middle of the model."""
        if self.state["slice_enabled"] and self.state["slice_point"].strip() in ("0, 0, 0", ""):
            self._move_slice(self._slice_normal(), 0.5)

    def _update_cad_faces(self) -> None:
        """List the faces of a CAD file that is meshed as a 2D face, and keep one chosen.

        The list stays empty, and the face field hidden, for a mesh file, a 3D model or a plane
        cut. A file with a single face lists just that face; one with several also offers all of
        them, each as a material.
        """
        flat = self.state["source"] == "file" and self.state["model_dim"] == 2
        path = self._model_path() if flat else ""
        ids: list[int] = []
        if flat and Path(path).suffix.lower() in api.CAD_SUFFIXES and Path(path).is_file():
            if self._face_ids is None or self._face_ids[0] != path:
                self._face_ids = (path, self.runner.call(api.cad_face_ids, path))
            ids = self._face_ids[1]
        items = [{"title": f"Face {i}", "value": str(i)} for i in ids]
        if len(ids) > 1:
            items.append({"title": "All faces, each a material", "value": "all"})
        self.state["cad_faces"] = items
        if items and str(self.state["cad_face"]) not in (item["value"] for item in items):
            self.state["cad_face"] = items[0]["value"]

    def check_watertight(self) -> None:
        """Check that a 3D model is closed and consistently oriented.

        Raises:
            ValueError: If it is not, with advice to repair or replace the model.
        """
        geometry = self.geometry
        if not isinstance(geometry, api.TriSurface):
            raise ValueError("only a 3D model has to be watertight")
        report = api.check_surface(geometry)
        problems = []
        if not report.watertight:
            problems.append(f"{report.open_edges} open edge(s) (holes)")
        if not report.oriented:
            problems.append(f"{report.misoriented_edges} edge(s) with inconsistent orientation")
        if problems:
            self.state["watertight"] = "not watertight"
            raise ValueError(
                f"The model is not watertight: {' and '.join(problems)}. "
                "Repair it in your CAD or mesh tool, or upload a different model."
            )
        self.state["watertight"] = "watertight"
        self.state["message"] = "The model is watertight"

    def _point_camera(self, name: str) -> None:
        """Put the camera in a standard view without telling the browser."""
        assert self.scene is not None
        axes = np.eye(3)
        if self.geometry is not None:
            frame = api.make_frame(self._job().frame, self.geometry)
            if frame.dimension == 2 and not self._slice_preview():
                self.scene.look_at(frame)
                return
            axes = frame.axes
        self.scene.look_along(name, axes)

    def view(self, name: str) -> None:
        """Show a standard view aligned with the coordinate frame.

        A 2D model is always seen face on.

        Args:
            name: ``"iso"``, ``"front"``, ``"back"``, ``"left"``, ``"right"``, ``"top"`` or
                ``"bottom"``.
        """
        if self.scene is None:
            return
        self._point_camera(name)
        self._refresh()

    def fit_frames(
        self, camera: Mapping[str, Any] | None = None, steps: int = 18
    ) -> list[CameraState]:
        """Camera poses that move to see the whole model, keeping the view direction.

        Args:
            camera: The camera of the browser view, if the user has moved it.
            steps: Number of poses.

        Returns:
            The poses, the last being the fitted view.
        """
        if self.scene is None:
            return []
        if camera is not None:
            self.scene.set_camera(camera)
        start = self.scene.camera_state()
        self.scene.fit()
        return camera_path(start, self.scene.camera_state(), steps)

    def view_frames(
        self, name: str, camera: Mapping[str, Any] | None = None, steps: int = 18
    ) -> list[CameraState]:
        """Camera poses that turn the view to a standard view, for an animation.

        The scene is left in the final view; the poses are not sent to the browser.

        Args:
            name: As for :meth:`view`.
            camera: The camera of the browser view, if the user has moved it.
            steps: Number of poses.

        Returns:
            The poses, the last being the standard view.
        """
        if self.scene is None:
            return []
        if camera is not None:
            self.scene.set_camera(camera)
        start = self.scene.camera_state()
        self._point_camera(name)
        return camera_path(start, self.scene.camera_state(), steps)

    # -- frame and grid --------------------------------------------------------------------
    def preview_grid(self) -> None:
        """Update the spacing plot and cell estimate."""
        if self.geometry is None:
            return
        job = self._job()
        frame = api.make_frame(job.frame, self.geometry)
        local = frame.to_local(self.geometry.vertices)[:, : frame.dimension]
        self.state["grid_box"] = [float(v) / 1e-3 for v in (*local.min(axis=0), *local.max(axis=0))]
        self._list_lines(job, frame)  # first: the grid may refuse the settings
        grid = api.make_grid(job, self.geometry, frame, cell_budget=None)
        self.state["plot_svg"] = spacing_svg(grid)
        text = f"{grid.n_cells:,} cells in the grid box"
        if grid.n_cells > api.CELL_BUDGET:
            text += f" (above the budget of {api.CELL_BUDGET:,})"
        self.state["estimate"] = text
        self._suggest(job)
        if self.state["node"] == "apply":
            self.estimate_mesh()

    def estimate_mesh(self) -> None:
        """Say what meshing will cost and warn of thin walls, on the Meshing step."""
        self.state["estimate_rows"], self.state["thin_note"] = [], ""
        if self.geometry is None:
            return
        job = self._job()
        frame = api.make_frame(job.frame, self.geometry)
        grid = api.make_grid(job, self.geometry, frame, cell_budget=None)
        materials = len({row["material"] for row in self.state["solid_rows"]})
        self.state["estimate_rows"] = estimate_rows(
            grid.n_cells, materials, bool(self.state["compress"])
        )
        if grid.n_cells <= api.CELL_BUDGET:
            walls = api.thin_walls(self.geometry, frame, grid)
            self.state["thin_note"] = thin_note(walls)

    def _suggest(self, job: api.MeshJob) -> None:
        """Offer a cell size that puts the flat faces on grid lines, in exact spacing."""
        assert self.geometry is not None
        size = api.suggest_size(job, self.geometry) if job.grid.spacing == "exact" else None
        text = "" if size is None else to_mm(size)
        current = job.grid.h
        if size is not None and current is not None and abs(current - size) <= 1e-9 * size:
            text = ""  # already in use
        self.state["suggested_h"] = text

    def use_suggested_size(self) -> None:
        """Take the suggested cell size."""
        if self.state["suggested_h"]:
            self.state["h"], self.state["n"] = self.state["suggested_h"], ""

    def _lines(self, job: api.MeshJob, frame: api.Frame) -> list[tuple[list[float], list[float]]]:
        """Per axis: the lines the user fixed and those found on the model, both in m."""
        assert self.geometry is not None
        local = frame.to_local(self.geometry.vertices)
        found = (
            api.snap_coordinates(self.geometry, local)
            if job.grid.auto_snap and job.grid.spacing == "fitted"
            else [[] for _ in range(frame.dimension)]
        )
        return [
            (list(job.grid.breakpoints.get(f"e{a + 1}", [])), found[a])
            for a in range(frame.dimension)
        ]

    def _region_ends(self, job: api.MeshJob, frame: api.Frame) -> list[list[float]]:
        """Per axis: the region ends that lie inside the model (m)."""
        assert self.geometry is not None
        local = frame.to_local(self.geometry.vertices)
        out = []
        for a, (low, high) in enumerate(zip(local.min(axis=0), local.max(axis=0), strict=True)):
            spec = job.grid.axes.get(f"e{a + 1}")
            segments = spec.segments if spec else []
            values = {v for s in segments if s.between for v in s.between}
            out.append(sorted(v for v in values if low < v < high))
        return out

    def _list_segments(self, lows: list[float], sizes: list[float]) -> None:
        """Describe each segment, by the region it covers measured from the model's start (mm)."""
        rows = []
        for index, segment in enumerate(self.state["segments"]):
            axis = str(segment["axis"])
            a = int(axis[1:]) - 1
            warning = ""
            if a >= len(sizes):
                where = f"{axis}: not an axis of this mesh"
            elif segment.get("between"):
                start, end = (float(v) - lows[a] for v in segment["between"])
                slack = 1e-6 * sizes[a]
                if end <= slack or start >= sizes[a] - slack:
                    warning = "Outside the model: ignored"
                elif start < -slack or end > sizes[a] + slack:
                    warning = "Partly outside the model"
                where = f"{axis}, {start + 0.0:.6g} to {end + 0.0:.6g} mm"
            else:
                number = sum(s["axis"] == axis for s in self.state["segments"][: index + 1])
                where = f"{axis}, segment {number}"
            rows.append({"text": f"{where}: {segment_text(segment)}", "warning": warning})
        self.state["segment_rows"] = rows

    def _list_lines(self, job: api.MeshJob, frame: api.Frame) -> None:
        """Fill the list of fixed grid lines; positions are from the start of the model."""
        assert self.geometry is not None
        local = frame.to_local(self.geometry.vertices)
        low, high = local.min(axis=0) * 1e3, local.max(axis=0) * 1e3  # mm
        size = high - low
        h = job.grid.h * 1e3 if job.grid.h else None
        if h is None and job.grid.n:
            h = float(np.max(size)) / job.grid.n
        rows = []
        ends = self._region_ends(job, frame)
        for a, (user, found) in enumerate(self._lines(job, frame)):
            cell = h or 0.0
            gap = job.grid.min_gap * 1e3 if job.grid.min_gap is not None else 0.1 * cell
            values = [v * 1e3 for v in user]
            automatic = [v * 1e3 for v in found]
            warnings = line_warnings(values, automatic, float(low[a]), float(high[a]), cell, gap)
            inner = [
                f"{v - low[a] + 0.0:.6g}"
                for v in automatic
                if low[a] + 1e-6 * size[a] < v < high[a] - 1e-6 * size[a]
            ]
            axis = frame.axes[a]
            k = int(np.argmax(np.abs(axis)))
            along = (
                f" along {'+' if axis[k] > 0 else '-'}{'xyz'[k]}" if abs(axis[k]) > 1 - 1e-9 else ""
            )
            rows.append(
                {
                    "axis": f"e{a + 1}",
                    "title": f"e{a + 1}{along}, 0 to {size[a]:.6g} mm",
                    "lines": [
                        {"index": i, "text": f"{v - low[a] + 0.0:.6g} mm", "warning": w}
                        for i, (v, w) in enumerate(zip(values, warnings, strict=True))
                    ],
                    "auto": f"Automatic (CAD): {', '.join(inner)} mm" if inner else "",
                    "regions": region_choices(
                        [v - low[a] for v in [*values, *automatic, *(e * 1e3 for e in ends[a])]],
                        float(size[a]),
                    ),
                }
            )
        self.state["line_rows"] = rows
        self._list_segments([float(v) for v in low], [float(v) for v in size])
        if self.state["line_axis"] not in [row["axis"] for row in rows]:
            self.state["line_axis"] = "e1"

    def add_line(self) -> None:
        """Fix the grid lines the form describes on its axis.

        Raises:
            ValueError: Without a model, or for a position that cannot be used.
        """
        if self.geometry is None:
            raise ValueError("load a model first")
        job = self._job()
        frame = api.make_frame(job.frame, self.geometry)
        axis = str(self.state["line_axis"])
        names = [f"e{a + 1}" for a in range(frame.dimension)]
        if axis not in names:
            raise ValueError(f"there is no axis {axis}")
        local = frame.to_local(self.geometry.vertices)[:, names.index(axis)] * 1e3  # mm
        low, high = float(np.min(local)), float(np.max(local))
        positions = new_positions(
            str(self.state["line_mode"]), str(self.state["line_value"]), low, high
        )
        values = parse_numbers(self.state[f"bp_{axis}"])
        for position in positions:
            if all(abs(position - v) > 1e-6 * (high - low) for v in values):
                values.append(position)
        self.state[f"bp_{axis}"] = ", ".join(f"{v + 0.0:.9g}" for v in values)
        self.preview_grid()
        self.redraw()

    def remove_line(self, axis: str, index: int) -> None:
        """Take one of the user's fixed grid lines away."""
        values = parse_numbers(self.state[f"bp_{axis}"])
        del values[index]
        self.state[f"bp_{axis}"] = ", ".join(f"{v:.9g}" for v in values)
        self.preview_grid()
        self.redraw()

    def add_segment(self, segment: dict[str, Any], start: str = "", end: str = "") -> None:
        """Give a region of an axis its own spacing.

        Args:
            segment: ``axis``, ``type`` and the spacing fields of the form (mm).
            start: Start of the region from the start of the model (mm); blank for the start.
            end: End of the region (mm); blank for the end of the model.

        Raises:
            ValueError: Without a model, or if the grid cannot be built with the segment.
        """
        if self.geometry is None:
            raise ValueError("load a model first")
        frame = api.make_frame(self._job().frame, self.geometry)
        names = [f"e{a + 1}" for a in range(frame.dimension)]
        if segment["axis"] not in names:
            raise ValueError(f"there is no axis {segment['axis']}")
        local = frame.to_local(self.geometry.vertices)[:, names.index(segment["axis"])] * 1e3  # mm
        low, size = float(np.min(local)), float(np.ptp(local))
        first, last = (
            parse_numbers(text, 1, label)[0] if str(text).strip() else default
            for text, label, default in ((start, "From", 0.0), (end, "To", size))
        )
        slack = 1e-6 * size
        if not -slack <= first < last <= size + slack:
            raise ValueError(f"give From and To between 0 and {size:.6g} mm, From below To")
        previous = self.state["segments"]
        for other in previous:  # said here in the form's terms; the grid would refuse it too
            if other["axis"] == segment["axis"] and other.get("between"):
                a, b = (float(v) - low for v in other["between"])
                if first < b - slack and a < last - slack:
                    raise ValueError(f"that overlaps the region {a:.6g} to {b:.6g} mm")
        between = [f"{low + first + 0.0:.9g}", f"{low + last + 0.0:.9g}"]
        self.state["segments"] = [*previous, {**segment, "between": between}]
        try:
            self.preview_grid()
        except ValueError:  # e.g. it overlaps another region
            self.state["segments"] = previous
            with contextlib.suppress(ValueError):
                self.preview_grid()
            raise
        self.redraw()

    def add_refinement(self) -> None:
        """Append the refinement zone of the form."""
        self.state["refinement"] = [*self.state["refinement"], refinement_zone(self.state)]

    def remove(self, key: str, index: int) -> None:
        """Delete an entry of ``segments``, ``refinement`` or ``sets``."""
        items = list(self.state[key])
        del items[index]
        self.state[key] = items
        if key == "sets":
            self.refresh_sets()

    # -- meshing ---------------------------------------------------------------------------
    def prepare(self) -> api.MeshJob:
        """Job to run, reloading the geometry if the input settings changed."""
        if self.needs_load():
            self.load()
        return self._job()

    def is_current(self, job: api.MeshJob, geometry: api.Geometry | None) -> bool:
        """Whether a mesh of ``job`` and ``geometry`` still matches the page's settings."""
        try:
            now = self._job()
        except ValueError:
            return False
        parts = ("input", "frame", "grid", "voxelize", "materials")
        return geometry is self.geometry and all(
            getattr(now, part) == getattr(job, part) for part in parts
        )

    def finish(self, result: api.MeshResult) -> None:
        """Show a finished run."""
        self.result = result
        if isinstance(self.geometry, api.TriSurface):
            self.state["watertight"] = "watertight"  # meshing refuses a surface with holes
        self._picked = np.empty((0, 3))
        self.state["stats"] = statistics_rows(result.statistics, result.mesh.dimension)
        self.state["size_note"] = size_note(result.mesh.grid.n_cells)
        self.state["overlap_note"] = overlap_note(result.statistics)
        self._count_sets()
        self.redraw()

    def apply(self) -> None:
        """Mesh synchronously (the app runs the same steps in a worker thread)."""
        job = self.prepare()
        result = self.mesher.call(api.run, job, geometry=self.geometry)
        self.state["node"] = "results"  # where the mesh is shown
        self.finish(result)

    # -- materials -------------------------------------------------------------------------
    def _list_solids(self) -> None:
        """List the bodies of the model with the materials the settings give them."""
        solids: Sequence[api.Solid | api.RegionSolid] = (
            () if self.geometry is None else self.geometry.solids
        )
        names: list[str] = []
        numbers: list[int] = []
        if solids:
            assert self.geometry is not None
            try:
                names, numbers = api.material_table(self._job(), self.geometry)
            except ValueError:  # the materials name bodies of another model
                self.state["materials"] = []
                names, numbers = api.material_table(self._job(), self.geometry)
        else:
            self.state["materials"] = []
        self.state["solid_rows"] = [
            {"id": i + 1, "solid": solid.name, "material": names[n - 1], "color": set_color(n - 1)}
            for i, (solid, n) in enumerate(zip(solids, numbers, strict=True))
        ]
        self.state["material_legend"] = [
            {"name": name, "color": set_color(i)} for i, name in enumerate(names)
        ]

    def set_material(self, index: int, name: str) -> None:
        """Give one body a material; bodies with the same material name form one material.

        Args:
            index: Row of ``solid_rows``.
            name: Material name; empty gives the body its own material again.
        """
        rows = [dict(row) for row in self.state["solid_rows"]]
        old = rows[index]["material"]
        name = str(name).strip() or rows[index]["solid"]
        if name == old:
            return
        rows[index]["material"] = name
        groups: dict[str, list[int]] = {}
        for row in rows:
            groups.setdefault(row["material"], []).append(row["id"])
        before = self.state["materials"], self.state["sets"]
        self.state["materials"] = [{"name": k, "solids": v} for k, v in groups.items()]
        if old not in groups:  # renamed: rules that select it follow
            self.state["sets"] = [
                {**s, "select": _renamed_material(s["select"], old, name)}
                for s in self.state["sets"]
            ]
        try:
            self._job()
        except ValueError:
            self.state["materials"], self.state["sets"] = before
            self.state["solid_rows"] = [dict(row) for row in self.state["solid_rows"]]
            raise
        self._list_solids()
        self.redraw()

    # -- sets ------------------------------------------------------------------------------
    def _count_sets(self) -> None:
        sizes = self.result.statistics.get("patches", {}) if self.result else {}
        self.state["sets"] = [
            {**s, "count": sizes.get(s["name"], 0), "color": set_color(i)}
            for i, s in enumerate(self.state["sets"])
        ]

    def refresh_sets(self) -> None:
        """Re-evaluate the set rules on the current mesh."""
        if self.result is not None:
            self.result = api.update_sets(self.result, self._job())
            self.finish(self.result)

    def _append_set(self, name: str, kind: str, select: dict[str, Any]) -> None:
        taken = {s["name"] for s in self.state["sets"]}
        name = name.strip() or f"set{len(taken) + 1}"
        if name in taken:
            raise ValueError(f"set {name!r} exists already")
        before = list(self.state["sets"])
        self.state["sets"] = [*before, {"name": name, "kind": kind, "select": select, "count": 0}]
        try:
            self._job()
            self.refresh_sets()
        except ValueError:
            self.state["sets"] = before
            raise

    def add_rule_set(self) -> None:
        """Create a set from the rule form."""
        rule = set_rule(self.state)
        self._append_set(self.state["set_name"], self.state["set_kind"], rule)
        self.state["set_name"] = ""

    def add_picked_set(self) -> None:
        """Create a set from the picked entities."""
        if not len(self._picked):
            raise ValueError("nothing is picked")
        points = [[float(to_mm(v)) for v in p] for p in self._picked]
        self._append_set(self.state["set_name"], self.state["set_kind"], {"points": points})
        self.state["set_name"] = ""
        self.clear_picked()

    def rename_set(self, index: int, name: str) -> None:
        """Rename a set and the rules that refer to it."""
        sets = [dict(s) for s in self.state["sets"]]
        old = sets[index]["name"]
        if name == old:
            return
        if any(s["name"] == name for s in sets):
            raise ValueError(f"set {name!r} exists already")
        sets[index]["name"] = name
        for item in sets:
            item["select"] = {
                key: [name if v == old else v for v in value]
                if key in ("union", "intersection", "difference", "between")
                else (name if key == "from" and value == old else value)
                for key, value in item["select"].items()
            }
        before = self.state["sets"]
        self.state["sets"] = sets
        try:
            self.refresh_sets()
        except ValueError:
            self.state["sets"] = before
            raise

    def clear_picked(self) -> None:
        """Forget picked entities."""
        self._picked = np.empty((0, 3))
        self.state["picked_count"] = 0
        self.redraw()

    # -- picking ---------------------------------------------------------------------------
    def box_selection(
        self, rectangle: Sequence[float], camera: Any = None, size: Sequence[int] | None = None
    ) -> None:
        """Handle a click or rubber band according to ``pick_mode``.

        Args:
            rectangle: ``[xmin, xmax, ymin, ymax]`` in window pixels.
            camera: VTK camera; defaults to the scene camera.
            size: Window size; defaults to the scene size.
        """
        mode = self.state["pick_mode"]
        if not mode:
            return
        if camera is None or size is None:
            assert self.scene is not None
            camera, size = self.scene.camera, self.scene.size()
        if mode == "set":
            if self.result is None:
                raise ValueError("apply the mesh before picking sets")
            kind = self.state["set_kind"]
            found = picking.pick(self.result.mesh, kind, camera, size, rectangle)
            self._picked = np.unique(np.vstack([self._picked, found]), axis=0)
            self.state["picked_count"] = len(self._picked)
            self.redraw()
            return
        centre = (0.5 * (rectangle[0] + rectangle[1]), 0.5 * (rectangle[2] + rectangle[3]))
        if mode == "region":
            self._pick_region(camera, size, np.asarray(centre))
            return
        self._pick_geometry(mode, camera, size, centre)

    def _pick_region(self, camera: Any, size: Sequence[int], click: NDArray[np.float64]) -> None:
        """Fill From and To with the stretch between grid lines that holds the clicked place.

        In 3D the click must hit the model; in 2D it may be anywhere in the plane of the shape.
        """
        geometry = self.geometry
        if geometry is None:
            raise ValueError("load a model first")
        frame = api.make_frame(self._job().frame, geometry)
        start, stop = picking.view_ray(camera, size, click)
        ray = stop - start
        if isinstance(geometry, api.TriSurface):
            hit = picking.Surface(geometry.corners).first_hit(start, stop)
            if hit is None:
                return  # a click on nothing
            # Just inside the model, so that a face lying on a grid line counts for its own side.
            extent = float(np.linalg.norm(np.ptp(geometry.vertices, axis=0)))
            point = hit[1] + 1e-6 * extent * ray / np.linalg.norm(ray)
        else:
            normal = np.cross(frame.axes[0], frame.axes[1])
            along = float(ray @ normal)
            if abs(along) <= 1e-9 * float(np.linalg.norm(ray)):
                return  # the shape is seen edge-on
            point = start + ray * float((geometry.vertices[0] - start) @ normal) / along
        axis = str(self.state["seg_axis"])
        row = next((r for r in self.state["line_rows"] if r["axis"] == axis), None)
        if row is None:
            raise ValueError(f"there is no axis {axis}")
        a = int(axis[1:]) - 1
        low = float(np.min(frame.to_local(geometry.vertices)[:, a]))
        place = (float(frame.to_local(point[None])[0, a]) - low) * 1e3  # mm from the start
        for region in row["regions"]:
            first, last = region["value"].split(",")
            if float(first) <= place <= float(last):
                self.state["seg_region"] = region["value"]
                self.state["seg_from"], self.state["seg_to"] = first, last
                self.state["message"] = f"Region picked: {axis}, {region['title']}"
                self.state["pick_mode"] = ""
                self.redraw()
                return

    def _form_region(self, frame: api.Frame) -> tuple[int, float, float] | None:
        """Axis and local ends (m) of the region in the segment form; None if there is none."""
        assert self.geometry is not None
        start, end = (str(self.state[key]).strip() for key in ("seg_from", "seg_to"))
        a = int(str(self.state["seg_axis"])[1:]) - 1
        if not (start or end) or a >= frame.dimension:
            return None
        local = frame.to_local(self.geometry.vertices)[:, a]
        low, high = float(np.min(local)), float(np.max(local))
        try:
            first = low + to_metres(start) if start else low
            last = low + to_metres(end) if end else high
        except ArithmeticError:  # not a number (yet)
            return None
        first, last = max(first, low), min(last, high)
        return (a, first, last) if first < last else None

    def _pick_geometry(
        self, mode: str, camera: Any, size: Sequence[int], pixel: Sequence[float]
    ) -> None:
        """Fix grid lines at the hole, face, edge or point of the model under a click."""
        geometry = self.geometry
        if geometry is None:
            raise ValueError("load a model first")
        frame = api.make_frame(self._job().frame, geometry)
        local = frame.to_local(geometry.vertices)
        found = self._picked_positions(geometry, frame, camera, size, np.asarray(pixel))
        if found is None:
            return  # a click on nothing
        added = []
        for axis, positions in sorted(found.items()):
            low, high = float(np.min(local[:, axis])), float(np.max(local[:, axis]))
            exact = 1e-6 * (high - low)
            values = parse_numbers(self.state[f"bp_e{axis + 1}"])
            count = 0
            for position in positions:
                # The model's ends are always lines, and nothing outside it is meshed.
                if not low + exact < position < high - exact:
                    continue
                if all(abs(position * 1e3 - v) > exact * 1e3 for v in values):
                    values.append(position * 1e3)
                    count += 1
            if count:
                self.state[f"bp_e{axis + 1}"] = ", ".join(f"{v + 0.0:.9g}" for v in values)
                added.append(f"{count} on e{axis + 1}")
        self.state["message"] = (
            f"Grid lines added: {', '.join(added)}" if added else "There are already lines there"
        )
        self.state["pick_mode"] = ""
        self.preview_grid()
        self.redraw()

    def _picked_positions(
        self,
        geometry: api.Geometry,
        frame: api.Frame,
        camera: Any,
        size: Sequence[int],
        click: NDArray[np.float64],
    ) -> snapping.Positions | None:
        """What the click means, as positions (m) per axis; None if it hit nothing."""
        local = frame.to_local(geometry.vertices)
        kind = str(self.state["line_pick_kind"])
        parts = str(self.state["line_pick_parts"])
        surface = geometry if isinstance(geometry, api.TriSurface) else None
        solid = picking.Surface(surface.corners) if surface is not None else None
        screen = picking.project(camera, size, geometry.vertices)

        def visible(point: NDArray[np.float64]) -> bool:
            if solid is None:
                return True
            start, stop = picking.view_ray(
                camera, size, picking.project(camera, size, point[None])[0]
            )
            hit = solid.first_hit(start, stop)
            slack = 1e-3 * float(np.linalg.norm(np.ptp(geometry.vertices, axis=0)))
            return hit is None or bool(
                np.linalg.norm(hit[1] - start) >= np.linalg.norm(point - start) - slack
            )

        if kind == "face" and surface is not None and solid is not None:
            hit = solid.first_hit(*picking.view_ray(camera, size, click))
            if hit is None:
                return None
            return snapping.face_positions(
                local, surface.triangles, surface.face_tag, hit[0], parts
            )
        if surface is not None:
            edges, keys = snapping.feature_edges(local, surface.triangles, surface.face_tag)
        else:
            assert isinstance(geometry, api.PolyRegion)
            edges, keys = geometry.segments, geometry.edge_tag
        if kind == "point":
            corners = np.unique(edges)
            away = np.linalg.norm(screen[corners] - click, axis=1)
            for k in np.argsort(away):
                if away[k] > _PICK_PIXELS:
                    break
                if visible(geometry.vertices[corners[k]]):
                    return snapping.point_positions(local[corners[k]])
            return None
        groups = snapping.chains(local, edges, keys)
        a, d = screen[edges[:, 0]], screen[edges[:, 1]] - screen[edges[:, 0]]
        t = np.sum((click - a) * d, axis=1) / np.maximum(np.sum(d * d, axis=1), 1e-12)
        t = np.clip(t, 0.0, 1.0)
        away = np.linalg.norm(a + t[:, None] * d - click, axis=1)
        for k in np.argsort(away):
            if away[k] > _PICK_PIXELS:
                break
            start, stop = geometry.vertices[edges[k]]
            if visible(start + t[k] * (stop - start)):
                return snapping.edge_positions(local, edges, groups, int(k), parts)
        if surface is None:  # a click inside a round hole of a flat shape
            assert isinstance(geometry, api.PolyRegion)
            return _hole_around(geometry, frame, local, edges, groups, camera, size, click, parts)
        return None

    # -- projects --------------------------------------------------------------------------
    def _settings(self) -> dict[str, Any]:
        """Job settings without what is recomputed, such as set sizes and colours."""
        settings = {key: copy.deepcopy(self.state[key]) for key in default_state()}
        settings["sets"] = [
            {key: s[key] for key in ("name", "kind", "select")} for s in settings["sets"]
        ]
        return settings

    def _snapshot(self) -> dict[str, Any]:
        return {**self._settings(), **{key: self.state[key] for key in VIEW_KEYS}}

    def check_unsaved(self) -> None:
        """Flag settings that differ from the saved or newly created project."""
        self.state["unsaved"] = self._snapshot() != self._saved

    def mark_saved(self) -> None:
        """Take the current settings as the saved ones."""
        self._saved = self._snapshot()
        self.state["unsaved"] = False

    def reset_reference(self) -> None:
        """Put every reference plane setting, and its visibility, back to the default."""
        defaults = {**default_state(), **view_state()}
        for key in (*REFERENCE_KEYS, "show_reference"):
            self.state[key] = defaults[key]

    def new_project(self) -> None:
        """Drop the model and mesh and return all settings to their defaults."""
        defaults = {**default_state(), **view_state()}
        for key in (*default_state(), *VIEW_KEYS):
            self.state[key] = defaults[key]
        for key in (
            "node",
            "model_name",
            "model_info",
            "model_count",
            "model_extent",
            "watertight",
            "face_ids",
            "cad_faces",
            "plot_svg",
            "estimate",
            "estimate_rows",
            "thin_note",
            "solid_rows",
            "material_legend",
            "mesh_note",
            "line_rows",
            "line_value",
            "segment_rows",
            "mesh_view",
            "seg_axis",
            "seg_region",
            "seg_from",
            "seg_to",
            "stats",
            "overlap_note",
            "size_note",
            "pick_mode",
            "picked_count",
            "set_name",
            "project_name",
            "error",
            *form_state(),
        ):
            self.state[key] = defaults[key]
        self.geometry, self.result, self._loaded = None, None, ()
        self._picked = np.empty((0, 3))
        self.redraw()
        self.state["message"] = "New project"
        self.mark_saved()

    def refresh_projects(self) -> None:
        """Update the list of saved projects."""
        self.state["project_list"] = project.list_projects(self.projects)

    def save_project(self, name: str, camera: Any = None, overwrite: bool = False) -> bool:
        """Save settings, view and a copy of the model under a project name.

        Args:
            name: Project name; one saved in other letter case keeps its name.
            camera: Camera of the browser view.
            overwrite: Replace another project of that name.

        Returns:
            ``False`` if another project has the name and ``overwrite`` is not set.

        Raises:
            ValueError: For an unsafe name or a missing model file.
        """
        name = project.stored_name(self.projects, name)
        current = str(self.state["project_name"])
        taken = name.lower() != current.lower() and project.exists(self.projects, name)
        if taken and not overwrite:
            return False
        model = None
        if self.state["source"] == "file" and str(self.state["file_path"]).strip():
            model = Path(self._model_path())
        content = project.Project(
            settings=self._settings(),
            view={key: self.state[key] for key in VIEW_KEYS},
            camera=project.normalize_camera(camera),
            meshed=self.result is not None,
            model=model,
        )
        saved = project.write_project(self.projects, name, content)
        if model is not None:
            # Work on the project's copy from now on; it is the same geometry.
            loaded = self._loaded == self._geometry_key()
            self.state["file_path"] = str(saved)
            if loaded:
                self._loaded = self._geometry_key()
        self.state["project_name"] = name
        self.state["message"] = f"Saved project {name}"
        self.mark_saved()
        return True

    def load_saved(self, name: str) -> project.Project:
        """Restore a project's settings and model; the caller regenerates the mesh.

        Returns:
            The project, for its ``meshed`` flag and camera.

        Raises:
            ValueError: If the project or its model cannot be read.
        """
        content = project.read_project(self.projects, name)
        self.new_project()
        for key, value in content.settings.items():
            self.state[key] = value
        if not self.state["model_dim"] and (content.model or self.state["source"] == "implicit"):
            # Saved before the model type was detected.
            self.state["model_dim"] = (
                3 if self.state["dimension"] == 3 or self.state["slice_enabled"] else 2
            )
        for key in VIEW_KEYS:
            if key in content.view:
                self.state[key] = content.view[key]
        self.state["project_name"] = project.check_name(name)
        self.mark_saved()
        if content.model is not None or content.settings["source"] == "implicit":
            self.load()
        self.state["message"] = f"Opened project {name}"
        return content

    def restore_camera(self, camera: dict[str, Any] | None) -> None:
        """Show the view saved with a project."""
        if self.scene is not None and camera is not None:
            self.scene.set_camera(camera)
            self.state["ortho"] = self.scene.parallel
            self._refresh()

    def toggle_projection(self, camera: dict[str, Any]) -> None:
        """Switch the 3D view between orthographic and perspective.

        Args:
            camera: The camera of the browser view, so that the user's viewpoint is kept.
        """
        if self.scene is None or not camera:
            return
        self.state["ortho"] = self.scene.toggle_projection(camera)
        self._refresh()

    # -- save ------------------------------------------------------------------------------
    def _require_result(self) -> api.MeshResult:
        if self.result is None:
            raise ValueError("apply the mesh first")
        # Export settings may have changed since meshing.
        return api.update_sets(self.result, self._job())

    def save(self) -> None:
        """Write the CGNS file and the project YAML next to it."""
        self.workspace.require_local("Saving by path")
        result = self._require_result()
        path = Path(str(self.state["save_path"]))
        api.export(result, str(path))
        project = path.with_suffix(".yaml")
        api.save_project(project, result.job, result.sets, result.statistics)
        self.state["message"] = f"wrote {path} and {project}"

    def download_writer(self) -> Callable[[Path], None]:
        """A function that writes the current mesh to a file; its ending picks the format.

        The mesh is taken now, so the file may be written on another thread.

        Raises:
            ValueError: If there is no mesh.
        """
        result = self._require_result()

        def write(target: Path) -> None:
            api.export(result, str(target))

        return write

    def project_text(self) -> str:
        """Project YAML for download."""
        result = self._require_result()
        target = self.upload_dir / "download.yaml"
        api.save_project(target, result.job, result.sets, result.statistics)
        return target.read_text(encoding="utf-8")

    def open_project(self, path: Path | str) -> None:
        """Restore the settings of a project file and load its model."""
        self.workspace.require_local("Reading a settings file by path")
        job = api.load_project(path)
        for key, value in state_from_job(job).items():
            self.state[key] = value
        self.load()

    def upload_settings(self, content: bytes) -> None:
        """Restore the settings of an uploaded project file, keeping the model that is open.

        A path named in the file is ignored: it means nothing on this server.

        Raises:
            ValueError: If the file is not a project file or is too large.
        """
        if len(content) > _MAX_SETTINGS_BYTES:
            raise ValueError("the settings file is too large")
        target = self.upload_dir / "settings.yaml"
        target.write_bytes(content)
        model = self._model_path()
        values = state_from_job(api.load_project(target))
        if values["source"] == "file":
            if not model:
                raise ValueError("open the model first, then read its settings")
            values["file_path"], values["model_dim"] = model, self.state["model_dim"]
        for key, value in values.items():
            self.state[key] = value
        self.load()
