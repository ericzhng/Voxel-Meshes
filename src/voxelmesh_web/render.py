r"""Module: voxelmesh_web.render

Description: Geometry and voxel mesh as pyvista datasets and actors.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
import pyvista as pv
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation, Slerp

from voxelmesh import api
from voxelmesh_web import picking
from voxelmesh_web.merge import merge_faces

# ParaView defaults: a light solid colour with dark blue edges.
_SURFACE_COLOR = "#e6e6e6"
_EDGE_COLOR = "#000080"
_PLANE_COLOR = "#f59e0b"  # cutting plane
_VOLUME_OPACITY = 0.35
MERGE_ABOVE = 1_000_000  # faces; a browser gets slow beyond this
_FEATURE_ANGLE = 30.0  # degrees, ParaView's default
_OUTLINE_INSET = 0.004  # of a 2D model's size, between the outlines of touching faces
# ParaView's representation menu, in its order (alphabetical by label).
GEOMETRY_MODES = ("feature", "points", "surface", "edges", "wire")
MESH_MODES = ("feature", "points", "surface", "edges", "volume", "wire")
# Of sets and materials. Hex, so that the page and the view show the same colour.
_SET_COLORS = (
    "#ff9800",  # orange
    "#d500f9",  # magenta
    "#00bcd4",  # cyan
    "#fdd835",  # yellow
    "#8bc34a",  # lime
    "#e53935",  # red
    "#1e88e5",  # blue
    "#795548",  # brown
)
# name -> (direction towards the eye, up), both in frame coordinates (e1, e2, e3).
VIEWS = {
    name: (np.array(eye, dtype=float), np.array(up, dtype=float))
    for name, eye, up in (
        ("iso", (1, -1, 1), (0, 0, 1)),
        ("front", (0, -1, 0), (0, 0, 1)),
        ("back", (0, 1, 0), (0, 0, 1)),
        ("left", (-1, 0, 0), (0, 0, 1)),
        ("right", (1, 0, 0), (0, 0, 1)),
        ("top", (0, 0, 1), (0, 1, 0)),
        ("bottom", (0, 0, -1), (0, -1, 0)),
    )
}
_AXIS_COLORS = ("red", "green", "blue")
# Fixed grid lines (planes in 3D): the user's in blue, those found on the model in grey.
LINE_COLORS = {"user": "#1971c2", "auto": "#868e96"}

# Colours of the reference in the view (and of its key in the panel). They differ from the red,
# green and blue of the X, Y, Z axes and from each other, so that each can be told at a glance.
REFERENCE_COLORS = {
    "plane": "#e8590c",  # orange: the translucent reference plane
    "tilt": "#d6336c",  # magenta: the axis the plane is tilted about
    "start": "#0c8599",  # teal: the axis the meshing direction starts along
    "direction": "#7048e8",  # violet, dotted: the meshing direction e1
}
REGION_COLOR = "#2f9e44"  # the region of the segment form
CHOSEN_COLOR = "#ff6f00"  # the CAD faces picked in a form
_FACE_LIFT = 1e-3  # they are drawn this fraction of the model size above its surface
_REFERENCE_MARGIN = 0.25  # the 3D reference plane overhangs the grid box by this fraction per side


def nice_step(extent: float, divisions: int = 10) -> float:
    """Round grid spacing that cuts ``extent`` into about ``divisions`` parts.

    Args:
        extent: Length (m) of the longest side of the model.
        divisions: Wanted number of grid cells along that side.

    Returns:
        A spacing (m) of the form 1, 2 or 5 times a power of ten, e.g. 10 mm for 100 mm.
    """
    if not extent > 0:
        return 1.0
    raw = extent / divisions
    power = 10.0 ** math.floor(math.log10(raw))
    mantissa = raw / power
    for limit, value in ((1.5, 1.0), (3.5, 2.0), (7.5, 5.0)):
        if mantissa < limit:
            return value * power
    return 10.0 * power


def format_length(value: float, scale: float = 1.0, name: str = "") -> str:
    """Length as text in a display unit, e.g. ``format_length(0.01, 1e-3, "mm")`` -> ``"10 mm"``."""
    return f"{round(value / scale, 6) + 0.0:.6g} {name}".strip()


def _plane(
    frame: api.Frame, low: NDArray[np.float64], high: NDArray[np.float64], axis: int, value: float
) -> pv.PolyData:
    """Rectangle (3D) or segment (2D) at ``value`` on a local axis, spanning the grid box."""
    dim = frame.dimension
    others = [k for k in range(dim) if k != axis]
    if dim == 3:
        u, v = others
        corners = np.empty((4, 3))
        corners[:, u] = [low[u], high[u], high[u], low[u]]
        corners[:, v] = [low[v], low[v], high[v], high[v]]
        corners[:, axis] = value
        return pv.PolyData(frame.to_global(corners), faces=[4, 0, 1, 2, 3])
    ends = np.empty((2, 2))
    ends[:, others[0]] = [low[others[0]], high[others[0]]]
    ends[:, axis] = value
    return pv.PolyData(frame.to_global(ends), lines=[2, 0, 1])


def _corners(low: NDArray[np.float64], high: NDArray[np.float64]) -> NDArray[np.float64]:
    """The 8 corners ``(8, 3)`` of a box."""
    return np.array(
        [[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]
    )


# Faces of the box whose corners are ordered as :func:`_corners` returns them.
_BOX_FACES = (
    (0, 1, 3, 2),
    (4, 6, 7, 5),
    (0, 4, 5, 1),
    (2, 3, 7, 6),
    (0, 2, 6, 4),
    (1, 5, 7, 3),
)


def _dashed(start: NDArray[np.float64], end: NDArray[np.float64], dashes: int = 30) -> pv.PolyData:
    """A dotted line from ``start`` to ``end``: ``dashes`` short segments with gaps between."""
    points = start + (end - start) * np.linspace(0.0, 1.0, 2 * dashes)[:, None]
    ids = np.arange(2 * dashes).reshape(-1, 2)
    lines = np.column_stack([np.full(dashes, 2), ids])
    return pv.PolyData(points, lines=lines.ravel())


def reference_grid(
    low: NDArray[np.float64], high: NDArray[np.float64], step: float
) -> NDArray[np.float64]:
    """Grid line segments over a box, on its minimum planes.

    Args:
        low: Box corner ``(d,)`` with the smallest coordinates (local frame, m).
        high: Opposite corner ``(d,)``.
        step: Line spacing (m); lines lie on multiples of it.

    Returns:
        Segments ``(S, 2, d)``. In 2D one family of lines in the plane; in 3D the three planes
        through ``low``, like the walls of a ParaView axes grid.
    """
    dim = len(low)
    start = np.floor(low / step + 1e-9) * step
    stop = np.ceil(high / step - 1e-9) * step
    ticks = [np.arange(a, b + 0.5 * step, step) for a, b in zip(start, stop, strict=True)]
    planes = [None] if dim == 2 else range(3)
    segments = []
    for normal in planes:
        axes = [a for a in range(dim) if a != normal]
        for along, across in (axes, axes[::-1]):
            for value in ticks[across]:
                ends = np.tile(np.zeros(dim), (2, 1))
                if normal is not None:
                    ends[:, normal] = low[normal]
                ends[:, across] = value
                ends[:, along] = (start[along], stop[along])
                segments.append(ends)
    return np.array(segments)


def geometry_data(geometry: api.Geometry) -> pv.PolyData:
    """Surface triangles or boundary segments with a ``tag`` cell array."""
    if isinstance(geometry, api.TriSurface):
        faces = np.column_stack([np.full(len(geometry.triangles), 3), geometry.triangles])
        data = pv.PolyData(geometry.vertices, faces=faces.ravel())
        data.cell_data["tag"] = geometry.face_tag
    else:
        lines = np.column_stack([np.full(len(geometry.segments), 2), geometry.segments])
        data = pv.PolyData(geometry.vertices, lines=lines.ravel())
        data.cell_data["tag"] = geometry.edge_tag
    return data


def feature_lines(data: pv.PolyData) -> pv.PolyData:
    """Boundary, sharp (over ParaView's 30 degrees) and non-manifold edges of triangles."""
    return data.extract_feature_edges(
        feature_angle=_FEATURE_ANGLE,
        boundary_edges=True,
        non_manifold_edges=True,
        feature_edges=True,
        manifold_edges=False,
    )


def outline_lines(geometry: api.TriSurface) -> pv.PolyData:
    """CAD edges of a model; of each body on its own where it has several.

    Two bodies that touch often have their own copy of the face between them, tessellated
    differently; taken together those copies would show as stray edges.
    """
    if not geometry.solids:
        return feature_lines(geometry_data(geometry))
    parts = [
        feature_lines(pv.PolyData.from_regular_faces(geometry.vertices, s.triangles))
        for s in geometry.solids
    ]
    lines = pv.merge([p for p in parts if p.n_cells]) if any(p.n_cells for p in parts) else parts[0]
    lines.clear_data()
    return lines


def _cell_arrays(
    mesh: api.VoxelMesh, cells: NDArray[np.int64], thin: NDArray[np.bool_]
) -> dict[str, NDArray[Any]]:
    """What the view colours and outlines, for the mesh cell behind each face."""
    index = tuple(cells.T)
    out: dict[str, NDArray[Any]] = {
        "fraction": mesh.fraction[index],
        "pinch": mesh.pinch_filled[index].astype(np.uint8),
        "thin": thin[index].astype(np.uint8),
    }
    if mesh.material is not None:
        out["material"] = mesh.material[index]
    return out


def _merged_surface(mesh: api.VoxelMesh, shown: NDArray[np.bool_]) -> pv.PolyData:
    """The outer faces joined into flat rectangles, each with the mean fraction of its cells."""
    thin = api.thin_cells(mesh.cell_mask)
    if mesh.dimension == 3:
        faces = api.boundary_faces(shown)
        cells, axis, outward = faces.cell, faces.axis, faces.outward
        row = np.arange(len(faces))
        u_axis, v_axis = (axis + 1) % 3, (axis + 2) % 3
        u, v = faces.index[row, u_axis], faces.index[row, v_axis]
        planes = [axis, outward, faces.index[row, axis]]
    else:
        cells = np.argwhere(shown)
        u, v = cells[:, 0], cells[:, 1]
        planes = []
    arrays = _cell_arrays(mesh, cells, thin)
    flags = [arrays["pinch"], arrays["thin"], arrays.get("material", arrays["pinch"])]
    groups = np.stack([np.asarray(c, np.int64) for c in (*planes, *flags)], axis=1)
    found = merge_faces(groups, u, v)
    first = found.first
    # Corners counter-clockwise about +axis; a face looking the other way runs them backwards.
    corner_u, corner_v = found.u[:, [0, 1, 1, 0]], found.v[:, [0, 0, 1, 1]]
    nodes = np.empty((len(first), 4, mesh.dimension), np.int64)
    if mesh.dimension == 3:
        back = outward[first] < 0
        corner_u[back], corner_v[back] = corner_u[back][:, ::-1], corner_v[back][:, ::-1]
        r = np.arange(len(first))
        nodes[r, :, axis[first]] = faces.index[first, axis[first]][:, None]
        nodes[r, :, u_axis[first]] = corner_u
        nodes[r, :, v_axis[first]] = corner_v
    else:
        nodes[:, :, 0], nodes[:, :, 1] = corner_u, corner_v
    size = tuple(n + 1 for n in mesh.grid.shape)
    flat = np.ravel_multi_index(tuple(nodes.reshape(-1, mesh.dimension).T), size)
    used, quads = np.unique(flat, return_inverse=True)
    points = mesh.node_points(np.stack(np.unravel_index(used, size), axis=1))
    data = pv.PolyData.from_regular_faces(points, quads.reshape(-1, 4))
    for name, values in arrays.items():
        data.cell_data[name] = values[first]
    total = np.bincount(found.owner, weights=arrays["fraction"])
    data.cell_data["fraction"] = (total / np.bincount(found.owner)).astype(np.float32)
    data.field_data["merged"] = np.array([1])
    return data


def voxel_surface(mesh: api.VoxelMesh, mask: NDArray[np.bool_] | None = None) -> pv.PolyData:
    """Visible quads of the kept cells with ``fraction`` and ``pinch`` cell arrays.

    Only the outer faces are drawn in 3D, so the data sent to the browser grows with the surface
    of the mesh and not with its volume. If the whole mesh has more than :data:`MERGE_ABOVE`
    faces, neighbouring flat ones are joined into rectangles and the data is marked with a
    ``merged`` field, also when only a part is shown.

    Args:
        mesh: The mesh.
        mask: Cells to show; defaults to the kept cells.

    Returns:
        Quads in global coordinates.
    """
    shown = mesh.cell_mask if mask is None else mask
    # By the whole mesh, so that a clip plane does not bring the cell edges back.
    drawn = len(mesh.boundary_faces) if mesh.dimension == 3 else mesh.n_cells
    if drawn > MERGE_ABOVE:
        return _merged_surface(mesh, shown)
    if mesh.dimension == 3:
        faces = api.boundary_faces(shown)
        cells = faces.cell
        nodes = tuple(n + 1 for n in mesh.grid.shape)
        corners = faces.node_indices().reshape(-1, 3)
        flat = np.ravel_multi_index((corners[:, 0], corners[:, 1], corners[:, 2]), nodes)
        used, quads = np.unique(flat, return_inverse=True)
        points = mesh.node_points(np.stack(np.unravel_index(used, nodes), axis=1))
        quads = quads.reshape(-1, 4)
    else:
        points, quads, cells = mesh.unstructured()
    data = pv.PolyData.from_regular_faces(points, quads)
    for name, values in _cell_arrays(mesh, cells, api.thin_cells(mesh.cell_mask)).items():
        data.cell_data[name] = values
    return data


def _rgb(colors: Sequence[str]) -> NDArray[np.uint8]:
    """Colour names as rows of 8-bit red, green and blue."""
    return np.array([pv.Color(c).int_rgb for c in colors], dtype=np.uint8)


def _visible(
    mesh: api.VoxelMesh, points: NDArray[np.float64], below: tuple[int, float] | None
) -> NDArray[np.bool_]:
    """Which global points are not above the local coordinate ``below``."""
    if below is None:
        return np.ones(len(points), dtype=bool)
    axis, limit = below
    local = mesh.frame.to_local(points)[:, axis]
    return np.asarray(local <= limit + 1e-9 * np.ptp(mesh.grid.nodes[axis]), dtype=bool)


def _clip_limit(mesh: api.VoxelMesh, clip: tuple[int, float]) -> float:
    """Upper face (local, m) of the cells that stay visible under a clip ``(axis, position)``."""
    axis, position = clip
    nodes = mesh.grid.nodes[axis]
    cut = nodes[0] + position * (nodes[-1] - nodes[0])
    # Every cell that starts below the cut is kept whole.
    return float(nodes[int(np.count_nonzero(nodes[:-1] < cut))])


def set_data(
    mesh: api.VoxelMesh, item: api.NamedSet, below: tuple[int, float] | None = None
) -> pv.DataSet:
    """Highlight geometry of one named set.

    Args:
        mesh: The mesh.
        item: The set.
        below: Optional ``(axis, local coordinate in m)``; entities centred above it are left out.

    Returns:
        Points, lines or quads in global coordinates.
    """
    faces = mesh.boundary_faces
    if item.kind == "node":
        shape = tuple(n + 1 for n in mesh.grid.shape)
        ijk = np.stack(np.unravel_index(item.ids, shape), axis=1)
        points = mesh.node_points(ijk)
        return pv.PolyData(points[_visible(mesh, points, below)])
    if item.kind == "edge":
        edges, _ = api.face_edges(faces, mesh.grid.shape)
        corners = edges.node_indices()[item.ids]
    else:
        corners = faces.node_indices()[item.ids]
    size = corners.shape[1]
    points = mesh.node_points(corners.reshape(-1, mesh.dimension))
    centres = points.reshape(len(corners), size, -1).mean(axis=1)
    points = points.reshape(len(corners), size, -1)[_visible(mesh, centres, below)].reshape(-1, 3)
    if size == 4:
        quads = points.reshape(-1, 4, 3)
        normals = np.cross(quads[:, 2] - quads[:, 0], quads[:, 3] - quads[:, 1])
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        lift = 0.02 * min(float(np.min(mesh.grid.sizes(a))) for a in range(mesh.dimension))
        points = (quads + lift * normals[:, None, :]).reshape(-1, 3)
    cells = np.column_stack(
        [np.full(len(points) // size, size), np.arange(len(points)).reshape(-1, size)]
    ).ravel()
    if size == 2:
        return pv.PolyData(points, lines=cells)
    return pv.PolyData(points, faces=cells)


class CameraState(NamedTuple):
    """Pose of the camera in global coordinates.

    Attributes:
        position: Eye ``(3,)``.
        focal: Point looked at ``(3,)``.
        up: View-up vector ``(3,)``.
        scale: Half the visible height in orthographic view.
    """

    position: NDArray[np.float64]
    focal: NDArray[np.float64]
    up: NDArray[np.float64]
    scale: float


def _basis(state: CameraState) -> NDArray[np.float64]:
    """Orthonormal camera axes (right, up, towards the eye) as columns."""
    back = state.position - state.focal
    back = back / np.linalg.norm(back)
    right = np.cross(state.up, back)
    right = right / np.linalg.norm(right)
    return np.column_stack([right, np.cross(back, right), back])


def camera_path(start: CameraState, end: CameraState, steps: int) -> list[CameraState]:
    """Poses that turn the camera from ``start`` to ``end`` about the point it looks at.

    The view direction follows the shortest rotation (also for a half turn), the point looked at
    moves in a straight line, and the distance and zoom change smoothly. Time is eased so the
    motion starts and stops gently.

    Args:
        start: Pose to leave.
        end: Pose to reach.
        steps: Number of poses to return, the last being ``end``.

    Returns:
        ``steps`` poses; just ``[end]`` if nothing changes.
    """
    turn = _basis(start).T @ _basis(end)
    moved = (
        np.linalg.norm(start.focal - end.focal) > 1e-12
        or abs(math.acos(max(-1.0, min(1.0, (np.trace(turn) - 1) / 2)))) > 1e-9
        or abs(start.scale - end.scale) > 1e-12
        or abs(
            np.linalg.norm(start.position - start.focal) - np.linalg.norm(end.position - end.focal)
        )
        > 1e-12
    )
    if steps < 2 or not moved:
        return [end]
    slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([_basis(start), _basis(end)])))
    d0 = float(np.linalg.norm(start.position - start.focal))
    d1 = float(np.linalg.norm(end.position - end.focal))
    poses = []
    for k in range(1, steps + 1):
        s = k / steps
        t = s * s * (3 - 2 * s)  # smoothstep
        axes = slerp(t).as_matrix()
        focal = start.focal + t * (end.focal - start.focal)
        distance = d0 * (d1 / d0) ** t
        scale = (
            start.scale * (end.scale / start.scale) ** t
            if start.scale > 0 < end.scale
            else end.scale
        )
        poses.append(CameraState(focal + axes[:, 2] * distance, focal, axes[:, 1], scale))
    poses[-1] = end
    return poses


class Scene:
    """Actors of the 3D view."""

    def __init__(self) -> None:
        """Create an off-screen plotter."""
        # pyvista's Plotter methods are typed through mixins that checkers misread.
        self.plotter: Any = pv.Plotter(off_screen=True)
        self.plotter.set_background("#f3f5f7")
        self._parallel = False
        self.merged = False  # the mesh shown has its flat faces joined
        # Set when the server moves the camera, so that the browser can follow.
        self.camera_moved = False
        self._actors: dict[str, Any] = {}
        self._inputs: dict[str, pv.DataSet] = {}  # the data each actor's mapper reads

    @property
    def camera(self) -> Any:
        """The VTK camera."""
        return self.plotter.camera

    def size(self) -> tuple[int, int]:
        """Window size in pixels."""
        width, height = self.plotter.render_window.GetSize()
        return int(width), int(height)

    def clear(self) -> None:
        """Hide all actors."""
        for actor in self._actors.values():
            actor.visibility = False

    def _put(self, name: str, data: pv.DataSet, **style: Any) -> None:
        """Show ``data`` in the actor called ``name``, creating the actor on first use.

        Actors are updated rather than replaced: the browser view knows VTK objects by their
        memory address, so a new object at the address of a deleted one inherits stale state.
        The style of a name must therefore not change.
        """
        if "scalars" in style:
            data.set_active_scalars(style["scalars"])
        actor = self._actors.get(name)
        if actor is None:
            actor = self.plotter.add_mesh(data, name=name, reset_camera=False, **style)
            self._actors[name], self._inputs[name] = actor, data
            return
        # Not ``actor.mapper.dataset``: with scalars, newer pyvista puts a filter before the
        # mapper and may then hand out the filter's output, a copy that changes go nowhere.
        held = self._inputs[name]
        held.copy_from(data)
        if "scalars" in style:
            held.set_active_scalars(style["scalars"])
            if "clim" not in style and not style.get("rgb"):
                actor.mapper.scalar_range = held.get_data_range(style["scalars"])
        actor.mapper.update()
        actor.visibility = True

    def show_geometry(
        self,
        geometry: api.Geometry,
        overlay: bool = False,
        mode: str = "wire",
        surface: api.TriSurface | None = None,
    ) -> None:
        """Model in one of ParaView's representations, or a faint wireframe over a mesh.

        Args:
            geometry: Surface or region.
            overlay: Draw a faint wireframe over a mesh instead; ``mode`` is ignored.
            mode: One of :data:`GEOMETRY_MODES`: ``"feature"`` (boundary, sharp and
                non-manifold edges), ``"points"``, ``"surface"``, ``"edges"`` (surface with
                edges) or ``"wire"``.
            surface: Triangles of the model file; a 2D region has none of its own. Without it
                every mode shows the outline of the region.
        """
        if overlay:
            # The CAD edges only; a flat region already is its outline.
            data = geometry_data(geometry)
            edges = outline_lines(geometry) if isinstance(geometry, api.TriSurface) else data
            if edges.n_cells:
                self._put("outline", edges, color="gray", line_width=2, opacity=0.6, lighting=False)
            else:  # a smooth closed body such as a sphere has none: show its triangles faintly
                self._put("outline_net", data, style="wireframe", color="gray", opacity=0.3)
            return
        if surface is None:
            self._put(
                "geom",
                geometry_data(geometry),
                scalars="tag",
                cmap="tab20",
                show_scalar_bar=False,
                line_width=3,
            )
            return
        data = geometry_data(surface)
        name = f"geom_{mode}"
        if mode == "points":
            self._put(
                name,
                data,
                style="points",
                color=_EDGE_COLOR,
                point_size=4,
                render_points_as_spheres=True,
                lighting=False,
            )
        elif mode == "wire":
            self._put(name, data, style="wireframe", color=_EDGE_COLOR, lighting=False)
        elif mode == "edges":
            self._put(name, data, color=_SURFACE_COLOR, show_edges=True, edge_color=_EDGE_COLOR)
        elif mode == "feature":
            lines = outline_lines(surface)
            if lines.n_cells:  # a smooth closed body has none
                self._put(name, lines, color=_EDGE_COLOR, line_width=2, lighting=False)
        else:
            self._put("geom_surface", data, color=_SURFACE_COLOR)

    def show_slice_plane(
        self, body: api.TriSurface, normal: NDArray[np.float64], offset: float
    ) -> None:
        """Faint body and a translucent plane through it, drawn to place a plane cut.

        Args:
            body: Triangles of the whole model (global coordinates, m).
            normal: Unit plane normal ``(3,)``.
            offset: Plane position along ``normal`` (m).
        """
        self._put("slice_body", geometry_data(body), color=_SURFACE_COLOR, opacity=0.2)
        other = np.eye(3)[int(np.argmin(np.abs(normal)))]
        u = np.cross(normal, other)
        u /= np.linalg.norm(u)
        v = np.cross(normal, u)
        a, b = body.vertices @ u, body.vertices @ v
        pad = 0.08 * max(float(np.ptp(a)), float(np.ptp(b)), 1e-12)
        a0, a1, b0, b1 = a.min() - pad, a.max() + pad, b.min() - pad, b.max() + pad
        corners = [(a0, b0), (a1, b0), (a1, b1), (a0, b1)]
        quad = np.array([normal * offset + p * u + q * v for p, q in corners])
        self._put(
            "slice_plane",
            pv.PolyData(quad, faces=[4, 0, 1, 2, 3]),
            color=_PLANE_COLOR,
            opacity=0.3,
            show_edges=True,
            edge_color=_PLANE_COLOR,
            line_width=2,
            lighting=False,
        )

    def show_bbox(
        self, frame: api.Frame, low: NDArray[np.float64], high: NDArray[np.float64]
    ) -> None:
        """Edges of the model's bounding box in the frame."""
        dim = len(low)
        corners = np.array(
            [[(low, high)[(i >> a) & 1][a] for a in range(dim)] for i in range(2**dim)]
        )
        lines = [
            [2, i, i | (1 << a)] for i in range(2**dim) for a in range(dim) if not i & (1 << a)
        ]
        data = pv.PolyData(frame.to_global(corners), lines=np.array(lines).ravel())
        self._put("bbox", data, color="#1f2933", line_width=1.5, lighting=False)

    def show_reference_grid(self, frame: api.Frame, segments: NDArray[np.float64]) -> None:
        """Light grid lines, given as local segments ``(S, 2, d)`` of a frame."""
        dim = segments.shape[-1]
        points = frame.to_global(segments.reshape(-1, dim))
        lines = np.column_stack([np.full(len(segments), 2), np.arange(len(points)).reshape(-1, 2)])
        data = pv.PolyData(points, lines=lines.ravel())
        self._put("refgrid", data, color="#9aa5b1", opacity=0.7, line_width=1, lighting=False)

    def _show_lines(
        self,
        frame: api.Frame,
        low: NDArray[np.float64],
        high: NDArray[np.float64],
        lines: list[tuple[list[float], list[float]]],
    ) -> None:
        """The fixed grid lines, reaching a little beyond the grid box so that they show."""
        dim = frame.dimension
        margin = 0.05 * np.max(high - low)
        exact = 1e-6 * np.max(high - low)
        for a, (user, found) in enumerate(lines):
            wide_low, wide_high = low - margin, high + margin
            automatic = [v for v in found if all(abs(v - u) > exact for u in user)]
            for kind, values in (("user", user), ("auto", automatic)):
                inside = [v for v in values if low[a] - exact <= v <= high[a] + exact]
                if kind == "auto":  # the model's ends are always lines: no need to mark them
                    inside = [v for v in inside if low[a] + exact < v < high[a] - exact]
                for number, value in enumerate(inside):
                    shape = _plane(frame, wide_low, wide_high, a, value)
                    name = f"line_{kind}{dim}_{a}_{number}"
                    color = LINE_COLORS[kind]
                    if dim == 3:
                        # Automatic planes can be many: outlines only, or they bury the model.
                        if kind == "user":
                            self._put(name, shape, color=color, opacity=0.18, lighting=False)
                        edge = shape.extract_all_edges()
                        width = 2.0 if kind == "user" else 1.0
                        self._put(
                            f"edge_{name}", edge, color=color, line_width=width, lighting=False
                        )
                    else:
                        self._put(name, shape, color=color, line_width=2.0, lighting=False)

    def show_region(
        self, frame: api.Frame, grid: api.RectilinearGrid, axis: int, start: float, end: float
    ) -> None:
        """Highlight the stretch of the grid box between two local coordinates on one axis.

        Args:
            frame: Mesh frame.
            grid: Grid whose box the highlight spans.
            axis: Local axis index.
            start: Lower end (m).
            end: Upper end (m).
        """
        dim = frame.dimension
        low = np.array([x[0] for x in grid.nodes])
        high = np.array([x[-1] for x in grid.nodes])
        margin = 0.02 * (high - low).max()
        low, high = low - margin, high + margin
        low[axis], high[axis] = start, end
        if dim == 3:
            box = pv.PolyData(
                frame.to_global(_corners(low, high)),
                faces=np.hstack([[4, *face] for face in _BOX_FACES]),
            )
            self._put("region3", box, color=REGION_COLOR, opacity=0.15, lighting=False)
            self._put(
                "edge_region3",
                box.extract_all_edges(),
                color=REGION_COLOR,
                line_width=2.0,
                lighting=False,
            )
        else:
            corners = np.array(
                [[low[0], low[1]], [high[0], low[1]], [high[0], high[1]], [low[0], high[1]]]
            )
            shape = pv.PolyData(frame.to_global(corners), faces=[4, 0, 1, 2, 3])
            self._put("region2", shape, color=REGION_COLOR, opacity=0.2, lighting=False)

    def show_frame(
        self,
        frame: api.Frame,
        grid: api.RectilinearGrid,
        lines: list[tuple[list[float], list[float]]],
        guides: tuple[NDArray[np.float64] | None, NDArray[np.float64]] | None = None,
        cover: NDArray[np.float64] | None = None,
        plane_axis: NDArray[np.float64] | None = None,
        show_reference: bool = True,
    ) -> None:
        """The reference and the fixed grid lines (planes in 3D).

        ``lines`` gives per axis the local coordinates (m) the user fixed and those found on the
        model; empty to draw none.

        The reference is orange: in 2D the line along ``e1`` at the start of ``e2``, in 3D the
        plane perpendicular to ``e3`` through the middle of the grid (so it cuts the model) and a
        little beyond it, with a line along ``e1``. The mesh is built parallel to it.

        ``guides`` adds the two axes that define the reference, through its centre: the global
        axis the plane is tilted about (blue, 3D only) and the axis the direction starts along
        (green), given as global unit vectors.

        ``cover`` gives the global points ``(N, 3)`` (m) that the 3D reference plane centres on and
        reaches beyond (default: the grid box). ``plane_axis`` is the first axis of the tilted
        plane (a global unit vector, default ``e1``) that the drawn rectangle is aligned to.
        With ``show_reference`` false only the fixed grid lines are drawn.
        """
        dim = frame.dimension
        low = np.array([x[0] for x in grid.nodes])
        high = np.array([x[-1] for x in grid.nodes])
        self._show_lines(frame, low, high, lines)
        if not show_reference:
            return
        if dim == 3:
            # The plane belongs to the reference plane alone: it is built from the tilted axes of
            # that plane and centred on the model, so neither the start axis nor the angle of the
            # meshing direction moves it. It reaches beyond the model's surface.
            points = cover if cover is not None else frame.to_global(_corners(low, high))
            centre = 0.5 * (points.min(axis=0) + points.max(axis=0))
            rel = points - centre
            scale = 1.0 + 2.0 * _REFERENCE_MARGIN
            normal = frame.axes[2]
            first = frame.axes[0] if plane_axis is None else plane_axis
            second = np.cross(normal, first)
            half_a = scale * float(np.abs(rel @ first).max())
            half_b = scale * float(np.abs(rel @ second).max())
            corners = np.array(
                [
                    centre - half_a * first - half_b * second,
                    centre + half_a * first - half_b * second,
                    centre + half_a * first + half_b * second,
                    centre - half_a * first + half_b * second,
                ]
            )
            self._put(
                "reference3",
                pv.PolyData(corners, faces=[4, 0, 1, 2, 3]),
                color=REFERENCE_COLORS["plane"],
                lighting=False,
                opacity=0.3,
            )
            along = frame.axes[0]
            half_e1 = scale * float(np.abs(rel @ along).max())
            ends = np.array([centre - half_e1 * along, centre + half_e1 * along])
            half = 0.75 * float(np.max(np.ptp(points, axis=0)))
        else:
            ends = frame.to_global(np.array([[low[0], low[1]], [high[0], low[1]]]))
            centre = frame.to_global((0.5 * (low + high))[None])[0]
            half = 0.75 * float(np.max(high - low))
        if guides is not None:
            tilt_axis, start_axis = guides
            for name, vector, color in (
                ("reference_tilt", tilt_axis, REFERENCE_COLORS["tilt"]),
                ("reference_start", start_axis, REFERENCE_COLORS["start"]),
            ):
                if vector is not None:
                    line = pv.PolyData(
                        np.array([centre - half * vector, centre + half * vector]), lines=[2, 0, 1]
                    )
                    self._put(name, line, color=color, line_width=3.0, lighting=False)
        name = "reference_e1" if dim == 3 else "reference2"  # the dotted meshing direction
        self._put(
            name,
            _dashed(ends[0], ends[1]),
            color=REFERENCE_COLORS["direction"],
            line_width=3.0,
            lighting=False,
        )

    def show_solids(self, geometry: api.Geometry, colors: Sequence[str]) -> None:
        """The bodies of a model, each in its colour: translucent in 3D, outlines in 2D.

        Args:
            geometry: A surface or region with solids.
            colors: Colour of each solid.
        """
        if not isinstance(geometry, api.TriSurface):
            segments, _ = geometry.all_segments()
            ends = geometry.vertices[segments]
            # Faces that touch share an edge: draw each outline a little inside its own face.
            inward = np.cross(geometry.normal, ends[:, 1] - ends[:, 0])
            length = np.linalg.norm(inward, axis=1, keepdims=True)
            step = _OUTLINE_INSET * float(np.max(np.ptp(geometry.vertices, axis=0)))
            points = (ends + step * (inward / np.maximum(length, 1e-300))[:, None, :]).reshape(
                -1, 3
            )
            pairs = np.arange(len(points)).reshape(-1, 2)
            outline = pv.PolyData(
                points, lines=np.column_stack([np.full(len(pairs), 2), pairs]).ravel()
            )
            sizes = [len(s.segments) for s in geometry.solids]
            outline.cell_data["rgb"] = np.repeat(_rgb(colors), sizes, axis=0)
            self._put("solid_lines", outline, scalars="rgb", rgb=True, line_width=3, lighting=False)
            return
        surface = geometry
        counts = [len(s.triangles) for s in surface.solids]
        triangles = np.concatenate([s.triangles for s in surface.solids])
        data = pv.PolyData.from_regular_faces(surface.vertices, triangles)
        data.cell_data["rgb"] = np.repeat(_rgb(colors), counts, axis=0)
        lines = outline_lines(surface)
        self._put("solids", data, scalars="rgb", rgb=True, opacity=0.5, ambient=0.45, diffuse=0.65)
        if lines.n_cells:
            self._put("solid_edges", lines, color=_EDGE_COLOR, line_width=2, lighting=False)

    def show_faces(self, geometry: api.Geometry, ids: Sequence[int]) -> None:
        """Highlight CAD faces of the model (2D: its edges).

        Args:
            geometry: Surface or region.
            ids: Face or edge ids.
        """
        if isinstance(geometry, api.TriSurface):
            triangles, tags = geometry.all_triangles()
            corners = geometry.vertices[triangles[np.isin(tags, ids)]]
            if not len(corners):
                return
            # Lifted a little off the surface below, which would otherwise show through.
            normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-300)
            lift = _FACE_LIFT * float(np.max(np.ptp(geometry.vertices, axis=0)))
            points = (corners + lift * normals[:, None, :]).reshape(-1, 3)
            data = pv.PolyData.from_regular_faces(points, np.arange(len(points)).reshape(-1, 3))
            self._put("chosen_faces", data, color=CHOSEN_COLOR, lighting=False)
            return
        segments, tags = geometry.all_segments()
        chosen = segments[np.isin(tags, ids)]
        if len(chosen):
            lines = np.column_stack([np.full(len(chosen), 2), chosen]).ravel()
            data = pv.PolyData(geometry.vertices, lines=lines)
            self._put("chosen_edges", data, color=CHOSEN_COLOR, line_width=6, lighting=False)

    def show_mesh(
        self,
        mesh: api.VoxelMesh,
        clip: tuple[int, float] | None = None,
        pinch: bool = True,
        mode: str = "edges",
        thin: bool = False,
        colors: Sequence[str] | None = None,
    ) -> None:
        """Voxels coloured by inside fraction, in one of ParaView's representations.

        Args:
            mesh: The mesh.
            clip: Optional ``(axis, position in [0, 1])`` clip plane.
            pinch: Outline pinch-filled cells.
            mode: One of :data:`MESH_MODES`. ``"volume"`` shows the body translucent, so
                that the inside fraction can be read through it (the browser view cannot
                volume-render a non-uniform grid).
            thin: Outline cells in runs shorter than three.
            colors: Colour name per material, to colour a mesh with materials by them.
        """
        self.merged = False
        if not mesh.n_cells:
            return
        mask = mesh.cell_mask
        if clip is not None:
            axis = clip[0]
            shape = [1] * mesh.dimension
            shape[axis] = -1
            nodes = mesh.grid.nodes[axis]
            mask = mask & (nodes[1:] <= _clip_limit(mesh, clip)).reshape(shape)
        if not mask.any():
            return
        data = voxel_surface(mesh, mask)
        self.merged = "merged" in data.field_data
        if self.merged and mode == "edges":
            mode = "surface"  # the outlines of the rectangles would pass for cells
        scalar = {
            "scalars": "fraction",
            "clim": (0.0, 1.0),
            "cmap": "viridis",
            "show_scalar_bar": False,
        }
        suffix = ""
        if colors and mesh.material is not None:
            numbers = np.asarray(data.cell_data["material"]) - 1
            data.cell_data["rgb"] = _rgb(colors)[numbers]
            scalar = {"scalars": "rgb", "rgb": True}
            suffix = "_material"
        # The browser view has a single headlight: keep slanted faces bright.
        light = {"ambient": 0.45, "diffuse": 0.65}
        name = ("mesh" if mode == "edges" else f"mesh_{mode}") + suffix
        if mode == "points":
            self._put(
                name, data, style="points", point_size=5, render_points_as_spheres=True, **scalar
            )
        elif mode == "wire":
            self._put(name, data, style="wireframe", lighting=False, **scalar)
        elif mode == "surface":
            self._put(name, data, **scalar, **light)
        elif mode == "volume":
            self._put(name, data, opacity=_VOLUME_OPACITY, **scalar, **light)
        elif mode == "feature":
            lines = feature_lines(data)
            if lines.n_cells:
                self._put(name, lines, color=_EDGE_COLOR, line_width=2, lighting=False)
        else:
            self._put(name, data, show_edges=True, **scalar, **light)
        for name, flag, shown, color in (
            ("pinch", "pinch", pinch, "red"),
            ("thin", "thin", thin, "orange"),
        ):
            found = np.asarray(data.cell_data[flag], dtype=bool)
            if shown and found.any():
                marked = pv.PolyData.from_regular_faces(data.points, data.regular_faces[found])
                self._put(name, marked, color=color, style="wireframe", line_width=4)

    def show_sets(
        self,
        mesh: api.VoxelMesh,
        sets: list[api.NamedSet],
        clip: tuple[int, float] | None = None,
    ) -> None:
        """Highlight named sets in their colours, cut like the mesh."""
        below = None if clip is None else (clip[0], _clip_limit(mesh, clip))
        for number, item in enumerate(sets):
            if not len(item.ids) or item.name == "unassigned":
                continue
            data = set_data(mesh, item, below)
            if not data.n_points:
                continue
            self._put(
                f"set{number}",
                data,
                color=set_color(number),
                lighting=False,
                line_width=5,
                point_size=10,
            )

    def show_points(self, points: NDArray[np.float64]) -> None:
        """Mark picked entities that are not yet a set."""
        if len(points):
            self._put("picked", pv.PolyData(points), color="red", point_size=12, lighting=False)

    def camera_state(self) -> CameraState:
        """The current pose of the camera."""
        camera = self.camera
        return CameraState(
            np.array(camera.position, dtype=np.float64),
            np.array(camera.focal_point, dtype=np.float64),
            np.array(camera.up, dtype=np.float64),
            float(camera.parallel_scale),
        )

    def apply_camera(self, state: CameraState) -> None:
        """Move the camera to a pose, keeping its projection."""
        camera = self.camera
        camera.position = state.position
        camera.focal_point = state.focal
        camera.up = state.up
        if self._parallel:
            camera.parallel_scale = state.scale
        self.plotter.reset_camera_clipping_range()
        self.camera_moved = True

    def fit(self) -> None:
        """Frame everything that is shown, keeping the view direction."""
        self.plotter.reset_camera()
        self.camera_moved = True

    def look_along(self, view: str, axes: NDArray[np.float64]) -> None:
        """Show one of the standard views of a frame.

        Args:
            view: A key of :data:`VIEWS`, e.g. ``"front"`` or ``"iso"``.
            axes: Unit vectors ``e1, e2, e3`` as rows ``(3, 3)``.
        """
        eye, up = VIEWS[view]
        self.plotter.view_vector(eye @ axes, viewup=up @ axes)
        self.plotter.reset_camera()
        self.camera_moved = True

    def set_camera(self, data: Mapping[str, Any]) -> None:
        """Restore a camera described like the browser view reports it."""
        camera = self.camera
        camera.position = data["position"]
        camera.focal_point = data["focalPoint"]
        camera.up = data["viewUp"]
        self._parallel = bool(data["parallelProjection"])
        camera.parallel_projection = self._parallel
        camera.parallel_scale = data["parallelScale"]
        camera.view_angle = data["viewAngle"]
        self.plotter.reset_camera_clipping_range()
        self.camera_moved = True

    @property
    def parallel(self) -> bool:
        """Whether the camera is orthographic (parallel projection)."""
        return self._parallel

    def toggle_projection(self, data: Mapping[str, Any]) -> bool:
        """Switch the view between orthographic and perspective, keeping the framing.

        Args:
            data: The camera of the browser view, as for :meth:`set_camera`.

        Returns:
            True if the view is orthographic afterwards.
        """
        self.set_camera(data)
        camera = self.camera
        tangent = math.tan(math.radians(camera.view_angle) / 2)
        position = np.asarray(camera.position, dtype=np.float64)
        focal = np.asarray(camera.focal_point, dtype=np.float64)
        distance = float(np.linalg.norm(focal - position))
        if self._parallel:
            # Back to perspective at the distance that shows the same part of the scene.
            if tangent > 0:
                distance = camera.parallel_scale / tangent
                position = focal + (position - focal) / np.linalg.norm(position - focal) * distance
                camera.position = tuple(float(v) for v in position)
            camera.parallel_projection = False
        else:
            camera.parallel_scale = distance * tangent
            camera.parallel_projection = True
        self._parallel = bool(camera.parallel_projection)
        self.plotter.reset_camera_clipping_range()
        self.camera_moved = True
        return self._parallel

    def look_at(self, frame: api.Frame | None) -> None:
        """Reset the camera; 2D meshes are seen along their normal.

        The screen keeps the global axes (z up, or y up when looking along z), so turning the
        frame turns the grid against the model, as the angle of ``e1`` says, instead of the
        model turning the opposite way.
        """
        if frame is not None and frame.dimension == 2:
            self.camera.parallel_projection = True
            self._parallel = True
            normal = frame.axes[2]
            up = np.array([0.0, 0.0, 1.0] if abs(normal[2]) < 0.9 else [0.0, 1.0, 0.0])
            self.plotter.view_vector(normal, viewup=up - (up @ normal) * normal)
        else:
            if self._parallel:
                self.camera.parallel_projection = False
                self._parallel = False
            self.plotter.view_isometric()
        self.plotter.reset_camera()
        self.camera_moved = True


def set_color(number: int) -> str:
    """Colour of the set with a given list position."""
    return _SET_COLORS[number % len(_SET_COLORS)]


__all__ = [
    "GEOMETRY_MODES",
    "LINE_COLORS",
    "MESH_MODES",
    "REFERENCE_COLORS",
    "CameraState",
    "Scene",
    "camera_path",
    "feature_lines",
    "format_length",
    "geometry_data",
    "nice_step",
    "picking",
    "reference_grid",
    "set_color",
    "set_data",
    "voxel_surface",
]
