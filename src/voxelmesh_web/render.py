r"""Module: voxelmesh_web.render

Description: Geometry and voxel mesh as pyvista datasets and actors.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from typing import Any

import numpy as np
import pyvista as pv
from numpy.typing import NDArray

from voxelmesh import api
from voxelmesh_web import picking

_SET_COLORS = ("orange", "magenta", "cyan", "yellow", "lime", "red", "blue", "brown")
_AXIS_COLORS = ("red", "green", "blue")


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


def voxel_surface(mesh: api.VoxelMesh, mask: NDArray[np.bool_] | None = None) -> pv.PolyData:
    """Visible quads of the kept cells with ``fraction`` and ``pinch`` cell arrays.

    Only the outer faces are drawn in 3D, so the data sent to the browser grows with the surface
    of the mesh and not with its volume.

    Args:
        mesh: The mesh.
        mask: Cells to show; defaults to the kept cells.

    Returns:
        Quads in global coordinates.
    """
    shown = mesh.cell_mask if mask is None else mask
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
    index = tuple(cells.T)
    data.cell_data["fraction"] = mesh.fraction[index]
    data.cell_data["pinch"] = mesh.pinch_filled[index].astype(np.uint8)
    return data


def set_data(mesh: api.VoxelMesh, item: api.NamedSet) -> pv.DataSet:
    """Highlight geometry of one named set."""
    faces = api.boundary_faces(mesh.cell_mask)
    if item.kind == "node":
        shape = tuple(n + 1 for n in mesh.grid.shape)
        ijk = np.stack(np.unravel_index(item.ids, shape), axis=1)
        return pv.PolyData(mesh.node_points(ijk))
    if item.kind == "edge":
        edges, _ = api.face_edges(faces, mesh.grid.shape)
        corners = edges.node_indices()[item.ids]
    else:
        corners = faces.node_indices()[item.ids]
    size = corners.shape[1]
    points = mesh.node_points(corners.reshape(-1, mesh.dimension))
    cells = np.column_stack(
        [np.full(len(corners), size), np.arange(len(points)).reshape(-1, size)]
    ).ravel()
    if size == 2:
        return pv.PolyData(points, lines=cells)
    return pv.PolyData(points, faces=cells)


class Scene:
    """Actors of the 3D view."""

    def __init__(self) -> None:
        """Create an off-screen plotter."""
        self.plotter = pv.Plotter(off_screen=True)
        self.plotter.set_background("white")
        self._parallel = False
        # Set when the server moves the camera, so that the browser can follow.
        self.camera_moved = False

    @property
    def camera(self) -> Any:
        """The VTK camera."""
        return self.plotter.camera

    def size(self) -> tuple[int, int]:
        """Window size in pixels."""
        width, height = self.plotter.render_window.GetSize()
        return int(width), int(height)

    def clear(self) -> None:
        """Remove all actors."""
        self.plotter.clear()

    def show_geometry(self, geometry: api.Geometry, overlay: bool = False) -> None:
        """Model coloured by CAD face, or as a faint wireframe over the result."""
        data = geometry_data(geometry)
        if overlay:
            self.plotter.add_mesh(data, style="wireframe", color="gray", opacity=0.4, name="geom")
        else:
            self.plotter.add_mesh(
                data,
                scalars="tag",
                cmap="tab20",
                show_scalar_bar=False,
                line_width=3,
                name="geom",
            )

    def show_frame(
        self,
        frame: api.Frame,
        grid: api.RectilinearGrid,
        breakpoints: dict[str, list[float]],
    ) -> None:
        """Triad, grid bounding box and translucent partition planes."""
        dim = frame.dimension
        low = np.array([x[0] for x in grid.nodes])
        high = np.array([x[-1] for x in grid.nodes])
        corners = np.array(
            [[(low, high)[(i >> a) & 1][a] for a in range(dim)] for i in range(2**dim)]
        )
        lines = [
            [2, i, i | (1 << a)] for i in range(2**dim) for a in range(dim) if not i & (1 << a)
        ]
        box = pv.PolyData(frame.to_global(corners), lines=np.array(lines).ravel())
        self.plotter.add_mesh(box, color="black", line_width=1, name="box")
        length = 0.3 * float(np.max(high - low))
        origin = frame.to_global(low[None])[0]
        for axis in range(dim):
            arrow = pv.Arrow(start=origin, direction=frame.axes[axis], scale=length)
            self.plotter.add_mesh(arrow, color=_AXIS_COLORS[axis], name=f"axis{axis}")
        if dim != 3:
            return
        for name, values in breakpoints.items():
            a = ("e1", "e2", "e3").index(name)
            u, v = (a + 1) % 3, (a + 2) % 3
            for number, value in enumerate(values):
                quad = np.empty((4, 3))
                quad[:, a] = value
                quad[:, u] = [low[u], high[u], high[u], low[u]]
                quad[:, v] = [low[v], low[v], high[v], high[v]]
                plane = pv.PolyData(frame.to_global(quad), faces=[4, 0, 1, 2, 3])
                self.plotter.add_mesh(
                    plane, color=_AXIS_COLORS[a], opacity=0.2, name=f"bp{a}_{number}"
                )

    def show_mesh(
        self,
        mesh: api.VoxelMesh,
        clip: tuple[int, float] | None = None,
        pinch: bool = True,
    ) -> None:
        """Voxels coloured by inside fraction.

        Args:
            mesh: The mesh.
            clip: Optional ``(axis, position in [0, 1])`` clip plane.
            pinch: Outline pinch-filled cells.
        """
        if not mesh.n_cells:
            return
        mask = mesh.cell_mask
        if clip is not None:
            axis, position = clip
            nodes = mesh.grid.nodes[axis]
            cut = nodes[0] + position * (nodes[-1] - nodes[0])
            # Keep every cell that starts below the cut.
            shape = [1] * mesh.dimension
            shape[axis] = -1
            mask = mask & (nodes[:-1] < cut).reshape(shape)
        if not mask.any():
            return
        data = voxel_surface(mesh, mask)
        self.plotter.add_mesh(
            data,
            scalars="fraction",
            clim=(0.0, 1.0),
            show_edges=True,
            cmap="viridis",
            # The browser view has a single headlight: keep slanted faces bright.
            ambient=0.45,
            diffuse=0.65,
            scalar_bar_args={"vertical": True, "position_x": 0.9, "position_y": 0.25},
            name="mesh",
        )
        filled = np.asarray(data.cell_data["pinch"], dtype=bool)
        if pinch and filled.any():
            marked = pv.PolyData.from_regular_faces(data.points, data.regular_faces[filled])
            self.plotter.add_mesh(
                marked, color="red", style="wireframe", line_width=4, name="pinch"
            )

    def show_sets(self, mesh: api.VoxelMesh, sets: list[api.NamedSet]) -> None:
        """Highlight named sets in their colours."""
        for number, item in enumerate(sets):
            if not len(item.ids) or item.name == "unassigned":
                continue
            self.plotter.add_mesh(
                set_data(mesh, item),
                color=set_color(number),
                line_width=5,
                point_size=10,
                name=f"set{number}",
            )

    def show_points(self, points: NDArray[np.float64]) -> None:
        """Mark picked entities that are not yet a set."""
        if len(points):
            self.plotter.add_mesh(pv.PolyData(points), color="red", point_size=12, name="picked")

    def look_at(self, frame: api.Frame | None) -> None:
        """Reset the camera; 2D meshes are seen along their normal."""
        if frame is not None and frame.dimension == 2:
            self.camera.parallel_projection = True
            self._parallel = True
            self.plotter.view_vector(frame.axes[2], viewup=frame.axes[1])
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


__all__ = ["Scene", "geometry_data", "picking", "set_color", "set_data", "voxel_surface"]
