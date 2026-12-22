r"""Module: voxelmesh_web.picking

Description: Screen picking and geometry queries, free of rendering.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
from vtkmodules.vtkCommonCore import mutable, vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData, vtkStaticCellLocator
from vtkmodules.vtkRenderingCore import vtkCamera

from voxelmesh import api


def client_camera(data: Mapping[str, Any]) -> vtkCamera:
    """Camera of the browser view from the description sent with a selection.

    Args:
        data: ``position``, ``focalPoint``, ``viewUp``, ``parallelProjection``,
            ``parallelScale`` and ``viewAngle`` as reported by vtk.js.

    Returns:
        An equivalent VTK camera.
    """
    camera = vtkCamera()
    camera.SetPosition(*data["position"])
    camera.SetFocalPoint(*data["focalPoint"])
    camera.SetViewUp(*data["viewUp"])
    camera.SetParallelProjection(bool(data["parallelProjection"]))
    camera.SetParallelScale(float(data["parallelScale"]))
    camera.SetViewAngle(float(data["viewAngle"]))
    # The default near plane (1 cm) would cut small models off.
    distance = camera.GetDistance()
    camera.SetClippingRange(1e-3 * distance, 1e3 * distance)
    return camera


def project(
    camera: vtkCamera, size: Sequence[int], points: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Display coordinates ``(N, 2)`` in pixels (origin bottom left) of world points ``(N, 3)``."""
    width, height = size
    matrix = camera.GetCompositeProjectionTransformMatrix(width / height, -1, 1)
    m = np.array([[matrix.GetElement(i, j) for j in range(4)] for i in range(4)])
    h = points @ m[:, :3].T + m[:, 3]
    ndc = h[:, :2] / h[:, 3:4]
    return np.asarray((ndc + 1.0) * 0.5 * np.array([width, height]), dtype=np.float64)


class Surface:
    """Ray intersection with a polygon soup."""

    def __init__(self, polygons: NDArray[np.float64]) -> None:
        """Build a locator over ``(F, k, 3)`` polygons."""
        count, size = polygons.shape[:2]
        points = vtkPoints()
        corners = np.ascontiguousarray(polygons.reshape(-1, 3))
        points.SetData(numpy_to_vtk(corners, deep=1))  # type: ignore[no-untyped-call]
        cells = vtkCellArray()
        offsets = np.arange(count + 1, dtype=np.int64) * size
        ids = np.arange(count * size, dtype=np.int64)
        cells.SetData(
            numpy_to_vtkIdTypeArray(offsets, deep=1),  # type: ignore[no-untyped-call]
            numpy_to_vtkIdTypeArray(ids, deep=1),  # type: ignore[no-untyped-call]
        )
        self._data = vtkPolyData()
        self._data.SetPoints(points)
        self._data.SetPolys(cells)
        self._locator = vtkStaticCellLocator()
        self._locator.SetDataSet(self._data)
        self._locator.BuildLocator()

    def first_hit(
        self, start: NDArray[np.float64], stop: NDArray[np.float64]
    ) -> tuple[int, NDArray[np.float64]] | None:
        """Cell id and point of the first intersection from ``start`` to ``stop``."""
        t: Any = mutable(0.0)
        sub: Any = mutable(0)
        cell: Any = mutable(0)
        x, pcoords = [0.0] * 3, [0.0] * 3
        locator: Any = self._locator
        hit = locator.IntersectWithLine(
            start.tolist(), stop.tolist(), 1e-12, t, x, pcoords, sub, cell
        )
        if not hit:
            return None
        return int(cell), np.array(x)


def view_ray(
    camera: vtkCamera, size: Sequence[int], pixel: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """World end points of the ray through a pixel."""
    width, height = size
    matrix = camera.GetCompositeProjectionTransformMatrix(width / height, -1, 1)
    m = np.array([[matrix.GetElement(i, j) for j in range(4)] for i in range(4)])
    inverse = np.linalg.inv(m)
    ndc = 2.0 * np.asarray(pixel, dtype=np.float64) / [width, height] - 1.0
    ends = []
    for depth in (-1.0, 1.0):
        h = inverse @ [ndc[0], ndc[1], depth, 1.0]
        ends.append(h[:3] / h[3])
    return ends[0], ends[1]


def entities(mesh: api.VoxelMesh, kind: str) -> NDArray[np.float64]:
    """Global points ``(N, 3)`` of the pickable ``"face"``, ``"edge"`` or ``"node"`` entities."""
    faces = api.boundary_faces(mesh.cell_mask)
    if kind == "node":
        return mesh.node_points(np.unique(faces.node_indices().reshape(-1, mesh.dimension), axis=0))
    if kind == "edge" and mesh.dimension == 3:
        edges, _ = api.face_edges(faces, mesh.grid.shape)
        return mesh.frame.to_global(edges.centroids(mesh.grid))
    return mesh.frame.to_global(faces.centroids(mesh.grid))


def front_facing(mesh: api.VoxelMesh, kind: str, eye: NDArray[np.float64]) -> NDArray[np.bool_]:
    """For 3D entities, ordered as :func:`entities`: does any adjacent face look at the eye?

    Args:
        mesh: A 3D voxel mesh.
        kind: ``"face"``, ``"edge"`` or ``"node"``.
        eye: Camera position, far along the view direction for parallel projection.
    """
    faces = api.boundary_faces(mesh.cell_mask)
    centres = mesh.frame.to_global(faces.centroids(mesh.grid))
    normals = faces.normals() @ mesh.frame.axes
    towards = eye - centres
    towards /= np.linalg.norm(towards, axis=1, keepdims=True)
    front = np.einsum("ij,ij->i", normals, towards) > 1e-6
    if kind == "face":
        return np.asarray(front, dtype=bool)
    if kind == "edge":
        edges, per_face = api.face_edges(faces, mesh.grid.shape)
        out = np.zeros(len(edges), bool)
        out[per_face[front].ravel()] = True
        return out
    ijk = faces.node_indices()
    unique, inverse = np.unique(ijk.reshape(-1, 3), axis=0, return_inverse=True)
    out = np.zeros(len(unique), bool)
    out[inverse.reshape(ijk.shape[:2])[front].ravel()] = True
    return out


def boundary_polygons(mesh: api.VoxelMesh) -> NDArray[np.float64]:
    """Global corner coordinates of the 3D boundary faces ``(F, 4, 3)``."""
    faces = api.boundary_faces(mesh.cell_mask)
    ijk = faces.node_indices()
    return mesh.node_points(ijk.reshape(-1, mesh.dimension)).reshape(*ijk.shape[:2], 3)


def _segments(mesh: api.VoxelMesh, kind: str) -> NDArray[np.float64] | None:
    """Global end points ``(N, 2, 3)`` of line-like entities, ordered as :func:`entities`."""
    faces = api.boundary_faces(mesh.cell_mask)
    if kind == "face" and mesh.dimension == 2:
        return boundary_polygons(mesh)
    if kind == "edge" and mesh.dimension == 3:
        edges, _ = api.face_edges(faces, mesh.grid.shape)
        ijk = edges.node_indices()
        return mesh.node_points(ijk.reshape(-1, 3)).reshape(len(ijk), 2, 3)
    if kind == "edge":
        return boundary_polygons(mesh)
    return None


def _click_distance(
    mesh: api.VoxelMesh,
    kind: str,
    camera: vtkCamera,
    size: Sequence[int],
    click: NDArray[np.float64],
    screen: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Pixel distance from a click to every entity."""
    lines = _segments(mesh, kind)
    if lines is None:
        return np.asarray(np.linalg.norm(screen - click, axis=1), dtype=np.float64)
    ends = project(camera, size, lines.reshape(-1, 3)).reshape(-1, 2, 2)
    a, d = ends[:, 0], ends[:, 1] - ends[:, 0]
    t = np.clip(np.sum((click - a) * d, axis=1) / np.maximum(np.sum(d * d, axis=1), 1e-12), 0, 1)
    return np.asarray(np.linalg.norm(a + t[:, None] * d - click, axis=1), dtype=np.float64)


def pick(
    mesh: api.VoxelMesh,
    kind: str,
    camera: vtkCamera,
    size: Sequence[int],
    rectangle: Sequence[float],
) -> NDArray[np.float64]:
    """Entities inside a screen rectangle that are visible from the camera.

    Args:
        mesh: The voxel mesh.
        kind: ``"face"``, ``"edge"`` or ``"node"``.
        camera: View camera.
        size: Window ``(width, height)`` in pixels.
        rectangle: ``[xmin, xmax, ymin, ymax]`` in pixels; a tiny rectangle is a click, which
            picks the face under the pointer, or the nearest edge or node within 20 pixels.

    Returns:
        Global points ``(M, 3)`` of the picked entities.
    """
    points = entities(mesh, kind)
    if not len(points):
        return points
    x0, x1 = sorted(float(v) for v in rectangle[:2])
    y0, y1 = sorted(float(v) for v in rectangle[2:])
    screen = project(camera, size, points)
    single = x1 - x0 < 4 and y1 - y0 < 4
    click = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    if single and kind == "face" and mesh.dimension == 3:
        hit = Surface(boundary_polygons(mesh)).first_hit(*view_ray(camera, size, click))
        return points[:0] if hit is None else points[[hit[0]]]
    if single:
        offset = _click_distance(mesh, kind, camera, size, click, screen)
        candidates = np.flatnonzero(offset <= 20.0)
        candidates = candidates[np.argsort(offset[candidates], kind="stable")]
    else:
        inside = (screen[:, 0] >= x0) & (screen[:, 0] <= x1)
        candidates = np.flatnonzero(inside & (screen[:, 1] >= y0) & (screen[:, 1] <= y1))
    if mesh.dimension == 3 and len(candidates):
        eye = np.array(camera.GetPosition())
        origins = np.broadcast_to(eye, (len(candidates), 3))
        if camera.GetParallelProjection():
            direction = np.array(camera.GetDirectionOfProjection())
            origins = points[candidates] - direction * (2.0 * camera.GetDistance())
            eye = np.array(camera.GetFocalPoint()) - direction * (1e6 * camera.GetDistance())
        front = front_facing(mesh, kind, eye)[candidates]
        surface = Surface(boundary_polygons(mesh))
        visible = []
        for index, origin in zip(candidates[front], origins[front], strict=True):
            # Stop just short of the entity so it does not hide itself.
            if surface.first_hit(origin, origin + (points[index] - origin) * (1 - 1e-6)) is None:
                visible.append(index)
                if single:
                    break
        candidates = np.array(visible, dtype=np.int64)
    elif single:
        candidates = candidates[:1]
    return np.asarray(points[candidates], dtype=np.float64)


def planar_face_normal(surface: api.TriSurface, cell: int) -> NDArray[np.float64]:
    """Unit normal of the planar face that holds a picked triangle.

    Models without CAD faces (a single tag) use the normal of the triangle itself.

    Raises:
        ValueError: If the CAD face is curved.
    """
    tag = surface.face_tag[cell]
    if len(np.unique(surface.face_tag)) > 1:
        areas = surface.area_vectors()[surface.face_tag == tag]
    else:
        areas = surface.area_vectors()[[cell]]
    total = areas.sum(axis=0)
    length = float(np.linalg.norm(total))
    if length == 0 or length < (1 - 1e-6) * float(np.linalg.norm(areas, axis=1).sum()):
        raise ValueError(f"face {tag} is not planar")
    return np.asarray(total / length, dtype=np.float64)


def _directions(vectors: NDArray[np.float64]) -> list[tuple[NDArray[np.float64], float]]:
    """Group parallel and antiparallel vectors; ``(unit axis, total length)``, largest first.

    Ties go to the axis closest to global z, then y, so symmetric models keep global axes.
    """
    lengths = np.linalg.norm(vectors, axis=1)
    vectors, lengths = vectors[lengths > 0], lengths[lengths > 0]
    units = vectors / lengths[:, None]
    # One sign per line: the largest component is positive.
    lead = units[np.arange(len(units)), np.argmax(np.abs(units), axis=1)]
    units *= np.where(lead < 0, -1.0, 1.0)[:, None]
    _, group = np.unique(np.round(units, 3), axis=0, return_inverse=True)
    group = group.reshape(-1)
    totals = np.bincount(group, weights=lengths)
    out = []
    for index in np.flatnonzero(totals >= 0.02 * lengths.sum()):
        members = group == index
        axis = (units[members] * lengths[members, None]).sum(axis=0)
        out.append((axis / np.linalg.norm(axis), float(totals[index])))
    top = max((size for _, size in out), default=1.0)
    out.sort(key=lambda g: (-round(g[1] / top, 3), -abs(g[0][2]), -abs(g[0][1])))
    return out


def _principal_direction(
    ends: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Major axis of an outline given by segment ends ``(S, 2, 3)``, e.g. of an ellipse.

    The segments are weighted by length, so uneven vertex spacing does not bias the axis. The
    sign is fixed so that the largest component is positive.

    Raises:
        ValueError: If the cloud has no preferred direction, e.g. a circle.
    """
    mid = ends.mean(axis=1)
    weight = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
    centred = mid - (mid * weight[:, None]).sum(axis=0) / weight.sum()
    values, vectors = np.linalg.eigh((centred * weight[:, None]).T @ centred)
    if values[-1] - values[-2] <= 1e-3 * values[-1]:
        raise ValueError("the outline has no straight edges or major axis to align with")
    axis = vectors[:, -1]
    axis = axis * (-1.0 if axis[np.argmax(np.abs(axis))] < 0 else 1.0)
    return np.asarray(axis / np.linalg.norm(axis), dtype=np.float64)


def aligned_axes(
    geometry: api.Geometry,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Frame that follows the flat faces of a body, or the straight edges of a 2D region.

    In 3D the normal ``e3`` is that of the largest set of parallel flat faces and ``e2`` that of
    the largest set perpendicular to it. In 2D ``e1`` follows the longest set of parallel edges.

    Args:
        geometry: Surface or region.

    Returns:
        ``(normal, direction)``: unit vectors ``(3,)`` for ``e3`` and ``e1``.

    Raises:
        ValueError: If the model has no dominant flat face or straight edge, e.g. a sphere.
    """
    if isinstance(geometry, api.PolyRegion):
        ends = geometry.vertices[geometry.segments]
        edges = _directions(ends[:, 1] - ends[:, 0])
        normal = np.asarray(geometry.normal, dtype=np.float64)
        if edges:
            return normal, edges[0][0]
        return normal, _principal_direction(ends)
    faces = _directions(geometry.area_vectors())
    if not faces:
        raise ValueError("the model has no flat faces to align with")
    normal = faces[0][0]
    side = next((axis for axis, _ in faces[1:] if abs(axis @ normal) < 1e-3), None)
    if side is None:
        # Only one flat direction (a cylinder): take the global axis least aligned with it.
        other = np.eye(3)[int(np.argmin(np.abs(normal)))]
        side = np.cross(normal, other)
    side = side - (side @ normal) * normal
    direction = np.cross(side / np.linalg.norm(side), normal)
    return normal, np.asarray(direction, dtype=np.float64)


def nearest_edge_direction(
    geometry: api.Geometry, point: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Direction of the CAD (feature) edge nearest to a global point.

    Raises:
        ValueError: If the geometry has no feature edges.
    """
    if isinstance(geometry, api.PolyRegion):
        pairs = geometry.segments
    else:
        f = geometry.triangles
        edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        tags = np.tile(geometry.face_tag, 3)
        unique, inverse = np.unique(edges, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        low = np.full(len(unique), np.iinfo(np.int64).max)
        high = np.full(len(unique), np.iinfo(np.int64).min)
        np.minimum.at(low, inverse, tags)
        np.maximum.at(high, inverse, tags)
        pairs = unique[low != high]
    if not len(pairs):
        raise ValueError("the model has no CAD edges to pick")
    a, b = geometry.vertices[pairs[:, 0]], geometry.vertices[pairs[:, 1]]
    d = b - a
    t = np.clip(np.einsum("ij,ij->i", point - a, d) / np.einsum("ij,ij->i", d, d), 0, 1)
    best = int(np.argmin(np.linalg.norm(a + t[:, None] * d - point, axis=1)))
    return np.asarray(d[best] / np.linalg.norm(d[best]), dtype=np.float64)
