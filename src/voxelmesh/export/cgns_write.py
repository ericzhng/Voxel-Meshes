r"""Module: voxelmesh.export.cgns_write

Description: Write voxel meshes as CGNS/HDF5.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import h5py
import numpy as np
from numpy.typing import NDArray

from voxelmesh.export.cgns_nodes import Block, add, add_array, mark
from voxelmesh.mesh.topology import BoundaryFaces, face_edges
from voxelmesh.mesh.voxel_mesh import VoxelMesh
from voxelmesh.sets.named_set import NamedSet

_AXES = "IJK"
COMPRESSIONS = ("gzip", "none")
_QUAD_4, _HEXA_8, _BAR_2 = 7, 17, 3


def _pad(mesh: VoxelMesh, layers: int) -> VoxelMesh:
    """Surround the box with ``layers`` of void cells."""
    if layers == 0:
        return mesh
    return VoxelMesh(
        mesh.grid.padded(layers),
        mesh.frame,
        np.pad(mesh.fraction, layers),
        np.pad(mesh.cell_mask, layers),
        np.pad(mesh.pinch_filled, layers),
        material=None if mesh.material is None else np.pad(mesh.material, layers),
        material_names=mesh.material_names,
    )


def _cell_fields(mesh: VoxelMesh) -> dict[str, NDArray[Any]]:
    fields: dict[str, NDArray[Any]] = {
        "CellMask": mesh.cell_mask.astype(np.int32),
        "VolumeFraction": mesh.fraction.astype(np.float64),
        "PinchFilled": mesh.pinch_filled.astype(np.int32),
    }
    if mesh.material is not None:
        fields["MaterialID"] = mesh.material.astype(np.int32)
    return fields


def _materials(zone: h5py.Group, mesh: VoxelMesh) -> None:
    """Names of the material numbers, as ``Materials/Material<number>``."""
    if mesh.material is None:
        return
    node = add(zone, "Materials", "UserDefinedData_t")
    for number, name in enumerate(mesh.material_names, 1):
        add(node, f"Material{number}", "Descriptor_t", name)


def _solution(
    zone: h5py.Group,
    name: str,
    location: str,
    fields: dict[str, NDArray[Any]],
    compression: str,
) -> None:
    node = add(zone, name, "FlowSolution_t")
    add(node, "GridLocation", "GridLocation_t", location)
    for field, values in fields.items():
        add(node, field, "DataArray_t", values, compression)


def _transposed(values: NDArray[Any], dtype: type[np.generic]) -> Block:
    """Blocks of ``values`` in HDF5 order, which lists the grid axes last to first."""

    def block(start: int, stop: int) -> NDArray[Any]:
        return np.ascontiguousarray(values[..., start:stop].T, dtype)

    return block


def _structured_coordinates(zone: h5py.Group, mesh: VoxelMesh, compression: str) -> None:
    """Global node coordinates, computed from the per-axis nodes a block at a time."""
    node = add(zone, "GridCoordinates", "GridCoordinates_t")
    frame, dim = mesh.frame, mesh.dimension
    shape = tuple(n + 1 for n in mesh.grid.shape)[::-1]
    for c, name in enumerate("XYZ"):
        terms = [frame.axes[a][c] * mesh.grid.nodes[a] for a in range(dim)]

        def block(
            start: int, stop: int, c: int = c, terms: list[NDArray[np.float64]] = terms
        ) -> NDArray[np.float64]:
            total = frame.origin[c] + terms[-1][start:stop]
            for term in terms[-2::-1]:
                total = total[..., None] + term
            return np.asarray(total, dtype=np.float64)

        add_array(node, f"Coordinate{name}", "DataArray_t", shape, np.float64, block, compression)


def _point_coordinates(zone: h5py.Group, points: NDArray[np.float64], compression: str) -> None:
    node = add(zone, "GridCoordinates", "GridCoordinates_t")
    for i, axis in enumerate("XYZ"):
        add(node, f"Coordinate{axis}", "DataArray_t", points[:, i], compression)


def _grid_data(zone: h5py.Group, mesh: VoxelMesh, ghost_layers: int) -> None:
    node = add(zone, "Grid", "UserDefinedData_t")
    for i, axis in enumerate(mesh.frame.axes, 1):
        add(node, f"AxisE{i}", "DataArray_t", np.asarray(axis, np.float64))
    add(node, "Origin", "DataArray_t", np.asarray(mesh.frame.origin, np.float64))
    for i, nodes in enumerate(mesh.grid.nodes, 1):
        add(node, f"NodesE{i}", "DataArray_t", np.asarray(nodes, np.float64))
    add(node, "GhostLayers", "DataArray_t", np.array([ghost_layers], np.int32))


def _boundary_condition(
    parent: h5py.Group,
    name: str,
    family: str,
    location: str,
    points: NDArray[np.int64],
) -> None:
    node = add(parent, name, "BC_t", "FamilySpecified")
    add(node, "FamilyName", "FamilyName_t", family)
    add(node, "GridLocation", "GridLocation_t", location)
    add(node, "PointList", "IndexArray_t", points.astype(np.int32))


def _subregion(zone: h5py.Group, name: str, ends: NDArray[np.int64]) -> None:
    """Edge set as consecutive 1-based node pairs ``(2 n, IndexDim)``."""
    node = add(zone, name, "ZoneSubRegion_t", np.array([1], np.int32))
    add(node, "FamilyName", "FamilyName_t", name)
    add(node, "GridLocation", "GridLocation_t", "Vertex")
    add(node, "PointList", "IndexArray_t", ends.astype(np.int32))


def _edge_nodes(
    faces: BoundaryFaces, shape: tuple[int, ...], ids: NDArray[np.int64]
) -> NDArray[np.int64]:
    edges, _ = face_edges(faces, shape)
    return edges.node_indices()[ids].reshape(-1, 3)


def _node_ijk(ids: NDArray[np.int64], shape: tuple[int, ...], layers: int) -> NDArray[np.int64]:
    """Node indices of linear ids of the unpadded grid, shifted into the padded one."""
    inner = tuple(n + 1 - 2 * layers for n in shape)
    return np.stack(np.unravel_index(ids, inner), axis=1) + layers


def _structured_sets(
    zone: h5py.Group, mesh: VoxelMesh, sets: Sequence[NamedSet], layers: int
) -> None:
    if not sets:
        return
    faces = mesh.boundary_faces
    boundary = add(zone, "ZoneBC", "ZoneBC_t")
    for item in sets:
        if item.kind == "node":
            points = _node_ijk(item.ids, mesh.grid.shape, layers) + 1
            if len(points):
                _boundary_condition(boundary, item.name, item.name, "Vertex", points)
        elif item.kind == "edge":
            if len(item.ids):
                _subregion(zone, item.name, _edge_nodes(faces, mesh.grid.shape, item.ids) + 1)
        else:
            directions = np.unique(faces.axis[item.ids])
            for axis in directions:
                rows = item.ids[faces.axis[item.ids] == axis]
                name = item.name
                if len(directions) > 1:
                    name = f"{name}_{_AXES[axis]}Face"
                location = f"{_AXES[axis]}FaceCenter"
                _boundary_condition(boundary, name, item.name, location, faces.index[rows] + 1)


def _unstructured_sets(
    zone: h5py.Group,
    mesh: VoxelMesh,
    sets: Sequence[NamedSet],
    layers: int,
    node_ids: NDArray[np.int64],
) -> None:
    if not sets:
        return
    faces = mesh.boundary_faces
    boundary = add(zone, "ZoneBC", "ZoneBC_t")
    face_location = "FaceCenter" if mesh.dimension == 3 else "EdgeCenter"
    for item in sets:
        if not len(item.ids):
            continue
        if item.kind == "face":
            # Boundary elements are numbered after the cells.
            points = mesh.n_cells + 1 + item.ids
            location = face_location
        elif item.kind == "node":
            points = node_ids[tuple(_node_ijk(item.ids, mesh.grid.shape, layers).T)]
            location = "Vertex"
        else:
            ijk = _edge_nodes(faces, mesh.grid.shape, item.ids)
            _subregion(zone, item.name, node_ids[tuple(ijk.T)].reshape(-1, 1))
            continue
        _boundary_condition(boundary, item.name, item.name, location, points.reshape(-1, 1))


def _structured_zone(
    base: h5py.Group,
    mesh: VoxelMesh,
    ghost_layers: int,
    sets: Sequence[NamedSet],
    compression: str,
) -> None:
    dim = mesh.dimension
    shape = tuple(n + 1 for n in mesh.grid.shape)
    size = np.array([shape, mesh.grid.shape, [0] * dim], np.int32)
    zone = add(base, "voxels", "Zone_t", size)
    add(zone, "ZoneType", "ZoneType_t", "Structured")
    _structured_coordinates(zone, mesh, compression)

    def field(node: h5py.Group, name: str, values: NDArray[Any], dtype: type[np.generic]) -> None:
        cgns_shape = values.shape[::-1]
        block = _transposed(values, dtype)
        add_array(node, name, "DataArray_t", cgns_shape, dtype, block, compression)

    cells = add(zone, "CellData", "FlowSolution_t")
    add(cells, "GridLocation", "GridLocation_t", "CellCenter")
    field(cells, "CellMask", mesh.cell_mask, np.int32)
    field(cells, "VolumeFraction", mesh.fraction, np.float64)
    field(cells, "PinchFilled", mesh.pinch_filled, np.int32)
    if mesh.material is not None:
        field(cells, "MaterialID", mesh.material, np.int32)
    nodes = add(zone, "NodeData", "FlowSolution_t")
    add(nodes, "GridLocation", "GridLocation_t", "Vertex")
    field(nodes, "NodeMask", mesh.node_mask(), np.int32)
    _grid_data(zone, mesh, ghost_layers)
    _materials(zone, mesh)
    _structured_sets(zone, mesh, sets, ghost_layers)


def _unstructured_zone(
    base: h5py.Group,
    mesh: VoxelMesh,
    ghost_layers: int,
    sets: Sequence[NamedSet],
    compression: str,
) -> None:
    dim = mesh.dimension
    points, connectivity, cells = mesh.unstructured()
    n_nodes, n_cells = len(points), len(connectivity)
    if n_cells == 0:
        raise ValueError("an unstructured zone needs at least one kept cell")
    size = np.array([[n_nodes], [n_cells], [0]], np.int32)
    zone = add(base, "elements", "Zone_t", size)
    add(zone, "ZoneType", "ZoneType_t", "Unstructured")
    _point_coordinates(zone, points, compression)

    used = mesh.node_mask()
    ids = np.full(used.shape, 0, np.int64)
    ids[used] = np.arange(1, n_nodes + 1)
    faces = mesh.boundary_faces
    face_nodes = ids[tuple(np.moveaxis(faces.node_indices(), -1, 0))]

    def elements(name: str, kind: int, first: int, table: NDArray[np.int64]) -> None:
        node = add(zone, name, "Elements_t", np.array([kind, 0], np.int32))
        span = np.array([first, first + len(table) - 1], np.int32)
        add(node, "ElementRange", "IndexRange_t", span)
        connectivity_data = table.ravel().astype(np.int32)
        add(node, "ElementConnectivity", "DataArray_t", connectivity_data, compression)

    elements("Elements", _HEXA_8 if dim == 3 else _QUAD_4, 1, connectivity + 1)
    elements("Boundary", _QUAD_4 if dim == 3 else _BAR_2, n_cells + 1, face_nodes)
    index = tuple(cells.T)
    fields = {k: v[index] for k, v in _cell_fields(mesh).items()}
    _solution(zone, "CellData", "CellCenter", fields, compression)
    _grid_data(zone, mesh, ghost_layers)
    _materials(zone, mesh)
    _unstructured_sets(zone, mesh, sets, ghost_layers, ids)


def _base(root: h5py.Group, name: str, cell_dim: int) -> h5py.Group:
    """A base of physical dimension 3 in SI units."""
    base = add(root, name, "CGNSBase_t", np.array([cell_dim, 3], np.int32))
    add(base, "DataClass", "DataClass_t", "Dimensional")
    units = [b"Kilogram", b"Meter", b"Second", b"Kelvin", b"Degree"]
    table = np.frombuffer(b"".join(u.ljust(32) for u in units), np.int8).reshape(5, 32)
    add(base, "DimensionalUnits", "DimensionalUnits_t", table)
    return base


def _set_zone(
    base: h5py.Group,
    mesh: VoxelMesh,
    name: str,
    corners: NDArray[np.int64],
    compression: str,
) -> None:
    """One set as an unstructured zone of its own, with its own nodes.

    Args:
        base: Base of cell dimension 2 for quadrilaterals, 1 for segments.
        mesh: Mesh the node indices belong to.
        name: Zone name.
        corners: Grid node indices of each element, ``(m, 2 | 4, dimension)``.
        compression: ``"gzip"`` or ``"none"``.
    """
    shape = tuple(n + 1 for n in mesh.grid.shape)
    linear = np.ravel_multi_index(tuple(np.moveaxis(corners, -1, 0)), shape)
    used, inverse = np.unique(linear, return_inverse=True)
    table = inverse.reshape(linear.shape) + 1
    size = np.array([[len(used)], [len(table)], [0]], np.int32)
    zone = add(base, name, "Zone_t", size)
    add(zone, "ZoneType", "ZoneType_t", "Unstructured")
    points = mesh.node_points(np.stack(np.unravel_index(used, shape), axis=1))
    _point_coordinates(zone, points, compression)
    kind = _QUAD_4 if table.shape[1] == 4 else _BAR_2
    node = add(zone, "Elements", "Elements_t", np.array([kind, 0], np.int32))
    add(node, "ElementRange", "IndexRange_t", np.array([1, len(table)], np.int32))
    add(node, "ElementConnectivity", "DataArray_t", table.ravel().astype(np.int32), compression)


def _set_bases(
    root: h5py.Group,
    mesh: VoxelMesh,
    sets: Sequence[NamedSet],
    layers: int,
    compression: str,
) -> None:
    """Copies of the named sets for viewers, beside the structured zone.

    VTK and ParaView skip the ``PointList`` boundary conditions of a structured zone. Each set is
    therefore written again as a small zone named after it, in the base ``FaceSets``,
    ``EdgeSets`` or ``NodeSets``. A node is a segment of zero length, because a zone of points
    alone is either not valid CGNS or not read by VTK. Solvers read ``Base``, which comes first.
    """
    faces = mesh.boundary_faces
    bases: dict[str, h5py.Group] = {}
    for item in sets:
        if not len(item.ids):
            continue
        if item.kind == "face":
            name, cell_dim = "FaceSets", mesh.dimension - 1
            corners = faces.node_indices()[item.ids]
        elif item.kind == "edge":
            name, cell_dim = "EdgeSets", 1
            corners = _edge_nodes(faces, mesh.grid.shape, item.ids).reshape(-1, 2, 3)
        else:
            name, cell_dim = "NodeSets", 1
            ijk = _node_ijk(item.ids, mesh.grid.shape, layers)
            corners = np.repeat(ijk[:, None, :], 2, axis=1)
        if name not in bases:
            bases[name] = _base(root, name, cell_dim)
        _set_zone(bases[name], mesh, item.name, corners, compression)


def write_cgns(
    path: Path | str,
    mesh: VoxelMesh,
    layout: str = "structured",
    ghost_layers: int = 0,
    sets: Sequence[NamedSet] = (),
    compression: str = "none",
) -> None:
    """Write a voxel mesh to a CGNS/HDF5 file.

    The structured layout is one zone over the full grid box with masks; the unstructured layout
    lists the kept cells and boundary faces as elements. Coordinates are global, in metres.
    With the structured layout alone, each named set is also written as a zone of its own in the
    base ``FaceSets``, ``EdgeSets`` or ``NodeSets``, which viewers can show.
    A mesh with materials also gets the cell field ``MaterialID`` (0 in void cells) and the
    names in ``Materials``.

    Args:
        path: Output file; parent directories are created.
        mesh: Mesh to write.
        layout: ``"structured"``, ``"unstructured"`` or ``"both"``.
        ghost_layers: Layers of void cells added around the box.
        sets: Named sets of this mesh, written as families, ``ZoneBC`` entries and, for
            edge sets, ``ZoneSubRegion`` nodes.
        compression: ``"none"`` stores arrays as they are. ``"gzip"`` stores large ones in
            compressed chunks: the file is many times smaller and every HDF5 build with zlib reads
            it, but VTK and ParaView open chunked files many times more slowly.

    Raises:
        ValueError: For an unknown layout or compression, or a negative layer count.
    """
    if layout not in ("structured", "unstructured", "both"):
        raise ValueError(f"unknown layout {layout!r}")
    if ghost_layers < 0:
        raise ValueError("ghost_layers must be >= 0")
    if compression not in COMPRESSIONS:
        raise ValueError(f"unknown compression {compression!r}")
    mesh = _pad(mesh, ghost_layers)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w", libver=("earliest", "v110"), track_order=True) as file:
        mark(cast(h5py.Group, file["/"]), "HDF5 MotherNode", "Root Node of HDF5 File", "MT")
        file.create_dataset(" format", data=np.frombuffer(b"IEEE_LITTLE_32\0", np.int8))
        version = f"HDF5 Version {h5py.version.hdf5_version}".encode().ljust(33, b"\0")
        file.create_dataset(" hdf5version", data=np.frombuffer(version, np.int8))
        add(file, "CGNSLibraryVersion", "CGNSLibraryVersion_t", np.array([4.2], np.float32))
        dim = mesh.dimension
        base = _base(file, "Base", dim)
        for item in sets:
            add(base, item.name, "Family_t")
        if layout in ("structured", "both"):
            _structured_zone(base, mesh, ghost_layers, sets, compression)
        if layout in ("unstructured", "both"):
            _unstructured_zone(base, mesh, ghost_layers, sets, compression)
        if layout == "structured":
            _set_bases(cast(h5py.Group, file["/"]), mesh, sets, ghost_layers, compression)
