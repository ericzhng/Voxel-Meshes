r"""Module: voxelmesh.export.cgns_write

Description: Write voxel meshes as CGNS/HDF5.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from pathlib import Path
from typing import Any

import h5py
import numpy as np
from numpy.typing import NDArray

from voxelmesh.export.cgns_nodes import add, mark
from voxelmesh.mesh.topology import boundary_faces
from voxelmesh.mesh.voxel_mesh import VoxelMesh

_AXES = "IJK"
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
    )


def _cell_fields(mesh: VoxelMesh) -> dict[str, NDArray[Any]]:
    return {
        "CellMask": mesh.cell_mask.astype(np.int32),
        "VolumeFraction": mesh.fraction.astype(np.float64),
        "PinchFilled": mesh.pinch_filled.astype(np.int32),
    }


def _solution(zone: h5py.Group, name: str, location: str, fields: dict[str, NDArray[Any]]) -> None:
    node = add(zone, name, "FlowSolution_t")
    add(node, "GridLocation", "GridLocation_t", location)
    for field, values in fields.items():
        add(node, field, "DataArray_t", values)


def _coordinates(zone: h5py.Group, points: NDArray[np.float64], shape: tuple[int, ...]) -> None:
    node = add(zone, "GridCoordinates", "GridCoordinates_t")
    for i, axis in enumerate("XYZ"):
        add(node, f"Coordinate{axis}", "DataArray_t", points[:, i].reshape(shape).T)


def _grid_data(zone: h5py.Group, mesh: VoxelMesh, ghost_layers: int) -> None:
    node = add(zone, "Grid", "UserDefinedData_t")
    for i, axis in enumerate(mesh.frame.axes, 1):
        add(node, f"AxisE{i}", "DataArray_t", np.asarray(axis, np.float64))
    add(node, "Origin", "DataArray_t", np.asarray(mesh.frame.origin, np.float64))
    for i, nodes in enumerate(mesh.grid.nodes, 1):
        add(node, f"NodesE{i}", "DataArray_t", np.asarray(nodes, np.float64))
    add(node, "GhostLayers", "DataArray_t", np.array([ghost_layers], np.int32))


def _structured_zone(base: h5py.Group, mesh: VoxelMesh, ghost_layers: int) -> None:
    dim = mesh.dimension
    shape = tuple(n + 1 for n in mesh.grid.shape)
    size = np.array([shape, mesh.grid.shape, [0] * dim], np.int32)
    zone = add(base, "voxels", "Zone_t", size)
    add(zone, "ZoneType", "ZoneType_t", "Structured")
    ijk = np.indices(shape).reshape(dim, -1).T
    _coordinates(zone, mesh.node_points(ijk), shape)
    # HDF5 shapes are the CGNS (i, j, k) dimensions reversed, hence the transposes.
    _solution(zone, "CellData", "CellCenter", {k: v.T for k, v in _cell_fields(mesh).items()})
    node_mask = mesh.node_mask().astype(np.int32)
    _solution(zone, "NodeData", "Vertex", {"NodeMask": node_mask.T})
    _grid_data(zone, mesh, ghost_layers)


def _unstructured_zone(base: h5py.Group, mesh: VoxelMesh, ghost_layers: int) -> None:
    dim = mesh.dimension
    points, connectivity, cells = mesh.unstructured()
    n_nodes, n_cells = len(points), len(connectivity)
    if n_cells == 0:
        raise ValueError("an unstructured zone needs at least one kept cell")
    size = np.array([[n_nodes], [n_cells], [0]], np.int32)
    zone = add(base, "elements", "Zone_t", size)
    add(zone, "ZoneType", "ZoneType_t", "Unstructured")
    _coordinates(zone, points, (n_nodes,))

    used = mesh.node_mask()
    ids = np.full(used.shape, 0, np.int64)
    ids[used] = np.arange(1, n_nodes + 1)
    faces = boundary_faces(mesh.cell_mask)
    face_nodes = ids[tuple(np.moveaxis(faces.node_indices(), -1, 0))]

    def elements(name: str, kind: int, first: int, table: NDArray[np.int64]) -> None:
        node = add(zone, name, "Elements_t", np.array([kind, 0], np.int32))
        span = np.array([first, first + len(table) - 1], np.int32)
        add(node, "ElementRange", "IndexRange_t", span)
        add(node, "ElementConnectivity", "DataArray_t", table.ravel().astype(np.int32))

    elements("Elements", _HEXA_8 if dim == 3 else _QUAD_4, 1, connectivity + 1)
    elements("Boundary", _QUAD_4 if dim == 3 else _BAR_2, n_cells + 1, face_nodes)
    index = tuple(cells.T)
    _solution(zone, "CellData", "CellCenter", {k: v[index] for k, v in _cell_fields(mesh).items()})
    _grid_data(zone, mesh, ghost_layers)


def write_cgns(
    path: Path | str,
    mesh: VoxelMesh,
    layout: str = "structured",
    ghost_layers: int = 0,
) -> None:
    """Write a voxel mesh to a CGNS/HDF5 file.

    The structured layout is one zone over the full grid box with masks; the unstructured layout
    lists the kept cells and boundary faces as elements. Coordinates are global, in metres.

    Args:
        path: Output file; parent directories are created.
        mesh: Mesh to write.
        layout: ``"structured"``, ``"unstructured"`` or ``"both"``.
        ghost_layers: Layers of void cells added around the box.

    Raises:
        ValueError: For an unknown layout or a negative layer count.
    """
    if layout not in ("structured", "unstructured", "both"):
        raise ValueError(f"unknown layout {layout!r}")
    if ghost_layers < 0:
        raise ValueError("ghost_layers must be >= 0")
    mesh = _pad(mesh, ghost_layers)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w", libver=("earliest", "v110"), track_order=True) as file:
        mark(file["/"], "HDF5 MotherNode", "Root Node of HDF5 File", "MT")
        file.create_dataset(" format", data=np.frombuffer(b"IEEE_LITTLE_32\0", np.int8))
        version = f"HDF5 Version {h5py.version.hdf5_version}".encode().ljust(33, b"\0")
        file.create_dataset(" hdf5version", data=np.frombuffer(version, np.int8))
        add(file, "CGNSLibraryVersion", "CGNSLibraryVersion_t", np.array([4.2], np.float32))
        dim = mesh.dimension
        base = add(file, "Base", "CGNSBase_t", np.array([dim, 3], np.int32))
        add(base, "DataClass", "DataClass_t", "Dimensional")
        units = [b"Kilogram", b"Meter", b"Second", b"Kelvin", b"Degree"]
        table = np.frombuffer(b"".join(u.ljust(32) for u in units), np.int8).reshape(5, 32)
        add(base, "DimensionalUnits", "DimensionalUnits_t", table)
        if layout in ("structured", "both"):
            _structured_zone(base, mesh, ghost_layers)
        if layout in ("unstructured", "both"):
            _unstructured_zone(base, mesh, ghost_layers)
