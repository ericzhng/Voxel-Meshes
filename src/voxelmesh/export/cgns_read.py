r"""Module: voxelmesh.export.cgns_read

Description: Minimal CGNS/HDF5 reader for files written here.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from numpy.typing import NDArray

from voxelmesh.export.cgns_nodes import text


@dataclass
class CgnsZone:
    """One zone, with arrays indexed ``[i, j, k]`` (structured) or flat (unstructured).

    Indices in ``bcs`` and connectivity stay 1-based, as stored.
    """

    kind: str
    size: NDArray[np.int64]
    coordinates: NDArray[np.float64]
    cell_data: dict[str, NDArray[Any]] = field(default_factory=dict)
    node_data: dict[str, NDArray[Any]] = field(default_factory=dict)
    grid: dict[str, NDArray[Any]] = field(default_factory=dict)
    elements: dict[str, tuple[int, NDArray[np.int64]]] = field(default_factory=dict)
    bcs: dict[str, tuple[str, NDArray[np.int64], str]] = field(default_factory=dict)
    subregions: dict[str, tuple[str, NDArray[np.int64]]] = field(default_factory=dict)
    materials: list[str] = field(default_factory=list)


@dataclass
class CgnsFile:
    """Content of a CGNS file: base dimensions, family names and zones."""

    cell_dim: int
    phys_dim: int
    families: list[str]
    zones: dict[str, CgnsZone]


def _label(node: Any) -> str:
    return bytes(node.attrs["label"]).split(b"\0")[0].decode()


def _data(node: Any, name: str) -> Any:
    return node[name][" data"][()]


def _children(node: Any, label: str) -> list[tuple[str, Any]]:
    return [
        (name, child)
        for name, child in node.items()
        if isinstance(child, h5py.Group) and _label(child) == label
    ]


def _zone(node: Any) -> CgnsZone:
    kind = text(_data(node, "ZoneType"))
    coords = node["GridCoordinates"]
    xyz = np.stack([_data(coords, f"Coordinate{a}").T for a in "XYZ"], axis=-1)
    zone = CgnsZone(kind, np.asarray(node[" data"][()], np.int64), xyz)
    for _, solution in _children(node, "FlowSolution_t"):
        cell = text(_data(solution, "GridLocation")) == "CellCenter"
        target = zone.cell_data if cell else zone.node_data
        for key, array in _children(solution, "DataArray_t"):
            target[key] = array[" data"][()].T
    for name, user in _children(node, "UserDefinedData_t"):
        if name == "Grid":
            zone.grid = {k: a[" data"][()] for k, a in _children(user, "DataArray_t")}
        elif name == "Materials":
            texts = {k: text(d[" data"][()]) for k, d in _children(user, "Descriptor_t")}
            zone.materials = [texts[f"Material{i + 1}"] for i in range(len(texts))]
    for name, element in _children(node, "Elements_t"):
        kind_id = int(element[" data"][0])
        table = np.asarray(_data(element, "ElementConnectivity"), np.int64)
        span = _data(element, "ElementRange")
        zone.elements[name] = (kind_id, table.reshape(int(span[1] - span[0]) + 1, -1))
    for _, boundary in _children(node, "ZoneBC_t"):
        for name, bc in _children(boundary, "BC_t"):
            family = text(_data(bc, "FamilyName")) if "FamilyName" in bc else ""
            points = np.asarray(_data(bc, "PointList"), np.int64)
            zone.bcs[name] = (text(_data(bc, "GridLocation")), points, family)
    for name, region in _children(node, "ZoneSubRegion_t"):
        points = np.asarray(_data(region, "PointList"), np.int64)
        zone.subregions[name] = (text(_data(region, "GridLocation")), points)
    return zone


def read_cgns(path: Path | str) -> CgnsFile:
    """Read a CGNS/HDF5 file written by :func:`voxelmesh.export.write_cgns`.

    Args:
        path: File to read.

    Returns:
        The parsed content.

    Raises:
        ValueError: If the file has no CGNS base.
    """
    with h5py.File(path, "r") as file:
        bases = _children(file, "CGNSBase_t")
        if not bases:
            raise ValueError(f"{path}: not a CGNS file")
        base = bases[0][1]
        cell_dim, phys_dim = (int(v) for v in base[" data"][()])
        families = [name for name, _ in _children(base, "Family_t")]
        zones = {name: _zone(node) for name, node in _children(base, "Zone_t")}
    return CgnsFile(cell_dim, phys_dim, families, zones)
