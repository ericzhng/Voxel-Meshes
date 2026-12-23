r"""Module: voxelmesh.export.fields

Description: Compact array files (HDF5 or NumPy) for solvers; layout in ``docs/FORMAT.md``.

A file is a flat set of named arrays and strings. Names with ``/`` are HDF5 groups. Indices are
0-based, arrays are in C order ``[i, j, k]``, lengths are in metres.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from voxelmesh.mesh.topology import face_edges, interface_faces
from voxelmesh.mesh.voxel_mesh import VoxelMesh
from voxelmesh.sets.named_set import NamedSet
from voxelmesh.voxelize.distance import SurfaceDistances

FIELD_SUFFIXES = (".h5", ".hdf5", ".npz")
FORMAT_NAME = "voxelmesh-fields"
FORMAT_VERSION = 1
# Arrays smaller than this are stored as they are; filters would not pay off.
_COMPRESS_FROM = 4096


def mesh_fields(
    mesh: VoxelMesh,
    sets: Sequence[NamedSet] = (),
    job: str = "",
    distances: SurfaceDistances | None = None,
) -> dict[str, Any]:
    """Collect what a compact file holds.

    Args:
        mesh: The mesh.
        sets: Named sets of this mesh.
        job: Job settings as YAML, kept for the record.
        distances: Distances to the true surface, if wanted.

    Returns:
        Arrays, strings and string lists by their name in the file.
    """
    dim = mesh.dimension
    faces = mesh.boundary_faces
    out: dict[str, Any] = {
        "format": FORMAT_NAME,
        "version": np.int32(FORMAT_VERSION),
        "dimension": np.int32(dim),
        "units": "m",
        "origin": np.asarray(mesh.frame.origin, np.float64),
        "axes": np.asarray(mesh.frame.axes[:dim], np.float64),
        **{f"nodes/e{a + 1}": np.asarray(mesh.grid.nodes[a], np.float64) for a in range(dim)},
        "cell/mask": mesh.cell_mask.astype(np.uint8),
        "cell/fraction": np.asarray(mesh.fraction, np.float32),
        "cell/pinch_filled": mesh.pinch_filled.astype(np.uint8),
        "boundary/axis": faces.axis.astype(np.int8),
        "boundary/outward": faces.outward.astype(np.int8),
        "boundary/cell": faces.cell.astype(np.int32),
    }
    if mesh.material is not None:
        joints = interface_faces(mesh.material)
        above = joints.cell.copy()
        above[np.arange(len(joints)), joints.axis] += 1
        out["cell/material"] = np.asarray(mesh.material, np.int32)
        out["material_names"] = list(mesh.material_names)
        out["interface/axis"] = joints.axis.astype(np.int8)
        out["interface/cell"] = joints.cell.astype(np.int32)
        out["interface/material"] = np.stack(
            [mesh.material[tuple(joints.cell.T)], mesh.material[tuple(above.T)]], axis=1
        ).astype(np.int32)
    node_shape = tuple(n + 1 for n in mesh.grid.shape)
    edges = None
    for item in sets:
        if item.kind == "node":
            ids = np.stack(np.unravel_index(item.ids, node_shape), axis=1)
        elif item.kind == "edge":
            edges = edges or face_edges(faces, mesh.grid.shape)[0]
            ids = edges.node_indices()[item.ids].reshape(-1, 2, dim)
        else:
            ids = item.ids
        out[f"sets/{item.name}/kind"] = item.kind
        out[f"sets/{item.name}/ids"] = ids.astype(np.int32)
    if distances is not None:
        out["distance/material"] = distances.material.astype(np.int32)
        out["distance/cell"] = distances.cell.astype(np.int32)
        out["distance/distance"] = distances.distance
        out["distance/normal"] = distances.normal.astype(np.float32)
        out["distance/face"] = distances.face.astype(np.int32)
        if distances.signed is not None:
            out["distance/signed"] = distances.signed
            out["distance/limit"] = np.float64(distances.limit)
    if job:
        out["job"] = job
    return out


def write_fields(path: Path | str, fields: dict[str, Any]) -> None:
    """Write named arrays to ``.h5``/``.hdf5`` (gzip) or ``.npz``.

    Args:
        path: Output file; its ending picks the format. Parent directories are created.
        fields: Arrays, strings and lists of strings by name.

    Raises:
        ValueError: For another file ending.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in FIELD_SUFFIXES:
        raise ValueError(f"{path.name}: compact files end in {', '.join(FIELD_SUFFIXES)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if suffix == ".npz":
        arrays = {
            k: np.array(v, dtype=np.str_) if isinstance(v, str | list) else v
            for k, v in fields.items()
        }
        with path.open("wb") as stream:  # savez would otherwise add ".npz" to other endings
            np.savez_compressed(stream, **arrays)  # type: ignore[arg-type, unused-ignore]
        return
    text = h5py.string_dtype("utf-8")
    with h5py.File(path, "w") as file:
        for name, value in fields.items():
            if isinstance(value, str):
                file.create_dataset(name, data=value, dtype=text)
            elif isinstance(value, list):
                file.create_dataset(name, data=np.array(value, dtype=object), dtype=text)
            elif np.size(value) >= _COMPRESS_FROM:
                file.create_dataset(
                    name, data=value, compression="gzip", compression_opts=1, shuffle=True
                )
            else:
                file.create_dataset(name, data=value)


def _plain(value: Any) -> Any:
    """Strings and string arrays as ``str`` and ``list[str]``."""
    if isinstance(value, np.ndarray) and value.dtype.kind == "U":
        return value.item() if value.ndim == 0 else [str(v) for v in value]
    return value


def read_fields(path: Path | str) -> dict[str, Any]:
    """Read a compact file written by :func:`write_fields`.

    Args:
        path: ``.h5``, ``.hdf5`` or ``.npz`` file.

    Returns:
        The arrays, strings and lists of strings by name, as in ``docs/FORMAT.md``.

    Raises:
        ValueError: If it is not such a file, or of a newer version.
    """
    path = Path(path)
    out: dict[str, Any] = {}
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            out = {name: _plain(archive[name]) for name in archive.files}
        out = {k: v[()] if isinstance(v, np.ndarray) and v.ndim == 0 else v for k, v in out.items()}
    else:

        def collect(name: str, node: Any) -> None:
            if not isinstance(node, h5py.Dataset):
                return
            if h5py.check_string_dtype(node.dtype) is not None:
                value = node.asstr()[()]
                out[name] = value if isinstance(value, str) else [str(v) for v in value]
            else:
                out[name] = node[()]

        with h5py.File(path, "r") as file:
            file.visititems(collect)
    if out.get("format") != FORMAT_NAME:
        raise ValueError(f"{path}: not a voxelmesh compact file")
    if int(out["version"]) > FORMAT_VERSION:
        raise ValueError(f"{path}: written by a newer version of voxelmesh")
    return out
