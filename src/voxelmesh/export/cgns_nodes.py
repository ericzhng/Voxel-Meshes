r"""Module: voxelmesh.export.cgns_nodes

Description: Low-level CGNS/HDF5 node layout (ADF mapping on h5py).

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import math
from collections.abc import Callable
from typing import Any

import h5py
import numpy as np
from numpy.typing import NDArray

_TYPES = {"int8": "C1", "int32": "I4", "int64": "I8", "float32": "R4", "float64": "R8"}


def _string_attribute(group: h5py.Group, name: str, value: str, size: int) -> None:
    """Fixed-length, null-terminated string attribute as the CGNS library writes it."""
    if len(value.encode()) >= size:
        raise ValueError(f"CGNS string {value!r} is longer than {size - 1} bytes")
    kind = h5py.h5t.C_S1.copy()
    kind.set_size(size)
    kind.set_strpad(h5py.h5t.STR_NULLTERM)
    space = h5py.h5s.create(h5py.h5s.SCALAR)
    attribute = h5py.h5a.create(group.id, name.encode(), kind, space)
    attribute.write(np.array(value.encode(), dtype=f"S{size}"), mtype=kind)


def mark(group: h5py.Group, name: str, label: str, kind: str) -> None:
    """Attach the CGNS node attributes to a group."""
    _string_attribute(group, "name", name, 33)
    _string_attribute(group, "label", label, 33)
    _string_attribute(group, "type", kind, 3)
    group.attrs.create("flags", np.array([1], dtype=np.int32))


# Arrays smaller than this are stored as they are; filters would not pay off.
_COMPRESS_FROM = 4096
# Rows written at a time, and the largest chunk, per number of dimensions. A chunk stays below
# the 1 MiB chunk cache of HDF5; larger ones make readers decompress them again and again.
_BLOCKS = {1: 131072, 2: 64, 3: 16}
_CHUNKS = {1: (16384,), 2: (64, 256), 3: (4, 64, 64)}

Block = Callable[[int, int], NDArray[Any]]


def _layout(shape: tuple[int, ...], compression: str) -> dict[str, Any]:
    """Dataset options: contiguous, or chunked with a byte shuffle and fast gzip."""
    if compression == "none" or math.prod(shape) < _COMPRESS_FROM:
        return {}
    limits = _CHUNKS[len(shape)]
    chunks = tuple(min(n, limit) for n, limit in zip(shape, limits, strict=True))
    return {"compression": "gzip", "compression_opts": 1, "shuffle": True, "chunks": chunks}


def add_array(
    parent: h5py.Group,
    name: str,
    label: str,
    shape: tuple[int, ...],
    dtype: type[np.generic],
    block: Block,
    compression: str = "none",
) -> h5py.Group:
    """Create a data node and fill it a block of rows at a time.

    Only one block is held in memory, so a large field needs no second copy of the mesh.

    Args:
        parent: Parent node.
        name: Node name, at most 32 bytes.
        label: SIDS label such as ``DataArray_t``.
        shape: CGNS dimensions reversed (C order), one to three of them.
        dtype: Element type.
        block: ``block(start, stop)`` returns the rows ``start:stop`` of the first axis.
        compression: ``"gzip"`` or ``"none"``.

    Returns:
        The new group.
    """
    group = parent.create_group(name, track_order=True)
    mark(group, name, label, _TYPES[np.dtype(dtype).name])
    options = _layout(shape, compression)
    data = group.create_dataset(" data", shape=shape, dtype=dtype, **options)
    step = _BLOCKS[len(shape)]
    for start in range(0, shape[0], step):
        stop = min(start + step, shape[0])
        data[start:stop] = block(start, stop)
    return group


def add(
    parent: h5py.Group,
    name: str,
    label: str,
    data: NDArray[Any] | str | None = None,
    compression: str = "none",
) -> h5py.Group:
    """Create a child node.

    Args:
        parent: Parent node.
        name: Node name, at most 32 bytes.
        label: SIDS label such as ``Zone_t``.
        data: String, or array whose shape is the CGNS dimensions reversed (C order).
        compression: ``"gzip"`` or ``"none"``, for large arrays.

    Returns:
        The new group.
    """
    group = parent.create_group(name, track_order=True)
    if isinstance(data, str):
        data = np.frombuffer(data.encode(), dtype=np.int8)
    if data is None:
        mark(group, name, label, "MT")
        return group
    mark(group, name, label, _TYPES[data.dtype.name])
    array = np.ascontiguousarray(data)
    options = _layout(array.shape, compression) if 1 <= array.ndim <= 3 else {}
    group.create_dataset(" data", data=array, **options)
    return group


def text(data: NDArray[Any]) -> str:
    """Decode a ``C1`` data array."""
    return np.asarray(data, dtype=np.int8).tobytes().decode().rstrip("\0 ")
