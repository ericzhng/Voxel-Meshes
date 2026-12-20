r"""Module: voxelmesh.export.cgns_nodes

Description: Low-level CGNS/HDF5 node layout (ADF mapping on h5py).

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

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


def add(
    parent: h5py.Group, name: str, label: str, data: NDArray[Any] | str | None = None
) -> h5py.Group:
    """Create a child node.

    Args:
        parent: Parent node.
        name: Node name, at most 32 bytes.
        label: SIDS label such as ``Zone_t``.
        data: String, or array whose shape is the CGNS dimensions reversed (C order).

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
    group.create_dataset(" data", data=np.ascontiguousarray(data))
    return group


def text(data: NDArray[Any]) -> str:
    """Decode a ``C1`` data array."""
    return np.asarray(data, dtype=np.int8).tobytes().decode().rstrip("\0 ")
