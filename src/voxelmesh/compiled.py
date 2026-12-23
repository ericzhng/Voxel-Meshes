r"""Module: voxelmesh.compiled

Description: Chooses between the compiled (Numba) kernels and their NumPy reference.

The compiled kernels are used when Numba can be imported. Set the environment variable
``VOXELMESH_NUMBA=0``, or ``ENABLED = False``, to run the NumPy versions instead. The first use
on a machine compiles them, which takes some seconds; the result is cached on disk.

Example:
    >>> from voxelmesh import compiled
    >>> compiled.ENABLED = False
    >>> compiled.kernels() is None
    True

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import functools
import importlib
import logging
import os
from types import ModuleType

_log = logging.getLogger(__name__)

ENABLED = os.environ.get("VOXELMESH_NUMBA", "1") != "0"


@functools.cache
def _load() -> ModuleType | None:
    try:
        return importlib.import_module("voxelmesh._kernels")
    except Exception as exc:  # Numba missing, or it cannot set up its cache
        _log.warning("compiled kernels are not available, using NumPy: %s", exc)
        return None


def kernels() -> ModuleType | None:
    """The compiled kernels, or ``None`` to use the NumPy versions."""
    return _load() if ENABLED else None
