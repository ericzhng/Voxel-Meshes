r"""Module: voxelmesh_web.merge

Description: Joins neighbouring flat faces into rectangles, so that a large mesh can be drawn.

Example:
    >>> import numpy as np
    >>> from voxelmesh_web.merge import merge_faces
    >>> u, v = np.divmod(np.arange(6), 3)
    >>> found = merge_faces(np.zeros((6, 1), np.int64), u, v)
    >>> found.u.tolist(), found.v.tolist()
    ([[0, 2]], [[0, 3]])

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray


class Rectangles(NamedTuple):
    """Outcome of :func:`merge_faces`.

    Attributes:
        first: One face of each rectangle ``(R,)``, to read its group from.
        u: Start and end (exclusive) index along the first in-plane axis ``(R, 2)``.
        v: The same along the second ``(R, 2)``.
        owner: Rectangle of every face ``(F,)``.
    """

    first: NDArray[np.int64]
    u: NDArray[np.int64]
    v: NDArray[np.int64]
    owner: NDArray[np.int64]


def _starts(columns: list[NDArray[np.int64]], step: NDArray[np.int64]) -> NDArray[np.bool_]:
    """Where a new run begins in sorted rows: a column changes, or ``step`` does not add one."""
    new = np.ones(len(step), dtype=bool)
    new[1:] = step[1:] != step[:-1] + 1
    for column in columns:
        new[1:] |= column[1:] != column[:-1]
    return new


def merge_faces(
    groups: NDArray[np.int64], u: NDArray[np.int64], v: NDArray[np.int64]
) -> Rectangles:
    """Cover unit faces with rectangles, never joining faces of different groups.

    Faces are first joined into runs along ``v``, then equal runs next to each other along ``u``.

    Args:
        groups: What faces must share to be joined, such as plane and colour ``(F, g)``.
        u: Index of each face along the first in-plane axis ``(F,)``.
        v: Index along the second ``(F,)``.

    Returns:
        The rectangles.
    """
    columns = [groups[:, c] for c in range(groups.shape[1])]
    order = np.lexsort((v, u, *columns[::-1]))
    new = _starts([*(c[order] for c in columns), u[order]], v[order])
    run_of = np.cumsum(new) - 1
    begin = np.flatnonzero(new)
    end = np.append(begin[1:], len(order)) - 1
    head = order[begin]  # one face of each run
    run_u, v0, v1 = u[head], v[head], v[order[end]] + 1
    run_columns = [c[head] for c in columns]

    joined = np.lexsort((run_u, v1, v0, *run_columns[::-1]))
    new = _starts([*(c[joined] for c in run_columns), v0[joined], v1[joined]], run_u[joined])
    rectangle_of_run = np.empty(len(head), np.int64)
    rectangle_of_run[joined] = np.cumsum(new) - 1
    begin = np.flatnonzero(new)
    end = np.append(begin[1:], len(joined)) - 1
    top = joined[begin]
    owner = np.empty(len(order), np.int64)
    owner[order] = rectangle_of_run[run_of]
    return Rectangles(
        head[top],
        np.stack([run_u[top], run_u[joined[end]] + 1], axis=1),
        np.stack([v0[top], v1[top]], axis=1),
        owner,
    )
