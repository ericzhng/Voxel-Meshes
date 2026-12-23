r"""Module: voxelmesh.mesh.pinch

Description: Detect and remove edge-only and corner-only contacts.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from itertools import combinations, product

import numpy as np
from numpy.typing import NDArray

from voxelmesh import compiled

Mask = NDArray[np.bool_]


def _block_offsets(dimension: int, axes: tuple[int, ...]) -> NDArray[np.int64]:
    """Index offsets of the cells of a 2x2 or 2x2x2 block spanned by ``axes``."""
    offsets = np.zeros((2 ** len(axes), dimension), dtype=np.int64)
    for row, bits in enumerate(product((0, 1), repeat=len(axes))):
        offsets[row, list(axes)] = bits
    return offsets


def _disconnected(size: int) -> NDArray[np.bool_]:
    """Table over occupancy codes of a ``2**size`` block: True when not face-connected."""
    cells = 2**size
    table = np.zeros(2**cells, dtype=bool)
    for code in range(1, 2**cells):
        members = {c for c in range(cells) if code >> c & 1}
        stack = [members.pop()]
        while stack:
            cell = stack.pop()
            for bit in range(size):
                neighbour = cell ^ (1 << bit)
                if neighbour in members:
                    members.remove(neighbour)
                    stack.append(neighbour)
        table[code] = bool(members)
    return table


_TABLES = {2: _disconnected(2), 3: _disconnected(3)}


def _find(mask: Mask, size: int) -> list[NDArray[np.int64]]:
    """Cell indices ``(M, 2**size, dim)`` of every pinched block spanned by ``size`` axes."""
    dim = mask.ndim
    blocks = []
    for axes in combinations(range(dim), size):
        offsets = _block_offsets(dim, axes)
        shape = [n - 1 if a in axes else n for a, n in enumerate(mask.shape)]
        if min(shape) <= 0:
            continue
        fast = compiled.kernels()
        if fast is not None:
            base = fast.find_blocks(mask, offsets, shape, _TABLES[size])
            blocks.append(base[:, None, :] + offsets[None, :, :])
            continue
        code = np.zeros(shape, dtype=np.uint8)
        for bit, offset in enumerate(offsets):
            index = tuple(slice(int(o), int(o) + n) for o, n in zip(offset, shape, strict=True))
            code |= mask[index].astype(np.uint8) << bit
        base = np.argwhere(_TABLES[size][code])
        blocks.append(base[:, None, :] + offsets[None, :, :])
    return blocks


def _pinched_blocks(mask: Mask) -> list[NDArray[np.int64]]:
    """Edge contacts first; corner contacts (3D) once no edge contact is left."""
    blocks = [b for b in _find(mask, 2) if len(b)]
    if not blocks and mask.ndim == 3:
        blocks = [b for b in _find(mask, 3) if len(b)]
    return blocks


def count_pinches(mask: Mask) -> int:
    """Number of 2x2 (and, if none, 2x2x2) blocks with an edge-only or corner-only contact."""
    return sum(len(b) for b in _pinched_blocks(mask))


def resolve_pinches(
    mask: Mask, fraction: NDArray[np.float32], mode: str = "fill"
) -> tuple[Mask, Mask]:
    """Remove non-manifold contacts between kept cells.

    Args:
        mask: Kept cells, 2D or 3D.
        fraction: Inside fraction per cell, same shape.
        mode: ``"fill"`` adds the neighbouring void cell with the largest fraction, ``"remove"``
            drops the kept cell with the smallest, ``"report"`` changes nothing.

    Returns:
        The new mask and the cells that were added.

    Raises:
        ValueError: For an unknown mode.
    """
    if mode not in ("fill", "remove", "report"):
        raise ValueError(f"unknown pinch mode {mode!r}")
    out = mask.copy()
    while mode != "report":
        blocks = _pinched_blocks(out)
        if not blocks:
            break
        for block in blocks:
            index = tuple(np.moveaxis(block, -1, 0))
            kept = out[index]
            # An earlier group of this sweep may already have resolved a block.
            code = (kept << np.arange(kept.shape[1])).sum(axis=1)
            size = int(np.log2(kept.shape[1]))
            still = _TABLES[size][code]
            if not still.any():
                continue
            block, kept = block[still], kept[still]
            index = tuple(np.moveaxis(block, -1, 0))
            if mode == "fill":
                # Only void cells that share a face with a kept cell can connect.
                m = np.arange(kept.shape[1])
                adjacent = np.zeros_like(kept)
                for bit in range(size):
                    adjacent |= kept[:, m ^ (1 << bit)]
                score = np.where(~kept & adjacent, fraction[index], -np.inf)
                choice = np.argmax(score, axis=1)
            else:
                score = np.where(kept, fraction[index], np.inf)
                choice = np.argmin(score, axis=1)
            cell = block[np.arange(len(block)), choice]
            out[tuple(cell.T)] = mode == "fill"
    return out, out & ~mask
