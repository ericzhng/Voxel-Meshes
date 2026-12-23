# Kernel interfaces

The hot kernels take and return NumPy arrays only, so each can be replaced by a compiled function
with the same signature. The NumPy versions stay as the reference: a compiled version is accepted
when it matches them on the tests named below.

## Compiled versions

Numba versions are in `voxelmesh/_kernels.py`; `voxelmesh/compiled.py` picks them when Numba can
be imported (`VOXELMESH_NUMBA=0` turns them off). `tests/test_compiled.py` compares both.

| Compiled | Stands for |
|---|---|
| `ray_hits` | the loop of `voxelize.rays.ray_hits` over triangles and rays |
| `column_fractions` | pairing and summing of the crossings in `fraction_3d` |
| `find_blocks` | the block codes of pinch detection |
| `thin_cells` | `mesh.thin.thin_cells` |
| `argwhere` | the face search of `boundary_faces` |
| `band_squared` | the 3D distance band of `voxelize.distance` |

Rules for them: no `fastmath` (the tie rules below need exact arithmetic), and parallel parts run
under one lock, since not every Numba threading layer allows concurrent callers. A C++ or CUDA
version can later take the place of any of them.

Common conventions: coordinates are `float64` in grid (local) axes, metres; indices are 0-based
`int64`; arrays are C-ordered and indexed `[i, j, k]`.

## 1. `fraction_3d(vertices, triangles, x_nodes, y_nodes, z_nodes, k) -> phi`

- In: `vertices (V, 3)`, `triangles (F, 3)`, node coordinates `(n_i + 1,)`, `k >= 1`.
- Out: `phi (n1, n2, n3)`, `float32` in `[0, 1]`.
- Semantics: for every cell column, `k x k` rays along axis 1 at the midpoints
  `y_j + (m + 0.5) / k * dy_j` (same for `z`). Crossings are sorted and paired (parity); the
  covered length of each cell is exact along axis 1; `phi` is the mean over the rays.
- Ties: a ray through an edge or vertex is assigned by perturbing it to `(y + eps, z + eps^2)`.
  The edge function is evaluated with the two vertex ids in ascending order, so both neighbouring
  triangles compute bit-identical values. A port must keep this, or shared edges can be counted
  twice.
- Error: raise if any ray has an odd number of crossings.
- Parallelism: columns are independent.
- Tests: `tests/test_voxelize.py` (exact box, brute force on a rotated torus, edge and vertex hits).

## 2. `fraction_2d(vertices, segments, x_nodes, y_nodes) -> phi`

- In: `vertices (V, 2)`, `segments (S, 2)` closed loops with the region on the left.
- Out: `phi (n1, n2)`, `float32`; exact area fractions by Green's theorem.
- Tests: `tests/test_2d.py`.

## 3. `resolve_pinches(mask, fraction, mode) -> (mask, added)`

- In: `mask` bool (2D or 3D), `fraction float32`, `mode` in `fill | remove | report`.
- A sweep fixes all 2x2 edge contacts, in axis-pair order. Only when none remain are
  disconnected 2x2x2 blocks (corner contacts) handled. Ties go to the first cell in block order.
- Tests: `tests/test_voxelize.py` (checkerboards, random masks).

## 4. `boundary_faces(mask) -> (axis, outward, index, cell)`

- Faces ordered by axis, then C order of the face index. Set ids and CGNS patches depend on this
  order.

See `benchmarks/RESULTS.md` for timings.
