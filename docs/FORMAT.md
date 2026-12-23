# Compact mesh file (`.h5`, `.npz`)

A flat set of named arrays for solvers, without the CGNS tree around them. Write one by giving the
output that ending, in the job (`output.cgns: mesh.h5`) or on the command line
(`voxelmesh run job.yaml -o mesh.h5`). CGNS stays the format for ParaView and other mesh tools.

- `.h5` / `.hdf5`: HDF5; larger arrays are gzip-compressed with the shuffle filter. A `/` in a
  name is an HDF5 group.
- `.npz`: NumPy archive with the same names. It loads with `allow_pickle=False`.

## Conventions

- Indices are **0-based**. A cell is `(i, j, k)` (`(i, j)` in 2D) along the grid axes `e1, e2, e3`.
- Arrays are in **C order** as listed: the last index runs fastest. MATLAB and Fortran see the
  dimensions reversed (below).
- Lengths are in **metres**.
- Grid coordinates are local to the reference frame. A point `q` in grid coordinates is at
  `origin + q @ axes` in space.

## Arrays

`n1, n2, n3` are the cell counts, `dim` is 2 or 3, `F` the number of boundary faces.

| Name | Type, shape | Meaning |
|---|---|---|
| `format` | string | `voxelmesh-fields` |
| `version` | int32 | 1 |
| `dimension` | int32 | 2 or 3 |
| `units` | string | `m` |
| `origin` | float64 `(3,)` | Point of the grid coordinates' zero |
| `axes` | float64 `(dim, 3)` | Unit vectors of `e1, e2[, e3]`, one per row |
| `nodes/e1`, `e2`, `e3` | float64 `(n + 1,)` | Node coordinates per axis |
| `cell/mask` | uint8 `(n1, n2[, n3])` | 1 where the cell is part of the mesh |
| `cell/fraction` | float32, same | Part of the cell inside the geometry, 0 to 1 |
| `cell/pinch_filled` | uint8, same | 1 where a cell was added to remove a pinch |
| `boundary/axis` | int8 `(F,)` | Axis of the face normal, 0, 1 or 2 |
| `boundary/outward` | int8 `(F,)` | +1 or -1: direction of the outward normal on that axis |
| `boundary/cell` | int32 `(F, dim)` | Mesh cell the face belongs to |
| `job` | string | Job settings as YAML |

With several materials also:

| Name | Type, shape | Meaning |
|---|---|---|
| `cell/material` | int32, grid shape | Material number from 1; 0 outside the mesh |
| `material_names` | strings | Name of material `n` at position `n - 1` |
| `interface/axis` | int8 `(I,)` | Axis of a face between two materials |
| `interface/cell` | int32 `(I, dim)` | The cell on the low side; the other is one up along the axis |
| `interface/material` | int32 `(I, 2)` | Materials on the low and high side |

Each named set has `sets/<name>/kind` (`face`, `edge` or `node`) and `sets/<name>/ids`:

| Kind | `ids` |
|---|---|
| `face` | `(m,)`: rows of the `boundary/` arrays (in 2D these are edges) |
| `node` | `(m, dim)`: node indices into `nodes/` |
| `edge` | `(m, 2, 3)`: node indices of both ends (3D only) |

Boundary faces in no set are listed in the set `unassigned`.

## Distances to the true surface

Cell kept or not is a staircase. For second-order boundary conditions, ask for the distances:
`output.distances: true`, or `output.distance_band: n` to add a signed distance field. The
surface must be watertight.

| Name | Type, shape | Meaning |
|---|---|---|
| `distance/material` | int32, grid shape | Body around the cell **centre**; 0 outside all of them |
| `distance/cell` | int32 `(M, dim)` | Cells with a surface between their centre and a neighbouring one |
| `distance/distance` | float64 `(M, 2 dim)` | Distance from the centre towards `-e1, +e1, -e2, +e2[, -e3, +e3]`; `inf` if none before the neighbouring centre |
| `distance/normal` | float32 `(M, 2 dim, dim)` | Outward normal of the surface met, grid coordinates |
| `distance/face` | int32 `(M, 2 dim)` | CAD face (2D: edge) id met; -1 if none |
| `distance/signed` | float32, grid shape | Signed distance to the surface, negative inside, cut off at `limit` |
| `distance/limit` | float64 | Width of the band (m) |

- A solver that uses them takes its unknowns from `distance/material > 0` (the centre is inside),
  not from `cell/mask` (at least half the cell is inside).
- `distance/cell` holds cells on both sides of the surface, so ghost-cell methods can use it too.
- Distances are measured to the **tessellated** surface. For CAD input its chord error,
  `input.chord_tolerance`, limits their accuracy. It goes no finer than 512 segments per circle
  of the model's size for solids and plane slices, and 4096 for flat 2D faces.

[examples/heat_conduction.py](../examples/heat_conduction.py) solves steady heat conduction from
such a file, with and without the distances.

## Reading it

Python:

```python
from voxelmesh import api

data = api.read_fields("mesh.h5")          # dict of arrays and strings
mask = data["cell/mask"].astype(bool)      # [i, j, k]
faces = data["sets/inlet/ids"]             # rows of the boundary arrays
cells = data["boundary/cell"][faces]       # (m, 3)
```

MATLAB or Octave: dimensions come reversed, and indices need `+ 1`.

```matlab
mask  = permute(h5read('mesh.h5', '/cell/mask'), [3 2 1]);   % mask(i, j, k)
x     = h5read('mesh.h5', '/nodes/e1');
cells = h5read('mesh.h5', '/boundary/cell')' + 1;            % F-by-3
```

Fortran (HDF5 high-level interface): declare the dimensions reversed, so the first index runs
fastest, and add 1 to stored indices.

```fortran
! fraction(n3, n2, n1) holds cell (i, j, k) at fraction(k+1, j+1, i+1)
call h5ltread_dataset_f(file_id, "cell/fraction", H5T_NATIVE_REAL, fraction, dims, ierr)
```

C and C++ (HDF5 high-level interface): C order as stored.

```cpp
std::vector<float> fraction(n1 * n2 * n3);   // cell (i, j, k) at (i * n2 + j) * n3 + k
H5LTread_dataset_float(file, "cell/fraction", fraction.data());
```
