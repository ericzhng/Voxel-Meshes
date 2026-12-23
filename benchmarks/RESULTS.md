# Baseline timings

Python implementation, 2026-12-19: Intel Core (model 165, stepping 5), Windows 11,
Python 3.12.12, numpy 2.4.3. Sphere with 65,024 triangles, `k = 4`, single thread, one run each.

```bash
python benchmarks/bench_voxelize.py --sizes 64 128 256 --profile
```

| grid | boundary faces | fraction s | pinch s | boundary s | stats s | CGNS s | volume error % |
|---|---|---|---|---|---|---|---|
| 64^3 | 19,368 | 0.17 | 0.01 | 0.00 | 0.03 | 0.03 | +0.0001 |
| 128^3 | 77,352 | 0.62 | 0.11 | 0.02 | 0.17 | 0.25 | -0.0002 |
| 256^3 | 308,792 | 2.45 | 0.85 | 0.13 | 1.18 | 3.44 | +0.0001 |

The volume error compares the fraction integral with the volume of the triangulated sphere.

Profile of the 256^3 case (own time): array reordering for the CGNS transpose 1.5 s,
`ray_crossings` 1.4 s, pinch detection 1.0 s, HDF5 dataset creation 0.8 s. No single kernel
dominates at this size; `fraction_3d` as a whole is the largest step inside meshing.

## After M10 to M12

2026-12-23, same machine, one run each. `n = 256` along the longest side, `k = 4`, structured CGNS
without compression. "Peak" is the peak working set of the whole process.

| case | grid | inside fractions s | classify s | statistics s | whole run s | CGNS s | peak GB | file MB |
|---|---|---|---|---|---|---|---|---|
| sphere, one body | 256 x 256 x 256 | 2.3 | 0.8 | 0.7 | 4.0 | 0.7 | 0.31 | 747 |
| fibre in matrix, two materials | 322 x 322 x 161 | 4.2 | 0.9 | 0.8 | 6.0 | 0.7 | 0.50 | 812 |

Before M10 the sphere took 3.4 s to write and 2.17 GB of memory. With `compression: gzip` its file
is 9 MB and takes 5.6 s to write, but VTK opens a compressed file 15 to 30 times more slowly.
Two materials give volume errors of -0.12 % (fibre) and +0.02 % (matrix) at this size.

## M13: compact file and distances

2026-12-23, same machine, the 256^3 sphere (130,000 triangles), one run each.

| output | distances s | write s | file MB | peak GB |
|---|---|---|---|---|
| `.h5` | - | 0.2 | 3.0 | 0.31 |
| `.npz` | - | 0.8 | 2.6 | 0.31 |
| `.h5` with distances | 1.1 | 0.8 | 17 | 0.63 |
| `.h5` with a signed band of 3 cells | 22 | 1.0 | 22 | 0.95 |

The signed band is the slow part; M14 compiles it.

`examples/heat_conduction.py`, largest temperature error on the ring (R = 50 mm, r = 25 mm):

| h mm | staircase | with distances |
|---|---|---|
| 5 | 4.4e-2 | 9.8e-4 |
| 2.5 | 3.2e-2 | 2.5e-4 |
| 1.25 | 1.9e-2 | 6.2e-5 |
| 0.625 | 8.4e-3 | 1.6e-5 |

## M14: compiled kernels, 512^3

2026-12-23, same machine (16 threads), one run each, kernels already compiled and cached. Grids
of the class 512^3 (134 million cells), `k = 4`. Peak is the working set of the whole process.

The 512^3 sphere, NumPy before and Numba after:

| stage | before s | after s |
|---|---|---|
| inside fractions | 10.0 | 2.5 |
| classify (pinches) | 6.3 | 2.0 |
| named sets | 1.0 | 0.3 |
| statistics | 7.1 | 2.2 |
| whole run | 24.6 | 7.2 |

| case | grid | run s | `.h5` s | `.h5` MB | CGNS s | CGNS GB | peak GB |
|---|---|---|---|---|---|---|---|
| sphere | 512 x 512 x 512 | 7.5 | 1.8 | 14 | 9.5 | 5.9 | 1.59 |
| sphere, tilted frame | 512 x 512 x 512 | 7.8 | 1.9 | 14 | - | - | 1.59 |
| fibre in matrix, two materials | 644 x 644 x 322 | 27.1 | 4.2 | 9 | - | - | 2.69 |

The target (the sphere in under 15 s and 3 GB with the compact file) is met. The two-material
case is slower because its per-material sums are still NumPy.

In the web page the sphere's 1,235,200 boundary faces join into 549,438 rectangles (42 MB of
arrays, 2.8 s).

