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
