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
