# Voxel Meshes: Implementation Plan

Status: draft, 2026-12-19. Python first; performance-critical kernels designed for a later C++ port.

## 1. Goal

Generate axis-aligned (in a user-chosen frame) voxel meshes of arbitrary 2D and 3D geometry:

- **Inputs:** CAD (STEP, IGES, BREP) and tessellated models (STL, OBJ, 3MF).
- **Frame:** a reference *line* (2D) or reference *surface plane* (3D) defines the mesh axes; the
  geometry's extent in that frame defines the grid bounds.
- **Grid:** per-axis profile: uniform, graded, or a function of the normalized coordinate
  `s in [0, 1]`. Default: equal cell size in every direction (square/cubic voxels).
- **Classification:** a cell is kept when its inside fraction exceeds a configurable threshold
  (default 0.5).
- **Named sets:** user-picked face/edge/node sets saved as named boundary patches.
- **Output:** CGNS (CGNS/HDF5) with mesh, patches, and optional per-cell fields.
- **Web UI:** import, view, define frame and grids, apply, inspect, pick sets, save, see stats.
  It sits on top of the core library, which never depends on it.

## 2. Architecture

```
            +-------------------------------+
            |  voxelmesh_web (trame + VTK)  |   UI only: state, widgets, picking
            +---------------+---------------+
                            | calls only voxelmesh.api
+---------------------------v-----------------------------------------------+
| voxelmesh (core library, no UI imports)                                   |
|                                                                           |
|  io/        geometry/     frame.py    grid/       voxelize/   mesh/       |
|  readers -> Geometry   -> Frame    -> Grid     -> fractions -> VoxelMesh  |
|  (CAD,      (TriSurface,  (origin,    (per-axis   (ray-interval (nodes,   |
|   STL,OBJ,   PolyRegion,   axes)       node        kernel)      cells,    |
|   3MF)       face tags)                coords)                  boundary) |
|                                                         |                 |
|  sets/ (selectors -> NamedSet) ---------------------------+                 |
|  export/cgns.py (h5py)   stats.py   config.py (YAML)   pipeline.py, cli.py |
+---------------------------------------------------------------------------+
```

Rules:

- The dependency direction is one-way: `voxelmesh_web` -> `voxelmesh`. The core stays usable from
  scripts, the CLI and tests, with no web stack installed.
- Kernels (`voxelize/`, `mesh/topology.py`) take and return plain NumPy arrays (no Python objects in
  hot loops), so each can be swapped for a C++ (nanobind/pybind11) implementation later behind the
  same signature.
- One config object (`MeshJob`) fully describes a run: input, units, frame, grid profiles,
  threshold and named-set rules. The UI edits a `MeshJob`; the CLI loads one from YAML.
  Reproducible by construction.

### Package layout

```
src/voxelmesh/
  __init__.py
  api.py               # stable facade used by CLI and web UI
  config.py            # dataclasses: MeshJob, FrameSpec, AxisProfile, SetRule; YAML load/validate
  units.py             # unit-name -> metre scale
  geometry/
    model.py           # TriSurface (V,3)/(F,3) + face_tag (F,); PolyRegion (loops) + edge_tag
    validate.py        # watertightness, orientation, degenerate faces
    section.py         # 2D: planar-geometry extraction, or slice a 3D model by a plane
  io/
    cad.py             # STEP/IGES/BREP via gmsh + OpenCASCADE -> tessellation with CAD face tags
    stl.py, obj.py     # tessellated readers (meshio or small native readers)
    threemf.py         # 3MF via zipfile + xml.etree (stdlib); honours build transforms, units
    project.py         # save/load project (job + resolved sets) as YAML
  frame.py             # Frame: origin, orthonormal axes; to_local / to_global; bounds in frame
  grid/
    profiles.py        # uniform, geometric, two-sided geometric, expression, explicit nodes
    expr.py            # safe expression parser (AST whitelist; never eval())
    grid.py            # RectilinearGrid: node coordinates per axis, cell sizes
  voxelize/
    rays.py            # ray/triangle and ray/segment crossings, vectorized
    fraction.py        # inside fraction per cell (ray-interval integration)
  mesh/
    voxel_mesh.py      # VoxelMesh: compact nodes, HEXA_8 / QUAD_4 cells, fraction field
    topology.py        # boundary faces/edges, connectivity components, non-manifold report
  sets/
    named_set.py       # NamedSet(kind=node|edge|face, ids, source_rule)
    selectors.py       # box, plane side, normal cone, sphere, CAD-face tag, frame-bound faces, ids
  export/
    cgns.py            # CGNS/HDF5 writer (h5py)
    cgns_read.py       # minimal reader for round-trip tests
  stats.py             # counts, volumes, size/aspect statistics
  pipeline.py          # run(job) -> MeshResult
  cli.py               # `voxelmesh run job.yaml -o out.cgns`
src/voxelmesh_web/
  app.py               # trame server entry point: `python -m voxelmesh_web`
  state.py             # UI state <-> MeshJob mapping
  views/               # import, frame, grid, sets, results panels
  render.py            # Geometry / VoxelMesh -> pyvista datasets
```

## 3. Core algorithms

### 3.1 Geometry import (everything becomes a tagged tessellation)

| Format | Reader | Notes |
|---|---|---|
| STEP, IGES, BREP | `gmsh` (OpenCASCADE kernel, in env) | Import, heal, surface-mesh with a chord-tolerance; keep the CAD face id per triangle (`face_tag`) to drive automatic patches. Set `Geometry.OCCTargetUnit = "M"`. Also read the exact CAD volume for error reporting. |
| STL (ascii/binary) | native NumPy reader (or `meshio`) | No units in file: `units` from config (default `mm`). Merge duplicate vertices. |
| OBJ | `meshio` / native | Groups (`g`/`o`) become `face_tag`. |
| 3MF | stdlib `zipfile` + `xml.etree` | Multiple objects, build-item transforms, the `unit` attribute. No new dependency. |

Everything is converted to metres at import. `geometry/validate.py` checks for closed, consistently
oriented, non-degenerate surfaces and reports problems. Parity ray-casting assumes a watertight
surface. For leaky meshes a generalized winding-number fallback (slower, robust to small holes) is
planned for M8.

**2D models.** A 2D model is a planar region bounded by closed loops (`PolyRegion`). Sources:
(a) a planar CAD face or planar curve loops (STEP/IGES), (b) a planar triangulated surface (its
boundary loops are extracted), or (c) a 3D model sliced by a user plane. See Open Question Q1.

### 3.2 Reference frame

- **3D:** reference plane = origin `o`, normal `n`, in-plane direction `d1`. Axes:
  `e1 = normalize(d1 - (d1.n) n)`, `e3 = n`, `e2 = e3 x e1` (right-handed). Presets: XY/YZ/ZX
  planes, and "pick a planar CAD face" (the face's plane and an edge direction).
- **2D:** reference line = point `o`, direction `d` in the model plane: `e1 = d`, `e2` = in-plane
  normal (right-handed with the plane normal).
- Grid bounds = min/max of the geometry vertices projected to `(e1, e2[, e3])`, plus an optional
  padding. Everything downstream works in local coordinates. Nodes are mapped back to global for
  export.

### 3.3 Grid profiles (per axis)

An axis profile maps the cell index to node positions `x_0 < x_1 < ... < x_N` on `[a, b]`:

| Profile | Parameters | Node formula |
|---|---|---|
| `uniform` | `n` or `h` | `x_i = a + (b - a) i / N` |
| `geometric` | `n`, `ratio` (last/first cell size) | sizes `h_k = h_0 r^k`, scaled to `L` |
| `two_sided` | `n`, `ratio`, `center` | geometric refinement toward both ends (or the centre) |
| `expression` | `n`, `f(s)` | `x_i = a + (b - a) f(i / N)`; `f` monotone, `f(0) = 0`, `f(1) = 1` (checked) |
| `explicit` | list of `s` values | user-given normalized node positions |

- `s` is the normalized coordinate along the axis, as specified.
- Expressions such as `"0.5*(1 - cos(pi*s))"` or `"tanh(3*s)/tanh(3)"` are parsed with
  `ast` and a whitelist (`+ - * / **`, numbers, `s`, `pi`, `e`, `sin cos tan exp log sqrt tanh
  sinh cosh abs`). No `eval`. This matters because the web UI accepts these strings.
- **Default (nothing specified):** one global size `h` (from `n` along the longest axis, or given
  directly) used on every axis, so voxels are square/cubic. `N_i = ceil(L_i / h)`, and the bounds
  are padded symmetrically to `N_i h` so every cell is exactly `h`.
- **Inheritance:** an axis without its own profile copies the first defined axis's profile
  type, scaled to its own length, so "all directions the same unless stated" holds.

### 3.4 Inside fraction: ray-interval integration

For each cell we need `phi = |cell ∩ solid| / |cell|`. Method (3D; 2D is the same one dimension
lower):

1. Choose the sweep axis `e1`. In each cell's `(e2, e3)` cross-section, place `k x k` sample
   rays parallel to `e1` (midpoint rule; `k` = `samples_per_axis`, default 4).
2. For each ray, intersect it with all triangles (vectorized, with a triangle bounding-box
   prefilter per ray row), sort the crossing coordinates, and pair them into inside intervals
   (parity).
3. Clip those intervals against the cell edges `x_i` along `e1`. The inside length per cell is
   *exact* along `e1`: no sampling error in that direction.
4. `phi(cell)` = mean over its `k^2` rays of (inside length / cell length).

Properties:

- Error is `O(1/k^2)` and only in boundary cells. Cells fully inside or outside get exactly 1 or 0.
- Cost is about `rays x crossings`, not `cells x triangles`. The work is independent per ray row,
  so it chunks well (memory) and parallelizes (later in C++/OpenMP).
- 2D: rays along `e1` sampled in `e2`, crossing segments of the boundary loops. Exact polygon
  clipping is an optional upgrade, because a rectangle is convex and the area is then exact.
- Robustness: rays are offset by a tiny deterministic jitter (seeded) to avoid passing exactly
  through vertices or edges. Coincident crossings are deduplicated.

**Validation:** sphere, cylinder, torus, and a box rotated against the frame, with analytic cell
fractions, volume convergence as `h -> 0` and `k -> inf`, and frame invariance (the same total
volume for any frame orientation, within tolerance).

### 3.5 Classification and mesh assembly

- `keep = phi > threshold` (default `threshold = 0.5`, set in the config). See Q3 on ties.
- Optional cleanup flags: remove islands smaller than `min_component_cells`, report (and
  optionally fix) non-manifold contacts, where cells touch only along an edge or at a vertex.
- `VoxelMesh` compacts nodes to those used by kept cells.
  - Connectivity: `HEXA_8` (C, 8) / `QUAD_4` (C, 4), CGNS node ordering.
  - Fields kept: `phi`, cell `(i, j, k)` index, local and global node coordinates.
- Boundary extraction: each cell face whose neighbour is not kept (or lies outside the grid) is a
  boundary face (`QUAD_4` in 3D, `BAR_2` in 2D). Every boundary face stores its owner cell, its
  outward normal (one of ±e1, ±e2, ±e3) and the nearest CAD face tag.

### 3.6 Named sets (boundary patches, line sets, node sets)

`NamedSet(name, kind, ids)`, where `kind` is one of `face` (boundary faces; edges in 2D), `edge`
(3D boundary edges, for line sets) or `node`.

Sets are stored as **rules**, re-evaluated after every remesh, together with the resolved ids:

| Selector | Example |
|---|---|
| frame bounds | faces on the `e1_min` / `e3_max` side of the grid |
| normal cone | boundary faces with normal within 10° of `+e3` |
| box / sphere / half-space | faces, edges or nodes whose centroid is inside the region |
| CAD face | faces whose nearest CAD face tag is in {12, 13} (STEP) or OBJ group "inlet" |
| explicit ids | from interactive picking in the UI |
| boolean | union / intersection / difference of other sets |

Edge sets are boundary edges shared by two selected faces sets, or lying in a region. Node sets
can be derived from any face or edge set, or picked directly. One option auto-creates one patch
per CAD face (named from STEP face names when present), and an `unassigned` patch collects the
remaining boundary faces so every boundary face has a BC.

### 3.7 CGNS export (`export/cgns.py`)

Written directly with `h5py` using the CGNS/HDF5 node layout (`label`, `name`, `type`, `flags`
attributes, and a ` data` dataset). That adds no dependency; `pyCGNS` is not needed.

```
CGNSLibraryVersion (R4: 4.x)
Base (CellDim = 3|2, PhysDim = 3)
  DataClass = Dimensional, DimensionalUnits (Kilogram, Meter, Second, Kelvin, Degree)
  Family_t per named set (FamilyName used by BCs/subregions)
  Zone (Unstructured; size = [nNodes, nCells, 0])
    GridCoordinates: CoordinateX/Y/Z (float64, global frame)
    Elements "Cells": HEXA_8 | QUAD_4, ElementRange 1..nCells
    Elements "<patch>": QUAD_4 | BAR_2 boundary elements, continuing the numbering
    ZoneBC
      BC "<patch>": BCTypeSimple default FamilySpecified, PointRange of that element section,
                    GridLocation = FaceCenter (EdgeCenter in 2D), FamilyName
      BC "<nodeset>": PointList of node ids, GridLocation = Vertex
    ZoneSubRegion_t for 3D edge (line) sets: BAR_2 section + subregion
    FlowSolution "CellData" (GridLocation = CellCenter): VolumeFraction, CellIndexIJK (optional)
```

- CGNS ids are 1-based; the conversion happens only inside the writer.
- Validation:
  - Round-trip through our reader.
  - Open with `pyvista.CGNSReader` (in env).
  - Optionally run `cgnscheck` (the conda-forge `cgns` package, not installed, so ask first).

### 3.8 Statistics (`stats.py`)

Reported in the CLI, the UI and the project file:

- Counts: cells, nodes, and boundary faces (also per patch).
- Grid size per axis, and the number of active vs. total cells.
- Volume: kept volume vs. geometry volume (exact CAD volume or mesh volume) and the error in %.
- Cell size min/max per axis, maximum aspect ratio, and maximum neighbour size ratio for graded
  grids.
- Topology: connected components and non-manifold contacts.

## 4. Configuration file (YAML)

```yaml
input:
  path: data/samples/bracket.step
  units: mm                 # used for STL/OBJ (no units in file); CAD/3MF carry their own
  dimension: 3              # 2 or 3
frame:
  type: plane               # plane (3D) | line (2D)
  origin: [0, 0, 0]
  normal: [0, 0, 1]
  direction: [1, 0, 0]      # in-plane e1
  padding: 0.0
grid:
  default: { profile: uniform, h: 0.5e-3 }   # all axes unless overridden
  axes:
    e3: { profile: geometric, n: 40, ratio: 4.0 }
    # e1: { profile: expression, n: 64, f: "0.5*(1-cos(pi*s))" }
voxelize:
  threshold: 0.5            # keep cell when inside fraction > threshold
  samples_per_axis: 4
  min_component_cells: 0
sets:
  - { name: bottom, kind: face, select: { normal: [0, 0, -1], angle_deg: 10 } }
  - { name: inlet,  kind: face, select: { cad_faces: [12, 13] } }
  - { name: probe,  kind: node, select: { sphere: { center: [0.01, 0, 0], radius: 2e-3 } } }
output:
  cgns: results/bracket.cgns
  fields: [VolumeFraction]
```

## 5. Web UI (`voxelmesh_web`)

**Stack:** `trame` + `trame-vtk` + `trame-vuetify` + `pyvista` (all already in `env_api`). It is
pure Python, the server renders with VTK, and picking and widgets are built in. The UI holds a
`MeshJob` and calls `voxelmesh.api`. A REST/JS front end could replace it later without touching
the core.

Panels (left drawer, 3D view right):

1. **Import:** upload or choose a file, set units and 2D/3D, show the model with CAD face colours,
   bounds, triangle count and a watertightness badge.
2. **Frame:** XY/YZ/ZX presets, numeric origin/normal/direction, or "pick a planar face" /
   "pick two points" (2D line). The frame triad and the grid bounding box are drawn live.
3. **Grid:** an "Same for all axes" toggle (on by default) with one profile editor. When off, there
   is one editor per axis (uniform, geometric, two-sided, expression, explicit). A 1D preview plots
   node spacing, and cell counts are estimated before meshing (warning above a cell budget).
4. **Apply:** threshold and samples; runs in a background thread with a progress bar.
5. **Result:**
   - Voxel view with fraction colouring, a clip plane, and an optional geometry overlay.
   - Statistics card: cells, nodes, boundary faces, volume error.
6. **Sets:** create a set from a rule form or from interactive cell/face/point picking (single and
   rubber-band). Sets are listed with colour, count, rename and delete.
7. **Save:** CGNS download or save to disk, plus the project YAML (job + sets).

## 6. Milestones

Each milestone ends with the full gate green and tests for its new behaviour.

| # | Deliverable | Key tests |
|---|---|---|
| M0 | Repo setup: AGENTS.md, README, .gitignore, pyproject, package skeleton | gate runs |
| M1 | `config`, `units`, `frame`, `grid/profiles`, safe `expr` | profile monotonicity and end points, ratio math, expression whitelist rejects `__import__`, frame orthonormality |
| M2 | STL/OBJ/3MF readers, `TriSurface`, validation | round-trip on generated cube/sphere; 3MF transforms and units |
| M3 | 3D ray-interval voxelization, `VoxelMesh`, boundary extraction, stats | analytic box/sphere fractions, volume convergence, frame invariance, boundary face count of a box |
| M4 | CGNS writer + reader; CLI `voxelmesh run` | round-trip equality, `pyvista.CGNSReader` loads it, 1-based ids |
| M5 | Named sets: selectors, rules, project file; BCs in CGNS | each selector on a box; every boundary face covered; rule re-evaluation after remesh |
| M6 | 2D pipeline: `PolyRegion`, slicing, QUAD_4/BAR_2, 2D CGNS | analytic disc/annulus area, 2D BCs |
| M7 | CAD import (STEP/IGES via gmsh/OCC) with face tags, auto patches | tiny generated STEP (box, cylinder) volume vs. OCC mass |
| M8 | Web UI (trame) on top of `api` | headless smoke test of state -> job mapping, no browser |
| M9 | Performance: chunking, cell budget, profiling, winding-number fallback; C++ kernel interface spec | benchmarks/ baseline numbers recorded |

## 7. Performance and the C++ path

- Memory: a 500^3 grid has 1.25e8 cells. Store `phi` as float32 only for the classification
  buffer, keep coordinates in float64, and process ray rows in slabs. The UI enforces a cell budget
  (default 2e7) with a warning.
- Profile first (`cProfile`, `line_profiler`), record results in `benchmarks/`.
- Port candidates, in order: ray/triangle crossing + interval clipping kernel, boundary
  extraction, node compaction. Interface: `fraction_3d(V, F, x, y, z, k) -> phi (nx, ny, nz)`. The
  Python version stays as the reference implementation for tests.

## 8. Open questions (defaults chosen; confirm or override)

- **Q1. What is a "2D model"?**
  - Default: a planar region from a planar CAD face, a planar triangulated surface, or a slice of
    a 3D model by a plane.
  - DXF/SVG sketches are not planned unless needed.
- **Q2. Grid in 3D.** The request mentions "two directions". Default: 3D uses three axes (two
  in-plane from the reference plane, one along its normal), each with a profile. 2D uses two.
- **Q3. Threshold tie.** Default `keep if phi > threshold` (strictly more than 50 %). A cell cut
  exactly in half by a face through its centre is then dropped. Use `>=` instead?
- **Q4. Expression meaning.** Default: `f(s)` maps the normalized index to the normalized node
  position. An alternative is a cell-size density `h(s)`; both can be offered.
- **Q5. CGNS node sets** are written as `BC_t` with `GridLocation = Vertex` (widely read). Some
  solvers prefer `ZoneSubRegion_t`. Which solver(s) will read these files?
- **Q6. Non-manifold voxel contacts** (cells touching only along an edge): keep (default, report
  only) or auto-fix by adding or removing cells?
- **Q7. Validation tool:** OK to add the conda-forge `cgns` package (for `cgnscheck`) to `env_api`
  later?
