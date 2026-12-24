# Voxel Meshes: Implementation Plan

Status (2026-12-24): M0 to M16 are implemented. Two acceptance conditions of
[ROADMAP.md](ROADMAP.md) are still open: CI has not passed on the three systems, and the hosted
app has not run on a server (§10). Python first; performance-critical kernels are compiled with
Numba and keep a later C++ port possible ([KERNELS.md](KERNELS.md)). This file is the single plan
of record; the milestones after M9 are detailed in the roadmap.

## 1. Goal

Generate voxel meshes of arbitrary 2D and 3D geometry, axis-aligned in a user-chosen frame:

- **Inputs:**
  - 3D: CAD (STEP, IGES, BREP) and tessellated models (STL, OBJ, 3MF).
  - 2D: a planar CAD face (default), or an implicit region `f(x, y) <= 0`.
- **Frame:** a reference line (2D) or reference surface (3D, a normal plus one in-surface vector)
  sets only the directions of the voxel axes. The geometry's extent along those axes sets the grid
  bounds.
- **Grid:** practical spacing controls per axis:
  - a global target size;
  - partition breakpoints the mesh must coincide with;
  - per-segment uniform, end-spacing or relative size-function distributions;
  - refinement zones.

  Default: one size in every direction.
- **Classification:** a cell is kept when its inside fraction `>= threshold` (default 0.5,
  configurable).
- **Cleanup:** cells that touch only along an edge or at a corner ("pinches") are filled in to
  connect.
- **Named sets:** user-picked face/edge/node sets saved as named boundary patches.
- **Output:** CGNS (CGNS/HDF5) laid out for a finite-difference structural solver: a structured
  grid with masks, also directly viewable in ParaView.
- **Web UI:** import, view, define frame and grids, apply, inspect, pick sets, save, see stats.
  It sits on top of the core library, which never depends on it.
- **Platforms:** Linux, Windows 11 and macOS; Python >= 3.11 (see §8).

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
|  (CAD,      (TriSurface,  (axes)      (spacing,   (sparse      (masks,    |
|   STL,OBJ,   PolyRegion,               break-      ray-         pinch     |
|   3MF,       implicit)                 points)     interval)    fill)     |
|   f(x,y))                                                       |         |
|  sets/ (selectors -> NamedSet) ---------------------------------+         |
|  export/cgns_*.py (h5py)   stats.py   config.py (YAML)   pipeline.py, cli.py |
+---------------------------------------------------------------------------+
```

Rules:

- The dependency direction is one-way: `voxelmesh_web` -> `voxelmesh`. The core stays usable from
  scripts, the CLI and tests, with no web stack installed.
- Kernels (`voxelize/`, `mesh/topology.py`, `mesh/pinch.py`) take and return plain NumPy arrays
  (no Python objects in hot loops), so each can be swapped for a C++ (nanobind/pybind11)
  implementation later behind the same signature.
- One config object (`MeshJob`) fully describes a run: input, units, frame, spacing,
  breakpoints, threshold, cleanup, named-set rules and export layout. The UI edits a `MeshJob`;
  the CLI loads one from YAML. Reproducible by construction.

### Package layout

```
src/voxelmesh/
  api.py               # stable facade used by the CLI and the web UI
  cli.py, __main__.py  # `voxelmesh run job.yaml -o out.cgns`
  config.py            # dataclasses: MeshJob and its parts; YAML load/validate/dump
  pipeline.py          # run(job) -> MeshResult
  frame.py             # Frame: orthonormal axes; to_local / to_global
  expr.py              # safe expression parser (AST whitelist; never eval()), for h(s) and f(x, y)
  units.py, limits.py, stats.py, examples.py
  compiled.py          # chooses the Numba kernels (_kernels.py) or the NumPy reference
  geometry/            # model (TriSurface), region (PolyRegion), implicit, section (plane cuts),
                       # features (auto-snap), validate, shapes
  io/                  # load (by suffix), cad (gmsh/OpenCASCADE), stl, obj, threemf, project
  grid/                # breakpoints, spacing, refinement, grid, suggest
  voxelize/            # rays, fraction (3D), fraction2d, winding, materials, thickness, distance
  mesh/                # voxel_mesh, pinch, topology, thin
  sets/                # named_set, selectors
  export/              # cgns_write, cgns_nodes, cgns_read, fields (.h5 / .npz)
src/voxelmesh_web/
  app.py, __main__.py  # trame server: `python -m voxelmesh_web`
  controller.py        # UI actions, without widgets
  state.py             # UI state <-> MeshJob mapping
  views/               # start page, shell (toolbar, view, status bar), panels (tree and forms)
  render.py, merge.py, plots.py, mathml.py     # what is drawn
  picking.py, snapping.py, gridlines.py, forms.py  # picking, grid planes, rule and zone forms
  estimate.py, snippets.py                     # cost before meshing, reading examples
  jobs.py, transfer.py, workspace.py, project.py   # worker process, HTTP files, folders
  static/              # upload and copy scripts, example pictures
deploy/                # container image and server setup (HOSTING.md)
```

## 3. Core algorithms

### 3.1 Geometry import (everything becomes a tagged tessellation or polygon region)

| Format | Reader | Notes |
|---|---|---|
| STEP, IGES, BREP | `gmsh` (OpenCASCADE kernel, in env) | Import, heal, surface-mesh with a chord-tolerance; keep the CAD face id per triangle (`face_tag`) to drive automatic patches. Set `Geometry.OCCTargetUnit = "M"`. Also read the exact CAD volume (area in 2D) for error reporting. |
| STL (ascii/binary) | native NumPy reader (or `meshio`) | No units in file: `units` from config (default `mm`). Merge duplicate vertices. |
| OBJ | `meshio` / native | Groups (`g`/`o`) become `face_tag`. |
| 3MF | stdlib `zipfile` + `xml.etree` | Multiple objects, build-item transforms, the `unit` attribute. No new dependency. |

Everything is converted to metres at import. `geometry/validate.py` checks for closed, consistently
oriented, non-degenerate surfaces and reports problems. Parity ray-casting assumes a watertight
surface. For leaky meshes a generalized winding-number fallback (slower, robust to small holes) is
planned for M9.

**2D models** are planar regions bounded by closed loops (`PolyRegion`, with an edge tag per
boundary segment):

1. **Planar CAD face (default).** A STEP/IGES/BREP file holding a planar face, or one face picked by
   id from a 3D CAD model. The face boundary is discretized with a chord tolerance, and its CAD
   edge ids become edge tags.
2. **Implicit region `f(x, y) <= 0`** inside a user-given window `[xmin, xmax] x [ymin, ymax]`
   (in the 2D frame, metres).
   - `f` is parsed by `expr.py` with variables `x, y`.
   - The contour `f = 0` is found by marching squares on a sampling grid finer than the voxel
     grid, and its points are refined by bisection.
   - The result is a `PolyRegion` that runs through the same 2D pipeline.
   - Example: `x**2/0.04 + y**2/0.01 - 1` is an ellipse.
3. Secondary: a planar triangulated surface (boundary loops extracted), or a 3D model sliced by a
   plane.

### 3.2 Reference frame (orientation only)

The frame only says which directions the voxel axes run in. It does not change how voxels are
computed. The job holds the two vectors below; the web page derives them from a reference plane or
line (§5).

- **3D:** reference surface given by its normal `n` and one in-surface vector `d`:
  `e3 = n / |n|`, `e1 = normalize(d - (d.e3) e3)`, `e2 = e3 x e1` (right-handed).
  - Presets XY/YZ/ZX are the starting planes of the web page.
- **2D:** reference line direction `d` in the face plane: `e1 = d`, and `e2` = the in-plane normal
  (right-handed with the plane normal).
- Grid bounds are the min/max of the geometry projected to `(e1, e2[, e3])`. They are always grid
  breakpoints (§3.3). Everything downstream works in local coordinates, and nodes are mapped back
  to global coordinates for export.

### 3.3 Cell size and grid spacing

This follows the spacing controls of practical structured/voxel meshers (Pointwise, ICEM, gmsh
size fields). It does not use a raw node-mapping function.

**1. Global target size `h`.** Applies to all axes unless an axis overrides it. If nothing is
given, `h` comes from `n` cells along the longest axis, so cells are (near) square or cubic.

**2. Partition breakpoints: the mesh coincides with them.** On each axis, the breakpoints are
forced node coordinates:

- The geometry's min/max extents (always).
- User partition lines (2D) or planes (3D), each perpendicular to one frame axis, given by axis
  and coordinate, or picked in the UI.
- `auto_snap: true` also adds planar CAD faces and straight CAD edges perpendicular to an axis
  (`geometry/features.py`). Steps, shoulders and flanges then line up exactly with cell faces.
- Breakpoints closer than `h_min_gap` are merged, with a warning.
- Limitation: a non-aligned or curved surface cannot coincide with a rectilinear grid. It is
  always resolved as a staircase, refined by spacing controls if needed.

Breakpoints split an axis into segments. Each segment is fitted exactly: `n = ceil(L / h)`, and the
actual size satisfies `h_actual <= h`. The grid therefore matches the bounds and every breakpoint
exactly, and the box is never padded.

**3. Per-segment distribution** (default `uniform`):

| Type | Parameters | Meaning |
|---|---|---|
| `uniform` | `h` or `n` | equal cells |
| `end_spacing` | `start`, `end` (first/last cell size, m); optional `growth_max` (default 1.2), `h_max` | Vinokur/tanh two-sided stretching; `n` chosen as the smallest count satisfying `growth_max` and `h_max` |
| `size_function` | `h(s)` relative shape, plus `n` or a reference size `h_ref` | `s in [0, 1]` is normalized within the segment; node positions equidistribute `1/h(s)`, so each cell's size follows `h(s)`; e.g. `"1 + 4*(s - 0.5)**2"` is fine in the middle and coarse at the ends |

- Expressions are parsed with `ast` and a whitelist (`+ - * / **`, numbers, the variables `s` /
  `x` / `y`, `pi`, `e`, and `sin cos tan exp log sqrt tanh sinh cosh abs min max`). No `eval`.
  This matters because the web UI accepts these strings.
- `h(s)` is checked to be finite and `> 0` on `[0, 1]`.
- A segment applies either by position (the k-th entry to the k-th piece between breakpoints) or,
  with `between: [from, to]` in local coordinates, to a region. Region ends become breakpoints.
  The distribution is designed over the whole region (`s`, `start`, `end`, `n` refer to it) and
  shared between the pieces that other breakpoints cut it into, so adding a breakpoint does not move
  spacing elsewhere. The web UI uses regions; the two kinds cannot be mixed on one axis.
- Neighbouring segments are blended. When the sizes on either side of a breakpoint differ by more
  than `growth_max`, the adjacent segment's end spacing is adjusted, with a warning in strict mode.

**4. Refinement zones (optional).** `h_min` applies within distance `d_min` of an entity (box,
plane, CAD face) and blends linearly to the global `h` at `d_max` (the gmsh "Distance +
Threshold" style). Because the grid is rectilinear, each zone is projected onto the axes. It then
becomes per-axis `end_spacing` segments, adding its own breakpoints at the zone edges.

**5. Inheritance:** an axis without its own settings uses the global `h`, its own breakpoints, and
uniform segments. This keeps "all directions the same unless stated".

**6. Exact spacing (`spacing: exact`, M11).** Every cell of an axis has exactly the requested size;
the grid starts at the low bound and reaches past the high one to whole cells (`multiple_of` rounds
the counts up). Breakpoints, segments and refinement are refused, and `auto_snap` is ignored.
`grid/suggest.py` offers the largest size up to the requested one that divides every distance
from the start to a flat face, so that all flat faces fall on grid lines.

### 3.4 Inside fraction: sparse ray-interval integration (native 3D)

For each cell we need `phi = |cell ∩ solid| / |cell|`. Only cells the surface cuts need real work.
Every other cell is fully inside or fully outside. The method is 3D; 2D is the same with
segments instead of triangles.

1. **Cut-cell detection.**
   - Bin each triangle into the cells its bounding box covers.
   - Confirm each candidate with an exact triangle-box overlap test (separating axis theorem).
   - The result is a sparse set of cut cells, roughly O(surface area / h^2).
2. **Uncut cells: one ray per column.**
   - For each `(j, k)` cell column, cast one ray along `e1` through the column centre.
   - Intersect it with the triangles binned to that column. Sort and pair the crossings into
     inside intervals (parity).
   - Each uncut cell in the column gets `phi = 1` if its centre lies in an inside interval, else 0.
3. **Cut cells only: k x k sub-rays.**
   - Cast `k x k` sub-rays (midpoint rule, `k = samples_per_axis`, default 4) through the cell's
     `(e2, e3)` cross-section.
   - The inside length along each ray is clipped to the cell's `e1` extent, which is exact along
     `e1`.
   - `phi` = the mean of (inside length / cell length) over the sub-rays. The error is O(1/k^2).
4. **2D:**
   - Uncut cells use the same column rays against the boundary segments.
   - Cut cells use exact rectangle-polygon clipping, which is exact because a rectangle is
     convex.

Properties:

- **Cost:** about `columns x crossings + cut cells x k^2`. Interior and exterior cells cost nothing
  beyond the column ray.
- **Scaling:** work is independent per column and per cut cell, so it chunks (memory) and
  parallelizes (later in C++/OpenMP).
- **Robustness:** rays are offset by a tiny deterministic jitter (seeded) so they never pass
  exactly through vertices or edges. Coincident crossings are deduplicated.

**Validation:**

- Analytic fractions: sphere, cylinder, torus, and a box rotated against the frame.
- Volume convergence as `h -> 0` and `k -> inf`.
- Frame invariance: the same total volume for any frame orientation, within tolerance.
- The sparse method matches a dense reference (k x k rays in every cell) on small grids.

### 3.5 Classification, pinch fill and mesh assembly

- **Keep rule:** `keep = phi >= threshold` (default `threshold = 0.5`, set in the config). A cell
  exactly half inside is kept.
- **Pinch cells (edge- or vertex-only contacts).**
  - Example: kept cells A at `(i, j, k)` and B at `(i+1, j+1, k)`, while both cells that would
    join them by a face, `(i+1, j, k)` and `(i, j+1, k)`, are removed. A and B then share only one
    edge. The diagonal case `(i+1, j+1, k+1)` shares only a corner.
  - Why it matters: the solid is "pinched" there. In a structural FD model that is a zero-area
    joint that can still carry load, giving a non-physical stiffness or singularity.
  - **Default `pinch: fill`:** add back the missing face-neighbour with the highest `phi`, so A and
    B share a face.
  - Iterate until no pinches remain. This terminates, because cells are only added.
  - Added cells are flagged (`PinchFilled` field) and counted in the stats.
  - Alternatives: `remove` (drop the weaker cell) or `report` (only list locations).
- **Islands:** remove components smaller than `min_component_cells` (default 0 = keep all).
  Connectivity is face-based.
- **`VoxelMesh`** holds the full grid box with:
  - `CellMask` (1 kept / 0 void), `VolumeFraction`, `PinchFilled`;
  - `NodeMask` (node belongs to at least one kept cell);
  - optional `ghost_layers` of void cells around the box (default 0, the solver adds its own; §3.7).

  The unstructured view (compact nodes, `HEXA_8` (C, 8) / `QUAD_4` (C, 4) in CGNS ordering) is
  derived from these on demand.
- **Boundary extraction:** each kept-cell face whose neighbour is void (or outside the grid) is a
  boundary face. Each boundary face stores:
  - its `(i, j, k)` and axis direction (I/J/K face);
  - its outward normal (one of ±e1, ±e2, ±e3);
  - the nearest CAD face tag.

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

Edge sets are boundary edges shared by two selected face sets, or lying in a region. Node sets
can be derived from any face or edge set, or picked directly. One option auto-creates one patch
per CAD face (named from STEP face names when present), and an `unassigned` patch collects the
remaining boundary faces so every boundary face has a BC. Partition breakpoints (§3.3) make
patches on axis-aligned CAD faces exact.

### 3.7 CGNS export: structured layout for the FD solver

The target solver is a finite-difference structural code. Its central-cell stencil uses
neighbouring cells: the full 3 x 3 ring in 2D (8 neighbours) and the full 3 x 3 x 3 block in 3D
(26 neighbours). On a voxel grid the best layout is a **structured zone over the full grid box**:

- Neighbour lookup is pure index arithmetic for any stencil size, with no connectivity search.
- The solver reads plain arrays.
- ParaView opens it directly: its CGNS reader loads the zone, and applying Threshold on
  `CellMask >= 1` shows only the kept cells.

The file is written directly with `h5py` using the CGNS/HDF5 node layout (`label`, `name`, `type`,
`flags` attributes, and a ` data` dataset). That adds no dependency; `pyCGNS` is not needed.

```
CGNSLibraryVersion (4.x)
Base (CellDim = 3|2, PhysDim = 3)
  DataClass = Dimensional, DimensionalUnits (Kilogram, Meter, Second, Kelvin, Degree)
  Family_t per named set
  Zone "voxels" (Structured; size = [[ni, nj, nk], [ni-1, nj-1, nk-1], [0, 0, 0]])
    GridCoordinates: CoordinateX/Y/Z (ni x nj x nk, float64, global frame)
    FlowSolution "CellData" (GridLocation = CellCenter):
      CellMask (int32), VolumeFraction (float64), PinchFilled (int32)
    FlowSolution "NodeData" (GridLocation = Vertex): NodeMask (int32)
    UserDefinedData "Grid": AxisE1/E2/E3 (frame vectors), NodesE1/E2/E3 (per-axis local node
      coordinates), GhostLayers
    ZoneBC
      BC "<face patch>": PointList of face indices, GridLocation = IFaceCenter | JFaceCenter |
                         KFaceCenter (one BC per direction when a patch spans several), FamilyName
      BC "<node set>":   PointList of (i, j, k), GridLocation = Vertex, FamilyName
    ZoneSubRegion_t "<edge set>": edge index lists (3D line sets)
Base "FaceSets" (CellDim = 2|1), "EdgeSets", "NodeSets" (CellDim = 1): for viewers, §10
```

- **Ghost layers:** the solver adds its own single ghost layer for boundary cells (enough for the
  3 x 3 x 3 stencil), so the mesher writes none by default (`ghost_layers: 0`). Setting
  `ghost_layers: n` pads the box with `n` layers of void cells instead. The count is always recorded
  in `UserDefinedData` so the solver can tell the two cases apart.
- **Index base:** CGNS indices are 1-based. The conversion happens only inside the writer and
  reader.
- **`export.layout`:**
  - `structured` (default);
  - `unstructured` (`HEXA_8` / `QUAD_4` zone with explicit `ElementConnectivity`, boundary
    elements and `ZoneBC` by element range, for tools that need an element list);
  - `both` (two zones in one file).
- **Validation:**
  - Round-trip through our reader.
  - `pyvista.CGNSReader` (the same VTK reader ParaView uses) loads it, and its mask threshold
    gives the expected cell count.
  - `cgnscheck` (from the conda-forge `cgns` package) reports no errors. These tests carry the
    `cgns` marker and skip when the tool is absent.

### 3.8 Statistics (`stats.py`)

Reported in the CLI, the UI and the project file:

- Counts: kept cells, active nodes, and boundary faces (also per patch), plus the number of
  pinch-filled cells.
- Grid size per axis, and active vs. total cells.
- Volume (area in 2D): kept volume vs. geometry volume (exact CAD volume or mesh volume) and the
  error in %.
- Cell size min/max per axis, maximum aspect ratio, and maximum neighbour size ratio (grading).
- Topology: connected components (face-based).

### 3.9 Materials (M12)

A model with several bodies gives every kept cell a material number, from 1 (`MaterialID`, 0 in
void cells).

- **Bodies:** each solid of a CAD file and each 3MF build item is a closed surface of its own.
  A shared CAD face is meshed once, so the faces of each solid are re-wound by their shared edges.
  Many STEP files hold one copy of a touching face per solid; both ways work. In 2D the bodies are
  the plane cuts of the solids, or the faces of a flat CAD file.
- **3D:** the rays of §3.4 are cast through every solid. Each stretch of a ray goes to the smallest
  solid that contains it (of equal ones, the first listed), so that an inclusion drawn inside a
  body stays and an overlap is never counted twice. A warning names the overlapping solids; the
  statistics list them as `overlapped_solids`, and the web page shows it on the Results step.
- **2D:** exact areas per region; the claim is made cell by cell, smallest region first. It is
  exact unless the boundaries of two overlapping regions cross the same cell.
- **Cell material:** the one that fills most of the cell. The keep rule uses the union. Cells added
  by the pinch fill outside all bodies take a neighbour's material.
- **Settings:** `materials` groups solids by number (from 1) or name; every solid left out is a
  material of its own. A model with one solid is meshed as before and has no materials.
- **Results:** cells, volume and volume error per material, the number of faces between materials
  (`interface_faces` in the API lists them), and the set selectors `material` (cells' nodes, or
  their boundary faces and edges) and `interface` (nodes where materials meet).

### 3.10 Solver output (M13)

- **Compact file** (`export/fields.py`, layout in [FORMAT.md](FORMAT.md)): chosen by a `.h5` or
  `.npz` ending. It holds what a solver indexes, not the CGNS tree; `api.read_fields` reads it back.
- **Distances** (`voxelize/distance.py`): rays through the cell centres along every axis give, per
  cell and side, the distance to the surface, its normal and CAD id, and whether the centre is
  inside. An optional signed band comes from point-to-triangle distances.
- **Accuracy:** the distances refer to the tessellated surface. Flat 2D faces may be cut up to
  4096 segments per circle, solids and slices up to 512.

## 4. Configuration file (YAML)

```yaml
input:
  path: data/samples/bracket.step
  units: mm                 # used for STL/OBJ (no units in file); CAD/3MF carry their own
  dimension: 3              # 2 or 3
  # 2D alternatives:
  # cad_face: 7             # pick one planar face from a CAD file (default 2D source)
  # implicit: { f: "x**2/0.04 + y**2/0.01 - 1", window: [-0.25, 0.25, -0.15, 0.15] }
  #   f and window are in implicit.units (default m); the web UI writes units: mm
frame:
  type: surface             # surface (3D) | line (2D)
  normal: [0, 0, 1]         # e3
  direction: [1, 0, 0]      # in-surface vector -> e1
grid:
  h: 0.5e-3                 # global target size (m), all axes unless overridden
  spacing: fitted           # or exact: equal cells, the box reaching past the model
  multiple_of: 8            # exact spacing only: round the cell counts up
  auto_snap: true           # add axis-perpendicular planar CAD faces as breakpoints
  breakpoints:
    e3: [0.002, 0.010]      # local coordinates (m) the mesh must coincide with
  axes:
    e3:
      segments:             # one entry per segment between breakpoints; omitted = uniform
        - { type: end_spacing, start: 0.1e-3, end: 0.5e-3, growth_max: 1.2 }
        - { type: uniform }
        - { type: size_function, h: "1 + 4*(s - 0.5)**2", h_ref: 0.5e-3 }
    e1:
      segments:             # or by region, independent of the breakpoints
        - { between: [0.030, 0.060], h: 1e-3 }
  refinement:
    - { near: { cad_faces: [12] }, h_min: 0.1e-3, d_min: 0.5e-3, d_max: 3e-3 }
voxelize:
  threshold: 0.5            # keep cell when inside fraction >= threshold
  samples_per_axis: 4
  pinch: fill               # fill | remove | report
  min_component_cells: 0
materials:                  # only for a model with several solids
  - { name: steel, solids: [1, 3] }     # solid numbers or names
sets:
  - { name: joint,  kind: node, select: { interface: [steel, solid_2] } }
  - { name: bottom, kind: face, select: { normal: [0, 0, -1], angle_deg: 10 } }
  - { name: load,   kind: face, select: { cad_faces: [12, 13] } }
  - { name: probe,  kind: node, select: { sphere: { center: [0.01, 0, 0], radius: 2e-3 } } }
output:
  cgns: results/bracket.cgns   # ending in .h5 or .npz: the compact file of FORMAT.md
  layout: structured        # structured | unstructured | both
  ghost_layers: 0          # the solver adds its own ghost layer; set >0 to pad in the file
  compression: none        # or gzip: far smaller files that VTK opens more slowly
  distances: false         # compact file only: distances to the true surface
  distance_band: 0         # cells of signed distance on each side; more than 0 implies distances
```

## 5. Web UI (`voxelmesh_web`)

**Stack:** `trame` + `trame-vtk` + `trame-vuetify` + `pyvista` (all already in `env_api`). It is
pure Python, the server renders with VTK, and picking and widgets are built in. The UI holds a
`MeshJob` and calls `voxelmesh.api`. A REST/JS front end could replace it later without touching
the core.

A start page offers a model file, a 2D formula, a project or a pictured example. With a model open,
a tree on the left leads through the steps and the 3D view is on the right. The view shows the
model in the steps before meshing, and the mesh from "Meshing" on.

1. **Geometry:** upload or replace the model; CAD chord tolerance; a watertightness check; a 2D
   plane cut of a solid or a face of a flat CAD file; or a formula shape or `f(x, y)` in a drawing
   area, previewed as typeset maths. Files without units (STL, OBJ, BREP) are read as millimetres
   and the Scale button on the view rescales the model per axis;
   choosing the unit itself is only possible in a job file.
2. **Materials** (several solids only): name each body; equal names make one material.
3. **Reference plane:** the model never turns. In 3D, start from the xy, yz or xz plane, tilt it
   about one of its axes, then turn the dotted meshing direction within it from axis 1 or 2. In 2D,
   turn a reference line from the x or y axis. A colour key names what is drawn, the reference can
   be hidden, and "Default" resets it. (This replaced picking a face or edge for the direction.)
4. **Grid:** cells "fitted to the model" or "exactly equal" with a suggested size; size or count;
   auto-snap; a plot of cell sizes; fixed planes and lines, typed or picked on the model.
   **Segments** give a region uniform, graded or `h(s)` spacing; **Refinement** zones are a plane,
   a box or CAD faces.
5. **Meshing:** keep threshold, pinch mode and rays per cell; the cells, memory, time and file
   sizes to expect, and a warning for thin walls; progress and Cancel.
6. **Results:** statistics; colour by material or inside fraction; highlight gap-filled cells and
   thin walls. The view has a clip plane, representations and a geometry overlay.
7. **Sets:** pick in the view (click or rubber band) or create from a rule; one patch per CAD
   face; rename, delete, colour and count.
8. **Export:** CGNS (layout, ghost layers, compression), `.h5` or `.npz` (with distances), each
   with a reading example to copy; the project settings; saving to disk when not hosted.

**Hosted mode** (`VOXELMESH_HOSTED=1`): no typed server paths; uploads and downloads go over HTTP;
meshing and CAD import run in a worker process with a time limit.

## 6. Milestones

Each milestone ends with the full gate green on all three OSes (CI) and tests for its new
behaviour.

| # | Deliverable | Key tests |
|---|---|---|
| M0 | Repo setup: AGENTS.md, README, .gitignore, pyproject, package skeleton (done) | gate runs |
| M0b | Python 3.11 + cross-OS setup (§8), `.gitattributes`, CI workflow, `cgns` in `env_api` | gate on 3.11/3.13 x 3 OSes; `cgnscheck` runs |
| M1 | `config`, `units`, `frame`, safe `expr`, `grid/` (breakpoints, spacing, refinement) | frame orthonormality; breakpoints hit exactly; `h_actual <= h`; Vinokur end spacings and growth cap; size-function equidistribution; whitelist rejects `__import__` |
| M2 | STL/OBJ/3MF readers, `TriSurface`, validation | round-trip on generated cube/sphere; 3MF transforms and units |
| M3 | Sparse ray-interval voxelization, `VoxelMesh`, `>=` keep rule, pinch fill, boundary extraction, stats | analytic box/sphere fractions; sparse == dense reference; convergence; frame invariance; half-inside cell kept; checkerboard pinches filled and none remain |
| M4 | Structured CGNS writer + reader (unstructured layout optional), optional ghost layers; CLI `voxelmesh run` | round-trip equality; `pyvista.CGNSReader` loads it and the mask threshold gives the kept count; `cgnscheck` clean; 1-based indices |
| M5 | Named sets: selectors, rules, project file; structured BCs in CGNS | each selector on a box; every boundary face covered; rule re-evaluation after remesh |
| M6 | 2D pipeline: CAD face, implicit `f(x, y)`, `PolyRegion`, exact clipping, 2D CGNS | analytic disc/ellipse/annulus area; implicit contour accuracy; 2D BCs |
| M7 | CAD import (STEP/IGES via gmsh/OCC) with face tags, auto-snap features, auto patches | tiny generated STEP (box, stepped block, cylinder): volume vs. OCC mass, steps coincide with breakpoints |
| M8 | Web UI (trame) on top of `api` | headless smoke test of state -> job mapping, no browser |
| M9 | Performance: chunking, cell budget, profiling, winding-number fallback; C++ kernel interface spec | `benchmarks/` baseline numbers recorded |
| M10 | Small files, low memory, input limits, working CI ([ROADMAP.md](ROADMAP.md)) | writer memory; file read by `cgnscheck` and `pyvista.CGNSReader` |
| M11 | Exactly equal cells, suggested size, thin-wall check | cell sizes equal the request |
| M12 | Material number per cell; overlapping solids fixed | exact volume per material |
| M13 | Compact solver file, distances to the true surface, heat problem | second-order error on curved walls |
| M14 | Compiled kernels, grids up to 512^3 | compiled == NumPy reference |
| M15 | Hosted app for invited people | separate state and files per visitor |
| M16 | Start page, forms instead of YAML, a guide | a mesh made without typing YAML |

## 7. Performance and the C++ path

- Memory: a 512^3 grid has 1.34e8 cells and meshes in about 1.6 GB. The fraction buffer is
  float32, masks take a byte per cell, coordinates stay float64 per axis, and columns are processed
  in slabs. The cell limit is 1.4e8 (`limits.MAX_CELLS`).
- Profile first (`cProfile`, `line_profiler`), and record results in `benchmarks/`.
- Hot kernels are compiled with Numba (M14): ray crossings and column sums, pinch detection,
  thin walls, boundary faces and the distance band. The NumPy versions stay as the reference and
  run when Numba is missing ([KERNELS.md](KERNELS.md)). C++ or CUDA can replace a kernel later
  without changing its signature.
- The web view joins flat faces above 1e6 faces.

## 8. Platforms and Python

- **Supported:** Linux, Windows 11 and macOS; Python >= 3.11.
- **Python syntax:** target 3.11.
  - Avoid 3.12-only features: PEP 695 `type` aliases and generic class syntax, PEP 701 nested
    f-string quotes, `typing.override`, `itertools.batched`.
  - Settings: ruff `target-version = "py311"`, mypy `python_version = "3.11"`, and
    `requires-python = ">=3.11"`.
- **Portable code rules:**
  - Use `pathlib` everywhere, with no shell calls and no hard-coded path separators.
  - Open text files with `encoding="utf-8"`, and STL/3MF in binary mode.
  - Create temp files with `tempfile` or pytest's `tmp_path`.
  - Call `gmsh.initialize(interruptible=False)`, because the web UI meshes in a worker thread
    where gmsh's signal handler would fail.
- **Line endings:** `.gitattributes` with `* text=auto eol=lf`, and `*.stl *.3mf *.cgns *.h5`
  marked binary.
- **CI** (`.github/workflows/ci.yml`):
  - Matrix: {ubuntu-latest, windows-latest, macos-latest} x {3.11, 3.13}.
  - conda-forge via `conda-incubator/setup-miniconda` (miniforge), so gmsh, h5py and cgns come
    from the same channel on every OS.
  - Runs the full gate. The `cad` / `web` / `cgns` markers skip cleanly when a package is missing.
- **Local development:** in `env_api` (Python 3.12, miniforge3). CI covers 3.11. The conda-forge
  `cgns` package (4.5.x, provides `cgnscheck`) is added to `env_api`:
  1. `conda install -n env_api -c conda-forge cgns --dry-run`. Abort if it would change h5py,
     hdf5, vtk, gmsh or python.
  2. Install it.
  3. Verify that `cgnscheck` runs.
- **Repo files to update in M0b:**
  - `pyproject.toml`: Python 3.11 and OS classifiers.
  - `AGENTS.md`: Python >= 3.11, the no-3.12-syntax rule, keep rule `>=`, portability rules, the
    structured CGNS convention, and `cgns` in the dependency list.
  - `README.md`: Python 3.11+, supported OSes, `cgns` in the fresh-environment command.
  - New files: `.gitattributes`, `.github/workflows/ci.yml`.

## 9. Decisions (resolved 2026-12-19)

| Topic | Decision |
|---|---|
| 2D model | Planar CAD face by default; also implicit `f(x, y) <= 0` within a window (§3.1) |
| Frame | Reference surface = normal + one in-surface vector (3D); line direction (2D). Orientation only (§3.2) |
| 3D voxelization | Native 3D sparse ray-interval method (§3.4) |
| Keep rule | `phi >= threshold`, default 0.5; exactly half inside is kept (§3.5) |
| Cell size | Global `h`, partition breakpoints the mesh coincides with, per-segment uniform / end spacing / relative size function `h(s)`, refinement zones (§3.3) |
| Solver / CGNS | FD structural solver with a full-neighbourhood stencil (8 neighbours in 2D, 26 in 3D). Structured zone + masks + IJK as the default layout, viewable in ParaView; unstructured layout optional (§3.7) |
| Ghost layers | One ghost layer for boundary cells, added by the solver. Mesher default `ghost_layers: 0`, optional padding (§3.7) |
| Pinch cells | Fill to connect, iterated; `remove` / `report` available (§3.5) |
| Validation tool | Add conda-forge `cgns` (`cgnscheck`) to `env_api` (§8) |
| Platforms | Linux, Windows 11, macOS; Python >= 3.11 (§8) |

No open items.

## 10. Implementation notes (2026-12-19)

Where the code differs from the text above:

| Section | As built | Reason |
|---|---|---|
| §2 | `voxelize/overlap.py` does not exist; `geometry/region.py`, `voxelize/fraction2d.py`, `voxelize/winding.py`, `export/cgns_nodes.py`, `io/load.py` were added | See below |
| §3.3 | Refinement zones define a size field that uniform segments equidistribute, instead of splitting axes into extra `end_spacing` segments | Same distance/threshold behaviour, fewer breakpoints |
| §3.3 | Vinokur end slopes are iterated until the first and last cell sizes match the request | The plain formula only prescribes slopes |
| §3.4 | No cut-cell detection: every column casts `k x k` rays | Same fractions; a column that crosses the surface needs those rays anyway |
| §3.4 | Ties are resolved by symbolic perturbation, not random jitter; `voxelize.seed` was dropped | Deterministic and watertight |
| §3.4 | 2D fractions are exact in every cell through Green's theorem, without clipping | Simpler |
| §3.5 | A cell is kept when `phi >= threshold - 1e-6` | Round-off must not drop an exactly half-inside cell |
| §3.6 | Set names are limited to 26 bytes | CGNS names hold 32 and split patches add a suffix |
| §3.7 | Edge sets are `ZoneSubRegion_t` node pairs (`GridLocation = Vertex`) | A structured zone has no edge indices |
| §3.7 | The structured layout repeats each named set as a small unstructured zone in the base `FaceSets`, `EdgeSets` or `NodeSets`; a node is a segment of zero length | VTK and ParaView skip `PointList` boundary conditions of a structured zone, and `PointList` is what the solver reads |
| §3.1 | Leaky 3D surfaces raise by default; `voxelize.leaky: winding` opts into the fallback | Never mesh a damaged model silently |
| §5 | Segment, refinement and set rule editors are add/remove forms with fields, no YAML | M16 |

Open items:

- `cgnscheck` (conda-forge `cgns` 4.5.1, installed in `env_api`) reports no errors for the 2D
  and 3D, structured and unstructured layouts with named sets and ghost layers. It does warn about:
  face patches inside the box ("not boundary elements", expected for a masked structured grid);
  custom field names; missing dimensional exponents; no family name on the zone; and a zero Z
  range in 2D.
- CI has not passed on macOS. In the run of 2026-12-24 on `feat/hosted-fd` (commit 347a8df) the
  Windows, Ubuntu and image jobs passed; the macOS jobs got no runner from GitHub, as in the runs
  before, so macOS is untested. The runs on `main` still stop in the type check.
- The hosted app has not run on a server. CI builds the image and starts it. The image job also
  has steps that start Caddy and ShinyProxy and work through
  [the checklist](HOSTING.md#check-after-installing) with `deploy/check_hosting.py`; they have not
  run yet. Sign-in through a provider and a certificate for a real domain need a server.
- Tried on Windows in hosted mode behind a stand-in proxy (2026-12-23): upload, a refused typed
  path, Cancel and an 8 million cell mesh work, and a 708 MB download raised the server's memory
  by 66 MB (ROADMAP M15). The settings in `deploy/` were also compared with the ShinyProxy
  documentation, and no error was found. Neither replaces a run on a server.
- CGNS compression (`output.compression: gzip`) is off by default. `cgnscheck`, our reader and
  VTK read the files, but VTK opens a chunked file, compressed or not, 15 to 30 times more
  slowly than a contiguous one.
