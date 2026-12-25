# Voxel Meshes

Generate voxel meshes of arbitrary 2D and 3D geometry, with named boundary patches and CGNS export.

> **Status:** milestones M0 to M9 of [docs/PLAN.md](docs/PLAN.md) and M10 to M16 of
> [docs/ROADMAP.md](docs/ROADMAP.md) are implemented. The local gate (ruff, mypy `--strict`,
> pytest) is green, and CI passes on Linux, Windows and macOS with Python 3.11 and 3.13. Still
> open: the hosted app has run in CI but not on a server of its own. That, and the deviations from
> the plan, are listed in [PLAN.md §10](docs/PLAN.md#10-implementation-notes-2026-12-19).

## Features

- **Inputs:** CAD (STEP, IGES, BREP via gmsh/OpenCASCADE) and tessellated models (STL, OBJ, 3MF).
- **2D and 3D:** QUAD_4 voxels aligned to a reference line (2D), or HEXA_8 voxels aligned to a
  reference plane (3D). The grid bounds are the model's extent in that frame.
- **Grid spacing:** global cell size, partition planes the mesh coincides with (optionally snapped
  to flat CAD faces), uniform / end-spacing (Vinokur) / size-function distributions for chosen regions and
  refinement zones. By default, equal cell size in all directions. For finite differences,
  `grid.spacing: exact` gives every cell exactly the requested size (the box reaches past the model
  to whole cells, optionally in multiples such as 8 for multigrid), with a suggested size that puts
  flat faces on grid lines. Cells in walls under 3 cells thick are counted and can be highlighted.
- **2D sources:** a planar CAD face, a flat triangulated surface, a plane slice of a body, or an
  implicit region `f(x, y) <= 0`.
- **Materials:** every cell of a model with several CAD solids, 3MF parts or flat faces carries a
  material number (`MaterialID`). Solids can be grouped and named; where they overlap, the smaller
  one keeps the space. Volumes are reported per material, and `material` and `interface` rules
  select the sets.
- **Cell selection:** a voxel is kept when its inside volume (area) fraction is `>=` a threshold
  (default 0.5, configurable), so an exactly half-inside cell is kept. Fractions come from a sparse
  ray-interval method in 3D and exact integration in 2D.
- **Cleanup:** cells that touch only at an edge or corner (pinches) are filled in to connect
  (`pinch: fill`, or `remove` / `report`); small islands can be dropped (`min_component_cells`).
  Leaky 3D surfaces raise an error unless `voxelize.leaky: winding` selects the winding-number
  fallback.
- **Named sets:** face, edge and node sets, chosen by rules (normal, region, CAD face, frame side)
  or picked interactively. They are saved as named boundary patches.
- **Export:** CGNS (HDF5), written directly with h5py. The default is a structured zone over the
  full grid box with `CellMask`, `VolumeFraction`, `PinchFilled` and `NodeMask` fields, for a
  finite-difference solver and ParaView. `output.layout` can also be `unstructured` (HEXA_8 /
  QUAD_4) or `both`. Named sets become `ZoneBC` / family patches; `output.ghost_layers` optionally
  pads the box with void cells (default 0).
- **Solver files:** end the output in `.h5` or `.npz` for a compact file of plain arrays (nodes,
  masks, materials, sets and face tables), optionally with the distances from the cell centres to
  the true surface for second-order boundary conditions. See [docs/FORMAT.md](docs/FORMAT.md).
- **Size and speed:** grids of up to 140 million cells (512^3). The hot loops are compiled with
  Numba, which takes some seconds the first time on a machine; `VOXELMESH_NUMBA=0` turns it off.
- **Statistics:** cells, nodes, boundary faces per patch, pinch-filled cells, components, volume
  error, and cell size, aspect and grading.
- **Web UI:** a start page with pictured examples; import and view models, name materials, set
  the frame and grid profiles, see the cost and thin walls before meshing, inspect the voxel mesh
  (fraction colouring, clip plane), make sets by picking or by rule, download CGNS, `.h5` or
  `.npz` with an example of reading it, and save or reopen projects. Built with trame + VTK on
  top of the core library.

A step-by-step introduction to the web page, ending in a heat problem solved on a downloaded
mesh, is in [docs/GUIDE.md](docs/GUIDE.md).

## Hosting

The web UI can run on a server for invited people: each signed-in person gets a container of
their own, with their own files and memory limit. Meshing runs in a separate process, so it can
be cancelled. See [docs/HOSTING.md](docs/HOSTING.md).

## Architecture

```
src/voxelmesh/       core library: io, geometry, frame, grid, voxelize, mesh, sets, export (no UI)
src/voxelmesh_web/   trame web UI; depends only on voxelmesh.api
tests/               pytest suite
docs/PLAN.md         design, decisions and implementation notes
docs/GUIDE.md        a first mesh, and a heat problem solved on one
docs/FORMAT.md       layout of the compact solver file, with reading examples
docs/HOSTING.md      running the web UI on a server
deploy/              container image and sign-in setup for that server
docs/KERNELS.md      kernel interfaces for the later C++ port
benchmarks/          baseline timings (RESULTS.md)
examples/            sample YAML jobs, STEP models and a finite-difference solver
```

The core never imports the UI stack, so it can be driven from scripts, a CLI or the web app.
The hot kernels are compiled with Numba and can move to C++ later behind the same NumPy-array
interfaces ([docs/KERNELS.md](docs/KERNELS.md)); the NumPy versions stay as the reference.

## Setup

Python >= 3.11 on Linux, Windows 11 and macOS. Development uses the conda environment `env_api` (miniforge3), which already
contains every dependency (numpy, scipy, h5py, gmsh, numba, meshio, PyYAML, pyvista, vtk, trame, pytest,
ruff, mypy). `cgnscheck` (conda-forge `cgns`) is optional; its test skips when absent.

```bash
conda run -n env_api python -m pytest -q
```

For a fresh environment elsewhere:

```bash
conda create -n voxel -c conda-forge python=3.12 numpy scipy h5py gmsh python-gmsh numba meshio pyyaml \
    pyvista vtk trame trame-vtk trame-vuetify pytest ruff mypy cgns
conda run -n voxel python -m pip install -e . --no-deps
```

## Usage

```bash
# Batch: mesh from a YAML job file and write CGNS
python examples/make_bracket.py
python -m voxelmesh run examples/bracket.yaml
python -m voxelmesh run examples/ellipse_2d.yaml -o results/ellipse.cgns
python -m voxelmesh run job.yaml -v    # log progress

# A compact file for a solver, and a heat problem solved from one
python -m voxelmesh run job.yaml -o results/mesh.h5
python examples/heat_conduction.py

# Windows: start the web UI and open the browser
run_app.bat

# Web UI (serves on localhost)
python -m voxelmesh_web --port 8080
```

### Projects

In the web UI, **Project > Save** keeps a model and its setup for next time. Each project is a
folder in `~/VoxelMeshProjects` (set `VOXELMESH_PROJECTS` to use another place) holding a copy of
the model, all settings, the display options and the camera. **Project > Open** restores them and
generates the mesh again if the project had one. The mesh itself is not stored: export it as CGNS.

Without `pip install -e .`, set `PYTHONPATH=src`. From Python:

```python
from voxelmesh import api

result = api.run(api.load_job("examples/ellipse_2d.yaml"))
api.export(result, "results/ellipse.cgns")
```

The job file format is described in [docs/PLAN.md §4](docs/PLAN.md#4-configuration-file-yaml).
Set rules take global coordinates; directions may also be `"+e1"`, `"-e3"` and so on. Selectors:
`side`, `normal`, `box`, `sphere`, `half_space`, `cad_faces`, `material`, `interface`, `points`,
`ids`, `from`, `between`, `union`, `intersection`, `difference`. Several keys in one rule intersect. Boundary faces in no
face set form the `unassigned` patch.

In the CGNS file, open the structured zone in ParaView and apply Threshold on `CellMask >= 1`.
For the named sets, also tick the bases `FaceSets`, `EdgeSets` and `NodeSets`: ParaView and VTK
do not read the boundary conditions of the structured zone, so each set is written there again,
as a block named after it. Nodes are segments of zero length; show them as points.

## Development

The checks (see [AGENTS.md](AGENTS.md)) must pass before every commit:

```bash
conda run -n env_api python -m ruff check src tests examples benchmarks
conda run -n env_api python -m ruff format --check src tests examples benchmarks
conda run -n env_api python -m mypy --strict src
conda run -n env_api python -m pytest -q
```

The `cad`, `web` and `cgns` test markers skip cleanly when gmsh, the web stack or `cgnscheck` is
missing. CI (`.github/workflows/ci.yml`) runs the same gate on Linux, Windows and macOS with
Python 3.11 and 3.13.

Commit messages follow `<type>(<scope>): <subject>` (see AGENTS.md).

## License

Proprietary. Copyright (c) 2026 Hui Zhang. All rights reserved; see [LICENSE](LICENSE).
