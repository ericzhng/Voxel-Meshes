# Voxel Meshes

Generate voxel meshes of arbitrary 2D and 3D geometry, with named boundary patches and CGNS export.

> **Status:** the milestones of [docs/PLAN.md](docs/PLAN.md) are implemented. CI has not been
> run yet.

## Features

- **Inputs:** CAD (STEP, IGES, BREP via gmsh/OpenCASCADE) and tessellated models (STL, OBJ, 3MF).
- **2D and 3D:** QUAD_4 voxels aligned to a reference line (2D), or HEXA_8 voxels aligned to a
  reference plane (3D). The grid bounds are the model's extent in that frame.
- **Grid spacing:** global cell size, partition planes the mesh coincides with (optionally snapped
  to flat CAD faces), per-segment uniform / end-spacing (Vinokur) / size-function distributions and
  refinement zones. By default, equal cell size in all directions.
- **2D sources:** a planar CAD face, a flat triangulated surface, a plane slice of a body, or an
  implicit region `f(x, y) <= 0`.
- **Cell selection:** a voxel is kept when its inside volume (area) fraction exceeds a threshold
  (default 0.5, configurable).
- **Named sets:** face, edge and node sets, chosen by rules (normal, region, CAD face, frame side)
  or picked interactively. They are saved as named boundary patches.
- **Export:** CGNS (HDF5) with mesh, boundary patches (ZoneBC / families) and per-cell volume
  fraction.
- **Statistics:** cells, nodes, boundary faces per patch, volume error, and cell size/aspect.
- **Web UI:** import and view models, set the frame and grid profiles, apply, inspect the voxel
  mesh, pick sets and save. Built with trame + VTK on top of the core library.

## Architecture

```
src/voxelmesh/       core library: io, geometry, frame, grid, voxelize, mesh, sets, export (no UI)
src/voxelmesh_web/   trame web UI; depends only on voxelmesh.api
tests/               pytest suite
docs/PLAN.md         design and roadmap
```

The core never imports the UI stack, so it can be driven from scripts, a CLI or the web app.
Hot kernels will be moved to C++ later behind the same NumPy-array interfaces.

## Setup

Python >= 3.11 on Linux, Windows 11 and macOS. Development uses the conda environment `env_api` (miniforge3), which already
contains every dependency (numpy, scipy, h5py, gmsh, meshio, PyYAML, pyvista, vtk, trame, pytest,
ruff, mypy).

```bash
conda run -n env_api python -m pytest -q
```

For a fresh environment elsewhere:

```bash
conda create -n voxel -c conda-forge python=3.12 numpy scipy h5py gmsh python-gmsh meshio pyyaml \
    pyvista vtk trame trame-vtk trame-vuetify pytest ruff mypy cgns
conda run -n voxel python -m pip install -e . --no-deps
```

## Usage

```bash
# Batch: mesh from a YAML job file and write CGNS
python examples/make_bracket.py
python -m voxelmesh run examples/bracket.yaml
python -m voxelmesh run examples/ellipse_2d.yaml -o results/ellipse.cgns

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
`side`, `normal`, `box`, `sphere`, `half_space`, `cad_faces`, `points`, `ids`, `from`, `between`,
`union`, `intersection`, `difference`. Several keys in one rule intersect. Boundary faces in no
face set form the `unassigned` patch.

In the CGNS file, open the structured zone in ParaView and apply Threshold on `CellMask >= 1`.

## Development

The checks (see [AGENTS.md](AGENTS.md)) must pass before every commit:

```bash
conda run -n env_api python -m ruff check src tests examples benchmarks
conda run -n env_api python -m ruff format --check src tests examples benchmarks
conda run -n env_api python -m mypy --strict src
conda run -n env_api python -m pytest -q
```

Commit messages follow `<type>(<scope>): <subject>` (see AGENTS.md).

## License

Copyright (c) 2026 Hui Zhang. All rights reserved.
