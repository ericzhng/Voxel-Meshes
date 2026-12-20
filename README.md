# Voxel Meshes

Generate voxel meshes of arbitrary 2D and 3D geometry, with named boundary patches and CGNS export.

> **Status:** early development (milestone M0, repo setup). The design, algorithms and milestones
> are in [docs/PLAN.md](docs/PLAN.md). The features below are the target.

## Features (planned)

- **Inputs:** CAD (STEP, IGES, BREP via gmsh/OpenCASCADE) and tessellated models (STL, OBJ, 3MF).
- **2D and 3D:** QUAD_4 voxels aligned to a reference line (2D), or HEXA_8 voxels aligned to a
  reference plane (3D). The grid bounds are the model's extent in that frame.
- **Grid profiles per axis:**
  - uniform, geometric or two-sided grading, an expression `f(s)` of the normalized coordinate
    `s in [0, 1]`, or explicit node positions;
  - by default, equal cell size in all directions.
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

## Usage (planned)

```bash
# Batch: mesh from a YAML job file and write CGNS
python -m voxelmesh run examples/bracket.yaml -o results/bracket.cgns

# Web UI
python -m voxelmesh_web --port 8080
```

A job file example is in [docs/PLAN.md §4](docs/PLAN.md#4-configuration-file-yaml).

## Development

The checks (see [AGENTS.md](AGENTS.md)) must pass before every commit:

```bash
conda run -n env_api python -m ruff check src tests
conda run -n env_api python -m ruff format --check src tests
conda run -n env_api python -m mypy --strict src
conda run -n env_api python -m pytest -q
```

Commit messages follow `<type>(<scope>): <subject>` (see AGENTS.md).

## License

Copyright (c) 2026 Hui Zhang. All rights reserved.
