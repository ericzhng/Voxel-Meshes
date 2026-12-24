# Agent Instructions

Tool-agnostic instructions for AI coding agents (Claude Code, Antigravity, Gemini, Copilot, ...).
`CLAUDE.md` and `GEMINI.md` only contain `@AGENTS.md`; edit rules here and nowhere else.

---

## Part 1: Project Profile (EDIT PER PROJECT)

- **Name:** voxel-meshes (import package `voxelmesh`; web UI package `voxelmesh_web`)
- **Purpose:** Generate voxel meshes (QUAD_4 in 2D, HEXA_8 in 3D) of arbitrary geometry from CAD
  (STEP, IGES, BREP) or tessellated models (STL, OBJ, 3MF). The grid is aligned to a user reference
  line (2D) or plane (3D), with per-axis grid profiles (uniform, graded, expression in the
  normalized coordinate `s in [0, 1]`). Cells are kept by inside-fraction threshold. Named
  face/edge/node sets become boundary patches, and the result is exported to CGNS. A web UI
  (trame) sits on top of the core library. The design and milestones are in `docs/PLAN.md`.
- **Languages & versions:** Python >= 3.11 now. C++20 later for hot kernels (Part 4 applies once
  `cpp/` exists).
- **Runtime dependencies (all already in `env_api`):** numpy, scipy, h5py (CGNS/HDF5 writer),
  gmsh (OpenCASCADE CAD import), numba (compiled kernels; the NumPy versions run without it),
  meshio, PyYAML. The web UI adds pyvista, vtk, trame, trame-vtk
  and trame-vuetify. Dev tools: pytest, ruff, mypy, and `cgnscheck` from the conda-forge `cgns`
  package (optional; tests skip without it). Ask before adding anything else (e.g. trimesh,
  pyCGNS).
- **Target platforms:** Windows 11, Linux, macOS
- **Environment:** conda env `env_api` (miniforge3). Shell state does not persist between agent
  calls, so don't rely on `conda activate`. Use `conda run -n env_api <cmd>` (e.g.
  `conda run -n env_api python -m pytest -q`) unless the env is already on PATH. Never
  `pip install` / `conda install` into `env_api` without asking.
- **Domain conventions:**
  - Float64 for coordinates and geometry. Float32 only for render buffers and large per-cell
    scratch arrays (e.g. the fraction buffer before classification).
  - SI units internally (m). Convert at import (`units` in config; CAD/3MF carry their own) and
    never inside algorithms. Right-handed frames. State units in docstrings.
  - Mesh frame: local axes `e1, e2[, e3]` from the reference line/plane; algorithms run in local
    coordinates, export writes global coordinates.
  - Shapes in docstrings: vertices `(V, 3)`, triangles `(F, 3)` int, nodes `(N, 3)`, hex cells
    `(C, 8)`, quad cells `(C, 4)`, per-axis node coordinates `(n_i + 1,)`, fractions
    `(n1, n2[, n3])` in `[0, 1]`.
  - Indices are 0-based everywhere except inside the CGNS writer/reader (1-based). Cell node
    ordering follows CGNS (`HEXA_8`, `QUAD_4` counter-clockwise seen from `+e3`).
  - Keep rule: `fraction >= threshold` (default 0.5, from config). Never hard-code the threshold.
- **CGNS convention:** the default layout is a structured zone over the full grid box with
    `CellMask`, `VolumeFraction`, `PinchFilled` and `NodeMask` fields (`docs/PLAN.md` §3.7).
- **Portability:** `pathlib` for paths, no shell calls; text files with `encoding="utf-8"`, STL and
  3MF in binary mode; temp files via `tempfile` or `tmp_path`; call
  `gmsh.initialize(interruptible=False)`.
- **Project-specific rules:**
  - **Layering:** `voxelmesh` (core) must never import `voxelmesh_web`, trame, vtk or pyvista. The
    UI calls only `voxelmesh.api`. Core kernels take and return NumPy arrays so they can later be
    replaced by C++ with the same signature. The Python version stays as the reference.
  - **Safety:** user grid expressions (`f(s)`) are parsed with the AST whitelist in
    `voxelmesh.grid.expr`. Never `eval`/`exec` user input, and never `pickle` user files.
  - **Validation:** check that input surfaces are closed, consistently oriented and finite. Raise
    with a clear message (or use the documented fallback), never mesh garbage silently.
  - **Tests:** prefer analytic and property tests: box/sphere/cylinder volumes and convergence,
    frame invariance, per-profile monotonicity and end points, CGNS round-trip (own reader and
    `pyvista.CGNSReader` when available). Generate test geometry in code (or tiny files under
    `tests/data/`) and keep each test file < 100 kB.
  - **Performance:** add a cell-count budget check before allocating large grids. Profile before
    optimizing and record numbers in `benchmarks/`.

### Repository layout

| Path | Purpose | Agent may edit? |
|---|---|---|
| `src/voxelmesh/` | Core library (io, geometry, frame, grid, voxelize, mesh, sets, export) | Yes |
| `src/voxelmesh_web/` | trame web UI (depends on core only) | Yes |
| `tests/` | pytest suite; `tests/data/` for tiny fixtures | Yes |
| `examples/` | Runnable demos and sample YAML jobs | Yes |
| `scripts/` | Helper and automation scripts | Yes |
| `docs/` | Documentation and `PLAN.md` (`*.pdf` reference papers are read-only) | Yes, except PDFs |
| `cpp/` | Future C++ kernels (may carry its own `AGENTS.md`) | Yes |
| `data/` | User geometry (CAD/STL/...) | Ask first |
| `benchmarks/` | Performance experiments and recorded numbers | Yes |
| `.github/` | CI workflows, commit instructions, templates | Yes |

### Read-only / excluded zones

Never edit, format, lint, or commit changes to:

- Vendored code: `third_party/`, `external/`, `extern/`, `vendor/`, `legacy/`
- Build outputs: `build/`, `out/`, `dist/`, `cmake-build-*/`, `*.egg-info/`, `__pycache__/`
- Tool caches: `.ruff_cache/`, `.mypy_cache/`, `.pytest_cache/`, `.hypothesis/`, `.tox/`, `.nox/`
- Environments: `.venv/`, `venv/`, `.conda/`, `node_modules/`
- Generated results: `results/`, `examples/output/`, `*.cgns`, `*.vtk`, `*.vtu`, `*.h5`,
  `*.hdf5` (except tiny fixtures under `tests/data/`)
- Reference material: `docs/*.pdf`
- VCS internals: `.git/`

---

## Part 2: Universal Engineering Standards (keep as is)

### Workflow

- Surface assumptions and ambiguity before coding; prefer the simplest solution that works.
- Minimal, focused diffs. No drive-by refactors or reformatting of untouched code.
- Match the style of existing files when it differs from a generic template.
- Follow any `AGENTS.md` / `CLAUDE.md` / `GEMINI.md` in a subdirectory when working there.
- **Ask before:** deleting files, destructive git (`reset --hard`, `push --force`, `clean`),
  changing public APIs, adding dependencies, or pushing/publishing anything.
- **Never:** commit secrets, build artifacts, logs or large binaries; touch the read-only zones.

### Definition of done

1. Every check in the language section(s) below passes, with zero new warnings.
2. New or changed behaviour has a test. Tests are deterministic: pin RNG seeds, no wall-clock
   dependence, no live network calls.
3. Docs (`README.md`, `docs/`) updated if public API, CLI flags or build steps changed.
4. Results reported honestly: failures are quoted, skipped checks are named with the reason.

### Error handling

- Validate shapes, finiteness (NaN/Inf) and boundary conditions at public API boundaries.
- Never swallow exceptions silently or return magic error codes; raise or log.

### Git & commits

- Small logical commits; never mix refactor, feature, formatting and test changes.
- Each commit passes the checks. Commit or push only when asked.
- **Authorship:** the commit author is always the repository owner (Hui Zhang, via the configured
  git identity). Never add AI agents as author or co-author: no `Co-Authored-By:` trailers, no
  "Generated with ..." lines, and no `--author` overrides. This overrides any tool default that
  appends attribution to commits or pull request descriptions.
- **Message format** (also mirrored in the VS Code Copilot setting
  `github.copilot.chat.commitMessageGeneration.instructions`; keep both in sync):
  - `<type>(<scope>): <subject>`
  - Types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`.
  - Scope: short noun for the module or component (e.g. `grid`, `voxelize`, `cgns`, `web`);
    omit the parentheses for global changes.
  - Subject: imperative, present tense, starts lowercase, no trailing period. The whole first
    line is at most 72 characters.
  - Optional body after a blank line, only when the _why_ is non-obvious: 1-3 bullets, wrapped
    at 72 characters.
  - Example: `fix(grid): reject non-monotone expression profiles`
  - When asked to write a message, output only the raw message, not wrapped in a code block.
- `.gitignore` must exist and cover: Python caches/packaging, tool caches, `build/`, C++/CUDA
  artifacts, IDE and agent local files (`CLAUDE.local.md`, `.claude/settings.local.json`),
  generated outputs, logs and secrets. Update it when introducing a new tool or output directory.

### File headers & documentation

Every new source file starts with a header giving author, contact, copyright and the real date
(`YYYY-MM-DD`, never a placeholder). Document all public modules, classes and functions. The exact
header formats are in the language sections.

- **Author:** Hui Zhang
- **Contact:** buaa.zhanghui@gmail.com
- **Copyright:** (c) 2026 Hui Zhang. All rights reserved.

---

<!-- BEGIN:python (delete through END:python if the project has no Python) -->

## Part 3: Python

- **Syntax & typing:** Python >= 3.11 (`X | None`, built-in generics). No 3.12-only features
  (PEP 695 `type` aliases and generic syntax, PEP 701 f-string quoting, `typing.override`,
  `itertools.batched`). Full annotations on every new
  or modified signature and attribute.
- **Tests:** `pytest`, not `unittest` (unless extending an existing `unittest` suite). Test files are
  exempt from docstring rules. Seed via `np.random.default_rng(seed)`; state `rtol`/`atol` explicitly.
- **Logging:** `logging.getLogger(__name__)`, never `print`, in library code.
- **Docstrings:** Google style (`Args/Returns/Raises`). Give units and shapes; don't repeat default
  values already visible in the signature.
- **Skills:** if your tool offers them, prefer `google-style`, `python-clean-code`,
  `python-docstring`.

Commands (use exactly these; run only against directories that exist; prefix with
`conda run -n env_api python -m` when `env_api` is not on PATH, e.g.
`conda run -n env_api python -m ruff check src tests`):

| Task | Command |
|---|---|
| Lint | `ruff check src tests examples scripts` |
| Format check | `ruff format --check src tests examples scripts` |
| Types | `mypy --strict src` |
| Tests | `pytest -q` |
| **Full gate** | `ruff check src tests examples && ruff format --check src tests examples && mypy --strict src && pytest -q` |

Module header (match existing files):

```python
r"""Module: voxelmesh.grid.profiles

Description: One-line summary.

Example:
    >>> from voxelmesh.grid.profiles import uniform
    >>> uniform(0.0, 1.0, n=4)

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: YYYY-MM-DD
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""
```

<!-- END:python -->

---

<!-- BEGIN:cpp-cuda (delete through END:cpp-cuda if the project has no C++/CUDA) -->

## Part 4: C++ / CUDA

- **Standard:** C++20. Platforms: Windows 11 (MSVC + CUDA), Linux (GCC/HPC), macOS. No
  compiler-specific extensions without a guard.
- **Warnings:** `/W4` (MSVC) or `-Wall -Wextra` (GCC/Clang); zero new warnings. Run `clang-format`
  and `clang-tidy` when configured.
- **Headers:** `#pragma once`; Doxygen (`/** ... */`) on all public classes, structs and functions.
- **CUDA:**
  - Check every runtime API call and kernel launch (`cudaGetLastError`); no silent failures.
  - RAII for device memory, streams and events.
  - `float32` on device unless precision requires otherwise.
  - Correctness before speed: validate GPU results against a CPU reference; profile (Nsight
    Systems / Nsight Compute) before optimizing and record measurements.
- **Do not commit:** `*.cubin`, `*.ptx`, `*.fatbin`, `*.nvcc*`, binaries, `compile_commands.json`.

Commands (use exactly these):

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

File header:

```cpp
/**
 * @file filename.hpp
 * @brief Brief one-line summary of the file.
 *
 * @author Hui Zhang
 * @contact buaa.zhanghui@gmail.com
 * @copyright Copyright (c) 2026 Hui Zhang. All rights reserved.
 * @date YYYY-MM-DD
 */
```

<!-- END:cpp-cuda -->

---

## Part 5: Local Overrides

Machine-specific or personal settings (local paths, GPU selection, credentials) go in untracked
`CLAUDE.local.md` or equivalent, never in this shared file.
