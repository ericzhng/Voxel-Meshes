# Voxel Meshes: a hosted app with grids made for finite differences

Status: agreed on 2026-12-23. This file details milestones M10 to M16, which follow M0 to M9 of
[PLAN.md](PLAN.md). M10 to M16 are implemented. Open: the server setup of M15
([HOSTING.md](HOSTING.md)) has passed in CI but has not run on a server of its own, with its
sign-in provider and domain (§10 of the plan). The findings below are as measured before the work.

## Context

The goals are better capability, ease of use and efficiency: an online app that people use to make
voxel meshes, and meshes that suit scientific computing, mostly finite differences (FD).

Decisions:

- The first release is for **invited people**, behind a login.
- Every cell carries a **material number** when a CAD file has several solids.
- Grids go up to **512³** (about 130 million cells).
- The **current page stays**, with one separate copy per visitor.

The core is in good shape: clean layers, kernels that only use arrays, a structured grid with
masks, 284 passing tests. These findings stand in the way. Measured on this PC, on a sphere with
65,000 triangles unless noted:

| Finding | Evidence |
|---|---|
| Cells cannot be exactly equal | 7 mm on the stepped pyramid gives 5.00 to 6.02 mm along e1 and e2, and 6.67 mm along e3 (snapping on) |
| **Bug:** overlapping or nested solids become holes | Two 50 mm boxes overlapping by 10 mm keep 200,000 mm³; the union is 225,000 mm³. The model still counts as watertight |
| CGNS is the only output, and nothing describes the true surface | Curved boundaries are staircases, so an FD solution is only first-order accurate there |
| Writing the file needs far more memory than meshing | At 256³: 2.2 GB against 0.4 GB, for a 744 MB file. At 128³, gzip cut the file from 94 to 1.6 MB (25 MB with a tilted grid) |
| Kernels use one core | A compiled test version of `fraction_3d` took 0.17 s instead of 2.34 s, equal within 1e-6. At 512³ today's kernels take 20 s and 1.5 GB |
| Not safe to put online | All visitors share one state. `file_path`, `save_path` and `project_path` come from the browser, so a visitor can make the server read or write any path |
| Meshing runs inside the web server | No cancel, and a crash in the CAD library stops the page. Downloads are held in memory and sent through the page's websocket |
| Some inputs are typed as YAML | Refinement "Where" and the set rules |

## Milestones

| # | Result |
|---|---|
| M10 | Small files, low memory, input limits, working CI |
| M11 | Exactly equal cells, with a suggested size and a check for thin walls |
| M12 | Material number per cell; overlapping solids fixed |
| M13 | A compact file for solvers, distances to the true surface, and a proof with a heat problem |
| M14 | Compiled kernels, grids up to 512³ |
| M15 | The hosted app for invited people |
| M16 | Start page, forms instead of YAML, a guide |

M15 depends only on M10, so the app can go online earlier if wanted. Each milestone includes its
part of the web page, tests, docs and small commits. New web code goes into new modules, because
[controller.py](../src/voxelmesh_web/controller.py) already has 1,417 lines.

### M10: Groundwork

- **File writing** ([cgns_write.py](../src/voxelmesh/export/cgns_write.py),
  [cgns_nodes.py](../src/voxelmesh/export/cgns_nodes.py)): write coordinates and masks slab by slab from
  the per-axis nodes, instead of building every node point first. Add `output.compression: gzip | none`.
  Names and layout stay the same. Gzip becomes the default only if `cgnscheck` and
  `pyvista.CGNSReader` both read the files. If a solver's HDF5 library lacks zlib, set `none`.
- **No repeated work:** [stats.py](../src/voxelmesh/stats.py) counts pinches again right after they were
  fixed (0.9 of 1.3 s at 256³); pass the known result on. Keep `boundary_faces` on the mesh instead of
  computing it again for the statistics, the sets and the file.
- **Limits in one place** (new `src/voxelmesh/limits.py`, checked by `MeshJob.validate`): cells, rays
  per cell, formula resolution, ghost layers, triangles, file size, and the number of 3MF parts
  (nested parts can multiply exponentially today).
- **CI and docs:** a GitHub remote now exists, so read the CI results and fix what fails. Update the
  outdated status in `docs/PLAN.md` and `README.md`.

### M11: Exactly equal cells

- **`grid.spacing: fitted | exact`** in [config.py](../src/voxelmesh/config.py) and `build_grid`
  ([grid.py](../src/voxelmesh/grid/grid.py)). `fitted` is today's behaviour. With `exact`, every cell has
  the requested size and the box grows to whole cells past the far side of the model. Fixed lines,
  segments and refinement are refused in this mode, with a clear message.
- **`grid.multiple_of`:** round the cell counts up, for example to a multiple of 8 for multigrid.
- **Suggested size** (new `src/voxelmesh/grid/suggest.py`): the largest size up to the requested one
  that puts every flat face on a grid line, from the existing `snap_coordinates`
  ([features.py](../src/voxelmesh/geometry/features.py)). A trial on five example parts gave 5 mm for the pyramid
  at 7 mm.
- **Thin walls:** count and highlight cells where the part is fewer than 3 cells thick, because a
  central difference needs a neighbour on both sides.
- **Page:** a choice at the top of the Grid form, "Fit to the model" or "Exactly equal", with the
  suggested size as a button.

### M12: Materials

- **Reading:** `TriSurface` ([model.py](../src/voxelmesh/geometry/model.py)) gains a list of solids, each
  with a name, its triangles and its CAD volume. [cad.py](../src/voxelmesh/io/cad.py) fills it per solid
  and keeps the faces between solids, which are dropped today.
  [threemf.py](../src/voxelmesh/io/threemf.py) makes one solid per build item. Other formats have one.
- **Meshing** (new `src/voxelmesh/voxelize/materials.py`): run the existing `fraction_3d` for each solid
  on its own bounding box, slab by slab. A cell takes the material with the largest share. Where solids
  overlap, the smaller one wins, because it is usually an inclusion drawn inside a larger body. The
  overlap is reported as a warning.
- **Settings:** `materials: [{name, solids}]` groups solids, for example all bolts as "steel". The
  default is one material per solid.
- **Results:** a `MaterialID` field in CGNS, cells and volume error per material, faces between
  materials, a `material` set rule, and snapping to the faces between solids.
- **2D:** a plane cut of an assembly keeps the materials. A flat CAD file with several faces can use
  each face as a material.
- **Page:** a Materials step with colour, name and grouping, and a "colour by material" view.
- **Examples:** a two-layer slab and a fibre in a matrix, in
  [make_models.py](../examples/make_models.py).

### M13: Output for finite difference solvers

- **Compact file** (new `src/voxelmesh/export/fields.py`): per-axis nodes, mask, material, fraction,
  named sets, boundary and interface tables, units, and the job settings. Written as `.h5` or `.npz`;
  `api.export` chooses the format by file ending. MATLAB, Fortran, C++ and Julia can read the `.h5`.
  A test file with nodes, mask and fraction took 0.7 MB at 128³.
- **Distances to the true surface** (new `src/voxelmesh/voxelize/distance.py`), optional:
  - for each boundary cell, the distance along each axis, the surface normal and the CAD face;
  - the signed distance in a band of a few cells around the surface.
  - Both reuse `ray_crossings` and `expand_ranges` from [rays.py](../src/voxelmesh/voxelize/rays.py).
- **Reading back:** `voxelmesh.api.read_fields(path)`, and `docs/FORMAT.md` with the layout and short
  reading examples in Python, MATLAB, Fortran and C++.
- **Proof** (new `examples/heat_conduction.py`, also a test): steady heat conduction solved with SciPy
  and compared with exact solutions. A two-layer slab checks the materials. A ring (the flat
  annulus model, the cross-section of a tube), hot inside and cold outside, checks the curved
  surfaces.

### M14: Speed, up to 512³

- **Compiled kernels with Numba**, behind the same functions: `fraction_3d`, pinch detection,
  `boundary_faces` and the distance band. The NumPy versions stay as the reference and as the fallback
  when Numba is missing. They must follow the edge rules in [KERNELS.md](KERNELS.md), which the test
  version did not implement.
- **Why Numba and not C++ now:** it needs no compiler and no separate builds for three systems, and the
  test ran 14 times faster on a 16-thread PC. The cost is a compile step on first use, 6.5 s in
  the test, which can be cached on disk.
  C++ or CUDA can still replace it later, because the functions keep their signatures.
- **Cell limit** raised from 20 to 140 million.
- **View:** the sphere at 512³ has 1.2 million faces. Above about 1 million, merge neighbouring flat
  faces and hide the cell edges, so the browser stays usable.
- **Large tilted grids:** the page suggests the compact file instead of CGNS, which must store three
  full coordinate arrays.

### M15: The hosted app

One container per person, started when they open the app and stopped when idle. This separates state,
files, memory and crashes, with little code of our own.

- **Server setup** (new `deploy/`): a container image of the app;
  [ShinyProxy](https://shinyproxy.io/documentation/configuration/) (Apache 2.0) for the login, one
  container per person, memory and CPU limits, a private folder each and idle shutdown; Caddy for HTTPS.
  - First step: a trial that the page works behind it. Its address handling supports sub-paths, but it
    has not been run there.
  - Sign-in through an existing provider (OpenID). The built-in password list is stored as plain
    text, so it is only for the trial.
- **Files** (new `src/voxelmesh_web/workspace.py`): paths are kept on the server and never come from the
  browser. In hosted mode, "Save on this computer" and "Settings file" by path are off, and refused by
  the server too. Settings can be uploaded instead.
- **Meshing in a separate process** (new `src/voxelmesh_web/jobs.py`): a Cancel button, a time limit,
  and an error message instead of a dead page when the CAD library crashes. CAD import runs there too.
- **Uploads and downloads over HTTP** instead of the websocket, through trame's `on_server_bind` hook.
- **`docs/HOSTING.md`:** install, invite someone, update, back up, choose a server size.

### M16: Ease of use

- **Start page:** open a file, start from an example with a picture (27 models exist), open a project,
  or use a formula.
- **Forms instead of YAML** in `_zone_panel` and `_sets_panel` ([panels.py](../src/voxelmesh_web/views/panels.py)):
  pick a plane, box or CAD faces for refinement; direction, side, box, sphere and set choices for rules.
- **Before meshing:** cells, memory, file size and expected time, with a warning for thin walls.
- **Export form:** choose the format, with a "How to read this file" example to copy.
- **`docs/GUIDE.md`:** a first mesh, then the two-material heat example from start to finish.

## New dependencies

Approved with this plan:

- **Numba** as a project dependency. It is already in `env_api` (0.68.1), so nothing is installed.
- **On the server only:** Docker, ShinyProxy and Caddy.

## Needed from the owner

- **For M10:** reading the CI results on GitHub, and pushing when a milestone is done.
- **For M15:** a Linux server with a domain name, the people to invite, and the sign-in provider. The
  estimate is 8 cores and 32 GB for about five people meshing at 512³ at once; an idle visitor needs
  about 0.25 GB. Docker is not on this PC, so GitHub would build and test the image.
- **Before the image or the code is shared:** a decision on gmsh, which reads the CAD files. It is GPL,
  and [its site](https://gmsh.info/) asks for a commercial licence in closed-source software. As far as is
  known, running it on one's own server is not distribution, but please have that checked.

## Not in this plan

A grid around the part (flow, acoustics), cells of different levels, public sign-up, a web API for
scripts, a new JavaScript page, and GPU kernels. Nothing above blocks adding them later.

## Verification

For every milestone:

- The full gate from `AGENTS.md` passes. The web tests and the core tests run at the same time to save
  time.
- Changes to the page are tried in headless Chrome, with the scripts used so far.
- Time, memory and file size at 256³ (from M14 also 512³) go into
  [RESULTS.md](../benchmarks/RESULTS.md).

| # | Done when |
|---|---|
| M10 | Writing CGNS at 256³ stays below 0.6 GB. `cgnscheck`, `pyvista.CGNSReader` and our reader give the same arrays as before. CI passes on all three systems |
| M11 | Cell sizes equal the requested size to round-off on every example. The pyramid at 7 mm suggests 5 mm. A plate 2 cells thick is reported |
| M12 | Touching, overlapping and nested boxes give the exact volume per material (225,000 mm³ in the case above). Models with one solid give the same mesh as today |
| M13 | The two-layer slab matches the exact solution to round-off. On a ring (the tube's cross-section), halving the cell size cuts the error about 4 times with the distances, against at most about 2 times without. `.h5` and `.npz` files read back unchanged |
| M14 | Compiled and NumPy kernels agree on all kernel tests. Target for the 512³ sphere: under 15 s and 3 GB, including the compact file |
| M15 | Two people at once see only their own model and files. A path outside the folder is refused. Cancel, a crash and the memory limit each show a message. A 500 MB download does not raise server memory. Closing the tab stops the container |
| M16 | From the start page to a downloaded mesh without typing YAML, checked in the browser with an example and with an uploaded file |

Sources: [ShinyProxy configuration](https://shinyproxy.io/documentation/configuration/),
[ShinyProxy expressions (folder per user)](https://shinyproxy.io/documentation/spel/),
[gmsh licence](https://gmsh.info/),
[VTK without a display](https://docs.vtk.org/en/latest/release_details/9.4/support-runtime-opengl-window-selection.html).
