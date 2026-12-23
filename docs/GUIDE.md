# Guide: from a model to a mesh for your solver

This guide makes a first mesh in the web page, then meshes a part of two materials and solves
heat conduction on the downloaded file.

Start the page with `python -m voxelmesh_web` (see [Setup](../README.md#setup)), or open the
address of a [hosted copy](HOSTING.md).

## A first mesh

1. **Start page.** Open a model file (STEP, IGES, BREP, STL, OBJ or 3MF, up to 1 GB), use a 2D
   formula, open a saved project, or click one of the examples.
2. **Geometry.** Check the size shown for the model. STL, OBJ and BREP files have no units, so
   their numbers are read as millimetres. The scale button above the view corrects a file
   written in other units.
3. **Reference plane** (optional). The grid follows the X, Y and Z axes. To tilt it, choose a
   plane, the angle it is tilted by and the direction of meshing in it.
4. **Grid.** Give a cell size.
   - "Fit to the model" ends the grid exactly on the model's bounds and on its flat faces, so
     cell sizes can differ slightly.
   - "Exactly equal" gives every cell that size, as many finite difference codes need. The
     button that offers a size puts the flat faces on grid lines.
5. **Meshing.** The table says what the grid will cost. A warning appears where the part is
   fewer than 3 cells thick, because a central difference needs a neighbour on both sides. Press
   "Generate mesh". A cell is kept if at least half of it is inside ("Keep threshold").
6. **Results.** Cell and node counts, the volume error and the cell sizes.
7. **Sets.** Name the faces, edges or nodes that get boundary conditions: pick them in the view,
   or choose a rule such as the side of the grid, a direction, a box or the CAD faces.
8. **Export.** Choose the format and press "Download mesh".

| Format | For |
|---|---|
| CGNS | ParaView and mesh tools |
| HDF5 arrays (`.h5`) | Your own solver, in any language with HDF5 |
| NumPy archive (`.npz`) | Python solvers |

"How to read this file" on the same step shows a short example for the chosen format.
[FORMAT.md](FORMAT.md) describes the arrays of the two compact formats.

**Project > Save** keeps the model and every setting for next time.

## Heat through two layers

A slab of 100 x 100 x 20 mm has a lower layer 8 mm thick with a conductivity of 1 W/m/K and an
upper layer of 5 W/m/K. The bottom is held at 0 K, the top at 1 K and the sides are insulated.

1. On the start page, click **Two-layer slab**.
2. **Materials** lists the two bodies: `solid_1` is the lower layer, `solid_2` the upper one.
3. **Grid:** set "Cell size" to 2 mm. Both layers are then whole cells: 4 and 6 of them.
4. **Meshing:** press "Generate mesh". The mesh has 25,000 cells.
5. **Sets:** enter the name `bottom`, choose the rule "Side of the grid" and the side `e3_min`,
   and press "Create from rule". Do the same for `top` with `e3_max`. Each set has 2500 faces.
6. **Export:** choose "HDF5 arrays" and press "Download mesh".
7. Solve it, from a copy of this repository:

   ```bash
   python examples/heat_conduction.py path/to/mesh.h5
   ```

The error against the exact solution is at round-off (about 1e-14 K or less).

[heat_conduction.py](../examples/heat_conduction.py) shows what a solver takes from the file:

- the cells of the mesh, `cell/mask`, and their sizes from `nodes/e1`, `e2`, `e3`;
- the conductivity of each cell from `cell/material`;
- between two cells, the conductance of two half cells in series, so that the jump of
  conductivity is handled exactly;
- the faces of the sets `bottom` and `top` from `sets/<name>/ids` and `boundary/`.

## Curved boundaries

Cells kept or not make a staircase of a curved surface, and a solution on it converges only at
first order. For second order, choose a compact format and tick **Add distances to the true
surface**. The file then has, for each cell next to the surface, the distance along each axis to
it. The same script solves a ring both ways (`python examples/heat_conduction.py`):

| Cell size | Error on the staircase | Error with the distances |
|---|---|---|
| 5 mm | 4.4e-2 K | 9.8e-4 K |
| 1.25 mm | 1.9e-2 K | 6.2e-5 K |

## Large meshes

Grids go up to 512 x 512 x 512 cells. A CGNS file of that size takes several gigabytes without
compression; the compact file of the same mesh is often a few tens of megabytes. Above about a
million faces the page draws flat faces joined together; the mesh itself is unchanged.
