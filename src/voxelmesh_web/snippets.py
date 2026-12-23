r"""Module: voxelmesh_web.snippets

Description: Short examples of reading a downloaded mesh, shown on the Export step.

``docs/FORMAT.md`` describes the arrays in full.

Example:
    >>> from voxelmesh_web.snippets import READ_EXAMPLES
    >>> sorted(READ_EXAMPLES)
    ['cgns', 'h5', 'npz']

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

_CGNS_PYTHON = """\
import pyvista as pv

blocks = pv.CGNSReader("mesh.cgns").read()
grid = blocks["Base"]["voxels"]["Internal"]  # the structured layout: the whole box
mesh = grid.threshold(0.5, scalars="CellMask")  # the cells of the mesh
fraction = mesh.cell_data["VolumeFraction"]
# The unstructured layout holds only the mesh: blocks["Base"]["elements"]["Internal"].
"""

_CGNS_PARAVIEW = """\
1. File > Open, choose mesh.cgns. For the named sets, also tick FaceSets (and NodeSets
   or EdgeSets) under Bases. Press Apply: each set is a block of its own.
2. Filters > Common > Threshold.
3. Scalars: CellMask. Lower threshold 1, upper threshold 1. Press Apply.
4. Colour by VolumeFraction, or by MaterialID with several materials.
5. To mark a set on the mesh, show the file again and tick only that set in the
   MultiBlock Inspector.
The unstructured layout holds only the mesh, so steps 2 and 3 are not needed.
Its sets are the patches of the elements zone.
"""

_H5_PYTHON = """\
import h5py

with h5py.File("mesh.h5") as f:
    mask = f["cell/mask"][...].astype(bool)  # [i, j, k] along e1, e2, e3
    x = f["nodes/e1"][...]  # node coordinates, metres
    face_cell = f["boundary/cell"][...]  # cell of each boundary face, from 0
    face_axis = f["boundary/axis"][...]  # axis of its normal
    outward = f["boundary/outward"][...]  # +1 or -1 along that axis
"""

_H5_MATLAB = """\
% MATLAB sees the dimensions reversed, and counts from 1.
mask  = permute(h5read('mesh.h5', '/cell/mask'), [3 2 1]);  % mask(i, j, k); 2D: [2 1]
x     = h5read('mesh.h5', '/nodes/e1');                     % metres
cells = h5read('mesh.h5', '/boundary/cell')' + 1;           % one boundary face per row
"""

_H5_CPP = """\
#include <hdf5_hl.h>
#include <vector>
// Cell (i, j, k) is at (i * n2 + j) * n3 + k.
hid_t file = H5Fopen("mesh.h5", H5F_ACC_RDONLY, H5P_DEFAULT);
hsize_t n[3];
H5LTget_dataset_info(file, "cell/mask", n, nullptr, nullptr);
std::vector<unsigned char> mask(n[0] * n[1] * n[2]);
H5LTread_dataset(file, "cell/mask", H5T_NATIVE_UCHAR, mask.data());
H5Fclose(file);
"""

_NPZ_PYTHON = """\
import numpy as np

data = np.load("mesh.npz", allow_pickle=False)
mask = data["cell/mask"].astype(bool)  # [i, j, k] along e1, e2, e3
x = data["nodes/e1"]  # node coordinates, metres
face_cell = data["boundary/cell"]  # cell of each boundary face, from 0
face_axis = data["boundary/axis"]  # axis of its normal
outward = data["boundary/outward"]  # +1 or -1 along that axis
"""

# format -> language -> text
READ_EXAMPLES: dict[str, dict[str, str]] = {
    "cgns": {"ParaView": _CGNS_PARAVIEW, "Python": _CGNS_PYTHON},
    "h5": {"Python": _H5_PYTHON, "MATLAB": _H5_MATLAB, "C++": _H5_CPP},
    "npz": {"Python": _NPZ_PYTHON},
}
