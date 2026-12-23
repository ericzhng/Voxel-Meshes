r"""Module: voxelmesh.api

Description: Stable facade used by the CLI and the web UI.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from voxelmesh.config import MeshJob, job_from_dict, job_to_dict, load_job, save_job
from voxelmesh.examples import EXAMPLES, Example, write_example
from voxelmesh.export import read_cgns, read_fields
from voxelmesh.frame import Frame
from voxelmesh.geometry.features import snap_coordinates
from voxelmesh.geometry.model import Solid, TriSurface
from voxelmesh.geometry.region import PolyRegion, RegionSolid
from voxelmesh.geometry.validate import check_surface
from voxelmesh.grid import RectilinearGrid
from voxelmesh.io.cad import SUFFIXES as CAD_SUFFIXES
from voxelmesh.io.cad import cad_face_ids
from voxelmesh.io.load import detect_dimension, load_surface
from voxelmesh.io.project import load_project, save_project
from voxelmesh.mesh.thin import thin_cells
from voxelmesh.mesh.topology import boundary_faces, face_edges, interface_faces
from voxelmesh.mesh.voxel_mesh import VoxelMesh
from voxelmesh.pipeline import (
    CELL_BUDGET,
    Geometry,
    MeshResult,
    export,
    load_geometry,
    make_frame,
    make_grid,
    material_table,
    run,
    suggest_size,
    surface_distances,
    update_sets,
)
from voxelmesh.sets import NamedSet
from voxelmesh.voxelize.thickness import ThinWalls, thin_walls

__all__ = [
    "CAD_SUFFIXES",
    "CELL_BUDGET",
    "EXAMPLES",
    "Example",
    "Frame",
    "Geometry",
    "MeshJob",
    "MeshResult",
    "NamedSet",
    "PolyRegion",
    "RectilinearGrid",
    "RegionSolid",
    "Solid",
    "ThinWalls",
    "TriSurface",
    "VoxelMesh",
    "boundary_faces",
    "cad_face_ids",
    "check_surface",
    "detect_dimension",
    "export",
    "face_edges",
    "interface_faces",
    "job_from_dict",
    "job_to_dict",
    "load_geometry",
    "load_job",
    "load_project",
    "load_surface",
    "make_frame",
    "make_grid",
    "material_table",
    "read_cgns",
    "read_fields",
    "run",
    "save_job",
    "save_project",
    "snap_coordinates",
    "suggest_size",
    "surface_distances",
    "thin_cells",
    "thin_walls",
    "update_sets",
    "write_example",
]
