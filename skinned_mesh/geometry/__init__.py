from __future__ import annotations

from skinned_mesh.geometry.joint_geometry import build_joint_geometry
from skinned_mesh.geometry.mesh_close import close_mesh_boundaries, ensure_watertight_volume
from skinned_mesh.geometry.mesh_merge import merge_part_meshes
from skinned_mesh.geometry.mesh_split import split_mesh_by_links

__all__ = [
    "build_joint_geometry",
    "close_mesh_boundaries",
    "ensure_watertight_volume",
    "merge_part_meshes",
    "split_mesh_by_links",
]
