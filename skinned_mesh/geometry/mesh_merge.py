from __future__ import annotations

from skinned_mesh.core.domain import FabricationMesh
from skinned_mesh.geometry.mesh_ops import merge_meshes


def merge_part_meshes(parts: dict[str, FabricationMesh]) -> FabricationMesh:
    ordered = tuple(parts[name] for name in sorted(parts.keys()))
    return merge_meshes(ordered)
