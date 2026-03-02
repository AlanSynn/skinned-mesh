from __future__ import annotations

from skinned_mesh.core.domain import FabricationMesh, Vector3
from skinned_mesh.geometry.mesh_ops import merge_meshes
from skinned_mesh.geometry.primitives import sphere_mesh


def build_bump_meshes(
    centers: tuple[Vector3, ...],
    radius: float,
    lat_steps: int = 10,
    lon_steps: int = 20,
) -> FabricationMesh:
    parts = tuple(sphere_mesh(c, radius, lat_steps=lat_steps, lon_steps=lon_steps) for c in centers)
    return merge_meshes(parts)
