from __future__ import annotations

from skinned_mesh.core.domain import FabricationMesh, JointHull
from skinned_mesh.core.errors import CsgError
from skinned_mesh.core.result import Result
from skinned_mesh.geometry.csg.adapter import build_boolean_backend
from skinned_mesh.geometry.primitives import sphere_mesh


def carve_joints(
    mesh: FabricationMesh,
    hulls: tuple[JointHull, ...],
) -> Result[FabricationMesh, CsgError]:
    if len(hulls) == 0:
        return Result.ok(mesh)

    backend = build_boolean_backend("manifold")
    subtractors = tuple(
        sphere_mesh(h.center, h.bounding_radius, lat_steps=16, lon_steps=32) for h in hulls
    )

    try:
        carved = backend.difference(mesh, subtractors)
    except RuntimeError as exc:
        return Result.err(CsgError(code="csg.backend", message=str(exc)))

    if len(carved.faces) == 0:
        return Result.err(CsgError(code="csg.empty", message="CSG carving produced empty mesh"))
    return Result.ok(carved)
