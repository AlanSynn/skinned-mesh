from __future__ import annotations

from skinned_mesh.algorithms.adaptive_scale import CoreSatisfaction
from skinned_mesh.app.pipeline_policies import CoreJointCount
from skinned_mesh.core.domain import FabricationMesh
from skinned_mesh.core.errors import PipelineError
from skinned_mesh.core.result import Result


def pipe_error(stage: str, code: str, message: str) -> PipelineError:
    return PipelineError(stage=stage, code=code, message=message)


def axis_index(axis: str) -> int:
    return {"x": 0, "y": 1, "z": 2}.get(axis.lower(), 2)


def mesh_extent(mesh: FabricationMesh, axis: str) -> float:
    i = axis_index(axis)
    bmin, bmax = mesh.bounds()
    return float(bmax[i] - bmin[i])


def scale_mesh(mesh: FabricationMesh, factor: float) -> FabricationMesh:
    return FabricationMesh(
        vertices=tuple((v[0] * factor, v[1] * factor, v[2] * factor) for v in mesh.vertices),
        faces=mesh.faces,
    )


def scale_mesh_to_target_height(
    mesh: FabricationMesh,
    target_height_mm: float | None,
    height_axis: str,
) -> Result[tuple[FabricationMesh, float], PipelineError]:
    if target_height_mm is None:
        return Result.ok((mesh, 1.0))
    extent = mesh_extent(mesh, height_axis)
    if extent <= 1e-12:
        return Result.err(
            pipe_error("scale", "scale.degenerate", "Mesh height extent is zero; cannot scale")
        )
    scale = float(target_height_mm / extent)
    return Result.ok((scale_mesh(mesh, scale), scale))


def core_count(status: CoreSatisfaction) -> CoreJointCount:
    return CoreJointCount(
        left=status.left_feasible,
        right=status.right_feasible,
        neck=1 if status.neck_feasible else 0,
    )
