from __future__ import annotations

from skinned_mesh.algorithms.mesh_repair import collect_unique_edges
from skinned_mesh.core.domain import FabricationMesh, RigidSegmentation, SkinWeights
from skinned_mesh.core.errors import SegmentationError
from skinned_mesh.core.result import Result


def _argmax_index(values: tuple[float, ...]) -> int:
    best_idx = 0
    best_val = values[0]
    for idx, value in enumerate(values[1:], start=1):
        if value > best_val:
            best_idx = idx
            best_val = value
    return best_idx


def segment_rigid_parts(
    mesh: FabricationMesh,
    skin: SkinWeights,
) -> Result[RigidSegmentation, SegmentationError]:
    if not skin.validate(vertex_count=len(mesh.vertices)):
        return Result.err(
            SegmentationError(
                code="segment.invalid_skin",
                message="Skinning weights do not match mesh vertex count or link count",
            )
        )

    dominant: list[int] = []
    for weights in skin.weights:
        dominant.append(_argmax_index(weights))

    transition_edges: list[tuple[int, int]] = []
    for i, j in collect_unique_edges(mesh.faces):
        if dominant[i] != dominant[j]:
            transition_edges.append((i, j))

    return Result.ok(
        RigidSegmentation(
            dominant_link_index=tuple(dominant),
            transition_edges=tuple(transition_edges),
        )
    )
