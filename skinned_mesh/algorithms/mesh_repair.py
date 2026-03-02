from __future__ import annotations

from collections.abc import Iterable
from math import isfinite

from skinned_mesh.core.domain import FabricationMesh
from skinned_mesh.core.errors import MeshError
from skinned_mesh.core.result import Result


def _round_key(vertex: tuple[float, float, float], tol: float) -> tuple[int, int, int]:
    return (
        round(vertex[0] / tol),
        round(vertex[1] / tol),
        round(vertex[2] / tol),
    )


def repair_mesh(mesh: FabricationMesh, tol: float = 1e-8) -> Result[FabricationMesh, MeshError]:
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        return Result.err(MeshError(code="mesh.empty", message="Mesh has no vertices or faces"))

    index_map: dict[tuple[int, int, int], int] = {}
    remap: list[int] = [-1] * len(mesh.vertices)
    repaired_vertices: list[tuple[float, float, float]] = []

    for idx, v in enumerate(mesh.vertices):
        if not all(isfinite(coord) for coord in v):
            return Result.err(
                MeshError(code="mesh.nan", message=f"Vertex {idx} contains non-finite values")
            )
        key = _round_key(v, tol)
        if key in index_map:
            remap[idx] = index_map[key]
        else:
            remap[idx] = len(repaired_vertices)
            index_map[key] = remap[idx]
            repaired_vertices.append(v)

    repaired_faces: list[tuple[int, int, int]] = []
    for face in mesh.faces:
        i, j, k = (remap[face[0]], remap[face[1]], remap[face[2]])
        if i == j or j == k or i == k:
            continue
        repaired_faces.append((i, j, k))

    if len(repaired_faces) == 0:
        return Result.err(MeshError(code="mesh.degenerate", message="All faces became degenerate"))

    return Result.ok(
        FabricationMesh(
            vertices=tuple(repaired_vertices),
            faces=tuple(repaired_faces),
        )
    )


def collect_unique_edges(faces: Iterable[tuple[int, int, int]]) -> set[tuple[int, int]]:
    edges: set[tuple[int, int]] = set()
    for i, j, k in faces:
        tri_edges = ((i, j), (j, k), (k, i))
        for a, b in tri_edges:
            lo, hi = (a, b) if a < b else (b, a)
            edges.add((lo, hi))
    return edges
