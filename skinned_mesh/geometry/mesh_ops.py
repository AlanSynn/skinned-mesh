from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from skinned_mesh.core.domain import FabricationMesh, Face3, Vector3


@dataclass(frozen=True)
class MeshArrays:
    vertices: NDArray[np.float64]
    faces: NDArray[np.int64]


def to_arrays(mesh: FabricationMesh) -> MeshArrays:
    return MeshArrays(
        vertices=np.asarray(mesh.vertices, dtype=np.float64),
        faces=np.asarray(mesh.faces, dtype=np.int64),
    )


def from_arrays(vertices: NDArray[np.float64], faces: NDArray[np.int64]) -> FabricationMesh:
    verts: tuple[Vector3, ...] = tuple((float(v[0]), float(v[1]), float(v[2])) for v in vertices)
    fcs: tuple[Face3, ...] = tuple((int(f[0]), int(f[1]), int(f[2])) for f in faces)
    return FabricationMesh(vertices=verts, faces=fcs)


def merge_meshes(meshes: tuple[FabricationMesh, ...]) -> FabricationMesh:
    if len(meshes) == 0:
        return FabricationMesh(vertices=tuple(), faces=tuple())

    vertices: list[Vector3] = []
    faces: list[Face3] = []
    offset = 0
    for mesh in meshes:
        vertices.extend(mesh.vertices)
        for i, j, k in mesh.faces:
            faces.append((i + offset, j + offset, k + offset))
        offset += len(mesh.vertices)

    return FabricationMesh(vertices=tuple(vertices), faces=tuple(faces))


def apply_transform(mesh: FabricationMesh, matrix: NDArray[np.float64]) -> FabricationMesh:
    arrays = to_arrays(mesh)
    verts = arrays.vertices
    homo = np.hstack([verts, np.ones((verts.shape[0], 1), dtype=np.float64)])
    transformed = (matrix @ homo.T).T[:, :3]
    return from_arrays(transformed, arrays.faces)


def require_trimesh() -> Any:
    try:
        import trimesh
    except ImportError as exc:  # pragma: no cover - import guard
        raise RuntimeError(
            "trimesh is required for CSG/mesh processing. Install project dependencies."
        ) from exc
    return trimesh


def to_trimesh(mesh: FabricationMesh) -> Any:
    trimesh = require_trimesh()
    arrays = to_arrays(mesh)
    return trimesh.Trimesh(vertices=arrays.vertices, faces=arrays.faces, process=False)


def from_trimesh(mesh: Any) -> FabricationMesh:
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    return from_arrays(vertices, faces)


def compact_mesh(mesh: FabricationMesh) -> FabricationMesh:
    if len(mesh.faces) == 0:
        return FabricationMesh(vertices=tuple(), faces=tuple())

    used: set[int] = set()
    for i, j, k in mesh.faces:
        used.add(i)
        used.add(j)
        used.add(k)

    ordered = sorted(used)
    remap = {old: new for new, old in enumerate(ordered)}
    new_vertices = tuple(mesh.vertices[i] for i in ordered)
    new_faces = tuple((remap[i], remap[j], remap[k]) for i, j, k in mesh.faces)
    return FabricationMesh(vertices=new_vertices, faces=new_faces)
