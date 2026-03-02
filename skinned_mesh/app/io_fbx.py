from __future__ import annotations

from pathlib import Path

import numpy as np

from skinned_mesh.core.domain import FabricationMesh
from skinned_mesh.core.errors import IoError
from skinned_mesh.core.result import Result


def load_fbx_mesh(path: str) -> Result[FabricationMesh, IoError]:
    p = Path(path)
    if not p.exists():
        return Result.err(IoError(code="io.missing", message=f"Missing input file: {path}"))

    try:
        import trimesh
    except ImportError as exc:  # pragma: no cover - import guard
        return Result.err(
            IoError(
                code="io.fbx.dep",
                message=f"trimesh is required for FBX loading: {exc}",
            )
        )

    try:
        loaded = trimesh.load(path, force="scene")
    except Exception as exc:
        return Result.err(IoError(code="io.fbx.load", message=f"{path}: {exc}"))

    if isinstance(loaded, trimesh.Scene):
        geometries = [
            g for g in loaded.geometry.values() if len(g.vertices) > 0 and len(g.faces) > 0
        ]
        if len(geometries) == 0:
            return Result.err(
                IoError(code="io.fbx.empty", message=f"FBX scene has no triangle geometry: {path}")
            )
        mesh = trimesh.util.concatenate(geometries)
    else:
        mesh = loaded

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if vertices.shape[0] == 0 or faces.shape[0] == 0:
        return Result.err(IoError(code="io.fbx.empty", message=f"FBX has no mesh data: {path}"))

    out = FabricationMesh(
        vertices=tuple((float(v[0]), float(v[1]), float(v[2])) for v in vertices),
        faces=tuple((int(f[0]), int(f[1]), int(f[2])) for f in faces),
    )
    return Result.ok(out)
