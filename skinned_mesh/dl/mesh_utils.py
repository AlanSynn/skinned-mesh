from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from skinned_mesh.core.errors import IoError
from skinned_mesh.core.result import Result


def load_mesh_vertices(mesh_path: str) -> Result[NDArray[np.float64], IoError]:
    ext = Path(mesh_path).suffix.lower()
    if ext == ".obj":
        return _load_obj_vertices(mesh_path)
    if ext == ".json":
        return _load_json_vertices(mesh_path)
    return Result.err(
        IoError(
            code="io.mesh_unsupported",
            message=f"Unsupported mesh extension: {ext} (expected .obj or .json)",
        )
    )


def _load_obj_vertices(mesh_path: str) -> Result[NDArray[np.float64], IoError]:
    path = Path(mesh_path)
    if not path.exists():
        return Result.err(IoError(code="io.missing", message=f"Missing mesh file: {mesh_path}"))

    vertices: list[tuple[float, float, float]] = []
    try:
        for line in path.read_text().splitlines():
            s = line.strip()
            if not s.startswith("v "):
                continue
            parts = s.split()
            if len(parts) < 4:
                return Result.err(
                    IoError(
                        code="io.obj.vertex",
                        message=f"Invalid vertex line in OBJ: {line}",
                    )
                )
            vertices.append((float(parts[1]), float(parts[2]), float(parts[3])))
    except OSError as exc:
        return Result.err(IoError(code="io.read", message=f"{mesh_path}: {exc}"))

    if len(vertices) == 0:
        return Result.err(IoError(code="io.obj.empty", message=f"No vertices in {mesh_path}"))

    return Result.ok(np.asarray(vertices, dtype=np.float64))


def _load_json_vertices(mesh_path: str) -> Result[NDArray[np.float64], IoError]:
    path = Path(mesh_path)
    if not path.exists():
        return Result.err(IoError(code="io.missing", message=f"Missing mesh file: {mesh_path}"))

    try:
        import json

        raw = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        return Result.err(IoError(code="io.read", message=f"{mesh_path}: {exc}"))

    if not isinstance(raw, dict):
        return Result.err(IoError(code="io.mesh_type", message="Mesh JSON must be an object"))

    vertices_obj = raw.get("vertices")
    if not isinstance(vertices_obj, list):
        return Result.err(IoError(code="io.mesh_shape", message="Mesh JSON needs vertices list"))

    vertices: list[tuple[float, float, float]] = []
    for item in vertices_obj:
        if not isinstance(item, list) or len(item) != 3:
            return Result.err(IoError(code="io.mesh_vertex", message="Invalid JSON vertex entry"))
        vertices.append((float(item[0]), float(item[1]), float(item[2])))

    if len(vertices) == 0:
        return Result.err(IoError(code="io.mesh_empty", message="Mesh JSON has zero vertices"))

    return Result.ok(np.asarray(vertices, dtype=np.float64))
