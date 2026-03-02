from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from skinned_mesh.core.domain import FabricationMesh


def _face_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    n = np.cross(v1 - v0, v2 - v0)
    lengths = np.linalg.norm(n, axis=1, keepdims=True)
    safe = np.where(lengths > 1e-12, lengths, 1.0)
    return n / safe


def write_binary_stl(path: str, mesh: FabricationMesh, header: str = "skinned-mesh") -> None:
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    normals = _face_normals(vertices.astype(np.float64), faces).astype(np.float32)

    h = header.encode("ascii", errors="ignore")[:80]
    h = h + b"\x00" * (80 - len(h))

    out = bytearray()
    out.extend(h)
    out.extend(struct.pack("<I", int(faces.shape[0])))

    for idx, face in enumerate(faces):
        n = normals[idx]
        tri = vertices[face]
        out.extend(struct.pack("<3f", float(n[0]), float(n[1]), float(n[2])))
        for v in tri:
            out.extend(struct.pack("<3f", float(v[0]), float(v[1]), float(v[2])))
        out.extend(struct.pack("<H", 0))

    Path(path).write_bytes(bytes(out))


def write_assembly_manifest(path: str, part_paths: dict[str, str], format_name: str) -> None:
    payload = {
        "format": format_name,
        "part_count": len(part_paths),
        "parts": [{"link": k, "path": v} for k, v in sorted(part_paths.items())],
    }
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True))
