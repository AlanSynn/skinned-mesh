from __future__ import annotations

from pathlib import Path


def mesh_loader_key(path: str) -> str:
    ext = Path(path).suffix.lower()
    if ext in (".obj", ".json", ".gltf", ".glb", ".fbx"):
        return ext
    return "unknown"
