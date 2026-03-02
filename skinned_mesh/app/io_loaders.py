from __future__ import annotations

import json
from pathlib import Path

from skinned_mesh.app.io_fbx import load_fbx_mesh
from skinned_mesh.app.io_gltf import load_gltf_input
from skinned_mesh.core.domain import FabricationMesh, LinkNode, LinkTree, MeshInputData, SkinWeights
from skinned_mesh.core.errors import IoError
from skinned_mesh.core.result import Result


def _read_json(path: str) -> Result[object, IoError]:
    p = Path(path)
    if not p.exists():
        return Result.err(IoError(code="io.missing", message=f"Missing input file: {path}"))

    try:
        return Result.ok(json.loads(p.read_text()))
    except json.JSONDecodeError as exc:
        return Result.err(IoError(code="io.invalid_json", message=f"{path}: {exc}"))


def _parse_mesh(raw: object) -> Result[FabricationMesh, IoError]:
    if not isinstance(raw, dict):
        return Result.err(IoError(code="io.mesh_type", message="Mesh file must be a JSON object"))

    vertices_obj = raw.get("vertices")
    faces_obj = raw.get("faces")
    if not isinstance(vertices_obj, list) or not isinstance(faces_obj, list):
        return Result.err(
            IoError(code="io.mesh_shape", message="Mesh JSON requires list fields: vertices, faces")
        )

    vertices: list[tuple[float, float, float]] = []
    for i, item in enumerate(vertices_obj):
        if not isinstance(item, list) or len(item) != 3:
            return Result.err(
                IoError(code="io.mesh_vertex", message=f"Invalid vertex format at index {i}")
            )
        vertices.append((float(item[0]), float(item[1]), float(item[2])))

    faces: list[tuple[int, int, int]] = []
    for i, item in enumerate(faces_obj):
        if not isinstance(item, list) or len(item) != 3:
            return Result.err(
                IoError(code="io.mesh_face", message=f"Invalid face format at index {i}")
            )
        faces.append((int(item[0]), int(item[1]), int(item[2])))

    return Result.ok(FabricationMesh(vertices=tuple(vertices), faces=tuple(faces)))


def _parse_obj_face_vertex(token: str, vertex_count: int) -> Result[int, IoError]:
    if token == "":
        return Result.err(IoError(code="io.obj.face_token", message="Empty OBJ face token"))
    fields = token.split("/")
    if len(fields) == 0 or fields[0] == "":
        return Result.err(IoError(code="io.obj.face_token", message=f"Invalid face token: {token}"))
    try:
        idx_raw = int(fields[0])
    except ValueError:
        return Result.err(
            IoError(code="io.obj.face_index", message=f"Invalid OBJ face index: {token}")
        )

    idx = idx_raw - 1 if idx_raw > 0 else vertex_count + idx_raw
    if idx < 0 or idx >= vertex_count:
        return Result.err(
            IoError(
                code="io.obj.face_oob",
                message=f"OBJ face index out of range: {idx_raw}",
            )
        )
    return Result.ok(idx)


def _load_obj_mesh(path: str) -> Result[FabricationMesh, IoError]:
    p = Path(path)
    if not p.exists():
        return Result.err(IoError(code="io.missing", message=f"Missing input file: {path}"))

    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []

    try:
        lines = p.read_text().splitlines()
    except OSError as exc:
        return Result.err(IoError(code="io.read", message=f"{path}: {exc}"))

    for line_no, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if line == "" or line.startswith("#"):
            continue
        if line.startswith("v "):
            parts = line.split()
            if len(parts) < 4:
                return Result.err(
                    IoError(code="io.obj.vertex", message=f"Invalid vertex at line {line_no}")
                )
            try:
                vertices.append((float(parts[1]), float(parts[2]), float(parts[3])))
            except ValueError:
                return Result.err(
                    IoError(
                        code="io.obj.vertex",
                        message=f"Invalid vertex numeric value at line {line_no}",
                    )
                )
            continue
        if line.startswith("f "):
            parts = line.split()[1:]
            if len(parts) < 3:
                return Result.err(
                    IoError(code="io.obj.face", message=f"Invalid face at line {line_no}")
                )
            idxs: list[int] = []
            for token in parts:
                idx_result = _parse_obj_face_vertex(token, len(vertices))
                if idx_result.is_err:
                    return Result.err(idx_result.error)
                idxs.append(idx_result.value)
            for i in range(1, len(idxs) - 1):
                faces.append((idxs[0], idxs[i], idxs[i + 1]))

    if len(vertices) == 0 or len(faces) == 0:
        return Result.err(
            IoError(code="io.obj.empty", message=f"OBJ has no vertices/faces: {path}")
        )

    return Result.ok(FabricationMesh(vertices=tuple(vertices), faces=tuple(faces)))


def _parse_skin(raw: object) -> Result[tuple[SkinWeights, LinkTree], IoError]:
    if not isinstance(raw, dict):
        return Result.err(IoError(code="io.skin_type", message="Skin file must be a JSON object"))

    link_names_obj = raw.get("link_names")
    weights_obj = raw.get("weights")
    parents_obj = raw.get("parents")

    if not isinstance(link_names_obj, list) or not all(isinstance(x, str) for x in link_names_obj):
        return Result.err(
            IoError(
                code="io.skin_links",
                message="link_names must be a list of strings",
            )
        )
    if not isinstance(weights_obj, list):
        return Result.err(IoError(code="io.skin_weights", message="weights must be a list"))
    if not isinstance(parents_obj, dict):
        return Result.err(IoError(code="io.skin_parents", message="parents must be a map"))

    link_names = tuple(link_names_obj)
    weights: list[tuple[float, ...]] = []
    for i, row in enumerate(weights_obj):
        if not isinstance(row, list):
            return Result.err(
                IoError(code="io.skin_weight_row", message=f"weights[{i}] must be a list")
            )
        weights.append(tuple(float(x) for x in row))

    nodes: list[LinkNode] = []
    for name in link_names:
        parent_obj = parents_obj.get(name)
        if parent_obj is not None and not isinstance(parent_obj, str):
            return Result.err(
                IoError(
                    code="io.skin_parent_type",
                    message=f"parents[{name}] must be string or null",
                )
            )
        nodes.append(LinkNode(name=name, parent=parent_obj))

    return Result.ok(
        (
            SkinWeights(link_names=link_names, weights=tuple(weights)),
            LinkTree(links=tuple(nodes)),
        )
    )


def _synth_single_root_skin(vertex_count: int) -> tuple[SkinWeights, LinkTree]:
    skin = SkinWeights(link_names=("root",), weights=tuple((1.0,) for _ in range(vertex_count)))
    links = LinkTree(links=(LinkNode(name="root", parent=None),))
    return (skin, links)


def load_input(mesh_path: str, skin_path: str | None) -> Result[MeshInputData, IoError]:
    mesh_ext = Path(mesh_path).suffix.lower()

    if mesh_ext in (".gltf", ".glb") and skin_path is None:
        return load_gltf_input(mesh_path)

    if mesh_ext == ".fbx":
        mesh = load_fbx_mesh(mesh_path)
    elif mesh_ext == ".obj":
        mesh = _load_obj_mesh(mesh_path)
    else:
        mesh_raw = _read_json(mesh_path)
        if mesh_raw.is_err:
            return Result.err(mesh_raw.error)
        mesh = _parse_mesh(mesh_raw.value)

    if mesh.is_err:
        return Result.err(mesh.error)

    if skin_path is None:
        skin_weights, links = _synth_single_root_skin(len(mesh.value.vertices))
        return Result.ok(MeshInputData(mesh=mesh.value, skin=skin_weights, links=links))

    skin_raw = _read_json(skin_path)
    if skin_raw.is_err:
        return Result.err(skin_raw.error)

    skin = _parse_skin(skin_raw.value)
    if skin.is_err:
        return Result.err(skin.error)

    skin_weights, links = skin.value
    return Result.ok(MeshInputData(mesh=mesh.value, skin=skin_weights, links=links))
