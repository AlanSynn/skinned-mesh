from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import numpy as np

from skinned_mesh.core.domain import FabricationMesh, LinkNode, LinkTree, MeshInputData, SkinWeights
from skinned_mesh.core.errors import IoError
from skinned_mesh.core.result import Result

_COMPONENT_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_COMPONENTS = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}


def _normalize_weights(weights: np.ndarray) -> np.ndarray:
    sums = np.sum(weights, axis=1, keepdims=True)
    safe = np.where(sums > 1e-12, sums, 1.0)
    return weights / safe


def _load_buffers(gltf: Any, source_path: str) -> Result[tuple[bytes, ...], IoError]:
    base = Path(source_path).parent
    blobs: list[bytes] = []
    for idx, buf in enumerate(gltf.buffers):
        uri = buf.uri
        if uri is None:
            blob = gltf.binary_blob()
            if blob is None:
                return Result.err(
                    IoError(code="io.gltf.buffer", message=f"Missing binary blob for buffer {idx}")
                )
            blobs.append(blob)
            continue
        if uri.startswith("data:"):
            payload = uri.split(",", maxsplit=1)[1]
            blobs.append(base64.b64decode(payload))
        else:
            p = base / uri
            if not p.exists():
                return Result.err(
                    IoError(code="io.gltf.buffer", message=f"Missing buffer file: {p}")
                )
            blobs.append(p.read_bytes())
    return Result.ok(tuple(blobs))


def _accessor_array(gltf: Any, buffers: tuple[bytes, ...], accessor_idx: int) -> np.ndarray:
    accessor = gltf.accessors[accessor_idx]
    buffer_view = gltf.bufferViews[accessor.bufferView]

    component_dtype = _COMPONENT_DTYPE[int(accessor.componentType)]
    num_components = _COMPONENTS[str(accessor.type)]
    item_size = np.dtype(component_dtype).itemsize * num_components

    data = buffers[int(buffer_view.buffer)]
    offset = int(getattr(buffer_view, "byteOffset", 0) or 0) + int(
        getattr(accessor, "byteOffset", 0) or 0
    )
    count = int(accessor.count)
    stride = int(getattr(buffer_view, "byteStride", 0) or 0)

    if stride == 0 or stride == item_size:
        arr = np.frombuffer(
            data,
            dtype=component_dtype,
            count=count * num_components,
            offset=offset,
        )
        arr = arr.reshape(count, num_components)
    else:
        raw = np.frombuffer(data, dtype=np.uint8, offset=offset, count=count * stride)
        rows = raw.reshape(count, stride)
        arr = np.frombuffer(
            rows[:, :item_size].reshape(-1).tobytes(),
            dtype=component_dtype,
        ).reshape(count, num_components)

    arr_f64 = arr.astype(np.float64)
    if bool(getattr(accessor, "normalized", False)) and component_dtype != np.float32:
        if component_dtype == np.uint8:
            arr_f64 = arr_f64 / 255.0
        elif component_dtype == np.uint16:
            arr_f64 = arr_f64 / 65535.0
    return arr_f64


def _tri_faces(indices: np.ndarray, mode: int | None) -> Result[np.ndarray, IoError]:
    triangles_mode = 4
    if mode is not None and int(mode) != triangles_mode:
        return Result.err(
            IoError(code="io.gltf.mode", message=f"Only TRIANGLES mode is supported, got {mode}")
        )

    flat = indices.reshape(-1)
    if flat.shape[0] % 3 != 0:
        return Result.err(
            IoError(code="io.gltf.indices", message="Index count is not a multiple of 3")
        )
    return Result.ok(flat.astype(np.int64).reshape(-1, 3))


def _build_parent_lookup(gltf: Any) -> dict[int, int | None]:
    parent: dict[int, int | None] = {i: None for i in range(len(gltf.nodes))}
    for idx, node in enumerate(gltf.nodes):
        children = getattr(node, "children", None)
        if children is None:
            continue
        for child_idx in children:
            parent[int(child_idx)] = idx
    return parent


def _load_skin(
    gltf: Any,
    primitive: Any,
    vertex_count: int,
    buffers: tuple[bytes, ...],
    skin_index: int,
) -> Result[tuple[SkinWeights, LinkTree], IoError]:
    skin = gltf.skins[skin_index]
    joints = [int(j) for j in skin.joints]
    if len(joints) == 0:
        return Result.err(IoError(code="io.gltf.skin", message="Skin has no joints"))

    joint_map = {node_idx: j for j, node_idx in enumerate(joints)}
    parents = _build_parent_lookup(gltf)

    link_names: list[str] = []
    nodes: list[LinkNode] = []
    for node_idx in joints:
        node = gltf.nodes[node_idx]
        name = node.name if node.name is not None and node.name != "" else f"joint_{node_idx}"

        p_idx = parents.get(node_idx)
        p_name: str | None = None
        while p_idx is not None:
            if p_idx in joint_map:
                p_node = gltf.nodes[p_idx]
                if p_node.name is not None and p_node.name != "":
                    p_name = p_node.name
                else:
                    p_name = f"joint_{p_idx}"
                break
            p_idx = parents.get(p_idx)

        link_names.append(name)
        nodes.append(LinkNode(name=name, parent=p_name))

    attrs = primitive.attributes
    joints_accessor = getattr(attrs, "JOINTS_0", None)
    weights_accessor = getattr(attrs, "WEIGHTS_0", None)
    if joints_accessor is None or weights_accessor is None:
        return Result.err(
            IoError(
                code="io.gltf.skin",
                message="Primitive is missing JOINTS_0/WEIGHTS_0 attributes",
            )
        )

    jraw = _accessor_array(gltf, buffers, int(joints_accessor)).astype(np.int64)
    wraw = _accessor_array(gltf, buffers, int(weights_accessor))
    if jraw.shape[0] != vertex_count or wraw.shape[0] != vertex_count:
        return Result.err(
            IoError(code="io.gltf.skin", message="JOINTS_0/WEIGHTS_0 count mismatch")
        )

    full = np.zeros((vertex_count, len(joints)), dtype=np.float64)
    cols = min(jraw.shape[1], wraw.shape[1])
    for c in range(cols):
        j_col = jraw[:, c]
        w_col = wraw[:, c]
        valid = (j_col >= 0) & (j_col < len(joints))
        ids = np.nonzero(valid)[0]
        full[ids, j_col[ids]] += w_col[ids]

    full = _normalize_weights(full)
    skin_weights = SkinWeights(
        link_names=tuple(link_names),
        weights=tuple(tuple(float(v) for v in row) for row in full),
    )
    return Result.ok((skin_weights, LinkTree(links=tuple(nodes))))


def load_gltf_input(path: str) -> Result[MeshInputData, IoError]:
    p = Path(path)
    if not p.exists():
        return Result.err(IoError(code="io.missing", message=f"Missing input file: {path}"))

    try:
        from pygltflib import GLTF2  # type: ignore[import-untyped]
    except ImportError as exc:  # pragma: no cover - import guard
        return Result.err(
            IoError(code="io.gltf.dep", message=f"pygltflib is required for glTF loading: {exc}")
        )

    try:
        gltf = GLTF2().load(path)
    except Exception as exc:
        return Result.err(IoError(code="io.gltf.load", message=f"{path}: {exc}"))

    buffers = _load_buffers(gltf, path)
    if buffers.is_err:
        return Result.err(buffers.error)

    if gltf.meshes is None or len(gltf.meshes) == 0:
        return Result.err(IoError(code="io.gltf.mesh", message="glTF has no meshes"))

    mesh_idx = 0
    node_idx = None
    for idx, node in enumerate(gltf.nodes):
        if node.mesh is not None:
            mesh_idx = int(node.mesh)
            node_idx = idx
            break

    primitive = gltf.meshes[mesh_idx].primitives[0]
    pos_idx = getattr(primitive.attributes, "POSITION", None)
    if pos_idx is None:
        return Result.err(IoError(code="io.gltf.position", message="Primitive missing POSITION"))

    positions = _accessor_array(gltf, buffers.value, int(pos_idx))[:, :3]

    if primitive.indices is not None:
        idx_arr = _accessor_array(gltf, buffers.value, int(primitive.indices)).reshape(-1)
    else:
        idx_arr = np.arange(positions.shape[0], dtype=np.int64)
    faces_result = _tri_faces(idx_arr, primitive.mode)
    if faces_result.is_err:
        return Result.err(faces_result.error)

    mesh = FabricationMesh(
        vertices=tuple((float(v[0]), float(v[1]), float(v[2])) for v in positions),
        faces=tuple((int(f[0]), int(f[1]), int(f[2])) for f in faces_result.value),
    )

    skin_idx = None
    if node_idx is not None and gltf.nodes[node_idx].skin is not None:
        skin_idx = int(gltf.nodes[node_idx].skin)
    elif gltf.skins is not None and len(gltf.skins) > 0:
        skin_idx = 0

    if skin_idx is None:
        return Result.err(IoError(code="io.gltf.skin", message="glTF has no skin definition"))

    skin = _load_skin(
        gltf=gltf,
        primitive=primitive,
        vertex_count=positions.shape[0],
        buffers=buffers.value,
        skin_index=skin_idx,
    )
    if skin.is_err:
        return Result.err(skin.error)

    return Result.ok(MeshInputData(mesh=mesh, skin=skin.value[0], links=skin.value[1]))
