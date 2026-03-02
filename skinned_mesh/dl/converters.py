from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from skinned_mesh.core.errors import IoError
from skinned_mesh.core.result import Result
from skinned_mesh.dl.mesh_utils import load_mesh_vertices


@dataclass(frozen=True)
class RigText:
    joint_names: tuple[str, ...]
    joints_xyz: NDArray[np.float64]
    parents_by_name: dict[str, str | None]


def _write_skin_json(
    skin_json_path: str,
    link_names: tuple[str, ...],
    parents: dict[str, str | None],
    weights: NDArray[np.float64],
) -> Result[str, IoError]:
    if weights.ndim != 2:
        return Result.err(
            IoError(code="io.skin_shape", message=f"Expected 2D weights, got {weights.ndim}D")
        )

    if weights.shape[1] != len(link_names):
        return Result.err(
            IoError(
                code="io.skin_dim",
                message=(
                    "Weights second dim mismatch links: "
                    f"{weights.shape[1]} vs {len(link_names)}"
                ),
            )
        )

    safe = np.clip(weights.astype(np.float64), 0.0, None)
    row_sum = np.sum(safe, axis=1, keepdims=True)
    row_sum[row_sum <= 1e-12] = 1.0
    normalized = safe / row_sum

    payload = {
        "link_names": list(link_names),
        "parents": {name: parents[name] for name in link_names},
        "weights": normalized.tolist(),
    }

    p = Path(skin_json_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload))
    return Result.ok(str(p))


def convert_riganything_npz_to_skin_json(
    npz_path: str,
    skin_json_path: str,
) -> Result[str, IoError]:
    path = Path(npz_path)
    if not path.exists():
        return Result.err(IoError(code="io.missing", message=f"Missing npz: {npz_path}"))

    data = np.load(path, allow_pickle=True)
    if "joints" not in data or "parents" not in data or "skinning_weights" not in data:
        return Result.err(
            IoError(
                code="io.riganything_keys",
                message="RigAnything npz missing one of: joints, parents, skinning_weights",
            )
        )

    joints = np.asarray(data["joints"], dtype=np.float64)
    parents_raw = np.asarray(data["parents"])  # may be int/object
    weights = np.asarray(data["skinning_weights"], dtype=np.float64)

    joint_count = int(joints.shape[0])
    link_names = tuple(f"joint_{i}" for i in range(joint_count))

    if weights.shape[0] == joint_count and weights.shape[1] != joint_count:
        weights = weights.T
    if weights.shape[1] != joint_count:
        return Result.err(
            IoError(
                code="io.riganything_weight_shape",
                message=(
                    "Unexpected skinning_weights shape "
                    f"{weights.shape} for {joint_count} joints"
                ),
            )
        )

    parents: dict[str, str | None] = {}
    for i in range(joint_count):
        p_raw = int(parents_raw[i]) if i < len(parents_raw) else i
        if p_raw < 0 or p_raw == i or p_raw >= joint_count:
            parents[link_names[i]] = None
        else:
            parents[link_names[i]] = link_names[p_raw]

    root_count = sum(1 for v in parents.values() if v is None)
    if root_count == 0 and joint_count > 0:
        parents[link_names[0]] = None

    return _write_skin_json(skin_json_path, link_names, parents, weights)


def convert_unirig_npz_to_skin_json(
    npz_path: str,
    skin_json_path: str,
) -> Result[str, IoError]:
    path = Path(npz_path)
    if not path.exists():
        return Result.err(IoError(code="io.missing", message=f"Missing npz: {npz_path}"))

    data = np.load(path, allow_pickle=True)
    if "skin" not in data:
        return Result.err(IoError(code="io.unirig_keys", message="UniRig npz missing skin"))

    skin = np.asarray(data["skin"], dtype=np.float64)

    names_raw = data["names"] if "names" in data else None
    parents_raw = data["parents"] if "parents" in data else None

    if names_raw is not None:
        names_list = [str(x) for x in list(np.asarray(names_raw, dtype=object))]
    else:
        names_list = []

    if parents_raw is None:
        joint_count = skin.shape[1] if skin.ndim == 2 else 0
        parents_idx: list[int | None] = [None] + [0] * max(0, joint_count - 1)
    else:
        parents_np = np.asarray(parents_raw, dtype=object)
        parents_idx = []
        for v in parents_np:
            if v is None:
                parents_idx.append(None)
            else:
                iv = int(v)
                parents_idx.append(None if iv < 0 else iv)
        joint_count = len(parents_idx)

    if len(names_list) != joint_count:
        names_list = [f"joint_{i}" for i in range(joint_count)]

    if skin.ndim != 2:
        return Result.err(IoError(code="io.unirig_skin_shape", message="UniRig skin must be 2D"))

    if skin.shape[1] == joint_count:
        weights = skin
    elif skin.shape[0] == joint_count:
        weights = skin.T
    else:
        return Result.err(
            IoError(
                code="io.unirig_weight_shape",
                message=f"Unexpected UniRig skin shape {skin.shape} for {joint_count} joints",
            )
        )

    link_names = tuple(names_list)
    parents: dict[str, str | None] = {}
    for idx, name in enumerate(link_names):
        p_idx = parents_idx[idx]
        if p_idx is None or p_idx < 0 or p_idx >= len(link_names) or p_idx == idx:
            parents[name] = None
        else:
            parents[name] = link_names[p_idx]

    root_count = sum(1 for v in parents.values() if v is None)
    if root_count == 0 and len(link_names) > 0:
        parents[link_names[0]] = None

    return _write_skin_json(skin_json_path, link_names, parents, weights)


def parse_magic_rig_txt(path: str) -> Result[RigText, IoError]:
    p = Path(path)
    if not p.exists():
        return Result.err(IoError(code="io.missing", message=f"Missing rig txt: {path}"))

    joints_name: list[str] = []
    joints_xyz: list[tuple[float, float, float]] = []
    parents: dict[str, str | None] = {}
    root_name: str | None = None

    for line in p.read_text().splitlines():
        s = line.strip()
        if s == "":
            continue
        parts = s.split()
        head = parts[0]
        if head == "joints" and len(parts) >= 5:
            name = parts[1]
            joints_name.append(name)
            joints_xyz.append((float(parts[2]), float(parts[3]), float(parts[4])))
            if name not in parents:
                parents[name] = None
        elif head == "root" and len(parts) >= 2:
            root_name = parts[1]
            parents[root_name] = None
        elif head == "hier" and len(parts) >= 3:
            parent = parts[1]
            child = parts[2]
            if child == parent:
                parents[child] = None
            else:
                parents[child] = parent

    if len(joints_name) == 0:
        return Result.err(IoError(code="io.magic_empty", message=f"No joints in {path}"))

    if root_name is None:
        root_name = joints_name[0]
        parents[root_name] = None

    for name in joints_name:
        parents.setdefault(name, None)

    return Result.ok(
        RigText(
            joint_names=tuple(joints_name),
            joints_xyz=np.asarray(joints_xyz, dtype=np.float64),
            parents_by_name=parents,
        )
    )


def convert_magic_txt_to_skin_json(
    rig_txt_path: str,
    mesh_path: str,
    skin_json_path: str,
    top_k: int = 4,
) -> Result[str, IoError]:
    rig = parse_magic_rig_txt(rig_txt_path)
    if rig.is_err:
        return Result.err(rig.error)

    mesh = load_mesh_vertices(mesh_path)
    if mesh.is_err:
        return Result.err(mesh.error)

    joints = rig.value.joints_xyz
    vertices = mesh.value

    if joints.shape[0] == 0:
        return Result.err(IoError(code="io.magic_no_joint", message="No joints to skin"))

    bbox_min = np.min(vertices, axis=0)
    bbox_max = np.max(vertices, axis=0)
    diag = float(np.linalg.norm(bbox_max - bbox_min))
    scale = max(diag, 1e-6)

    dist = np.linalg.norm(vertices[:, None, :] - joints[None, :, :], axis=2)
    dist = dist / scale
    alpha = 18.0
    raw = np.exp(-alpha * dist)

    if top_k < raw.shape[1]:
        idx = np.argpartition(raw, kth=raw.shape[1] - top_k, axis=1)
        mask = np.zeros_like(raw, dtype=bool)
        keep = idx[:, -top_k:]
        np.put_along_axis(mask, keep, True, axis=1)
        raw = np.where(mask, raw, 0.0)

    link_names = rig.value.joint_names
    return _write_skin_json(
        skin_json_path=skin_json_path,
        link_names=link_names,
        parents=rig.value.parents_by_name,
        weights=raw,
    )
