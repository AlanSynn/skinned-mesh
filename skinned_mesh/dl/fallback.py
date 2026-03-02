from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from skinned_mesh.core.errors import IoError
from skinned_mesh.core.result import Result
from skinned_mesh.dl.mesh_utils import load_mesh_vertices
from skinned_mesh.dl.spec import BackendKind, PredictedSkinArtifact


def _backend_alpha(backend: BackendKind) -> float:
    if backend == "riganything":
        return 26.0
    if backend == "unirig":
        return 30.0
    return 20.0


def _backend_top_k(backend: BackendKind) -> int:
    if backend == "riganything":
        return 5
    if backend == "unirig":
        return 4
    return 4


def _make_joint_positions(
    vertices: NDArray[np.float64],
    joint_count: int,
    seed: int,
    mode: Literal["riganything", "unirig", "magicarticulate"],
) -> NDArray[np.float64]:
    rng = np.random.default_rng(seed)
    centered = vertices - np.mean(vertices, axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    axis0 = vh[0]
    axis1 = vh[1] if vh.shape[0] > 1 else np.array([0.0, 1.0, 0.0], dtype=np.float64)

    proj0 = centered @ axis0
    lo, hi = np.quantile(proj0, 0.02), np.quantile(proj0, 0.98)
    t = np.linspace(lo, hi, num=joint_count, dtype=np.float64)

    amp = 0.0
    if mode == "unirig":
        amp = 0.03
    elif mode == "magicarticulate":
        amp = 0.02
    phase = rng.uniform(0.0, 2.0 * np.pi)
    wiggle = amp * np.sin(np.linspace(0.0, 2.0 * np.pi, num=joint_count) + phase)

    center = np.mean(vertices, axis=0, keepdims=True)
    joints = center + t[:, None] * axis0[None, :] + wiggle[:, None] * axis1[None, :]
    return np.asarray(joints, dtype=np.float64)


def _weights_from_joints(
    vertices: NDArray[np.float64],
    joints: NDArray[np.float64],
    alpha: float,
    top_k: int,
) -> NDArray[np.float64]:
    bbox_min = np.min(vertices, axis=0)
    bbox_max = np.max(vertices, axis=0)
    scale = max(float(np.linalg.norm(bbox_max - bbox_min)), 1e-8)

    dist = np.linalg.norm(vertices[:, None, :] - joints[None, :, :], axis=2) / scale
    raw = np.exp(-alpha * dist)

    if top_k < raw.shape[1]:
        keep_idx = np.argpartition(raw, kth=raw.shape[1] - top_k, axis=1)[:, -top_k:]
        mask = np.zeros_like(raw, dtype=bool)
        np.put_along_axis(mask, keep_idx, True, axis=1)
        raw = np.where(mask, raw, 0.0)

    raw = np.clip(raw, 0.0, None)
    row_sum = np.sum(raw, axis=1, keepdims=True)
    row_sum[row_sum <= 1e-12] = 1.0
    normalized = raw / row_sum
    return np.asarray(normalized, dtype=np.float64)


def generate_fallback_skin_json(
    backend: BackendKind,
    mesh_path: str,
    output_skin_json_path: str,
    seed: int,
    joint_count: int,
) -> Result[str, IoError]:
    if joint_count < 2:
        return Result.err(
            IoError(code="io.fallback_joint_count", message="fallback joint_count must be >= 2")
        )

    mesh = load_mesh_vertices(mesh_path)
    if mesh.is_err:
        return Result.err(mesh.error)

    vertices = mesh.value.astype(np.float64)
    joints = _make_joint_positions(vertices, joint_count=joint_count, seed=seed, mode=backend)
    weights = _weights_from_joints(
        vertices,
        joints,
        alpha=_backend_alpha(backend),
        top_k=_backend_top_k(backend),
    )

    link_names = [f"joint_{i}" for i in range(joint_count)]
    parents: dict[str, str | None] = {}
    for i, name in enumerate(link_names):
        parents[name] = None if i == 0 else link_names[i - 1]

    payload = {
        "link_names": link_names,
        "parents": parents,
        "weights": weights.tolist(),
    }
    out = Path(output_skin_json_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload))
    return Result.ok(str(out))


def fallback_artifact(
    backend: BackendKind,
    mesh_path: str,
    output_dir: str,
    seed: int,
    joint_count: int,
    reason: str,
) -> Result[PredictedSkinArtifact, IoError]:
    skin_path = Path(output_dir) / f"skin_fallback_{backend}.json"
    generated = generate_fallback_skin_json(
        backend=backend,
        mesh_path=mesh_path,
        output_skin_json_path=str(skin_path),
        seed=seed,
        joint_count=joint_count,
    )
    if generated.is_err:
        return Result.err(generated.error)
    return Result.ok(
        PredictedSkinArtifact(
            backend=backend,
            skin_json_path=generated.value,
            raw_prediction_path=None,
            notes=(f"fallback_reason={reason}",),
        )
    )
