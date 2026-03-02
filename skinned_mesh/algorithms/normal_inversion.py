from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse  # type: ignore[import-untyped]
from scipy.sparse import linalg as spla  # type: ignore[import-untyped]

from skinned_mesh.core.domain import FabricationMesh
from skinned_mesh.core.result import ErrorInfo, Result


@dataclass(frozen=True)
class NormalInversionInfo:
    iterations: int
    applied: bool


def _normalize_rows(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=1, keepdims=True)
    safe = np.where(n > 1e-12, n, 1.0)
    out = v / safe
    out[n[:, 0] <= 1e-12] = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return out


def _vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)

    accum = np.zeros_like(vertices, dtype=np.float64)
    for corner in range(3):
        np.add.at(accum, faces[:, corner], face_normals)
    return _normalize_rows(accum)


def _cotangent(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    cross = np.linalg.norm(np.cross(a, b), axis=1)
    dot = np.einsum("ij,ij->i", a, b)
    safe = np.where(cross > 1e-12, cross, 1e-12)
    return np.asarray(dot / safe, dtype=np.float64)


def _cotangent_laplacian(vertices: np.ndarray, faces: np.ndarray) -> sparse.csr_matrix:
    i = faces[:, 0]
    j = faces[:, 1]
    k = faces[:, 2]

    vi = vertices[i]
    vj = vertices[j]
    vk = vertices[k]

    cot_i = _cotangent(vj - vi, vk - vi)
    cot_j = _cotangent(vk - vj, vi - vj)
    cot_k = _cotangent(vi - vk, vj - vk)

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    def add_edge(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> None:
        for aa, bb, ww in zip(a.tolist(), b.tolist(), w.tolist(), strict=True):
            wt = 0.5 * float(ww)
            rows.extend([aa, bb, aa, bb])
            cols.extend([bb, aa, aa, bb])
            vals.extend([-wt, -wt, wt, wt])

    add_edge(i, j, cot_k)
    add_edge(j, k, cot_i)
    add_edge(k, i, cot_j)

    n = vertices.shape[0]
    mat = sparse.coo_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)
    return mat.tocsr()


def _load_target_normals(path: str, vertex_count: int) -> Result[np.ndarray, ErrorInfo]:
    p = Path(path)
    if not p.exists():
        return Result.err(ErrorInfo(code="normal.missing", message=f"Missing normal map: {path}"))

    ext = p.suffix.lower()
    normals: np.ndarray
    try:
        if ext == ".npy":
            normals = np.asarray(np.load(p), dtype=np.float64)
        elif ext == ".npz":
            payload = np.load(p)
            key = "normals" if "normals" in payload else payload.files[0]
            normals = np.asarray(payload[key], dtype=np.float64)
        else:
            obj = json.loads(p.read_text())
            if isinstance(obj, dict):
                data = obj.get("normals")
            else:
                data = obj
            normals = np.asarray(data, dtype=np.float64)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        return Result.err(ErrorInfo(code="normal.invalid", message=str(exc)))

    if normals.ndim != 2 or normals.shape[1] != 3:
        return Result.err(
            ErrorInfo(code="normal.shape", message="normal map must have shape (N, 3)")
        )
    if normals.shape[0] != vertex_count:
        return Result.err(
            ErrorInfo(
                code="normal.vertex_count",
                message=(
                    f"normal map vertex count mismatch: expected {vertex_count}, "
                    f"got {normals.shape[0]}"
                ),
            )
        )

    return Result.ok(_normalize_rows(normals))


def invert_normal_mapping_weighted_ls(
    mesh: FabricationMesh,
    normal_map_path: str | None,
    iterations: int = 0,
) -> Result[tuple[FabricationMesh, NormalInversionInfo], ErrorInfo]:
    if normal_map_path is None:
        return Result.ok((mesh, NormalInversionInfo(iterations=0, applied=False)))

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if vertices.shape[0] == 0 or faces.shape[0] == 0:
        return Result.err(ErrorInfo(code="normal.empty", message="Mesh is empty"))

    target = _load_target_normals(normal_map_path, vertex_count=vertices.shape[0])
    if target.is_err:
        return Result.err(target.error)

    iters = 4 if iterations <= 0 else iterations
    lap = _cotangent_laplacian(vertices, faces)
    n = vertices.shape[0]
    eye = sparse.eye(3 * n, format="csr", dtype=np.float64)
    jac = sparse.kron(sparse.eye(3, format="csr", dtype=np.float64), lap, format="csr")

    lambda_p = 1e-3
    lambda_n = 1.0
    lhs = lambda_p * eye + lambda_n * (jac.T @ jac)

    current = vertices.copy()
    for _ in range(iters):
        normals_now = _vertex_normals(current, faces)
        residual = (target.value - normals_now).reshape(-1)
        rhs = lambda_n * (jac.T @ residual)
        try:
            delta = spla.spsolve(lhs, rhs)
        except Exception as exc:  # pragma: no cover - sparse solver failure
            return Result.err(ErrorInfo(code="normal.solve", message=str(exc)))

        step = delta.reshape(n, 3)
        max_step = float(np.max(np.linalg.norm(step, axis=1)))
        if max_step > 0.25:
            step *= 0.25 / max_step
        current = current + step

    out_mesh = FabricationMesh(
        vertices=tuple((float(v[0]), float(v[1]), float(v[2])) for v in current),
        faces=mesh.faces,
    )
    return Result.ok((out_mesh, NormalInversionInfo(iterations=iters, applied=True)))
