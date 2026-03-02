from __future__ import annotations

import numpy as np

from skinned_mesh.algorithms.scale_axis_medial import MedialPoint
from skinned_mesh.core.domain import FabricationMesh, Transition


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n <= 1e-12:
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return v / n


def _point_line_distance(point: np.ndarray, line_point: np.ndarray, line_dir: np.ndarray) -> float:
    diff = point - line_point
    cross = np.cross(diff, line_dir)
    return float(np.linalg.norm(cross))


def choose_joint_center(
    candidates: tuple[MedialPoint, ...],
    transition: Transition,
) -> np.ndarray | None:
    if len(candidates) == 0:
        return None

    c = np.asarray(transition.center, dtype=np.float64)
    n = _normalize(np.asarray(transition.normal, dtype=np.float64))

    best: np.ndarray | None = None
    best_key: tuple[float, float] | None = None
    for p in candidates:
        pt = np.asarray(p.point3d, dtype=np.float64)
        dist = _point_line_distance(pt, c, n)
        key = (dist, -p.radius)
        if best_key is None or key < best_key:
            best_key = key
            best = pt

    return best


def _fibonacci_directions(count: int) -> np.ndarray:
    idx = np.arange(count, dtype=np.float64)
    phi = (1.0 + np.sqrt(5.0)) * 0.5
    theta = 2.0 * np.pi * idx / phi
    z = 1.0 - 2.0 * (idx + 0.5) / count
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    dirs = np.column_stack([x, y, z])
    return np.asarray(dirs, dtype=np.float64)


def _ray_triangle_distances(
    origin: np.ndarray,
    direction: np.ndarray,
    triangles: np.ndarray,
) -> np.ndarray:
    eps = 1e-9
    v0 = triangles[:, 0, :]
    v1 = triangles[:, 1, :]
    v2 = triangles[:, 2, :]

    edge1 = v1 - v0
    edge2 = v2 - v0
    h = np.cross(np.broadcast_to(direction[None, :], edge2.shape), edge2)
    a = np.einsum("ij,ij->i", edge1, h)

    valid = np.abs(a) > eps
    f = np.zeros_like(a)
    f[valid] = 1.0 / a[valid]

    s = origin[None, :] - v0
    u = f * np.einsum("ij,ij->i", s, h)

    q = np.cross(s, edge1)
    v = f * np.einsum("ij,ij->i", np.broadcast_to(direction[None, :], q.shape), q)
    t = f * np.einsum("ij,ij->i", edge2, q)

    mask = valid & (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & ((u + v) <= 1.0) & (t > eps)
    hits = np.where(mask, t, np.inf)
    return hits


def estimate_rmax(
    mesh: FabricationMesh,
    center: np.ndarray,
    direction_count: int,
) -> float:
    if len(mesh.faces) == 0:
        return 0.0

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    triangles = vertices[faces]

    directions = _fibonacci_directions(max(direction_count, 8))
    best = np.inf
    for d in directions:
        dn = _normalize(d)
        forward = _ray_triangle_distances(center, dn, triangles)
        backward = _ray_triangle_distances(center, -dn, triangles)
        fmin = float(np.min(forward))
        bmin = float(np.min(backward))
        if np.isfinite(fmin) and np.isfinite(bmin):
            best = min(best, 0.5 * (fmin + bmin))

    if not np.isfinite(best):
        best = float(np.min(np.linalg.norm(vertices - center[None, :], axis=1)))
    return max(best, 0.0)
