from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import Voronoi  # type: ignore[import-untyped]

from skinned_mesh.core.domain import FabricationMesh, Transition


@dataclass(frozen=True)
class MedialPoint:
    point3d: tuple[float, float, float]
    radius: float


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n <= 1e-12:
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return v / n


def plane_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = _normalize(normal)
    seed = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(n, seed))) > 0.9:
        seed = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u = _normalize(np.cross(n, seed))
    v = _normalize(np.cross(n, u))
    return (u, v)


def _segment_plane_intersection(
    a: np.ndarray,
    b: np.ndarray,
    plane_point: np.ndarray,
    plane_normal: np.ndarray,
) -> np.ndarray | None:
    da = float(np.dot(a - plane_point, plane_normal))
    db = float(np.dot(b - plane_point, plane_normal))

    eps = 1e-9
    if abs(da) <= eps and abs(db) <= eps:
        return a
    if da * db > 0.0:
        return None

    denom = da - db
    if abs(denom) <= eps:
        return None

    t = da / (da - db)
    if t < -eps or t > 1.0 + eps:
        return None
    return np.asarray(a + t * (b - a), dtype=np.float64)


def mesh_plane_intersections(
    mesh: FabricationMesh,
    transition: Transition,
) -> np.ndarray:
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)

    c = np.asarray(transition.center, dtype=np.float64)
    n = _normalize(np.asarray(transition.normal, dtype=np.float64))

    points: list[np.ndarray] = []
    for i, j, k in faces:
        tri = (vertices[i], vertices[j], vertices[k])
        edges = ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0]))
        local_hits: list[np.ndarray] = []
        for a, b in edges:
            hit = _segment_plane_intersection(a, b, c, n)
            if hit is not None:
                local_hits.append(hit)

        if len(local_hits) >= 2:
            points.extend(local_hits[:2])

    if len(points) == 0:
        return np.empty((0, 3), dtype=np.float64)

    arr = np.vstack(points)
    rounded = np.round(arr, decimals=6)
    _, unique_idx = np.unique(rounded, axis=0, return_index=True)
    return arr[np.sort(unique_idx)]


def ordered_cross_section_polygon(
    points3d: np.ndarray,
    center: np.ndarray,
    normal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if points3d.shape[0] < 3:
        return (
            np.empty((0, 2), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
        )

    u, v = plane_basis(normal)
    rel = points3d - center[None, :]
    points2d = np.column_stack([rel @ u, rel @ v])

    centroid2d = np.mean(points2d, axis=0)
    angles = np.arctan2(points2d[:, 1] - centroid2d[1], points2d[:, 0] - centroid2d[0])
    order = np.argsort(angles)
    return points2d[order], points3d[order]


def sample_polygon_boundary(poly2d: np.ndarray, sample_count: int) -> np.ndarray:
    if poly2d.shape[0] < 3:
        return np.empty((0, 2), dtype=np.float64)

    closed = np.vstack([poly2d, poly2d[0]])
    seg = closed[1:] - closed[:-1]
    seg_len = np.linalg.norm(seg, axis=1)
    perimeter = float(np.sum(seg_len))
    if perimeter <= 1e-12:
        return np.empty((0, 2), dtype=np.float64)

    ts = np.linspace(0.0, perimeter, num=sample_count, endpoint=False, dtype=np.float64)
    samples: list[np.ndarray] = []
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])

    for t in ts:
        edge_idx = int(np.searchsorted(cum, t, side="right") - 1)
        edge_idx = min(max(edge_idx, 0), len(seg_len) - 1)
        local = t - cum[edge_idx]
        ratio = local / max(seg_len[edge_idx], 1e-12)
        p = closed[edge_idx] + ratio * seg[edge_idx]
        samples.append(p)

    return np.vstack(samples)


def _point_in_polygon(point: np.ndarray, poly: np.ndarray) -> bool:
    x, y = float(point[0]), float(point[1])
    inside = False
    n = poly.shape[0]
    for i in range(n):
        j = (i + 1) % n
        xi, yi = float(poly[i, 0]), float(poly[i, 1])
        xj, yj = float(poly[j, 0]), float(poly[j, 1])
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / max(yj - yi, 1e-12) + xi
        )
        if intersects:
            inside = not inside
    return inside


def compute_medial_axis_points(
    poly2d: np.ndarray,
    center: np.ndarray,
    normal: np.ndarray,
    boundary_samples: int,
) -> tuple[MedialPoint, ...]:
    if poly2d.shape[0] < 3:
        return tuple()

    boundary = sample_polygon_boundary(poly2d, sample_count=boundary_samples)
    if boundary.shape[0] < 4:
        return tuple()

    vor = Voronoi(boundary)
    u, v = plane_basis(normal)
    medial: list[MedialPoint] = []

    for vertex in vor.vertices:
        if not _point_in_polygon(vertex, poly2d):
            continue
        d = np.linalg.norm(boundary - vertex[None, :], axis=1)
        radius = float(np.min(d))
        if radius <= 1e-8:
            continue
        p3 = center + vertex[0] * u + vertex[1] * v
        medial.append(
            MedialPoint(
                point3d=(float(p3[0]), float(p3[1]), float(p3[2])),
                radius=radius,
            )
        )

    return tuple(medial)
