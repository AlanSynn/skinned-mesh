from __future__ import annotations

from math import pi

import numpy as np
from numpy.typing import NDArray

from skinned_mesh.core.domain import FabricationMesh, Vector3
from skinned_mesh.geometry.mesh_ops import from_arrays


def _normalize(v: NDArray[np.float64]) -> NDArray[np.float64]:
    n = float(np.linalg.norm(v))
    if n <= 1e-12:
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return v / n


def _orthonormal_basis(
    axis: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    axis_n = _normalize(axis)
    seed = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(axis_n, seed))) > 0.9:
        seed = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u = _normalize(np.cross(axis_n, seed))
    v = _normalize(np.cross(axis_n, u))
    return (u, v)


def sphere_mesh(
    center: Vector3,
    radius: float,
    lat_steps: int = 20,
    lon_steps: int = 40,
) -> FabricationMesh:
    if radius <= 0.0:
        return FabricationMesh(vertices=tuple(), faces=tuple())

    lats = np.linspace(0.0, pi, lat_steps + 1, dtype=np.float64)
    lons = np.linspace(0.0, 2.0 * pi, lon_steps, endpoint=False, dtype=np.float64)
    sin_lat = np.sin(lats)
    cos_lat = np.cos(lats)
    sin_lon = np.sin(lons)
    cos_lon = np.cos(lons)

    x = radius * np.outer(sin_lat, cos_lon)
    y = radius * np.outer(sin_lat, sin_lon)
    z = radius * np.outer(cos_lat, np.ones_like(lons))

    pts = np.stack([x, y, z], axis=2).reshape(-1, 3)
    center_np = np.asarray(center, dtype=np.float64)
    pts = pts + center_np[None, :]

    faces: list[tuple[int, int, int]] = []
    row = lon_steps
    for i in range(lat_steps):
        for j in range(lon_steps):
            a = i * row + j
            b = i * row + ((j + 1) % lon_steps)
            c = (i + 1) * row + j
            d = (i + 1) * row + ((j + 1) % lon_steps)
            if i != 0:
                faces.append((a, c, b))
            if i != lat_steps - 1:
                faces.append((b, c, d))

    return from_arrays(pts.astype(np.float64), np.asarray(faces, dtype=np.int64))


def cylinder_mesh(
    center: Vector3,
    axis: Vector3,
    radius: float,
    height: float,
    segments: int = 40,
    capped: bool = True,
) -> FabricationMesh:
    if radius <= 0.0 or height <= 0.0:
        return FabricationMesh(vertices=tuple(), faces=tuple())

    axis_np = _normalize(np.asarray(axis, dtype=np.float64))
    u, v = _orthonormal_basis(axis_np)
    c = np.asarray(center, dtype=np.float64)

    angles = np.linspace(0.0, 2.0 * pi, segments, endpoint=False, dtype=np.float64)
    circle = (
        np.cos(angles)[:, None] * u[None, :] + np.sin(angles)[:, None] * v[None, :]
    ) * radius

    half = 0.5 * height
    bottom = c[None, :] - half * axis_np[None, :] + circle
    top = c[None, :] + half * axis_np[None, :] + circle

    vertices = np.vstack([bottom, top])
    faces: list[tuple[int, int, int]] = []

    for i in range(segments):
        j = (i + 1) % segments
        b0 = i
        b1 = j
        t0 = segments + i
        t1 = segments + j
        faces.append((b0, t0, b1))
        faces.append((b1, t0, t1))

    if capped:
        bottom_center_idx = vertices.shape[0]
        top_center_idx = vertices.shape[0] + 1
        vertices = np.vstack([
            vertices,
            (c - half * axis_np),
            (c + half * axis_np),
        ])
        for i in range(segments):
            j = (i + 1) % segments
            faces.append((bottom_center_idx, j, i))
            faces.append((top_center_idx, segments + i, segments + j))

    return from_arrays(vertices.astype(np.float64), np.asarray(faces, dtype=np.int64))


def torus_mesh(
    center: Vector3,
    axis: Vector3,
    major_radius: float,
    minor_radius: float,
    major_segments: int = 48,
    minor_segments: int = 24,
) -> FabricationMesh:
    if major_radius <= 0.0 or minor_radius <= 0.0:
        return FabricationMesh(vertices=tuple(), faces=tuple())

    axis_np = _normalize(np.asarray(axis, dtype=np.float64))
    u, v = _orthonormal_basis(axis_np)
    c = np.asarray(center, dtype=np.float64)

    a = np.linspace(0.0, 2.0 * pi, major_segments, endpoint=False, dtype=np.float64)
    b = np.linspace(0.0, 2.0 * pi, minor_segments, endpoint=False, dtype=np.float64)
    aa, bb = np.meshgrid(a, b, indexing="ij")

    ring_dir = np.cos(aa)[..., None] * u[None, None, :] + np.sin(aa)[..., None] * v[None, None, :]
    radial = np.cos(bb)[..., None] * ring_dir
    normal = np.sin(bb)[..., None] * axis_np[None, None, :]

    pts = c[None, None, :] + major_radius * ring_dir + minor_radius * (radial + normal)
    vertices = pts.reshape(-1, 3)

    faces: list[tuple[int, int, int]] = []
    for i in range(major_segments):
        ni = (i + 1) % major_segments
        for j in range(minor_segments):
            nj = (j + 1) % minor_segments
            a0 = i * minor_segments + j
            a1 = i * minor_segments + nj
            b0 = ni * minor_segments + j
            b1 = ni * minor_segments + nj
            faces.append((a0, b0, a1))
            faces.append((a1, b0, b1))

    return from_arrays(vertices.astype(np.float64), np.asarray(faces, dtype=np.int64))


def box_mesh(
    center: Vector3,
    axis: Vector3,
    width: float,
    height: float,
    depth: float,
) -> FabricationMesh:
    if width <= 0.0 or height <= 0.0 or depth <= 0.0:
        return FabricationMesh(vertices=tuple(), faces=tuple())

    a = _normalize(np.asarray(axis, dtype=np.float64))
    u, v = _orthonormal_basis(a)
    c = np.asarray(center, dtype=np.float64)

    hw = 0.5 * width
    hh = 0.5 * height
    hd = 0.5 * depth

    corners = []
    for sw in (-1.0, 1.0):
        for sh in (-1.0, 1.0):
            for sd in (-1.0, 1.0):
                p = c + sw * hw * u + sh * hh * v + sd * hd * a
                corners.append(p)

    vertices = np.asarray(corners, dtype=np.float64)
    faces = np.asarray(
        [
            (0, 4, 6),
            (0, 6, 2),
            (1, 3, 7),
            (1, 7, 5),
            (0, 1, 5),
            (0, 5, 4),
            (2, 6, 7),
            (2, 7, 3),
            (0, 2, 3),
            (0, 3, 1),
            (4, 5, 7),
            (4, 7, 6),
        ],
        dtype=np.int64,
    )
    return from_arrays(vertices, faces)
