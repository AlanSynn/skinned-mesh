from __future__ import annotations

from math import cos, pi, sin

import numpy as np

from skinned_mesh.algorithms.range_constraints import BallSlotProfile
from skinned_mesh.core.domain import FabricationMesh, Vector3
from skinned_mesh.geometry.mesh_ops import from_arrays, merge_meshes
from skinned_mesh.geometry.primitives import box_mesh


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n <= 1e-12:
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return v / n


def _basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    seed = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(normal, seed))) > 0.9:
        seed = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u = _normalize(np.cross(normal, seed))
    v = _normalize(np.cross(normal, u))
    return u, v


def _rotate_about_axis(vec: np.ndarray, axis: np.ndarray, angle_rad: float) -> np.ndarray:
    axis_n = _normalize(axis)
    c = cos(angle_rad)
    s = sin(angle_rad)
    rotated = vec * c + np.cross(axis_n, vec) * s + axis_n * np.dot(axis_n, vec) * (1.0 - c)
    return np.asarray(rotated, dtype=np.float64)


def build_ball_slot_channel(
    center: Vector3,
    normal: Vector3,
    neck_radius: float,
    profile: BallSlotProfile,
    channel_half_width: float,
) -> FabricationMesh:
    if neck_radius <= 0.0 or channel_half_width <= 0.0 or len(profile.samples) < 3:
        return FabricationMesh(vertices=tuple(), faces=tuple())

    c = np.asarray(center, dtype=np.float64)
    n = _normalize(np.asarray(normal, dtype=np.float64))
    u, v = _basis(n)

    base_pts: list[np.ndarray] = []
    top_pts: list[np.ndarray] = []
    for sample in profile.samples:
        theta = sample.theta_deg * pi / 180.0
        dir_xy = cos(theta) * u + sin(theta) * v
        base = c + neck_radius * dir_xy - channel_half_width * n
        top = c + neck_radius * dir_xy + (sample.depth + channel_half_width) * n
        base_pts.append(base)
        top_pts.append(top)

    verts = np.vstack([np.asarray(base_pts), np.asarray(top_pts)])
    ring = len(profile.samples)
    faces: list[tuple[int, int, int]] = []
    for i in range(ring):
        j = (i + 1) % ring
        b0 = i
        b1 = j
        t0 = ring + i
        t1 = ring + j
        faces.append((b0, t0, b1))
        faces.append((b1, t0, t1))

    return from_arrays(verts.astype(np.float64), np.asarray(faces, dtype=np.int64))


def build_hinge_stopper_walls(
    center: Vector3,
    axis: Vector3,
    radius: float,
    span_width: float,
    forward_deg: float,
    backward_deg: float,
    thickness: float,
) -> FabricationMesh:
    if radius <= 0.0 or span_width <= 0.0 or thickness <= 0.0:
        return FabricationMesh(vertices=tuple(), faces=tuple())

    c = np.asarray(center, dtype=np.float64)
    a = _normalize(np.asarray(axis, dtype=np.float64))
    u, _ = _basis(a)

    wall_meshes: list[FabricationMesh] = []
    for deg in (forward_deg, -backward_deg):
        angle = deg * pi / 180.0
        radial = _rotate_about_axis(u, a, angle)
        wall_center = c + radial * radius
        wall_axis = np.cross(a, radial)
        wall = box_mesh(
            center=(float(wall_center[0]), float(wall_center[1]), float(wall_center[2])),
            axis=(float(wall_axis[0]), float(wall_axis[1]), float(wall_axis[2])),
            width=span_width,
            height=thickness,
            depth=thickness,
        )
        wall_meshes.append(wall)

    return merge_meshes(tuple(wall_meshes))
