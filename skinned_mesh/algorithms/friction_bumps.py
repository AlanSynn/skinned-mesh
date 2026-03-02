from __future__ import annotations

import numpy as np

from skinned_mesh.core.domain import AMProfile, OptimizedJoint, Vector3


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n <= 1e-12:
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return v / n


def _orthogonal(v: np.ndarray) -> np.ndarray:
    axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(v, axis))) > 0.9:
        axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return _normalize(np.cross(v, axis))


def bump_centers_for_joint(joint: OptimizedJoint, am: AMProfile) -> tuple[Vector3, ...]:
    center = np.asarray(joint.center, dtype=np.float64)
    normal = _normalize(np.asarray(joint.normal, dtype=np.float64))
    tangent = _orthogonal(normal)

    if joint.model_kind == "ball_socket":
        assert joint.parameters_ball is not None
        r = joint.parameters_ball.r
        offset = max(0.2 * r, am.friction_bump_radius_mm)
        p = center + tangent * offset
        return ((float(p[0]), float(p[1]), float(p[2])),)

    assert joint.parameters_hinge is not None
    R = joint.parameters_hinge.R
    offset = max(0.25 * R, am.friction_bump_radius_mm)
    p1 = center + tangent * offset
    p2 = center - tangent * offset
    return (
        (float(p1[0]), float(p1[1]), float(p1[2])),
        (float(p2[0]), float(p2[1]), float(p2[2])),
    )
