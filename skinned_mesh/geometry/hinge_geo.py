from __future__ import annotations

import numpy as np

from skinned_mesh.algorithms.friction_bumps import bump_centers_for_joint
from skinned_mesh.algorithms.range_constraints import hinge_stopper_angles
from skinned_mesh.core.domain import (
    AMProfile,
    JointGeometryBundle,
    JointRangeSpec,
    OptimizedJoint,
    Transition,
)
from skinned_mesh.geometry.bump_geo import build_bump_meshes
from skinned_mesh.geometry.mesh_ops import merge_meshes
from skinned_mesh.geometry.primitives import box_mesh, cylinder_mesh, torus_mesh
from skinned_mesh.geometry.slot_geo import build_hinge_stopper_walls


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n <= 1e-12:
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return v / n


def _orthogonal(v: np.ndarray) -> np.ndarray:
    seed = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(v, seed))) > 0.9:
        seed = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return _normalize(np.cross(v, seed))


def build_hinge_geometry(
    joint: OptimizedJoint,
    transition: Transition,
    am: AMProfile,
    ranges: JointRangeSpec,
    enable_friction_bumps: bool,
    enable_range_geometry: bool,
) -> JointGeometryBundle:
    assert joint.parameters_hinge is not None

    center = np.asarray(joint.center, dtype=np.float64)
    normal = _normalize(np.asarray(joint.normal, dtype=np.float64))
    tangent = _orthogonal(normal)

    R = joint.parameters_hinge.R
    r = joint.parameters_hinge.r
    b = joint.parameters_hinge.b
    d = am.min_clearance_mm

    pin_parts = [
        cylinder_mesh(
            center=joint.center,
            axis=joint.normal,
            radius=r,
            height=b,
            segments=48,
        )
    ]

    bridge_size = max(2.0 * d, 0.2 * b)
    bridge_height = max(2.0 * d, R)
    for sign in (-1.0, 1.0):
        c = center + sign * (0.5 * b) * normal
        bridge = box_mesh(
            center=(float(c[0]), float(c[1]), float(c[2])),
            axis=(float(tangent[0]), float(tangent[1]), float(tangent[2])),
            width=bridge_size,
            height=bridge_height,
            depth=2.0 * r,
        )
        pin_parts.append(bridge)

    bumps = bump_centers_for_joint(joint, am)
    if enable_friction_bumps and len(bumps) > 0:
        pin_parts.append(build_bump_meshes(bumps, radius=am.friction_bump_radius_mm))

    socket_parts = [
        torus_mesh(
            center=joint.center,
            axis=joint.normal,
            major_radius=R + d,
            minor_radius=r + d,
            major_segments=56,
            minor_segments=28,
        )
    ]

    if enable_friction_bumps and len(bumps) > 0:
        socket_parts.append(
            build_bump_meshes(
                centers=bumps,
                radius=am.friction_bump_radius_mm + d,
            )
        )

    if enable_range_geometry:
        fwd, back = hinge_stopper_angles(ranges.hinge_range)
        stoppers = build_hinge_stopper_walls(
            center=joint.center,
            axis=joint.normal,
            radius=max(R + d, r + d),
            span_width=max(b + 2.0 * d, 3.0 * d),
            forward_deg=fwd,
            backward_deg=-back,
            thickness=max(d, 0.1 * r),
        )
        if len(stoppers.faces) > 0:
            socket_parts.append(stoppers)

    return JointGeometryBundle(
        transition_id=joint.transition_id,
        root_side_link=transition.root_side_link,
        leaf_side_link=transition.leaf_side_link,
        pin_mesh=merge_meshes(tuple(pin_parts)),
        socket_subtract_mesh=merge_meshes(tuple(socket_parts)),
    )
