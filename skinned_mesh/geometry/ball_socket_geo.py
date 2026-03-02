from __future__ import annotations

from math import sqrt

from skinned_mesh.algorithms.friction_bumps import bump_centers_for_joint
from skinned_mesh.algorithms.range_constraints import compute_ball_slot_profile
from skinned_mesh.core.domain import (
    AMProfile,
    JointGeometryBundle,
    JointRangeSpec,
    OptimizedJoint,
    Transition,
)
from skinned_mesh.geometry.bump_geo import build_bump_meshes
from skinned_mesh.geometry.mesh_ops import merge_meshes
from skinned_mesh.geometry.primitives import cylinder_mesh, sphere_mesh
from skinned_mesh.geometry.slot_geo import build_ball_slot_channel


def build_ball_socket_geometry(
    joint: OptimizedJoint,
    transition: Transition,
    am: AMProfile,
    ranges: JointRangeSpec,
    enable_friction_bumps: bool,
    enable_range_geometry: bool,
) -> JointGeometryBundle:
    assert joint.parameters_ball is not None

    center = joint.center
    normal = joint.normal
    r = joint.parameters_ball.r
    h = joint.parameters_ball.h
    d = am.min_clearance_mm

    pin_parts = [sphere_mesh(center=center, radius=r)]

    bumps = bump_centers_for_joint(joint, am)
    if enable_friction_bumps and len(bumps) > 0:
        pin_parts.append(build_bump_meshes(bumps, radius=am.friction_bump_radius_mm))

    socket_parts = [sphere_mesh(center=center, radius=r + d)]
    throat = sqrt(max(0.0, r * r - (r - d) * (r - d)))
    opening_radius = max(throat + d, 0.25 * r)
    opening = cylinder_mesh(
        center=(
            center[0] + normal[0] * (0.5 * h),
            center[1] + normal[1] * (0.5 * h),
            center[2] + normal[2] * (0.5 * h),
        ),
        axis=normal,
        radius=opening_radius,
        height=max(2.0 * h, d * 2.0),
        segments=40,
    )
    socket_parts.append(opening)

    if enable_friction_bumps and len(bumps) > 0:
        socket_parts.append(
            build_bump_meshes(
                centers=bumps,
                radius=am.friction_bump_radius_mm + d,
            )
        )

    if enable_range_geometry:
        profile = compute_ball_slot_profile(
            params=joint.parameters_ball,
            min_clearance_mm=d,
            brange=ranges.ball_range,
        )
        slot_mesh = build_ball_slot_channel(
            center=center,
            normal=normal,
            neck_radius=max(r - d, 1e-4),
            profile=profile,
            channel_half_width=max(d, 0.15 * r),
        )
        if len(slot_mesh.faces) > 0:
            socket_parts.append(slot_mesh)

    return JointGeometryBundle(
        transition_id=joint.transition_id,
        root_side_link=transition.root_side_link,
        leaf_side_link=transition.leaf_side_link,
        pin_mesh=merge_meshes(tuple(pin_parts)),
        socket_subtract_mesh=merge_meshes(tuple(socket_parts)),
    )
