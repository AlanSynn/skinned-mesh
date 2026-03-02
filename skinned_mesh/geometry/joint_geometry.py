from __future__ import annotations

from skinned_mesh.core.domain import (
    AMProfile,
    JointGeometryBundle,
    JointRangeSpec,
    OptimizedJoint,
    Transition,
)
from skinned_mesh.geometry.ball_socket_geo import build_ball_socket_geometry
from skinned_mesh.geometry.hinge_geo import build_hinge_geometry


def build_joint_geometry(
    joint: OptimizedJoint,
    transition: Transition,
    am: AMProfile,
    ranges: JointRangeSpec,
    enable_friction_bumps: bool,
    enable_range_geometry: bool,
) -> JointGeometryBundle:
    if joint.model_kind == "ball_socket":
        return build_ball_socket_geometry(
            joint=joint,
            transition=transition,
            am=am,
            ranges=ranges,
            enable_friction_bumps=enable_friction_bumps,
            enable_range_geometry=enable_range_geometry,
        )
    return build_hinge_geometry(
        joint=joint,
        transition=transition,
        am=am,
        ranges=ranges,
        enable_friction_bumps=enable_friction_bumps,
        enable_range_geometry=enable_range_geometry,
    )
