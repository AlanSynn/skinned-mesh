from __future__ import annotations

from math import sqrt

import numpy as np

from skinned_mesh.algorithms.friction_bumps import bump_centers_for_joint
from skinned_mesh.core.domain import AMProfile, JointHull, OptimizedJoint


def build_joint_hull(joint: OptimizedJoint, am: AMProfile) -> JointHull:
    if joint.model_kind == "ball_socket":
        assert joint.parameters_ball is not None
        r = joint.parameters_ball.r
        radius = r + am.min_clearance_mm
        bumps = bump_centers_for_joint(joint, am)
        return JointHull(
            transition_id=joint.transition_id,
            center=joint.center,
            bounding_radius=float(radius),
            model_kind=joint.model_kind,
            bump_centers=bumps,
        )

    assert joint.parameters_hinge is not None
    R = joint.parameters_hinge.R
    b = joint.parameters_hinge.b
    radius = sqrt((b / 2.0) ** 2 + R * R) + am.min_clearance_mm
    bumps = bump_centers_for_joint(joint, am)
    return JointHull(
        transition_id=joint.transition_id,
        center=joint.center,
        bounding_radius=float(radius),
        model_kind=joint.model_kind,
        bump_centers=bumps,
    )


def hulls_collide(a: JointHull, b: JointHull, min_offset: float) -> bool:
    ac = np.array(a.center, dtype=np.float64)
    bc = np.array(b.center, dtype=np.float64)
    dist = float(np.linalg.norm(ac - bc))
    return dist < (a.bounding_radius + b.bounding_radius + min_offset)
