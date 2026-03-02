from __future__ import annotations

import numpy as np

from skinned_mesh.core.domain import (
    AMProfile,
    BallSocketParameters,
    BallSocketRange,
    JointRangeSpec,
    OptimizedJoint,
    Transition,
)
from skinned_mesh.geometry.joint_geometry import build_joint_geometry


def _am() -> AMProfile:
    return AMProfile(
        min_clearance_mm=0.3,
        amin_mm2=0.5,
        friction_bump_radius_mm=0.7,
        resolution_hint_mm=0.1,
    )


def test_ball_socket_geometry_has_pin_and_socket_components() -> None:
    transition = Transition(
        transition_id="root->limb",
        root_side_link="root",
        leaf_side_link="limb",
        center=(0.0, 0.0, 0.0),
        normal=(1.0, 0.0, 0.0),
        eigenvalues=(0.1, 0.2, 0.3),
        points=((0.0, 0.0, 0.0),),
    )
    joint = OptimizedJoint(
        transition_id="root->limb",
        model_kind="ball_socket",
        center=(0.0, 0.0, 0.0),
        normal=(1.0, 0.0, 0.0),
        rmax=2.0,
        min_critical_area=1.0,
        critical_areas=(1.0, 1.0, 1.0),
        parameters_ball=BallSocketParameters(r=0.8, h=0.45),
        parameters_hinge=None,
        feasible=True,
    )

    geo = build_joint_geometry(
        joint=joint,
        transition=transition,
        am=_am(),
        ranges=JointRangeSpec(
            kind="ball_socket",
            ball_range=BallSocketRange(constant_beta_deg=10.0, phi_a_deg=None, phi_b_deg=None),
            hinge_range=None,
        ),
        enable_friction_bumps=True,
        enable_range_geometry=True,
    )

    assert len(geo.pin_mesh.vertices) > 0
    assert len(geo.pin_mesh.faces) > 0
    assert len(geo.socket_subtract_mesh.vertices) > 0
    assert len(geo.socket_subtract_mesh.faces) > 0

    v = np.asarray(geo.pin_mesh.vertices, dtype=np.float64)
    d = np.linalg.norm(v - np.array(joint.center, dtype=np.float64)[None, :], axis=1)
    assert float(np.max(d)) >= joint.parameters_ball.r
