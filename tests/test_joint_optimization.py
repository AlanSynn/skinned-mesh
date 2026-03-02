from __future__ import annotations

from skinned_mesh.algorithms.joint_models import ball_critical_areas, hinge_critical_areas
from skinned_mesh.algorithms.joint_optimize import optimize_joint_at_location
from skinned_mesh.core.domain import (
    AMProfile,
    BallSocketParameters,
    BallSocketRange,
    HingeParameters,
    HingeRange,
    JointRangeSpec,
    OrientedJointLocation,
)


def _am() -> AMProfile:
    return AMProfile(
        min_clearance_mm=0.3,
        amin_mm2=0.5,
        friction_bump_radius_mm=0.7,
        resolution_hint_mm=0.1,
    )


def test_ball_critical_areas_nonnegative() -> None:
    am = _am()
    params = BallSocketParameters(r=0.8, h=0.45)
    areas = ball_critical_areas(
        params,
        rmax=1.2,
        am=am,
        brange=BallSocketRange(constant_beta_deg=10.0, phi_a_deg=None, phi_b_deg=None),
    )
    assert all(a >= 0.0 for a in areas)


def test_hinge_critical_areas_nonnegative() -> None:
    am = _am()
    params = HingeParameters(R=0.9, r=0.45, b=1.1)
    areas = hinge_critical_areas(
        params,
        rmax=1.6,
        am=am,
        hrange=HingeRange(forward_deg=20.0, backward_deg=10.0, frame_angle_deg=0.0),
    )
    assert all(a >= 0.0 for a in areas)


def test_optimize_ball_joint() -> None:
    loc = OrientedJointLocation(
        transition_id="root->limb",
        center=(0.0, 0.0, 0.0),
        normal=(1.0, 0.0, 0.0),
        rmax=1.4,
    )
    res = optimize_joint_at_location(
        loc,
        am=_am(),
        ranges=JointRangeSpec(
            kind="ball_socket",
            ball_range=BallSocketRange(constant_beta_deg=12.0, phi_a_deg=None, phi_b_deg=None),
            hinge_range=None,
        ),
    )
    assert res.is_ok
    assert res.value.model_kind == "ball_socket"
    assert res.value.parameters_ball is not None


def test_optimize_hinge_joint() -> None:
    loc = OrientedJointLocation(
        transition_id="root->limb",
        center=(0.0, 0.0, 0.0),
        normal=(0.0, 1.0, 0.0),
        rmax=2.0,
    )
    res = optimize_joint_at_location(
        loc,
        am=_am(),
        ranges=JointRangeSpec(
            kind="hinge",
            ball_range=None,
            hinge_range=HingeRange(forward_deg=40.0, backward_deg=15.0, frame_angle_deg=0.0),
        ),
    )
    assert res.is_ok
    assert res.value.model_kind == "hinge"
    assert res.value.parameters_hinge is not None
