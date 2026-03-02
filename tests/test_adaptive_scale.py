from __future__ import annotations

from skinned_mesh.algorithms.adaptive_scale import solve_scale_factor_for_core_feasibility
from skinned_mesh.core.domain import (
    AdaptiveScalePolicy,
    AMProfile,
    CoreTransitionSet,
    HingeRange,
    JointRangeSpec,
    OrientedJointLocation,
)


def _am() -> AMProfile:
    return AMProfile(
        min_clearance_mm=0.3,
        amin_mm2=10.0,
        friction_bump_radius_mm=0.7,
        resolution_hint_mm=0.1,
    )


def _hinge_spec() -> JointRangeSpec:
    return JointRangeSpec(
        kind="hinge",
        ball_range=None,
        hinge_range=HingeRange(forward_deg=15.0, backward_deg=15.0, frame_angle_deg=0.0),
    )


def _loc(tid: str, rmax: float) -> OrientedJointLocation:
    return OrientedJointLocation(
        transition_id=tid,
        center=(0.0, 0.0, 0.0),
        normal=(0.0, 0.0, 1.0),
        rmax=rmax,
    )


def test_adaptive_scale_finds_factor_when_core_becomes_feasible() -> None:
    locations = (
        _loc("l0", 2.5),
        _loc("r0", 2.5),
    )
    ranges = {"l0": _hinge_spec(), "r0": _hinge_spec()}
    core = CoreTransitionSet(arm_left_ids=("l0",), arm_right_ids=("r0",), neck_id=None)
    policy = AdaptiveScalePolicy(
        enabled=True,
        max_height_mm=300.0,
        require_arm_per_side=1,
        require_neck_joint=False,
        hard_fail_if_unsatisfied=True,
    )

    out = solve_scale_factor_for_core_feasibility(
        base_height_mm=100.0,
        policy=policy,
        am=_am(),
        locations=locations,
        ranges_by_transition=ranges,
        core=core,
    )
    assert out.is_ok
    assert out.value.scale_factor > 1.0
    assert out.value.scale_factor <= 3.0
    assert out.value.base_status.satisfied() is False
    assert out.value.chosen_status.satisfied() is True


def test_adaptive_scale_errors_when_neck_requirement_cannot_be_met() -> None:
    locations = (
        _loc("l0", 5.0),
        _loc("r0", 5.0),
    )
    ranges = {"l0": _hinge_spec(), "r0": _hinge_spec()}
    core = CoreTransitionSet(arm_left_ids=("l0",), arm_right_ids=("r0",), neck_id=None)
    policy = AdaptiveScalePolicy(
        enabled=True,
        max_height_mm=300.0,
        require_arm_per_side=1,
        require_neck_joint=True,
        hard_fail_if_unsatisfied=True,
    )

    out = solve_scale_factor_for_core_feasibility(
        base_height_mm=100.0,
        policy=policy,
        am=_am(),
        locations=locations,
        ranges_by_transition=ranges,
        core=core,
    )
    assert out.is_err
    assert out.error.code == "scale.core_unsatisfied"
