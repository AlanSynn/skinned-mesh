from __future__ import annotations

from skinned_mesh.algorithms.joint_collision import resolve_joint_collisions
from skinned_mesh.algorithms.joint_hulls import build_joint_hull, hulls_collide
from skinned_mesh.core.domain import (
    AMProfile,
    BallSocketParameters,
    BallSocketRange,
    JointRangeSpec,
    OptimizedJoint,
)


def _am() -> AMProfile:
    return AMProfile(
        min_clearance_mm=0.3,
        amin_mm2=0.2,
        friction_bump_radius_mm=0.7,
        resolution_hint_mm=0.1,
    )


def _joint(transition_id: str, x: float) -> OptimizedJoint:
    return OptimizedJoint(
        transition_id=transition_id,
        model_kind="ball_socket",
        center=(x, 0.0, 0.0),
        normal=(1.0, 0.0, 0.0),
        rmax=1.2,
        min_critical_area=1.0,
        critical_areas=(1.0, 1.2, 1.1),
        parameters_ball=BallSocketParameters(r=0.8, h=0.45),
        parameters_hinge=None,
        feasible=True,
    )


def test_collision_resolution_removes_or_reduces_collisions() -> None:
    am = _am()
    joints = (
        _joint("a", 0.0),
        _joint("b", 0.9),
        _joint("c", 1.8),
    )

    ranges = {
        j.transition_id: JointRangeSpec(
            kind="ball_socket",
            ball_range=BallSocketRange(constant_beta_deg=10.0, phi_a_deg=None, phi_b_deg=None),
            hinge_range=None,
        )
        for j in joints
    }

    resolved = resolve_joint_collisions(joints, am, ranges)
    assert resolved.is_ok

    final_joints = resolved.value.joints
    hulls = [build_joint_hull(j, am) for j in final_joints]
    for i in range(len(hulls)):
        for j in range(i + 1, len(hulls)):
            assert not hulls_collide(hulls[i], hulls[j], min_offset=am.min_clearance_mm / 2.0)
