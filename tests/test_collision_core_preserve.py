from __future__ import annotations

import skinned_mesh.algorithms.joint_collision as collision_mod
from skinned_mesh.algorithms.joint_collision import resolve_joint_collisions
from skinned_mesh.core.domain import (
    AMProfile,
    BallSocketParameters,
    BallSocketRange,
    JointRangeSpec,
    OptimizedJoint,
)
from skinned_mesh.core.result import Result


def _am() -> AMProfile:
    return AMProfile(
        min_clearance_mm=0.3,
        amin_mm2=0.2,
        friction_bump_radius_mm=0.7,
        resolution_hint_mm=0.1,
    )


def _joint(transition_id: str, x: float, strength: float) -> OptimizedJoint:
    return OptimizedJoint(
        transition_id=transition_id,
        model_kind="ball_socket",
        center=(x, 0.0, 0.0),
        normal=(1.0, 0.0, 0.0),
        rmax=1.2,
        min_critical_area=strength,
        critical_areas=(strength, strength, strength),
        parameters_ball=BallSocketParameters(r=0.8, h=0.45),
        parameters_hinge=None,
        feasible=True,
    )


def test_collision_preserve_core_excludes_unprotected_first() -> None:
    joints = (
        _joint("core", 0.0, 3.0),
        _joint("aux_a", 0.2, 1.0),
        _joint("aux_b", 0.4, 1.0),
    )
    ranges = {
        j.transition_id: JointRangeSpec(
            kind="ball_socket",
            ball_range=BallSocketRange(constant_beta_deg=10.0, phi_a_deg=None, phi_b_deg=None),
            hinge_range=None,
        )
        for j in joints
    }

    out = resolve_joint_collisions(
        joints=joints,
        am=_am(),
        ranges_by_transition=ranges,
        protected_transition_ids=("core",),
        preserve_core_first=True,
        core_rmax_decay_schedule=(1.0,),
        allow_model_flip_for_core=False,
    )
    assert out.is_ok
    excluded = set(out.value.report.excluded_transition_ids)
    assert "core" not in excluded
    assert ("aux_a" in excluded) or ("aux_b" in excluded)


def test_collision_no_progress_decay_does_not_loop_forever(monkeypatch) -> None:
    joints = (
        _joint("core", 0.0, 3.0),
        _joint("aux", 0.2, 1.0),
    )
    by_id = {j.transition_id: j for j in joints}
    ranges = {
        j.transition_id: JointRangeSpec(
            kind="ball_socket",
            ball_range=BallSocketRange(constant_beta_deg=10.0, phi_a_deg=None, phi_b_deg=None),
            hinge_range=None,
        )
        for j in joints
    }

    monkeypatch.setattr(collision_mod, "build_joint_hull", lambda joint, am: joint.transition_id)
    monkeypatch.setattr(collision_mod, "hulls_collide", lambda a, b, min_offset: True)
    monkeypatch.setattr(
        collision_mod,
        "optimize_joint_at_location",
        lambda loc, am, ranges: Result.ok(by_id[loc.transition_id]),
    )

    out = resolve_joint_collisions(
        joints=joints,
        am=_am(),
        ranges_by_transition=ranges,
        protected_transition_ids=("core",),
        preserve_core_first=True,
        core_rmax_decay_schedule=(1.0,),
        allow_model_flip_for_core=False,
        max_steps=20,
    )
    assert out.is_ok
    assert out.value.report.excluded_transition_ids == ("aux",)
