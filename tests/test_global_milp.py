from __future__ import annotations

from skinned_mesh.algorithms.joint_global_opt import select_joints_milp
from skinned_mesh.app.optimizer_policy_schema import default_global_optimizer_policy
from skinned_mesh.core.domain import AMProfile, BallSocketParameters, OptimizedJoint
from skinned_mesh.core.optimizer_domain import TransitionEvidence


def _joint(tid: str, x: float, area: float) -> OptimizedJoint:
    return OptimizedJoint(
        transition_id=tid,
        model_kind="ball_socket",
        center=(x, 0.0, 0.0),
        normal=(1.0, 0.0, 0.0),
        rmax=1.5,
        min_critical_area=area,
        critical_areas=(area, area, area),
        parameters_ball=BallSocketParameters(r=1.0, h=0.6),
        parameters_hinge=None,
        feasible=True,
    )


def test_global_milp_respects_collision_constraints() -> None:
    candidates = (
        _joint("a", 0.0, 20.0),
        _joint("b", 0.1, 10.0),
        _joint("c", 8.0, 8.0),
    )
    evidence = {
        "a": TransitionEvidence(
            "a",
            motion_energy=1.0,
            torque_proxy_nmm=1.0,
            required_area_mm2=10.0,
            chain_id="torso",
        ),
        "b": TransitionEvidence(
            "b",
            motion_energy=1.0,
            torque_proxy_nmm=1.0,
            required_area_mm2=10.0,
            chain_id="torso",
        ),
        "c": TransitionEvidence(
            "c",
            motion_energy=1.0,
            torque_proxy_nmm=1.0,
            required_area_mm2=10.0,
            chain_id="leg",
        ),
    }
    policy = default_global_optimizer_policy()
    out = select_joints_milp(
        candidates=candidates,
        evidence=evidence,
        am=AMProfile(
            min_clearance_mm=0.3,
            amin_mm2=10.0,
            friction_bump_radius_mm=0.7,
            resolution_hint_mm=0.1,
        ),
        collision_margin_mm=0.0,
        policy=policy,
    )
    assert out.is_ok
    selected = set(out.value.selected_transition_ids)
    assert "c" in selected
    assert not ({"a", "b"} <= selected)
    assert "a" in selected
