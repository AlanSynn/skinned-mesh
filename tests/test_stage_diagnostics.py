from __future__ import annotations

from skinned_mesh.app.pipeline_joints import RejectedJointCandidate
from skinned_mesh.app.stage_diagnostics import build_stage_diagnostics
from skinned_mesh.core.domain import OptimizedJoint, OrientedJointLocation, Transition


def _transition(tid: str) -> Transition:
    return Transition(
        transition_id=tid,
        root_side_link="a",
        leaf_side_link="b",
        center=(0.0, 0.0, 0.0),
        normal=(1.0, 0.0, 0.0),
        eigenvalues=(1.0, 2.0, 3.0),
        points=((0.0, 0.0, 0.0),),
    )


def _sat(tid: str, x: float, rmax: float) -> OrientedJointLocation:
    return OrientedJointLocation(
        transition_id=tid,
        center=(x, 0.0, 0.0),
        normal=(1.0, 0.0, 0.0),
        rmax=rmax,
    )


def _joint(tid: str) -> OptimizedJoint:
    return OptimizedJoint(
        transition_id=tid,
        model_kind="ball_socket",
        center=(0.0, 0.0, 0.0),
        normal=(1.0, 0.0, 0.0),
        rmax=2.0,
        min_critical_area=12.0,
        critical_areas=(12.0, 13.0, 14.0),
        parameters_ball=None,
        parameters_hinge=None,
        feasible=True,
    )


def test_stage_diagnostics_tracks_drop_sets_and_reasons() -> None:
    transitions = (_transition("t0"), _transition("t1"), _transition("t2"))
    sat = (_sat("t0", 1.0, 2.0), _sat("t1", 2.0, 2.0), _sat("t2", 3.0, 3.0))
    optimized_after_sat = (_joint("t0"), _joint("t1"))
    optimized_pre_collision = (_joint("t0"),)
    final = (_joint("t0"),)
    rejected = (
        RejectedJointCandidate(
            transition_id="t2",
            reason_code="joint.below_amin",
            message="below Amin",
            min_critical_area=0.5,
        ),
    )

    diag = build_stage_diagnostics(
        transitions=transitions,
        sat_locations=sat,
        optimized_after_sat=optimized_after_sat,
        optimized_pre_collision=optimized_pre_collision,
        final_joints=final,
        rejected_transition_count=4,
        rejected_optimize=rejected,
        rejected_global_opt=(
            RejectedJointCandidate(
                transition_id="t1",
                reason_code="global.milp_dropped",
                message="Dropped by MILP.",
                min_critical_area=None,
            ),
        ),
    )

    assert diag.transitions_total == 3
    assert diag.transitions_rejected_total == 4
    assert diag.dropped_after_sat_ids == ("t2",)
    assert diag.dropped_after_global_opt_ids == ("t1",)
    assert diag.dropped_after_collision_ids == tuple()
    assert len(diag.dropped_after_sat_details) == 1
    assert diag.dropped_after_sat_details[0].reason_code == "joint.below_amin"
    assert len(diag.dropped_after_global_opt_details) == 1
    assert diag.dropped_after_global_opt_details[0].reason_code == "global.milp_dropped"
