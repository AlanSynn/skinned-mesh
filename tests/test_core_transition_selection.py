from __future__ import annotations

from skinned_mesh.algorithms.core_transition_selection import select_core_transitions
from skinned_mesh.core.domain import (
    AutoModelPolicy,
    FabricationMesh,
    OrientedJointLocation,
    Transition,
)


def _mesh() -> FabricationMesh:
    vertices = (
        (-10.0, -2.0, -10.0),
        (10.0, -2.0, -10.0),
        (10.0, 2.0, -10.0),
        (-10.0, 2.0, -10.0),
        (-10.0, -2.0, 10.0),
        (10.0, -2.0, 10.0),
        (10.0, 2.0, 10.0),
        (-10.0, 2.0, 10.0),
    )
    faces = (
        (0, 1, 2),
        (0, 2, 3),
        (4, 6, 5),
        (4, 7, 6),
    )
    return FabricationMesh(vertices=vertices, faces=faces)


def _transition(tid: str, center: tuple[float, float, float]) -> Transition:
    return Transition(
        transition_id=tid,
        root_side_link="r",
        leaf_side_link="c",
        center=center,
        normal=(0.0, 0.0, 1.0),
        eigenvalues=(0.01, 0.2, 0.3),
        points=(center,),
    )


def _sat(tid: str, center: tuple[float, float, float], rmax: float) -> OrientedJointLocation:
    return OrientedJointLocation(
        transition_id=tid,
        center=center,
        normal=(0.0, 0.0, 1.0),
        rmax=rmax,
    )


def test_select_core_transitions_picks_left_right_and_neck() -> None:
    transitions = (
        _transition("left_a", (-8.0, 0.0, 1.0)),
        _transition("left_b", (-7.0, 0.0, -2.0)),
        _transition("left_extra", (-8.5, 0.0, 0.0)),
        _transition("right_a", (8.0, 0.0, 1.0)),
        _transition("right_b", (7.0, 0.0, -2.0)),
        _transition("right_extra", (8.4, 0.0, 0.0)),
        _transition("neck", (0.0, 0.0, 8.5)),
        _transition("torso", (0.5, 0.0, 0.0)),
    )
    sat = (
        _sat("left_a", (-8.0, 0.0, 1.0), 2.1),
        _sat("left_b", (-7.0, 0.0, -2.0), 1.8),
        _sat("left_extra", (-8.5, 0.0, 0.0), 0.4),
        _sat("right_a", (8.0, 0.0, 1.0), 2.2),
        _sat("right_b", (7.0, 0.0, -2.0), 1.7),
        _sat("right_extra", (8.4, 0.0, 0.0), 0.3),
        _sat("neck", (0.0, 0.0, 8.5), 1.0),
        _sat("torso", (0.5, 0.0, 0.0), 0.8),
    )
    policy = AutoModelPolicy(
        limb_hinge_preferred=True,
        arm_lateral_ratio_min=0.45,
        arm_height_ratio_min=0.35,
        arm_height_ratio_max=0.80,
        neck_lateral_ratio_max=0.18,
        neck_height_ratio_min=0.62,
    )

    out = select_core_transitions(
        transitions=transitions,
        sat_locations=sat,
        mesh=_mesh(),
        axis_height="z",
        policy=policy,
        arm_per_side=2,
    )
    assert out.arm_left_ids == ("left_a", "left_b")
    assert out.arm_right_ids == ("right_a", "right_b")
    assert out.neck_id == "neck"
