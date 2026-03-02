from __future__ import annotations

import numpy as np

from skinned_mesh.algorithms.strength_targets import estimate_per_joint_required_area
from skinned_mesh.core.domain import OrientedJointLocation, Transition
from skinned_mesh.core.optimizer_domain import MaterialProfile, MotionTrace


def test_strength_targets_increase_with_motion_energy() -> None:
    transitions = (
        Transition(
            transition_id="root->leaf",
            root_side_link="root",
            leaf_side_link="leaf",
            center=(0.0, 0.0, 0.0),
            normal=(1.0, 0.0, 0.0),
            eigenvalues=(0.0, 1.0, 2.0),
            points=((0.0, 0.0, 0.0),),
        ),
        Transition(
            transition_id="root->leaf2",
            root_side_link="root",
            leaf_side_link="leaf2",
            center=(0.0, 0.0, 0.0),
            normal=(1.0, 0.0, 0.0),
            eigenvalues=(0.0, 1.0, 2.0),
            points=((0.0, 0.0, 0.0),),
        ),
    )
    sat = (
        OrientedJointLocation(
            transition_id="root->leaf",
            center=(0.0, 0.0, 0.0),
            normal=(1.0, 0.0, 0.0),
            rmax=2.0,
        ),
        OrientedJointLocation(
            transition_id="root->leaf2",
            center=(0.0, 0.0, 0.0),
            normal=(1.0, 0.0, 0.0),
            rmax=2.0,
        ),
    )

    frames = 60
    t = np.linspace(0.0, 1.0, frames)
    positions = np.zeros((frames, 3, 3), dtype=np.float64)
    positions[:, 0, :] = 0.0
    positions[:, 1, 0] = t
    positions[:, 2, 0] = np.sin(8.0 * np.pi * t)
    motion = MotionTrace(
        joint_names=("root", "leaf", "leaf2"),
        parents=(-1, 0, 0),
        positions_xyz=positions,
        fps=20.0,
    )

    out = estimate_per_joint_required_area(
        transitions=transitions,
        sat_locations=sat,
        motion=motion,
        material=MaterialProfile(
            density_kg_m3=1240.0,
            allowable_shear_mpa=18.0,
            safety_factor=1.8,
        ),
        global_amin_mm2=10.0,
    )
    assert out.is_ok
    req = out.value.required_area_mm2
    assert req["root->leaf"] >= 10.0
    assert req["root->leaf2"] >= req["root->leaf"]


def test_strength_targets_fail_on_motion_joint_name_mismatch() -> None:
    transitions = (
        Transition(
            transition_id="a->b",
            root_side_link="a",
            leaf_side_link="b",
            center=(0.0, 0.0, 0.0),
            normal=(1.0, 0.0, 0.0),
            eigenvalues=(0.0, 1.0, 2.0),
            points=((0.0, 0.0, 0.0),),
        ),
    )
    sat = (
        OrientedJointLocation(
            transition_id="a->b",
            center=(0.0, 0.0, 0.0),
            normal=(1.0, 0.0, 0.0),
            rmax=2.0,
        ),
    )
    positions = np.zeros((10, 2, 3), dtype=np.float64)
    motion = MotionTrace(
        joint_names=("root", "leaf"),
        parents=(-1, 0),
        positions_xyz=positions,
        fps=20.0,
    )
    out = estimate_per_joint_required_area(
        transitions=transitions,
        sat_locations=sat,
        motion=motion,
        material=MaterialProfile(
            density_kg_m3=1240.0,
            allowable_shear_mpa=18.0,
            safety_factor=1.8,
        ),
        global_amin_mm2=10.0,
    )
    assert out.is_err
    assert out.error.code == "strength.motion_joint_missing"
