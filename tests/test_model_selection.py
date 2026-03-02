from __future__ import annotations

from skinned_mesh.algorithms.model_selection import select_model_kind
from skinned_mesh.core.domain import (
    AutoModelPolicy,
    CoreTransitionSet,
    JointDefaults,
    JointOverride,
    JointOverrideSet,
)


def test_select_model_kind_respects_override_then_core_policy() -> None:
    core = CoreTransitionSet(
        arm_left_ids=("left_arm",),
        arm_right_ids=("right_arm",),
        neck_id="neck",
    )
    defaults = JointDefaults(default_model="ball_socket", default_beta_deg=10.0)
    overrides = JointOverrideSet(
        overrides=(
            JointOverride(
                transition_id="left_arm",
                model_kind="ball_socket",
                hinge_range=None,
                ball_range=None,
            ),
        )
    )
    policy = AutoModelPolicy(
        limb_hinge_preferred=True,
        arm_lateral_ratio_min=0.45,
        arm_height_ratio_min=0.35,
        arm_height_ratio_max=0.80,
        neck_lateral_ratio_max=0.18,
        neck_height_ratio_min=0.62,
    )

    assert (
        select_model_kind(
            transition_id="left_arm",
            core=core,
            defaults=defaults,
            overrides=overrides,
            policy=policy,
        )
        == "ball_socket"
    )
    assert (
        select_model_kind(
            transition_id="right_arm",
            core=core,
            defaults=defaults,
            overrides=overrides,
            policy=policy,
        )
        == "hinge"
    )
    assert (
        select_model_kind(
            transition_id="torso",
            core=core,
            defaults=defaults,
            overrides=overrides,
            policy=policy,
        )
        == "ball_socket"
    )
