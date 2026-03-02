from __future__ import annotations

from skinned_mesh.core.domain import (
    AutoModelPolicy,
    CoreTransitionSet,
    JointDefaults,
    JointModelKind,
    JointOverrideSet,
    Transition,
)


def select_model_kind(
    transition_id: str,
    core: CoreTransitionSet,
    defaults: JointDefaults,
    overrides: JointOverrideSet,
    policy: AutoModelPolicy,
) -> JointModelKind:
    by_id = overrides.by_transition()
    override = by_id.get(transition_id)
    if override is not None and override.model_kind is not None:
        return override.model_kind

    if policy.limb_hinge_preferred:
        if transition_id in core.arm_left_ids or transition_id in core.arm_right_ids:
            return "hinge"
    return defaults.default_model


def build_model_kind_map(
    transitions: tuple[Transition, ...],
    core: CoreTransitionSet,
    defaults: JointDefaults,
    overrides: JointOverrideSet,
    policy: AutoModelPolicy,
) -> dict[str, JointModelKind]:
    out: dict[str, JointModelKind] = {}
    for t in transitions:
        out[t.transition_id] = select_model_kind(
            transition_id=t.transition_id,
            core=core,
            defaults=defaults,
            overrides=overrides,
            policy=policy,
        )
    return out
