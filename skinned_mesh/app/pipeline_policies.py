from __future__ import annotations

from dataclasses import dataclass

from skinned_mesh.app.config_schema import resolve_range_spec
from skinned_mesh.core.domain import (
    CoreTransitionSet,
    JointDefaults,
    JointModelKind,
    JointOverrideSet,
    JointRangeSpec,
    OrientedJointLocation,
    Transition,
)


@dataclass(frozen=True)
class CoreJointCount:
    left: int
    right: int
    neck: int


@dataclass(frozen=True)
class CoreDiagnostics:
    arm_left_ids: tuple[str, ...]
    arm_right_ids: tuple[str, ...]
    neck_id: str | None
    model_kinds: dict[str, JointModelKind]
    scale_factor: float
    base_counts: CoreJointCount
    scaled_counts: CoreJointCount
    final_counts: CoreJointCount


def _scale_vec3(p: tuple[float, float, float], factor: float) -> tuple[float, float, float]:
    return (p[0] * factor, p[1] * factor, p[2] * factor)


def scale_transitions(
    transitions: tuple[Transition, ...],
    factor: float,
) -> tuple[Transition, ...]:
    return tuple(
        Transition(
            transition_id=t.transition_id,
            root_side_link=t.root_side_link,
            leaf_side_link=t.leaf_side_link,
            center=_scale_vec3(t.center, factor),
            normal=t.normal,
            eigenvalues=t.eigenvalues,
            points=tuple(_scale_vec3(p, factor) for p in t.points),
        )
        for t in transitions
    )


def scale_sat_locations(
    locations: tuple[OrientedJointLocation, ...],
    factor: float,
) -> tuple[OrientedJointLocation, ...]:
    return tuple(
        OrientedJointLocation(
            transition_id=loc.transition_id,
            center=_scale_vec3(loc.center, factor),
            normal=loc.normal,
            rmax=loc.rmax * factor,
        )
        for loc in locations
    )


def build_ranges_by_transition(
    transitions: tuple[Transition, ...],
    model_kinds: dict[str, JointModelKind],
    defaults: JointDefaults,
    overrides: JointOverrideSet,
) -> dict[str, JointRangeSpec]:
    out: dict[str, JointRangeSpec] = {}
    for t in transitions:
        forced = model_kinds.get(t.transition_id)
        out[t.transition_id] = resolve_range_spec(
            transition_id=t.transition_id,
            defaults=defaults,
            overrides=overrides,
            forced_model_kind=forced,
        )
    return out


def count_core_final_joints(
    core: CoreTransitionSet,
    final_transition_ids: set[str],
) -> CoreJointCount:
    left = sum(1 for tid in core.arm_left_ids if tid in final_transition_ids)
    right = sum(1 for tid in core.arm_right_ids if tid in final_transition_ids)
    neck = 1 if core.neck_id is not None and core.neck_id in final_transition_ids else 0
    return CoreJointCount(left=left, right=right, neck=neck)
