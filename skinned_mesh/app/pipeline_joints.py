from __future__ import annotations

from dataclasses import dataclass

from skinned_mesh.algorithms.joint_collision import (
    CollisionResolutionOutput,
    resolve_joint_collisions,
)
from skinned_mesh.algorithms.joint_optimize import optimize_joint_at_location
from skinned_mesh.app.config_schema import resolve_range_spec
from skinned_mesh.app.pipeline_utils import pipe_error
from skinned_mesh.core.domain import (
    AMProfile,
    CollisionPolicy,
    CoreTransitionSet,
    JointDefaults,
    JointGeometryBundle,
    JointModelKind,
    JointOverrideSet,
    JointRangeSpec,
    OptimizedJoint,
    OrientedJointLocation,
    Transition,
)
from skinned_mesh.core.errors import PipelineError
from skinned_mesh.core.result import Result
from skinned_mesh.geometry import build_joint_geometry, ensure_watertight_volume


@dataclass(frozen=True)
class RejectedJointCandidate:
    transition_id: str
    reason_code: str
    message: str
    min_critical_area: float | None


@dataclass(frozen=True)
class JointOptimizationSummary:
    optimized: tuple[OptimizedJoint, ...]
    notes: tuple[str, ...]
    rejected: tuple[RejectedJointCandidate, ...]


def optimize_joints(
    sat_locations: tuple[OrientedJointLocation, ...],
    ranges_by_transition: dict[str, JointRangeSpec],
    am: AMProfile,
) -> JointOptimizationSummary:
    notes: list[str] = []
    optimized: list[OptimizedJoint] = []
    rejected: list[RejectedJointCandidate] = []
    for loc in sat_locations:
        range_spec = ranges_by_transition[loc.transition_id]
        maybe_joint = optimize_joint_at_location(loc, am=am, ranges=range_spec)
        if maybe_joint.is_err:
            msg = (
                f"Joint {loc.transition_id} rejected during optimization: "
                f"{maybe_joint.error.message}"
            )
            notes.append(msg)
            rejected.append(
                RejectedJointCandidate(
                    transition_id=loc.transition_id,
                    reason_code=maybe_joint.error.code,
                    message=maybe_joint.error.message,
                    min_critical_area=None,
                )
            )
            continue
        if not maybe_joint.value.feasible:
            msg = (
                f"Joint {loc.transition_id} below Amin "
                f"({maybe_joint.value.min_critical_area:.4f})."
            )
            notes.append(msg)
            rejected.append(
                RejectedJointCandidate(
                    transition_id=loc.transition_id,
                    reason_code="joint.below_amin",
                    message=msg,
                    min_critical_area=maybe_joint.value.min_critical_area,
                )
            )
            continue
        optimized.append(maybe_joint.value)
    return JointOptimizationSummary(
        optimized=tuple(optimized),
        notes=tuple(notes),
        rejected=tuple(rejected),
    )


def build_alternate_specs(
    model_kinds: dict[str, JointModelKind],
    defaults: JointDefaults,
    overrides: JointOverrideSet,
) -> dict[str, tuple[JointRangeSpec, ...]]:
    out: dict[str, tuple[JointRangeSpec, ...]] = {}
    for tid, kind in model_kinds.items():
        flipped: JointModelKind = "hinge" if kind == "ball_socket" else "ball_socket"
        out[tid] = (
            resolve_range_spec(
                tid,
                defaults=defaults,
                overrides=overrides,
                forced_model_kind=flipped,
            ),
        )
    return out


def resolve_collisions_for_joints(
    optimized: tuple[OptimizedJoint, ...],
    ranges_by_transition: dict[str, JointRangeSpec],
    core: CoreTransitionSet,
    collision: CollisionPolicy,
    am: AMProfile,
    alternate_specs_by_transition: dict[str, tuple[JointRangeSpec, ...]],
) -> Result[CollisionResolutionOutput, PipelineError]:
    max_steps = max(1200, len(optimized) * 250)
    resolved = resolve_joint_collisions(
        joints=optimized,
        am=am,
        ranges_by_transition=ranges_by_transition,
        protected_transition_ids=core.protected_transition_ids(),
        alternate_specs_by_transition=alternate_specs_by_transition,
        preserve_core_first=collision.preserve_core_first,
        core_rmax_decay_schedule=collision.core_rmax_decay_schedule,
        allow_model_flip_for_core=collision.allow_model_flip_for_core,
        max_steps=max_steps,
    )
    if resolved.is_err:
        return Result.err(
            pipe_error(
                "collision_resolve",
                resolved.error.code,
                resolved.error.message,
            )
        )
    return Result.ok(resolved.value)


def build_joint_geometry_bundles(
    final_joints: tuple[OptimizedJoint, ...],
    transition_by_id: dict[str, Transition],
    ranges_by_transition: dict[str, JointRangeSpec],
    am: AMProfile,
    enable_friction_bumps: bool,
    enable_range_geometry: bool,
) -> Result[tuple[JointGeometryBundle, ...], PipelineError]:
    bundles: list[JointGeometryBundle] = []
    for joint in final_joints:
        transition = transition_by_id.get(joint.transition_id)
        if transition is None:
            return Result.err(
                pipe_error("joint_geo", "joint.transition_missing", joint.transition_id)
            )
        joint_ranges = ranges_by_transition.get(joint.transition_id)
        if joint_ranges is None:
            return Result.err(pipe_error("joint_geo", "joint.range_missing", joint.transition_id))
        geo = build_joint_geometry(
            joint=joint,
            transition=transition,
            am=am,
            ranges=joint_ranges,
            enable_friction_bumps=enable_friction_bumps,
            enable_range_geometry=enable_range_geometry,
        )
        bundles.append(
            JointGeometryBundle(
                transition_id=geo.transition_id,
                root_side_link=geo.root_side_link,
                leaf_side_link=geo.leaf_side_link,
                pin_mesh=ensure_watertight_volume(geo.pin_mesh),
                socket_subtract_mesh=ensure_watertight_volume(geo.socket_subtract_mesh),
            )
        )
    return Result.ok(tuple(bundles))
