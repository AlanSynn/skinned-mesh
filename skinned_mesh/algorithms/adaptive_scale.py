from __future__ import annotations

from dataclasses import dataclass

from skinned_mesh.algorithms.joint_optimize import optimize_joint_at_location
from skinned_mesh.core.domain import (
    AdaptiveScalePolicy,
    AMProfile,
    CoreTransitionSet,
    JointRangeSpec,
    OrientedJointLocation,
)
from skinned_mesh.core.errors import AdaptiveScaleError
from skinned_mesh.core.result import Result


@dataclass(frozen=True)
class CoreSatisfaction:
    left_feasible: int
    right_feasible: int
    neck_feasible: bool
    required_per_side: int
    require_neck: bool

    def satisfied(self) -> bool:
        if self.left_feasible < self.required_per_side:
            return False
        if self.right_feasible < self.required_per_side:
            return False
        if self.require_neck and not self.neck_feasible:
            return False
        return True


@dataclass(frozen=True)
class ScaleSolveOutput:
    scale_factor: float
    base_status: CoreSatisfaction
    chosen_status: CoreSatisfaction


def _scaled_location(loc: OrientedJointLocation, scale: float) -> OrientedJointLocation:
    c = loc.center
    return OrientedJointLocation(
        transition_id=loc.transition_id,
        center=(c[0] * scale, c[1] * scale, c[2] * scale),
        normal=loc.normal,
        rmax=loc.rmax * scale,
    )


def evaluate_core_feasibility(
    locations: tuple[OrientedJointLocation, ...],
    ranges_by_transition: dict[str, JointRangeSpec],
    core: CoreTransitionSet,
    am: AMProfile,
    required_per_side: int,
    require_neck: bool,
    scale_factor: float,
) -> CoreSatisfaction:
    left = 0
    right = 0
    neck_ok = False
    by_id = {loc.transition_id: loc for loc in locations}

    for tid in core.arm_left_ids:
        loc = by_id.get(tid)
        ranges = ranges_by_transition.get(tid)
        if loc is None or ranges is None:
            continue
        maybe_joint = optimize_joint_at_location(
            _scaled_location(loc, scale_factor),
            am=am,
            ranges=ranges,
        )
        if maybe_joint.is_ok and maybe_joint.value.feasible:
            left += 1

    for tid in core.arm_right_ids:
        loc = by_id.get(tid)
        ranges = ranges_by_transition.get(tid)
        if loc is None or ranges is None:
            continue
        maybe_joint = optimize_joint_at_location(
            _scaled_location(loc, scale_factor),
            am=am,
            ranges=ranges,
        )
        if maybe_joint.is_ok and maybe_joint.value.feasible:
            right += 1

    if core.neck_id is not None:
        loc = by_id.get(core.neck_id)
        ranges = ranges_by_transition.get(core.neck_id)
        if loc is not None and ranges is not None:
            maybe_joint = optimize_joint_at_location(
                _scaled_location(loc, scale_factor),
                am=am,
                ranges=ranges,
            )
            neck_ok = bool(maybe_joint.is_ok and maybe_joint.value.feasible)

    return CoreSatisfaction(
        left_feasible=left,
        right_feasible=right,
        neck_feasible=neck_ok,
        required_per_side=required_per_side,
        require_neck=require_neck,
    )


def solve_scale_factor_for_core_feasibility(
    base_height_mm: float,
    policy: AdaptiveScalePolicy,
    am: AMProfile,
    locations: tuple[OrientedJointLocation, ...],
    ranges_by_transition: dict[str, JointRangeSpec],
    core: CoreTransitionSet,
) -> Result[ScaleSolveOutput, AdaptiveScaleError]:
    if base_height_mm <= 1e-12:
        return Result.err(
            AdaptiveScaleError(code="scale.base_height", message="Base height is non-positive")
        )

    base_status = evaluate_core_feasibility(
        locations=locations,
        ranges_by_transition=ranges_by_transition,
        core=core,
        am=am,
        required_per_side=policy.require_arm_per_side,
        require_neck=policy.require_neck_joint,
        scale_factor=1.0,
    )
    if base_status.satisfied() or not policy.enabled:
        return Result.ok(
            ScaleSolveOutput(scale_factor=1.0, base_status=base_status, chosen_status=base_status)
        )

    max_factor = max(1.0, policy.max_height_mm / base_height_mm)
    max_status = evaluate_core_feasibility(
        locations=locations,
        ranges_by_transition=ranges_by_transition,
        core=core,
        am=am,
        required_per_side=policy.require_arm_per_side,
        require_neck=policy.require_neck_joint,
        scale_factor=max_factor,
    )
    if not max_status.satisfied():
        return Result.err(
            AdaptiveScaleError(
                code="scale.core_unsatisfied",
                message=(
                    "Core joint constraints unsatisfied at max height "
                    f"{policy.max_height_mm:.3f}mm "
                    f"(left={max_status.left_feasible}, right={max_status.right_feasible}, "
                    f"neck={max_status.neck_feasible})"
                ),
            )
        )

    lo = 1.0
    hi = max_factor
    chosen = max_status
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        status = evaluate_core_feasibility(
            locations=locations,
            ranges_by_transition=ranges_by_transition,
            core=core,
            am=am,
            required_per_side=policy.require_arm_per_side,
            require_neck=policy.require_neck_joint,
            scale_factor=mid,
        )
        if status.satisfied():
            hi = mid
            chosen = status
        else:
            lo = mid

    return Result.ok(
        ScaleSolveOutput(
            scale_factor=hi,
            base_status=base_status,
            chosen_status=chosen,
        )
    )
