from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from skinned_mesh.algorithms.joint_hulls import build_joint_hull, hulls_collide
from skinned_mesh.algorithms.joint_optimize import optimize_joint_at_location
from skinned_mesh.core.domain import (
    AMProfile,
    JointRangeSpec,
    OptimizedJoint,
    OrientedJointLocation,
)
from skinned_mesh.core.errors import GlobalOptimizeError, JointOptimizeError
from skinned_mesh.core.optimizer_domain import (
    GlobalOptimizerPolicy,
    GlobalSelectionResult,
    ObjectivePriority,
    TransitionEvidence,
)
from skinned_mesh.core.result import Result


@dataclass(frozen=True)
class ContinuousRejectedCandidate:
    transition_id: str
    reason_code: str
    message: str
    min_critical_area: float | None


@dataclass(frozen=True)
class ContinuousOptimizeOutput:
    candidates: tuple[OptimizedJoint, ...]
    rejected: tuple[ContinuousRejectedCandidate, ...]


def optimize_candidates_continuous(
    locations: tuple[OrientedJointLocation, ...],
    ranges_by_transition: dict[str, JointRangeSpec],
    required_area_mm2: dict[str, float],
    am: AMProfile,
) -> Result[ContinuousOptimizeOutput, JointOptimizeError]:
    candidates: list[OptimizedJoint] = []
    rejected: list[ContinuousRejectedCandidate] = []

    for loc in locations:
        spec = ranges_by_transition.get(loc.transition_id)
        if spec is None:
            return Result.err(
                JointOptimizeError(
                    code="joint.range_missing",
                    message=f"Missing JointRangeSpec for {loc.transition_id}",
                )
            )
        target_amin = required_area_mm2.get(loc.transition_id, am.amin_mm2)
        local_am = AMProfile(
            min_clearance_mm=am.min_clearance_mm,
            amin_mm2=target_amin,
            friction_bump_radius_mm=am.friction_bump_radius_mm,
            resolution_hint_mm=am.resolution_hint_mm,
        )
        out = optimize_joint_at_location(loc, am=local_am, ranges=spec)
        if out.is_err:
            rejected.append(
                ContinuousRejectedCandidate(
                    transition_id=loc.transition_id,
                    reason_code=out.error.code,
                    message=out.error.message,
                    min_critical_area=None,
                )
            )
            continue
        if not out.value.feasible:
            rejected.append(
                ContinuousRejectedCandidate(
                    transition_id=loc.transition_id,
                    reason_code="joint.below_required_area",
                    message=(
                        f"Joint {loc.transition_id} below required area "
                        f"({out.value.min_critical_area:.4f} < {target_amin:.4f})."
                    ),
                    min_critical_area=out.value.min_critical_area,
                )
            )
            continue
        candidates.append(out.value)

    return Result.ok(
        ContinuousOptimizeOutput(candidates=tuple(candidates), rejected=tuple(rejected))
    )


def _collision_pairs(
    joints: tuple[OptimizedJoint, ...],
    am: AMProfile,
    collision_margin_mm: float,
) -> tuple[tuple[int, int], ...]:
    hulls = [build_joint_hull(j, am) for j in joints]
    out: list[tuple[int, int]] = []
    for i in range(len(hulls)):
        for j in range(i + 1, len(hulls)):
            if hulls_collide(hulls[i], hulls[j], min_offset=collision_margin_mm):
                out.append((i, j))
    return tuple(out)


def _weights(
    joints: tuple[OptimizedJoint, ...],
    evidence: dict[str, TransitionEvidence],
    objective: ObjectivePriority,
) -> np.ndarray:
    w = np.zeros((len(joints),), dtype=np.float64)
    for i, joint in enumerate(joints):
        ev = evidence.get(joint.transition_id)
        motion = 0.0 if ev is None else ev.motion_energy
        area = max(joint.min_critical_area, 0.0)
        if objective == "strength_first":
            score = 3.0 * area + 0.25 * motion
        elif objective == "coverage_first":
            score = 1.0 + 0.75 * area + 0.75 * motion
        else:
            score = 2.0 * area + 0.50 * motion
        w[i] = score
    return w


def select_joints_milp(
    candidates: tuple[OptimizedJoint, ...],
    evidence: dict[str, TransitionEvidence],
    am: AMProfile,
    collision_margin_mm: float,
    policy: GlobalOptimizerPolicy,
) -> Result[GlobalSelectionResult, GlobalOptimizeError]:
    if len(candidates) == 0:
        return Result.ok(
            GlobalSelectionResult(
                selected_transition_ids=tuple(),
                dropped_transition_ids=tuple(),
                objective_value=0.0,
                status="empty",
            )
        )

    pairs = _collision_pairs(candidates, am=am, collision_margin_mm=collision_margin_mm)
    weights = _weights(candidates, evidence=evidence, objective=policy.objective_priority)
    c = -weights
    integrality = np.ones((len(candidates),), dtype=np.int8)
    bounds = Bounds(lb=np.zeros_like(c), ub=np.ones_like(c))

    constraints: list[LinearConstraint] = []
    if len(pairs) > 0:
        a = np.zeros((len(pairs), len(candidates)), dtype=np.float64)
        b = np.ones((len(pairs),), dtype=np.float64)
        for row, (i, j) in enumerate(pairs):
            a[row, i] = 1.0
            a[row, j] = 1.0
        constraints.append(LinearConstraint(a, -np.inf * np.ones_like(b), b))

    try:
        out = milp(
            c=c,
            integrality=integrality,
            bounds=bounds,
            constraints=constraints if len(constraints) > 0 else None,
            options={"time_limit": float(policy.milp_time_limit_sec)},
        )
    except ValueError as exc:
        return Result.err(GlobalOptimizeError(code="global.milp_error", message=str(exc)))

    if out.x is None:
        return Result.err(
            GlobalOptimizeError(
                code="global.milp_no_solution",
                message=f"MILP did not return a solution (status={out.status})",
            )
        )

    chosen = tuple(i for i, x in enumerate(out.x.tolist()) if float(x) >= 0.5)
    selected = tuple(candidates[i].transition_id for i in chosen)
    selected_set = set(selected)
    dropped = tuple(c.transition_id for c in candidates if c.transition_id not in selected_set)

    objective = float(np.dot(weights, np.asarray(out.x, dtype=np.float64)))
    return Result.ok(
        GlobalSelectionResult(
            selected_transition_ids=selected,
            dropped_transition_ids=dropped,
            objective_value=objective,
            status=f"status_{out.status}",
        )
    )


def refine_selected_continuous(
    selected: tuple[OptimizedJoint, ...],
    required_area_mm2: dict[str, float],
    am: AMProfile,
    max_iter: int,
) -> Result[tuple[OptimizedJoint, ...], JointOptimizeError]:
    # Current refinement keeps centers fixed and preserves the global MILP
    # collision-feasible set. This stage is intentionally conservative.
    _ = (required_area_mm2, am, max_iter)
    return Result.ok(selected)
