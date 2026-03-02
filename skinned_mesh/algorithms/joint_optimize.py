from __future__ import annotations

from math import sqrt

import numpy as np

from skinned_mesh.algorithms.joint_models import (
    ball_critical_areas,
    hinge_critical_areas,
    is_ball_feasible,
    is_hinge_feasible,
    min_critical_area,
)
from skinned_mesh.core.domain import (
    AMProfile,
    BallSocketParameters,
    HingeParameters,
    JointRangeSpec,
    OptimizedJoint,
    OrientedJointLocation,
)
from skinned_mesh.core.errors import JointOptimizeError
from skinned_mesh.core.result import Result


def _optimize_ball(
    loc: OrientedJointLocation,
    am: AMProfile,
    ranges: JointRangeSpec,
) -> tuple[BallSocketParameters | None, tuple[float, float, float], float]:
    rmax = loc.rmax
    d = am.min_clearance_mm

    if rmax <= d * 1.5:
        return None, (0.0, 0.0, 0.0), 0.0

    best_params: BallSocketParameters | None = None
    best_areas = (0.0, 0.0, 0.0)
    best_min = 0.0

    r_candidates = np.linspace(d * 1.05, rmax * 0.98, num=36)
    for r in r_candidates:
        lower = sqrt(max(0.0, r * r - (r - d) * (r - d))) + 1e-6
        upper = (r - d) - 1e-6
        if lower >= upper:
            continue
        h_candidates = np.linspace(lower, upper, num=32)

        for h in h_candidates:
            params = BallSocketParameters(r=float(r), h=float(h))
            if not is_ball_feasible(params, rmax=rmax, am=am):
                continue
            areas = ball_critical_areas(params, rmax=rmax, am=am, brange=ranges.ball_range)
            area_min = min_critical_area(areas)
            if area_min > best_min:
                best_min = area_min
                best_params = params
                best_areas = areas

    return best_params, best_areas, best_min


def _hinge_bounds(rmax: float, d: float) -> tuple[float, float, float, float, float, float]:
    r_lo = d * 1.05
    r_hi = max(r_lo + 1e-3, 0.45 * rmax)
    R_lo = r_lo + d + 1e-3
    R_hi = max(R_lo + 1e-3, 0.9 * rmax)
    b_lo = 2.0 * d + 1e-3
    b_hi = max(b_lo + 1e-3, 1.8 * rmax)
    return r_lo, r_hi, R_lo, R_hi, b_lo, b_hi


def _optimize_hinge(
    loc: OrientedJointLocation,
    am: AMProfile,
    ranges: JointRangeSpec,
) -> tuple[HingeParameters | None, tuple[float, float, float], float]:
    rmax = loc.rmax
    d = am.min_clearance_mm

    if rmax <= 2.0 * d:
        return None, (0.0, 0.0, 0.0), 0.0

    best_params: HingeParameters | None = None
    best_areas = (0.0, 0.0, 0.0)
    best_min = 0.0

    r_lo, r_hi, R_lo, R_hi, b_lo, b_hi = _hinge_bounds(rmax, d)
    r_candidates = np.linspace(r_lo, r_hi, num=22)
    R_candidates = np.linspace(R_lo, R_hi, num=22)
    b_candidates = np.linspace(b_lo, b_hi, num=22)

    for r in r_candidates:
        for R in R_candidates:
            if R <= r + d:
                continue
            for b in b_candidates:
                params = HingeParameters(R=float(R), r=float(r), b=float(b))
                if not is_hinge_feasible(params, rmax=rmax, am=am):
                    continue
                areas = hinge_critical_areas(params, rmax=rmax, am=am, hrange=ranges.hinge_range)
                area_min = min_critical_area(areas)
                if area_min > best_min:
                    best_min = area_min
                    best_params = params
                    best_areas = areas

    return best_params, best_areas, best_min


def optimize_joint_at_location(
    loc: OrientedJointLocation,
    am: AMProfile,
    ranges: JointRangeSpec,
) -> Result[OptimizedJoint, JointOptimizeError]:
    if ranges.kind == "ball_socket":
        ball_params, areas, area_min = _optimize_ball(loc, am, ranges)
        if ball_params is None:
            return Result.err(
                JointOptimizeError(
                    code="joint.infeasible",
                    message=f"No feasible ball-socket for {loc.transition_id}",
                )
            )
        feasible = area_min >= am.amin_mm2
        return Result.ok(
            OptimizedJoint(
                transition_id=loc.transition_id,
                model_kind="ball_socket",
                center=loc.center,
                normal=loc.normal,
                rmax=loc.rmax,
                min_critical_area=area_min,
                critical_areas=areas,
                parameters_ball=ball_params,
                parameters_hinge=None,
                feasible=feasible,
            )
        )

    hinge_params, areas, area_min = _optimize_hinge(loc, am, ranges)
    if hinge_params is None:
        return Result.err(
            JointOptimizeError(
                code="joint.infeasible",
                message=f"No feasible hinge for {loc.transition_id}",
            )
        )
    feasible = area_min >= am.amin_mm2
    return Result.ok(
        OptimizedJoint(
            transition_id=loc.transition_id,
            model_kind="hinge",
            center=loc.center,
            normal=loc.normal,
            rmax=loc.rmax,
            min_critical_area=area_min,
            critical_areas=areas,
            parameters_ball=None,
            parameters_hinge=hinge_params,
            feasible=feasible,
        )
    )
