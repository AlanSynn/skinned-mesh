from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

from skinned_mesh.app.pipeline_joints import RejectedJointCandidate
from skinned_mesh.core.domain import OptimizedJoint, OrientedJointLocation, Transition


@dataclass(frozen=True)
class StageDropDetail:
    transition_id: str
    reason_code: str
    message: str
    min_critical_area: float | None


@dataclass(frozen=True)
class SatQualityDetail:
    transition_id: str
    center_offset_mm: float
    offset_along_normal_mm: float
    offset_in_plane_mm: float
    rmax_mm: float
    offset_over_rmax: float


@dataclass(frozen=True)
class StageDiagnostics:
    transitions_total: int
    transitions_rejected_total: int
    sat_total: int
    optimized_after_sat_total: int
    optimized_pre_collision_total: int
    final_total: int
    dropped_after_sat_ids: tuple[str, ...]
    dropped_after_global_opt_ids: tuple[str, ...]
    dropped_after_collision_ids: tuple[str, ...]
    dropped_after_sat_details: tuple[StageDropDetail, ...]
    dropped_after_global_opt_details: tuple[StageDropDetail, ...]
    sat_offset_stats_mm: dict[str, float]
    sat_offset_over_rmax_stats: dict[str, float]
    sat_quality_top_offset: tuple[SatQualityDetail, ...]


def _vec_sub(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _norm(v: tuple[float, float, float]) -> float:
    return sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _normalize(v: tuple[float, float, float]) -> tuple[float, float, float]:
    n = _norm(v)
    if n <= 1e-12:
        return (1.0, 0.0, 0.0)
    return (v[0] / n, v[1] / n, v[2] / n)


def _project(
    v: tuple[float, float, float],
    n: tuple[float, float, float],
) -> tuple[float, float, float]:
    t = _dot(v, n)
    return (t * n[0], t * n[1], t * n[2])


def _quantiles(values: list[float]) -> dict[str, float]:
    if len(values) == 0:
        return {"min": 0.0, "p50": 0.0, "p90": 0.0, "max": 0.0}
    s = sorted(values)
    n = len(s)

    def q(p: float) -> float:
        idx = round((n - 1) * p)
        idx = min(max(idx, 0), n - 1)
        return float(s[idx])

    return {
        "min": float(s[0]),
        "p50": q(0.50),
        "p90": q(0.90),
        "max": float(s[-1]),
    }


def build_stage_diagnostics(
    transitions: tuple[Transition, ...],
    sat_locations: tuple[OrientedJointLocation, ...],
    optimized_after_sat: tuple[OptimizedJoint, ...],
    optimized_pre_collision: tuple[OptimizedJoint, ...],
    final_joints: tuple[OptimizedJoint, ...],
    rejected_transition_count: int,
    rejected_optimize: tuple[RejectedJointCandidate, ...],
    rejected_global_opt: tuple[RejectedJointCandidate, ...] = tuple(),
) -> StageDiagnostics:
    transition_ids = {t.transition_id for t in transitions}
    sat_by_id = {s.transition_id: s for s in sat_locations}
    after_sat_ids = {j.transition_id for j in optimized_after_sat}
    pre_ids = {j.transition_id for j in optimized_pre_collision}
    final_ids = {j.transition_id for j in final_joints}

    dropped_after_sat_ids = tuple(
        sorted(tid for tid in sat_by_id.keys() if tid not in after_sat_ids)
    )
    dropped_after_global_opt_ids = tuple(sorted(tid for tid in after_sat_ids if tid not in pre_ids))
    dropped_after_collision_ids = tuple(sorted(tid for tid in pre_ids if tid not in final_ids))

    rejected_by_id = {r.transition_id: r for r in rejected_optimize}
    dropped_details: list[StageDropDetail] = []
    for tid in dropped_after_sat_ids:
        r = rejected_by_id.get(tid)
        if r is None:
            dropped_details.append(
                StageDropDetail(
                    transition_id=tid,
                    reason_code="joint.unknown",
                    message="Dropped after SAT but no optimize detail was recorded",
                    min_critical_area=None,
                )
            )
        else:
            dropped_details.append(
                StageDropDetail(
                    transition_id=tid,
                    reason_code=r.reason_code,
                    message=r.message,
                    min_critical_area=r.min_critical_area,
                )
            )
    rejected_global_by_id = {r.transition_id: r for r in rejected_global_opt}
    dropped_global_details: list[StageDropDetail] = []
    for tid in dropped_after_global_opt_ids:
        r = rejected_global_by_id.get(tid)
        if r is None:
            dropped_global_details.append(
                StageDropDetail(
                    transition_id=tid,
                    reason_code="global.unknown",
                    message="Dropped by global optimization but no detail was recorded",
                    min_critical_area=None,
                )
            )
        else:
            dropped_global_details.append(
                StageDropDetail(
                    transition_id=tid,
                    reason_code=r.reason_code,
                    message=r.message,
                    min_critical_area=r.min_critical_area,
                )
            )

    sat_quality: list[SatQualityDetail] = []
    for t in transitions:
        s = sat_by_id.get(t.transition_id)
        if s is None:
            continue
        n = _normalize(t.normal)
        delta = _vec_sub(s.center, t.center)
        along_abs = abs(_dot(delta, n))
        proj = _project(delta, n)
        in_plane = _vec_sub(delta, proj)
        in_plane_len = _norm(in_plane)
        dist = _norm(delta)
        rmax = max(s.rmax, 1e-12)
        sat_quality.append(
            SatQualityDetail(
                transition_id=t.transition_id,
                center_offset_mm=dist,
                offset_along_normal_mm=along_abs,
                offset_in_plane_mm=in_plane_len,
                rmax_mm=s.rmax,
                offset_over_rmax=dist / rmax,
            )
        )

    sat_quality_sorted = sorted(sat_quality, key=lambda x: x.center_offset_mm, reverse=True)

    return StageDiagnostics(
        transitions_total=len(transition_ids),
        transitions_rejected_total=rejected_transition_count,
        sat_total=len(sat_by_id),
        optimized_after_sat_total=len(after_sat_ids),
        optimized_pre_collision_total=len(pre_ids),
        final_total=len(final_ids),
        dropped_after_sat_ids=dropped_after_sat_ids,
        dropped_after_global_opt_ids=dropped_after_global_opt_ids,
        dropped_after_collision_ids=dropped_after_collision_ids,
        dropped_after_sat_details=tuple(dropped_details),
        dropped_after_global_opt_details=tuple(dropped_global_details),
        sat_offset_stats_mm=_quantiles([x.center_offset_mm for x in sat_quality]),
        sat_offset_over_rmax_stats=_quantiles([x.offset_over_rmax for x in sat_quality]),
        sat_quality_top_offset=tuple(sat_quality_sorted[:12]),
    )
