from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from skinned_mesh.core.domain import (
    AutoModelPolicy,
    CoreTransitionSet,
    FabricationMesh,
    OrientedJointLocation,
    Transition,
)


@dataclass(frozen=True)
class _TransitionFeature:
    transition_id: str
    center: np.ndarray
    lateral_ratio: float
    height_ratio: float
    rmax: float
    side: str


def _axis_index(axis_name: str) -> int:
    table = {"x": 0, "y": 1, "z": 2}
    return table.get(axis_name, 2)


def _lateral_index(height_axis: int, extents: np.ndarray) -> int:
    candidates = [0, 1, 2]
    candidates.remove(height_axis)
    a = candidates[0]
    b = candidates[1]
    return a if extents[a] >= extents[b] else b


def _build_features(
    mesh: FabricationMesh,
    transitions: tuple[Transition, ...],
    sat_locations: tuple[OrientedJointLocation, ...],
    height_axis: str,
) -> tuple[_TransitionFeature, ...]:
    sat_by_id = {s.transition_id: s for s in sat_locations}
    bmin_v, bmax_v = mesh.bounds()
    bmin = np.asarray(bmin_v, dtype=np.float64)
    bmax = np.asarray(bmax_v, dtype=np.float64)
    ext = np.maximum(bmax - bmin, 1e-6)

    h_axis = _axis_index(height_axis)
    l_axis = _lateral_index(h_axis, ext)
    h_min = float(bmin[h_axis])
    h_extent = float(ext[h_axis])
    l_mid = float(0.5 * (bmin[l_axis] + bmax[l_axis]))
    l_half = float(max(0.5 * ext[l_axis], 1e-6))

    out: list[_TransitionFeature] = []
    for t in transitions:
        sat = sat_by_id.get(t.transition_id)
        center = np.asarray(sat.center if sat is not None else t.center, dtype=np.float64)
        rmax = float(sat.rmax) if sat is not None else 0.0
        lateral_ratio = float(abs(center[l_axis] - l_mid) / l_half)
        height_ratio = float((center[h_axis] - h_min) / h_extent)
        side = "left" if center[l_axis] < l_mid else "right"
        out.append(
            _TransitionFeature(
                transition_id=t.transition_id,
                center=center,
                lateral_ratio=lateral_ratio,
                height_ratio=height_ratio,
                rmax=rmax,
                side=side,
            )
        )
    return tuple(out)


def select_core_transitions(
    transitions: tuple[Transition, ...],
    sat_locations: tuple[OrientedJointLocation, ...],
    mesh: FabricationMesh,
    axis_height: str,
    policy: AutoModelPolicy,
    arm_per_side: int,
) -> CoreTransitionSet:
    features = _build_features(
        mesh=mesh,
        transitions=transitions,
        sat_locations=sat_locations,
        height_axis=axis_height,
    )

    arm_candidates = [
        f
        for f in features
        if f.lateral_ratio >= policy.arm_lateral_ratio_min
        and policy.arm_height_ratio_min <= f.height_ratio <= policy.arm_height_ratio_max
    ]
    left = [f for f in arm_candidates if f.side == "left"]
    right = [f for f in arm_candidates if f.side == "right"]
    left.sort(key=lambda f: (f.rmax, f.lateral_ratio), reverse=True)
    right.sort(key=lambda f: (f.rmax, f.lateral_ratio), reverse=True)

    neck_candidates = [
        f
        for f in features
        if f.lateral_ratio <= policy.neck_lateral_ratio_max
        and f.height_ratio >= policy.neck_height_ratio_min
    ]
    neck_candidates.sort(key=lambda f: (f.height_ratio, f.rmax), reverse=True)
    neck_id = neck_candidates[0].transition_id if len(neck_candidates) > 0 else None

    return CoreTransitionSet(
        arm_left_ids=tuple(f.transition_id for f in left[:arm_per_side]),
        arm_right_ids=tuple(f.transition_id for f in right[:arm_per_side]),
        neck_id=neck_id,
    )
