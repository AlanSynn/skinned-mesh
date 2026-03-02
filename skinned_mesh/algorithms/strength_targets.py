from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from skinned_mesh.core.domain import OrientedJointLocation, Transition
from skinned_mesh.core.errors import StrengthTargetError
from skinned_mesh.core.optimizer_domain import MaterialProfile, MotionTrace, TransitionEvidence
from skinned_mesh.core.result import Result


@dataclass(frozen=True)
class StrengthTargetOutput:
    required_area_mm2: dict[str, float]
    evidence_by_transition: dict[str, TransitionEvidence]


def _name_to_index(trace: MotionTrace) -> dict[str, int]:
    return {name: idx for idx, name in enumerate(trace.joint_names)}


def _pair_motion_energy(
    trace: MotionTrace,
    root_idx: int,
    leaf_idx: int,
) -> float:
    rel = trace.positions_xyz[:, leaf_idx, :] - trace.positions_xyz[:, root_idx, :]
    if rel.shape[0] < 3:
        return 0.0
    vel = (rel[1:, :] - rel[:-1, :]) * trace.fps
    if vel.shape[0] < 2:
        return float(np.mean(np.linalg.norm(vel, axis=1)))
    acc = (vel[1:, :] - vel[:-1, :]) * trace.fps
    return float(np.mean(np.linalg.norm(acc, axis=1)))


def _material_scale(material: MaterialProfile) -> float:
    shear_allow = max(material.allowable_shear_mpa / material.safety_factor, 0.1)
    density_scale = material.density_kg_m3 / 1000.0
    return density_scale / shear_allow


def estimate_per_joint_required_area(
    transitions: tuple[Transition, ...],
    sat_locations: tuple[OrientedJointLocation, ...],
    motion: MotionTrace | None,
    material: MaterialProfile,
    global_amin_mm2: float,
) -> Result[StrengthTargetOutput, StrengthTargetError]:
    if global_amin_mm2 <= 0.0:
        return Result.err(
            StrengthTargetError(
                code="strength.invalid_amin",
                message="global_amin_mm2 must be positive",
            )
        )
    sat_by_id = {s.transition_id: s for s in sat_locations}
    evidence: dict[str, TransitionEvidence] = {}
    required: dict[str, float] = {}

    name_to_idx: dict[str, int] = {}
    if motion is not None:
        if motion.positions_xyz.ndim != 3 or motion.positions_xyz.shape[-1] != 3:
            return Result.err(
                StrengthTargetError(
                    code="strength.motion_shape",
                    message="MotionTrace.positions_xyz must have shape (F, J, 3)",
                )
            )
        name_to_idx = _name_to_index(motion)

    k = _material_scale(material)
    missing_links: list[str] = []
    for t in transitions:
        loc = sat_by_id.get(t.transition_id)
        rmax = 0.0 if loc is None else max(loc.rmax, 0.0)
        energy = 0.0
        if motion is not None:
            root_idx = name_to_idx.get(t.root_side_link)
            leaf_idx = name_to_idx.get(t.leaf_side_link)
            if root_idx is None or leaf_idx is None:
                missing_links.append(t.transition_id)
            else:
                energy = _pair_motion_energy(motion, root_idx=root_idx, leaf_idx=leaf_idx)

        torque_proxy = energy * max(rmax, 1e-6)
        # Conservative conversion: higher motion energy and larger lever arm require
        # more area; keep a practical cap to avoid exploding targets.
        area = global_amin_mm2 + 0.05 * torque_proxy * k
        cap = 8.0 * global_amin_mm2
        area_clamped = float(min(max(area, global_amin_mm2), cap))
        required[t.transition_id] = area_clamped
        evidence[t.transition_id] = TransitionEvidence(
            transition_id=t.transition_id,
            motion_energy=float(energy),
            torque_proxy_nmm=float(torque_proxy),
            required_area_mm2=area_clamped,
            chain_id=t.root_side_link,
        )
    if len(missing_links) > 0:
        sample = ", ".join(sorted(missing_links)[:8])
        suffix = "..." if len(missing_links) > 8 else ""
        return Result.err(
            StrengthTargetError(
                code="strength.motion_joint_missing",
                message=(
                    "Motion joint names do not match transitions for: "
                    f"{sample}{suffix}"
                ),
            )
        )

    return Result.ok(
        StrengthTargetOutput(
            required_area_mm2=required,
            evidence_by_transition=evidence,
        )
    )
