from __future__ import annotations

from dataclasses import dataclass
from math import acos, pi, tan

import numpy as np

from skinned_mesh.core.domain import BallSocketParameters, BallSocketRange, HingeRange


@dataclass(frozen=True)
class BallSlotSample:
    theta_deg: float
    depth: float


@dataclass(frozen=True)
class BallSlotProfile:
    alpha_deg: float
    samples: tuple[BallSlotSample, ...]


def _phi_theta(theta_rad: float, brange: BallSocketRange | None) -> float:
    if brange is None:
        return 0.0
    if brange.constant_beta_deg is not None:
        return brange.constant_beta_deg * pi / 180.0

    a_deg = 0.0 if brange.phi_a_deg is None else brange.phi_a_deg
    b_deg = 0.0 if brange.phi_b_deg is None else brange.phi_b_deg
    value = (a_deg * np.sin(theta_rad) + b_deg * np.cos(theta_rad)) * pi / 180.0
    return float(value)


def compute_ball_slot_profile(
    params: BallSocketParameters,
    min_clearance_mm: float,
    brange: BallSocketRange | None,
    sample_count: int = 72,
) -> BallSlotProfile:
    r0 = params.r - min_clearance_mm
    if r0 <= 1e-9:
        return BallSlotProfile(alpha_deg=0.0, samples=tuple())

    alpha = acos(np.clip(params.h / r0, -1.0, 1.0))
    alpha_deg = alpha * 180.0 / pi

    samples: list[BallSlotSample] = []
    thetas = np.linspace(0.0, 2.0 * pi, sample_count, endpoint=False, dtype=np.float64)
    for theta in thetas:
        denom = tan(alpha + _phi_theta(float(theta), brange))
        if abs(denom) < 1e-9:
            f_theta = 0.0
        else:
            f_theta = params.h - (r0 / denom)
        samples.append(
            BallSlotSample(
                theta_deg=float(theta * 180.0 / pi),
                depth=float(max(0.0, f_theta)),
            )
        )

    return BallSlotProfile(alpha_deg=float(alpha_deg), samples=tuple(samples))


def hinge_stopper_angles(hrange: HingeRange | None) -> tuple[float, float]:
    if hrange is None:
        return (15.0, -15.0)
    return (float(hrange.forward_deg), float(-hrange.backward_deg))
