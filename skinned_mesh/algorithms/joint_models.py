from __future__ import annotations

from math import acos, cos, pi, sin, sqrt, tan

from skinned_mesh.core.domain import (
    AMProfile,
    BallSocketParameters,
    BallSocketRange,
    HingeParameters,
    HingeRange,
)


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def is_ball_feasible(params: BallSocketParameters, rmax: float, am: AMProfile) -> bool:
    r = params.r
    h = params.h
    d = am.min_clearance_mm
    if not (rmax > r > d):
        return False
    lower = sqrt(max(0.0, r * r - (r - d) * (r - d)))
    if not (r - d > h > lower):
        return False
    return True


def is_hinge_feasible(params: HingeParameters, rmax: float, am: AMProfile) -> bool:
    d = am.min_clearance_mm
    if not (params.r > d):
        return False
    if not (params.R > d + params.r):
        return False
    if not (params.b > 2.0 * d):
        return False
    if not (rmax * rmax > (params.b / 2.0) ** 2 + params.R * params.R):
        return False
    return True


def _ball_phi(theta: float, brange: BallSocketRange | None) -> float:
    if brange is None:
        return 0.0
    if brange.constant_beta_deg is not None:
        return brange.constant_beta_deg * pi / 180.0
    a = 0.0 if brange.phi_a_deg is None else brange.phi_a_deg
    b = 0.0 if brange.phi_b_deg is None else brange.phi_b_deg
    return (a * sin(theta) + b * cos(theta)) * pi / 180.0


def ball_critical_areas(
    params: BallSocketParameters,
    rmax: float,
    am: AMProfile,
    brange: BallSocketRange | None,
) -> tuple[float, float, float]:
    d = am.min_clearance_mm
    r = params.r
    h = params.h
    r0 = r - d

    a1 = pi * max(rmax * rmax - r * r, 0.0)

    throat = sqrt(max(r * r - r0 * r0, 0.0))
    a2 = 2.0 * pi * r0 * max(h - throat, 0.0)

    a3 = pi * max(r0 * r0 - h * h, 0.0)

    if brange is not None:
        alpha = acos(_clamp(h / max(r0, 1e-9), -1.0, 1.0))
        s = sqrt(max(r * r - r0 * r0, 0.0))
        n = 360
        dtheta = 2.0 * pi / n
        reduction = 0.0
        max_phi = 0.0
        for i in range(n):
            theta = i * dtheta
            phi = _ball_phi(theta, brange)
            max_phi = max(max_phi, phi)
            angle = alpha + phi
            tan_angle = tan(angle)
            if abs(tan_angle) <= 1e-9:
                f_theta = 0.0
            else:
                f_theta = h - (r0 / tan_angle)
            reduction += min(s, max(0.0, f_theta)) * r0 * dtheta
        a2 = max(0.0, a2 - reduction)

        if alpha + max_phi > pi / 2.0:
            exceed = alpha + max_phi - pi / 2.0
            ratio = _clamp(exceed / (pi / 2.0), 0.0, 1.0)
            a1 = max(0.0, a1 * (1.0 - ratio))

    return (a1, a2, a3)


def hinge_critical_areas(
    params: HingeParameters,
    rmax: float,
    am: AMProfile,
    hrange: HingeRange | None,
) -> tuple[float, float, float]:
    d = am.min_clearance_mm
    R, r, b = params.R, params.r, params.b

    a1 = 2.0 * pi * max(r - d, 0.0) ** 2
    a2 = 2.0 * max(b - 2.0 * d, 0.0) * max(R - d - r, 0.0)
    a3 = pi * rmax * rmax - 2.0 * b * max(R - (r - d), 0.0)
    a3 = max(0.0, a3)

    if hrange is not None:
        alpha = acos(_clamp(0.5, -1.0, 1.0))
        g_f = hrange.forward_deg * pi / 180.0
        g_b = hrange.backward_deg * pi / 180.0
        for gamma in (g_f, g_b):
            if alpha + gamma > pi / 2.0:
                exceed = alpha + gamma - pi / 2.0
                ratio = _clamp(exceed / (pi / 2.0), 0.0, 1.0)
                reduction = ratio * 0.5 * pi * max(r - d, 0.0) ** 2
                a3 = max(0.0, a3 - reduction)

    return (a1, a2, a3)


def min_critical_area(areas: tuple[float, float, float]) -> float:
    return min(areas[0], areas[1], areas[2])
