from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from skinned_mesh.algorithms.scale_axis_joint import choose_joint_center, estimate_rmax
from skinned_mesh.algorithms.scale_axis_medial import (
    compute_medial_axis_points,
    mesh_plane_intersections,
    ordered_cross_section_polygon,
)
from skinned_mesh.algorithms.scale_axis_pruning import prune_scale_axis_points
from skinned_mesh.core.domain import FabricationMesh, OrientedJointLocation, Transition
from skinned_mesh.core.errors import SatError
from skinned_mesh.core.result import Result


@dataclass(frozen=True)
class ScaleAxisConfig:
    grid_steps: int
    boundary_samples: int = 256
    scale_factor: float = 1.25
    rmax_rays: int = 96


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n <= 1e-12:
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return v / n


def _fast_joint_center_guess(
    center: np.ndarray,
    normal: np.ndarray,
    bmin: np.ndarray,
    bmax: np.ndarray,
) -> np.ndarray:
    bbox_center = 0.5 * (bmin + bmax)
    t = float(np.dot(bbox_center - center, normal))
    projected = center + t * normal

    eps = 1e-6
    lower = bmin + eps
    upper = bmax - eps
    if np.any(lower >= upper):
        lower = bmin
        upper = bmax
    return np.minimum(np.maximum(projected, lower), upper)


def _point_within_bbox(
    point: np.ndarray,
    bmin: np.ndarray,
    bmax: np.ndarray,
    margin: float,
) -> bool:
    lo = bmin - margin
    hi = bmax + margin
    return bool(np.all(point >= lo) and np.all(point <= hi))


def _ray_triangle_distances(
    origin: np.ndarray,
    direction: np.ndarray,
    triangles: np.ndarray,
) -> np.ndarray:
    eps = 1e-9
    v0 = triangles[:, 0, :]
    v1 = triangles[:, 1, :]
    v2 = triangles[:, 2, :]

    edge1 = v1 - v0
    edge2 = v2 - v0
    h = np.cross(np.broadcast_to(direction[None, :], edge2.shape), edge2)
    a = np.einsum("ij,ij->i", edge1, h)

    valid = np.abs(a) > eps
    f = np.zeros_like(a)
    f[valid] = 1.0 / a[valid]

    s = origin[None, :] - v0
    u = f * np.einsum("ij,ij->i", s, h)

    q = np.cross(s, edge1)
    v = f * np.einsum("ij,ij->i", np.broadcast_to(direction[None, :], q.shape), q)
    t = f * np.einsum("ij,ij->i", edge2, q)

    mask = valid & (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & ((u + v) <= 1.0) & (t > eps)
    return np.where(mask, t, np.inf)


def _line_midpoint_from_triangles(
    origin: np.ndarray,
    direction: np.ndarray,
    triangles: np.ndarray,
) -> np.ndarray | None:
    dn = _normalize(direction)
    forward = _ray_triangle_distances(origin=origin, direction=dn, triangles=triangles)
    backward = _ray_triangle_distances(origin=origin, direction=-dn, triangles=triangles)

    forward_finite = forward[np.isfinite(forward)]
    backward_finite = backward[np.isfinite(backward)]
    if forward_finite.size == 0 and backward_finite.size == 0:
        return None

    signed_hits = np.concatenate([forward_finite, -backward_finite], axis=0)
    if signed_hits.size < 2:
        return None
    signed_hits.sort()

    # Remove nearly duplicate t values from edge/vertex grazing hits.
    uniq: list[float] = []
    for t in signed_hits:
        tf = float(t)
        if len(uniq) == 0 or abs(tf - uniq[-1]) > 1e-6:
            uniq.append(tf)

    if len(uniq) < 2:
        return None

    # Closed meshes alternate outside/inside after sorted intersections.
    # Use the nearest inside interval midpoint along the test line.
    best_mid_t: float | None = None
    best_abs = float("inf")
    for i in range(0, len(uniq) - 1, 2):
        mid_t = 0.5 * (uniq[i] + uniq[i + 1])
        abs_mid = abs(mid_t)
        if abs_mid < best_abs:
            best_abs = abs_mid
            best_mid_t = mid_t

    if best_mid_t is None:
        return None
    return origin + best_mid_t * dn


def _has_hits_on_both_sides(
    origin: np.ndarray,
    direction: np.ndarray,
    triangles: np.ndarray,
) -> bool:
    dn = _normalize(direction)
    forward = _ray_triangle_distances(origin=origin, direction=dn, triangles=triangles)
    backward = _ray_triangle_distances(origin=origin, direction=-dn, triangles=triangles)
    return bool(np.any(np.isfinite(forward)) and np.any(np.isfinite(backward)))


def line_midpoint_from_mesh(
    mesh: FabricationMesh,
    origin: np.ndarray,
    direction: np.ndarray,
) -> np.ndarray | None:
    if len(mesh.faces) == 0:
        return None
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    triangles = vertices[faces]
    return _line_midpoint_from_triangles(origin=origin, direction=direction, triangles=triangles)


def _sanitize_center_with_mesh_line(
    center: np.ndarray,
    transition_center: np.ndarray,
    normal: np.ndarray,
    triangles: np.ndarray,
    bmin: np.ndarray,
    bmax: np.ndarray,
    bbox_margin: float,
) -> np.ndarray:
    # Keep SAT pick when the line through center already intersects on both
    # sides; this typically indicates a stable in-mesh center.
    if _has_hits_on_both_sides(origin=center, direction=normal, triangles=triangles):
        return center

    for origin in (center, transition_center):
        candidate = _line_midpoint_from_triangles(
            origin=origin,
            direction=normal,
            triangles=triangles,
        )
        if candidate is None:
            continue
        if _point_within_bbox(candidate, bmin=bmin, bmax=bmax, margin=bbox_margin):
            return candidate
    return center


def _place_single_transition(
    mesh: FabricationMesh,
    transition: Transition,
    cfg: ScaleAxisConfig,
    triangles: np.ndarray,
    bmin: np.ndarray,
    bmax: np.ndarray,
) -> Result[OrientedJointLocation, SatError]:
    center = np.asarray(transition.center, dtype=np.float64)
    normal = _normalize(np.asarray(transition.normal, dtype=np.float64))

    use_fast = cfg.grid_steps <= 0
    picked: np.ndarray | None = None
    mesh_diag = float(np.linalg.norm(bmax - bmin))
    bbox_margin = max(1e-6, 0.05 * mesh_diag)
    rmax_cap = max(1e-6, 0.55 * mesh_diag)
    fallback = _fast_joint_center_guess(center=center, normal=normal, bmin=bmin, bmax=bmax)

    if not use_fast:
        intersections = mesh_plane_intersections(mesh, transition)
        poly2d, _ = ordered_cross_section_polygon(intersections, center, normal)
        medial = compute_medial_axis_points(
            poly2d=poly2d,
            center=center,
            normal=normal,
            boundary_samples=max(cfg.boundary_samples, 24),
        )
        # Prefer raw medial candidates. Our pruning stage can retain outlier
        # candidates with inflated radius, which may push centers far away.
        picked = choose_joint_center(medial, transition)
        if picked is None:
            pruned = prune_scale_axis_points(medial, scale_factor=max(cfg.scale_factor, 1.0))
            picked = choose_joint_center(pruned, transition)

    if picked is None:
        picked = fallback
    elif not _point_within_bbox(picked, bmin=bmin, bmax=bmax, margin=bbox_margin):
        picked = fallback

    picked = _sanitize_center_with_mesh_line(
        center=picked,
        transition_center=center,
        normal=normal,
        triangles=triangles,
        bmin=bmin,
        bmax=bmax,
        bbox_margin=bbox_margin,
    )

    rmax = estimate_rmax(mesh=mesh, center=picked, direction_count=max(cfg.rmax_rays, 8))
    if rmax > rmax_cap:
        # SAT occasionally yields unstable cross-sections; fall back to a clamped
        # center estimate to avoid runaway joint radius.
        fallback_rmax = estimate_rmax(
            mesh=mesh,
            center=fallback,
            direction_count=max(cfg.rmax_rays, 8),
        )
        picked = fallback
        rmax = fallback_rmax
    if rmax > rmax_cap:
        return Result.err(
            SatError(
                code="sat.rmax_outlier",
                message=(
                    f"Computed outlier rmax={rmax:.6f} for {transition.transition_id} "
                    f"(cap={rmax_cap:.6f})"
                ),
            )
        )
    if rmax <= 0.0:
        return Result.err(
            SatError(
                code="sat.nonpositive_rmax",
                message=f"Computed non-positive rmax for {transition.transition_id}",
            )
        )

    return Result.ok(
        OrientedJointLocation(
            transition_id=transition.transition_id,
            center=(float(picked[0]), float(picked[1]), float(picked[2])),
            normal=(float(normal[0]), float(normal[1]), float(normal[2])),
            rmax=float(rmax),
        )
    )


def place_joint_centers_on_scale_axis(
    mesh: FabricationMesh,
    transitions: tuple[Transition, ...],
    sat_cfg: ScaleAxisConfig,
) -> Result[tuple[OrientedJointLocation, ...], SatError]:
    if len(transitions) == 0:
        return Result.ok(tuple())

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    triangles = vertices[faces]
    bmin = np.min(vertices, axis=0)
    bmax = np.max(vertices, axis=0)

    out: list[OrientedJointLocation] = []
    for transition in transitions:
        placed = _place_single_transition(
            mesh,
            transition,
            sat_cfg,
            triangles=triangles,
            bmin=bmin,
            bmax=bmax,
        )
        if placed.is_err:
            return Result.err(placed.error)
        out.append(placed.value)

    return Result.ok(tuple(out))
