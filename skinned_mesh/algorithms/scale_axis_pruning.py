from __future__ import annotations

import numpy as np

from skinned_mesh.algorithms.scale_axis_medial import MedialPoint


def prune_scale_axis_points(
    points: tuple[MedialPoint, ...],
    scale_factor: float,
) -> tuple[MedialPoint, ...]:
    if len(points) <= 1:
        return points

    kept: list[MedialPoint] = []
    sorted_pts = sorted(points, key=lambda p: p.radius, reverse=True)

    for cand in sorted_pts:
        c = np.asarray(cand.point3d, dtype=np.float64)
        rc = scale_factor * cand.radius
        contained = False
        for parent in kept:
            p = np.asarray(parent.point3d, dtype=np.float64)
            rp = scale_factor * parent.radius
            if float(np.linalg.norm(c - p)) + rc <= rp:
                contained = True
                break
        if not contained:
            kept.append(cand)

    return tuple(kept)
