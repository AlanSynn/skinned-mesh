from __future__ import annotations

from dataclasses import dataclass
from random import Random

import numpy as np

from skinned_mesh.core.domain import (
    FabricationMesh,
    LinkTree,
    RigidSegmentation,
    SkinWeights,
    Transition,
)
from skinned_mesh.core.errors import TransitionError
from skinned_mesh.core.result import Result


@dataclass(frozen=True)
class TransitionEstimationOutput:
    transitions: tuple[Transition, ...]
    rejected_count: int


def _ordered_link_pair(
    a: str,
    b: str,
    depth_map: dict[str, int],
    rng: Random,
) -> tuple[str, str]:
    depth_a = depth_map[a]
    depth_b = depth_map[b]
    if depth_a < depth_b:
        return a, b
    if depth_b < depth_a:
        return b, a
    if rng.random() < 0.5:
        return a, b
    return b, a


def _vector3(arr: np.ndarray) -> tuple[float, float, float]:
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def _are_adjacent_links(
    a: str,
    b: str,
    parent_map: dict[str, str | None],
) -> bool:
    return parent_map.get(a) == b or parent_map.get(b) == a


def estimate_oriented_transitions(
    mesh: FabricationMesh,
    skin: SkinWeights,
    seg: RigidSegmentation,
    links: LinkTree,
    degeneracy_factor: float,
    seed: int,
    allow_non_adjacent_links: bool = False,
) -> Result[TransitionEstimationOutput, TransitionError]:
    if not links.is_valid():
        return Result.err(
            TransitionError(
                code="transition.invalid_tree",
                message="Link tree is invalid or not rooted",
            )
        )

    depth_map = links.depth_map()
    parent_map = links.parent_map()
    rng = Random(seed)
    link_names = skin.link_names

    grouped_edges: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for j, k in seg.transition_edges:
        lj_idx = seg.dominant_link_index[j]
        lk_idx = seg.dominant_link_index[k]
        if lj_idx == lk_idx:
            continue
        lj = link_names[lj_idx]
        lk = link_names[lk_idx]
        if not allow_non_adjacent_links and not _are_adjacent_links(lj, lk, parent_map):
            continue
        ordered = _ordered_link_pair(lj, lk, depth_map, rng)
        grouped_edges.setdefault(ordered, []).append((j, k))

    transitions: list[Transition] = []
    rejected = 0

    vertices_np = np.asarray(mesh.vertices, dtype=np.float64)

    for (m, o), edges in grouped_edges.items():
        points: list[np.ndarray] = []
        root_vertices: list[np.ndarray] = []
        leaf_vertices: list[np.ndarray] = []

        for j, k in edges:
            lj_idx = seg.dominant_link_index[j]
            lk_idx = seg.dominant_link_index[k]
            lj = link_names[lj_idx]
            lk = link_names[lk_idx]

            wj = skin.weights[j][lj_idx]
            wk = skin.weights[k][lk_idx]
            denom = wj + wk
            if denom <= 1e-12:
                continue

            pjk = (wj / denom) * vertices_np[j] + (wk / denom) * vertices_np[k]
            points.append(pjk)

            if lj == m and lk == o:
                root_vertices.append(vertices_np[j])
                leaf_vertices.append(vertices_np[k])
            elif lj == o and lk == m:
                root_vertices.append(vertices_np[k])
                leaf_vertices.append(vertices_np[j])

        if len(points) < 3:
            rejected += 1
            continue

        point_matrix = np.vstack(points)
        mean = np.mean(point_matrix, axis=0)
        centered = point_matrix - mean
        cov = centered.T @ centered / float(max(1, len(points) - 1))

        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals_sorted = np.sort(eigvals)
        lam1 = float(eigvals_sorted[0])
        lam2 = float(eigvals_sorted[1])
        lam3 = float(eigvals_sorted[2])

        if lam2 <= 1e-12:
            rejected += 1
            continue

        if (lam3 / lam2) >= degeneracy_factor:
            rejected += 1
            continue

        normal = eigvecs[:, int(np.argmin(eigvals))]

        root_pos = 0
        leaf_neg = 0
        for rv in root_vertices:
            if float(np.dot(rv - mean, normal)) > 0.0:
                root_pos += 1
        for lv in leaf_vertices:
            if float(np.dot(lv - mean, normal)) < 0.0:
                leaf_neg += 1

        sign = 1.0 if root_pos >= leaf_neg else -1.0
        oriented_normal = sign * normal

        transition_id = f"{m}->{o}"
        transitions.append(
            Transition(
                transition_id=transition_id,
                root_side_link=m,
                leaf_side_link=o,
                center=_vector3(mean),
                normal=_vector3(oriented_normal),
                eigenvalues=(lam1, lam2, lam3),
                points=tuple(_vector3(p) for p in points),
            )
        )

    transitions.sort(key=lambda t: t.transition_id)
    return Result.ok(
        TransitionEstimationOutput(
            transitions=tuple(transitions),
            rejected_count=rejected,
        )
    )
