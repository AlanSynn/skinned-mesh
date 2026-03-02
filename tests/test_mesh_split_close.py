from __future__ import annotations

from collections import defaultdict

from skinned_mesh.core.domain import FabricationMesh, RigidSegmentation
from skinned_mesh.geometry.mesh_close import close_mesh_boundaries
from skinned_mesh.geometry.mesh_split import split_mesh_by_links


def _cube() -> FabricationMesh:
    vertices = (
        (-1.0, -1.0, -1.0),
        (1.0, -1.0, -1.0),
        (1.0, 1.0, -1.0),
        (-1.0, 1.0, -1.0),
        (-1.0, -1.0, 1.0),
        (1.0, -1.0, 1.0),
        (1.0, 1.0, 1.0),
        (-1.0, 1.0, 1.0),
    )
    faces = (
        (0, 1, 2),
        (0, 2, 3),
        (4, 6, 5),
        (4, 7, 6),
        (0, 5, 1),
        (0, 4, 5),
        (3, 2, 6),
        (3, 6, 7),
        (0, 3, 7),
        (0, 7, 4),
        (1, 5, 6),
        (1, 6, 2),
    )
    return FabricationMesh(vertices=vertices, faces=faces)


def _boundary_edge_count(mesh: FabricationMesh) -> int:
    counts: dict[tuple[int, int], int] = defaultdict(int)
    for i, j, k in mesh.faces:
        for a, b in ((i, j), (j, k), (k, i)):
            edge = (a, b) if a < b else (b, a)
            counts[edge] += 1
    return sum(1 for _, c in counts.items() if c == 1)


def test_split_and_close_mesh_parts() -> None:
    mesh = _cube()
    seg = RigidSegmentation(
        dominant_link_index=(0, 1, 1, 0, 0, 1, 1, 0),
        transition_edges=((0, 1),),
    )
    parts = split_mesh_by_links(mesh, seg, ("left", "right"))
    assert set(parts.keys()) == {"left", "right"}

    left_closed = close_mesh_boundaries(parts["left"])
    right_closed = close_mesh_boundaries(parts["right"])

    assert len(left_closed.faces) >= len(parts["left"].faces)
    assert len(right_closed.faces) >= len(parts["right"].faces)
    assert _boundary_edge_count(left_closed) <= _boundary_edge_count(parts["left"])
    assert _boundary_edge_count(right_closed) <= _boundary_edge_count(parts["right"])
