from __future__ import annotations

import numpy as np

from skinned_mesh.algorithms.scale_axis import line_midpoint_from_mesh
from skinned_mesh.core.domain import FabricationMesh


def _unit_cube_mesh() -> FabricationMesh:
    vertices = (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 1.0),
        (1.0, 1.0, 1.0),
        (0.0, 1.0, 1.0),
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


def test_line_midpoint_inside_segment_from_internal_origin() -> None:
    mesh = _unit_cube_mesh()
    origin = np.asarray([0.5, 0.5, 0.2], dtype=np.float64)
    direction = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    mid = line_midpoint_from_mesh(mesh=mesh, origin=origin, direction=direction)
    assert mid is not None
    assert np.allclose(mid, np.asarray([0.5, 0.5, 0.5], dtype=np.float64), atol=1e-6)


def test_line_midpoint_inside_segment_from_external_origin() -> None:
    mesh = _unit_cube_mesh()
    origin = np.asarray([0.5, 0.5, 1.8], dtype=np.float64)
    direction = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    mid = line_midpoint_from_mesh(mesh=mesh, origin=origin, direction=direction)
    assert mid is not None
    assert np.allclose(mid, np.asarray([0.5, 0.5, 0.5], dtype=np.float64), atol=1e-6)


def test_line_midpoint_returns_none_for_non_intersecting_line() -> None:
    mesh = _unit_cube_mesh()
    origin = np.asarray([2.0, 2.0, 2.0], dtype=np.float64)
    direction = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
    mid = line_midpoint_from_mesh(mesh=mesh, origin=origin, direction=direction)
    assert mid is None
