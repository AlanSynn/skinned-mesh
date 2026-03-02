from __future__ import annotations

from skinned_mesh.algorithms.scale_axis import ScaleAxisConfig, place_joint_centers_on_scale_axis
from skinned_mesh.core.domain import FabricationMesh, Transition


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


def test_scale_axis_fast_mode_places_center_without_sampling() -> None:
    mesh = _unit_cube_mesh()
    transition = Transition(
        transition_id="t0",
        root_side_link="root",
        leaf_side_link="child",
        center=(0.5, 0.5, 0.0),
        normal=(0.0, 0.0, 1.0),
        eigenvalues=(0.01, 0.2, 0.2),
        points=((0.5, 0.5, 0.0),),
    )

    out = place_joint_centers_on_scale_axis(
        mesh=mesh,
        transitions=(transition,),
        sat_cfg=ScaleAxisConfig(grid_steps=0),
    )
    assert out.is_ok

    loc = out.value[0]
    assert 0.0 < loc.center[0] < 1.0
    assert 0.0 < loc.center[1] < 1.0
    assert 0.0 < loc.center[2] < 1.0
    assert loc.rmax > 0.0
