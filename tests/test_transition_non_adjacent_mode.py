from __future__ import annotations

from skinned_mesh.algorithms.transition_estimation import estimate_oriented_transitions
from skinned_mesh.core.domain import (
    FabricationMesh,
    LinkNode,
    LinkTree,
    RigidSegmentation,
    SkinWeights,
)


def test_transition_non_adjacent_allowed_in_baseline_mode() -> None:
    mesh = FabricationMesh(
        vertices=(
            (-1.0, -1.0, 0.0),
            (1.0, -1.0, 0.0),
            (1.0, 1.0, 0.0),
            (-1.0, 1.0, 0.0),
        ),
        faces=((0, 1, 2), (0, 2, 3)),
    )
    skin = SkinWeights(
        link_names=("root", "a", "b", "c"),
        weights=(
            (0.0, 0.0, 1.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
            (0.0, 0.0, 1.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        ),
    )
    seg = RigidSegmentation(
        dominant_link_index=(2, 3, 2, 3),
        transition_edges=((0, 1), (1, 2), (2, 3), (3, 0)),
    )
    links = LinkTree(
        links=(
            LinkNode(name="root", parent=None),
            LinkNode(name="a", parent="root"),
            LinkNode(name="b", parent="a"),
            LinkNode(name="c", parent="root"),
        )
    )

    strict = estimate_oriented_transitions(
        mesh=mesh,
        skin=skin,
        seg=seg,
        links=links,
        degeneracy_factor=4.0,
        seed=1234,
        allow_non_adjacent_links=False,
    )
    relaxed = estimate_oriented_transitions(
        mesh=mesh,
        skin=skin,
        seg=seg,
        links=links,
        degeneracy_factor=4.0,
        seed=1234,
        allow_non_adjacent_links=True,
    )
    assert strict.is_ok
    assert relaxed.is_ok
    assert len(strict.value.transitions) == 0
    assert len(relaxed.value.transitions) == 1
