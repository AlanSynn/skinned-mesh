from __future__ import annotations

import json
from pathlib import Path

from skinned_mesh.algorithms.segmentation import segment_rigid_parts
from skinned_mesh.algorithms.transition_estimation import estimate_oriented_transitions
from skinned_mesh.app.io_loaders import load_input

EXAMPLE_MESH = Path("examples/cube_mesh.json")
EXAMPLE_SKIN = Path("examples/cube_skin.json")


def test_example_inputs_exist() -> None:
    assert EXAMPLE_MESH.exists()
    assert EXAMPLE_SKIN.exists()

    mesh = json.loads(EXAMPLE_MESH.read_text())
    skin = json.loads(EXAMPLE_SKIN.read_text())
    assert "vertices" in mesh and "faces" in mesh
    assert "weights" in skin and "link_names" in skin


def test_segmentation_and_transition_estimation() -> None:
    loaded = load_input(str(EXAMPLE_MESH), str(EXAMPLE_SKIN))
    assert loaded.is_ok

    seg = segment_rigid_parts(loaded.value.mesh, loaded.value.skin)
    assert seg.is_ok
    assert len(seg.value.transition_edges) > 0

    out = estimate_oriented_transitions(
        mesh=loaded.value.mesh,
        skin=loaded.value.skin,
        seg=seg.value,
        links=loaded.value.links,
        degeneracy_factor=6.0,
        seed=1234,
    )
    assert out.is_ok
    assert len(out.value.transitions) >= 1

    ids = [t.transition_id for t in out.value.transitions]
    assert "root->limb" in ids

    tr = next(t for t in out.value.transitions if t.transition_id == "root->limb")
    assert abs(tr.center[0]) < 1e-6
    assert tr.eigenvalues[2] >= tr.eigenvalues[1] >= tr.eigenvalues[0]
