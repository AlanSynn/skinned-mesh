from __future__ import annotations

import json
from pathlib import Path

from skinned_mesh.dl.backends.base import BackendRunInput
from skinned_mesh.dl.backends.riganything import RigAnythingAdapter
from skinned_mesh.dl.spec import RigAnythingConfig


def test_riganything_fallback_when_repo_missing(tmp_path: Path) -> None:
    mesh = tmp_path / "mesh.obj"
    mesh.write_text(
        "\n".join(
            [
                "v 0 0 0",
                "v 1 0 0",
                "v 0 1 0",
                "f 1 2 3",
            ]
        )
        + "\n"
    )

    adapter = RigAnythingAdapter(
        RigAnythingConfig(
            enabled=True,
            fallback_if_unavailable=True,
            fallback_joint_count=8,
            repo_dir=str(tmp_path / "missing_repo"),
            python_bin="python",
            checkpoint_path=None,
            simplify=True,
            target_face_count=1024,
            timeout_sec=10,
        )
    )

    res = adapter.run(
        BackendRunInput(mesh_path=str(mesh), output_dir=str(tmp_path / "out"), seed=42)
    )
    assert res.is_ok
    assert Path(res.value.skin_json_path).exists()

    data = json.loads(Path(res.value.skin_json_path).read_text())
    assert len(data["link_names"]) == 8
    assert len(data["weights"]) == 3
