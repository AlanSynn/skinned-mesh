from __future__ import annotations

import json
from pathlib import Path

from skinned_mesh.app.io_loaders import load_input


def test_obj_mesh_loading(tmp_path: Path) -> None:
    obj_path = tmp_path / "mesh.obj"
    skin_path = tmp_path / "skin.json"

    obj_path.write_text(
        "\n".join(
            [
                "v 0 0 0",
                "v 1 0 0",
                "v 0 1 0",
                "v 0 0 1",
                "f 1 2 3",
                "f 1 2 4",
            ]
        )
        + "\n"
    )

    skin = {
        "link_names": ["root", "limb"],
        "parents": {"root": None, "limb": "root"},
        "weights": [
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ],
    }
    skin_path.write_text(json.dumps(skin))

    loaded = load_input(str(obj_path), str(skin_path))
    assert loaded.is_ok
    assert len(loaded.value.mesh.vertices) == 4
    assert len(loaded.value.mesh.faces) == 2
