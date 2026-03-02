from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from skinned_mesh.dl.converters import (
    convert_magic_txt_to_skin_json,
    convert_riganything_npz_to_skin_json,
    convert_unirig_npz_to_skin_json,
)


def test_convert_riganything_npz(tmp_path: Path) -> None:
    npz_path = tmp_path / "riganything.npz"
    out_path = tmp_path / "skin.json"

    np.savez(
        npz_path,
        joints=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64),
        parents=np.array([0, 0], dtype=np.int64),
        skinning_weights=np.array([[0.9, 0.1], [0.2, 0.8]], dtype=np.float64),
    )

    res = convert_riganything_npz_to_skin_json(str(npz_path), str(out_path))
    assert res.is_ok

    data = json.loads(out_path.read_text())
    assert data["link_names"] == ["joint_0", "joint_1"]
    assert data["parents"]["joint_0"] is None
    assert len(data["weights"]) == 2


def test_convert_unirig_npz_transposed(tmp_path: Path) -> None:
    npz_path = tmp_path / "unirig.npz"
    out_path = tmp_path / "skin.json"

    np.savez(
        npz_path,
        skin=np.array([[0.8, 0.2], [0.1, 0.9]], dtype=np.float64).T,
        names=np.array(["root", "child"], dtype=object),
        parents=np.array([None, 0], dtype=object),
    )

    res = convert_unirig_npz_to_skin_json(str(npz_path), str(out_path))
    assert res.is_ok

    data = json.loads(out_path.read_text())
    assert data["link_names"] == ["root", "child"]
    assert data["parents"]["root"] is None
    assert data["parents"]["child"] == "root"


def test_convert_magic_txt_with_generated_skin(tmp_path: Path) -> None:
    mesh_path = tmp_path / "mesh.obj"
    rig_path = tmp_path / "pred.txt"
    out_path = tmp_path / "skin.json"

    mesh_path.write_text(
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

    rig_path.write_text(
        "\n".join(
            [
                "joints joint0 0 0 0",
                "joints joint1 1 0 0",
                "root joint0",
                "hier joint0 joint1",
            ]
        )
        + "\n"
    )

    res = convert_magic_txt_to_skin_json(str(rig_path), str(mesh_path), str(out_path))
    assert res.is_ok

    data = json.loads(out_path.read_text())
    assert data["parents"]["joint0"] is None
    assert data["parents"]["joint1"] == "joint0"
    assert len(data["weights"]) == 3
