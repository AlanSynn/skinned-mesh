from __future__ import annotations

from pathlib import Path

import numpy as np

from skinned_mesh.adapters.anytop_motion import load_anytop_motion


def test_load_anytop_motion_from_cond_and_npy(tmp_path: Path) -> None:
    cond = {
        "Spider": {
            "parents": np.array([-1, 0, 1], dtype=np.int64),
            "joints_names": np.array(["root", "hip", "knee"], dtype=object),
        }
    }
    cond_path = tmp_path / "cond.npy"
    np.save(cond_path, cond)

    motion = np.zeros((6, 3, 13), dtype=np.float64)
    motion[:, 1, 0] = np.linspace(0.0, 1.0, 6)
    motion[:, 2, 1] = np.linspace(0.0, 0.5, 6)
    motion_path = tmp_path / "sample.npy"
    np.save(motion_path, motion)

    out = load_anytop_motion(
        cond_path=str(cond_path),
        motion_files=(str(motion_path),),
        object_type="Spider",
        fps=20.0,
    )
    assert out.is_ok
    assert out.value.joint_names == ("root", "hip", "knee")
    assert out.value.parents == (-1, 0, 1)
    assert out.value.positions_xyz.shape == (6, 3, 3)


def test_load_anytop_motion_requires_object_type(tmp_path: Path) -> None:
    cond = {
        "Spider": {
            "parents": np.array([-1, 0, 1], dtype=np.int64),
            "joints_names": np.array(["root", "hip", "knee"], dtype=object),
        }
    }
    cond_path = tmp_path / "cond.npy"
    np.save(cond_path, cond)
    motion = np.zeros((4, 3, 13), dtype=np.float64)
    motion_path = tmp_path / "sample.npy"
    np.save(motion_path, motion)

    out = load_anytop_motion(
        cond_path=str(cond_path),
        motion_files=(str(motion_path),),
        object_type=None,
        fps=20.0,
    )
    assert out.is_err
    assert out.error.code == "motion.object_type_required"
