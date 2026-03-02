from __future__ import annotations

import struct
from pathlib import Path

from skinned_mesh.app.io_stl import write_binary_stl
from skinned_mesh.core.domain import FabricationMesh


def test_binary_stl_writer_outputs_triangle_count(tmp_path: Path) -> None:
    mesh = FabricationMesh(
        vertices=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        faces=((0, 1, 2),),
    )
    out = tmp_path / "mesh.stl"
    write_binary_stl(str(out), mesh)

    data = out.read_bytes()
    assert len(data) >= 84
    tri_count = struct.unpack("<I", data[80:84])[0]
    assert tri_count == 1
