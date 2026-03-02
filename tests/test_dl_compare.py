from __future__ import annotations

import json
from pathlib import Path

from skinned_mesh.dl.compare import run_dl_comparison_from_path


def test_dl_compare_all_unavailable(tmp_path: Path) -> None:
    mesh = tmp_path / "mesh.obj"
    cfg = tmp_path / "compare.yaml"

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

    cfg.write_text(
        "\n".join(
            [
                f"mesh_path: {mesh}",
                f"output_dir: {tmp_path / 'out'}",
                "seed: 1",
                "backends:",
                "  - riganything",
                "  - unirig",
                "  - magicarticulate",
                "riganything:",
                "  enabled: false",
                "  repo_dir: external/RigAnything",
                "  python_bin: .venv/bin/python",
                "  checkpoint_path: null",
                "  simplify: true",
                "  target_face_count: 8192",
                "  timeout_sec: 10",
                "unirig:",
                "  enabled: false",
                "  repo_dir: external/UniRig",
                "  python_bin: .venv/bin/python",
                "  seed: 1",
                "  timeout_sec: 10",
                "magicarticulate:",
                "  enabled: false",
                "  repo_dir: external/MagicArticulate",
                "  python_bin: .venv/bin/python",
                "  pretrained_weights: null",
                "  hier_order: true",
                "  input_pc_num: 8192",
                "  timeout_sec: 10",
                "pipeline:",
                "  degeneracy_factor: 4.0",
                "  sat_grid_steps: 5",
                "  min_clearance_mm: 0.1",
                "  amin_mm2: 0.01",
                "  friction_bump_radius_mm: 0.1",
                "  resolution_hint_mm: 0.1",
                "  default_model: ball_socket",
                "  default_beta_deg: 10.0",
            ]
        )
        + "\n"
    )

    result = run_dl_comparison_from_path(str(cfg))
    assert result.is_ok

    summary_json = tmp_path / "out" / "comparison_summary.json"
    summary_md = tmp_path / "out" / "comparison_summary.md"
    assert summary_json.exists()
    assert summary_md.exists()

    data = json.loads(summary_json.read_text())
    assert len(data["metrics"]) == 3
    assert all(item["status"] == "unavailable" for item in data["metrics"])
