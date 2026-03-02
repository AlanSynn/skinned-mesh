from __future__ import annotations

import json
from pathlib import Path

from skinned_mesh.app.config_schema import load_config
from skinned_mesh.app.pipeline import run_pipeline


def test_pipeline_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "input_mesh_path: examples/cube_mesh.json",
                "input_skin_path: examples/cube_skin.json",
                f"output_dir: {out_dir}",
                "output_format: obj",
                "csg_backend: none",
                "enable_friction_bumps: true",
                "enable_range_geometry: true",
                "close_boundaries: true",
                "seed: 1234",
                "degeneracy_factor: 6.0",
                "normal_map_path: null",
                "sat:",
                "  grid_steps: 8",
                "am_profile:",
                "  min_clearance_mm: 0.3",
                "  amin_mm2: 0.2",
                "  friction_bump_radius_mm: 0.7",
                "  resolution_hint_mm: 0.1",
                "defaults:",
                "  default_model: ball_socket",
                "  default_beta_deg: 10.0",
                "overrides: []",
                "optimizer:",
                "  mode: paper_baseline",
            ]
        )
        + "\n"
    )

    cfg = load_config(str(cfg_path))
    assert cfg.is_ok

    res = run_pipeline(cfg.value)
    assert res.is_ok

    artifacts = res.value
    assert Path(artifacts.output_mesh_path).exists()
    assert Path(artifacts.report_path).exists()

    report = json.loads(Path(artifacts.report_path).read_text())
    assert int(report["transition_count"]) >= 1
    assert int(report["optimized_joint_count"]) >= 1
