from __future__ import annotations

import json
from pathlib import Path

from skinned_mesh.app.visualize_compare import render_comparison_visualization


def test_render_comparison_visualization(tmp_path: Path) -> None:
    compare_dir = tmp_path / "compare"
    backend_dir = compare_dir / "pipeline" / "riganything"
    backend_dir.mkdir(parents=True, exist_ok=True)

    (backend_dir / "fabricated_mesh.obj").write_text(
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
    (backend_dir / "transitions.json").write_text(
        json.dumps([{"center": [0.3, 0.2, 0.0]}], indent=2)
    )
    (backend_dir / "joints.json").write_text(
        json.dumps([{"center": [0.4, 0.25, 0.0]}], indent=2)
    )
    (backend_dir / "report.json").write_text(json.dumps({"ok": True}))

    summary = {
        "mesh_path": "examples/spiderman_mesh.obj",
        "metrics": [
            {
                "backend": "riganything",
                "status": "ok",
                "transition_count": 1,
                "optimized_joint_count": 1,
                "excluded_joint_count": 0,
                "rejected_transition_count": 0,
                "report_path": str(backend_dir / "report.json"),
                "message": "ok",
            },
            {
                "backend": "unirig",
                "status": "unavailable",
                "transition_count": None,
                "optimized_joint_count": None,
                "excluded_joint_count": None,
                "rejected_transition_count": None,
                "report_path": None,
                "message": "missing checkpoints",
            },
        ],
    }
    compare_dir.mkdir(parents=True, exist_ok=True)
    (compare_dir / "comparison_summary.json").write_text(json.dumps(summary, indent=2))

    out = render_comparison_visualization(str(compare_dir))
    assert out.exists()
    html = out.read_text()
    assert "riganything" in html
    assert "unirig" in html
    assert "No render available" in html

    svg = compare_dir / "visualization_assets" / "riganything_iso.svg"
    assert svg.exists()
