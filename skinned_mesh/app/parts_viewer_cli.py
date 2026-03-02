from __future__ import annotations

import argparse
import sys

from skinned_mesh.app.parts_viewer import render_parts_viewer


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="skinned-mesh-view-parts",
        description="Render interactive HTML viewer for pipeline stages, parts, joints, and skin",
    )
    parser.add_argument(
        "--run-dir",
        required=True,
        help=(
            "Pipeline output directory "
            "(fabricated_mesh.obj, parts/, stage_*, transitions.json, joints.json)"
        ),
    )
    parser.add_argument(
        "--output-html",
        default=None,
        help="Optional output HTML path (default: <run-dir>/parts_viewer.html)",
    )
    args = parser.parse_args()

    try:
        out = render_parts_viewer(run_dir=args.run_dir, output_html=args.output_html)
    except (ValueError, FileNotFoundError, OSError) as exc:
        print(f"[parts-viz-error] {exc}", file=sys.stderr)
        return 1

    print(f"Parts viewer written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
