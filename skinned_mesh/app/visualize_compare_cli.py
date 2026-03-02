from __future__ import annotations

import argparse
import sys

from skinned_mesh.app.visualize_compare import render_comparison_visualization


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="skinned-mesh-visualize-compare",
        description="Render HTML/SVG visualization for DL comparison outputs",
    )
    parser.add_argument(
        "--compare-dir",
        required=True,
        help="Directory containing comparison_summary.json",
    )
    parser.add_argument(
        "--output-html",
        default=None,
        help="Optional output HTML path (default: <compare-dir>/visualization.html)",
    )
    parser.add_argument(
        "--max-edges",
        type=int,
        default=7000,
        help="Maximum number of wireframe edges to draw per backend",
    )
    args = parser.parse_args()

    if args.max_edges <= 0:
        print("[viz-error] --max-edges must be > 0", file=sys.stderr)
        return 2

    try:
        out = render_comparison_visualization(
            compare_dir=args.compare_dir,
            output_html=args.output_html,
            max_edges=args.max_edges,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"[viz-error] {exc}", file=sys.stderr)
        return 1

    print(f"Visualization written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
