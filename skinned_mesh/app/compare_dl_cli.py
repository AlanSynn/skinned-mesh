from __future__ import annotations

import argparse
import sys

from skinned_mesh.dl.compare import run_dl_comparison_from_path


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="skinned-mesh-compare-dl",
        description="Run DL auto-rigging backends and compare converted fabrication metrics",
    )
    parser.add_argument("--config", required=True, help="Path to DL comparison YAML config")
    args = parser.parse_args()

    result = run_dl_comparison_from_path(args.config)
    if result.is_err:
        print(
            f"[compare-error] stage={result.error.stage} backend={result.error.backend} "
            f"code={result.error.code} msg={result.error.message}",
            file=sys.stderr,
        )
        return 1

    summary = result.value
    print("DL comparison completed.")
    print(summary.markdown_table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
