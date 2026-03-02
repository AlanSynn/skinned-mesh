from __future__ import annotations

import argparse
import sys

from skinned_mesh.app.config_schema import load_config
from skinned_mesh.app.pipeline import run_pipeline


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="skinned-mesh",
        description="Estimate fabricatable articulated models from skinned meshes",
    )
    parser.add_argument("--config", required=True, help="Path to pipeline YAML config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if cfg.is_err:
        print(f"[config-error] {cfg.error.code}: {cfg.error.message}", file=sys.stderr)
        return 2

    result = run_pipeline(cfg.value)
    if result.is_err:
        print(
            f"[pipeline-error] stage={result.error.stage} code={result.error.code} "
            f"msg={result.error.message}",
            file=sys.stderr,
        )
        return 1

    artifacts = result.value
    print("Pipeline completed.")
    print(f"- mesh: {artifacts.output_mesh_path}")
    print(f"- report: {artifacts.report_path}")
    print(f"- transitions: {artifacts.transitions_path}")
    print(f"- joints: {artifacts.joints_path}")
    if artifacts.assembly_manifest_path is not None:
        print(f"- assembly: {artifacts.assembly_manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
