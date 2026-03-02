from __future__ import annotations

import time
from pathlib import Path

from skinned_mesh.core.result import Result
from skinned_mesh.dl.backends.base import BackendRunInput, ensure_dir
from skinned_mesh.dl.converters import convert_magic_txt_to_skin_json
from skinned_mesh.dl.errors import DLError
from skinned_mesh.dl.fallback import fallback_artifact
from skinned_mesh.dl.runner import ensure_exists, python_has_modules, run_command
from skinned_mesh.dl.spec import MagicArticulateConfig, PredictedSkinArtifact


class MagicArticulateAdapter:
    def __init__(self, config: MagicArticulateConfig):
        self._config = config

    def name(self) -> str:
        return "magicarticulate"

    def _fallback_or_error(
        self,
        run_input: BackendRunInput,
        stage: str,
        code: str,
        message: str,
    ) -> Result[PredictedSkinArtifact, DLError]:
        if self._config.fallback_if_unavailable:
            fallback = fallback_artifact(
                backend="magicarticulate",
                mesh_path=run_input.mesh_path,
                output_dir=run_input.output_dir,
                seed=run_input.seed,
                joint_count=self._config.fallback_joint_count,
                reason=f"{stage}:{code}:{message}",
            )
            if fallback.is_ok:
                return Result.ok(fallback.value)
            return Result.err(
                DLError(
                    code="fallback_failed",
                    message=fallback.error.message,
                    backend=self.name(),
                    stage="fallback",
                )
            )
        return Result.err(
            DLError(code=code, message=message, backend=self.name(), stage=stage)
        )

    def run(self, run_input: BackendRunInput) -> Result[PredictedSkinArtifact, DLError]:
        if not self._config.enabled:
            return Result.err(
                DLError(
                    code="disabled",
                    message="MagicArticulate backend is disabled in config",
                    backend=self.name(),
                    stage="preflight",
                )
            )

        repo_dir = self._config.repo_dir
        mesh_path = Path(run_input.mesh_path).expanduser()
        if not mesh_path.is_absolute():
            mesh_path = Path.cwd() / mesh_path
        input_mesh = str(mesh_path)

        output_root = Path(run_input.output_dir).expanduser()
        if not output_root.is_absolute():
            output_root = Path.cwd() / output_root
        python_path = Path(self._config.python_bin).expanduser()
        if not python_path.is_absolute():
            python_path = Path.cwd() / python_path
        python_bin = str(python_path)
        if not ensure_exists(repo_dir):
            return self._fallback_or_error(
                run_input=run_input,
                stage="preflight",
                code="repo_missing",
                message=f"Missing MagicArticulate repo: {repo_dir}",
            )
        has_mod, mod_msg = python_has_modules(
            python_bin=python_bin,
            modules=("torch", "trimesh", "accelerate", "mesh2sdf"),
            cwd=repo_dir,
        )
        if not has_mod:
            return self._fallback_or_error(
                run_input=run_input,
                stage="preflight",
                code="deps_missing",
                message=mod_msg,
            )

        if self._config.pretrained_weights is None:
            return self._fallback_or_error(
                run_input=run_input,
                stage="preflight",
                code="weights_missing",
                message="magicarticulate.pretrained_weights is required",
            )
        weights_path = Path(self._config.pretrained_weights).expanduser()
        if not weights_path.is_absolute():
            weights_path = Path.cwd() / weights_path
        weights = str(weights_path)
        if not ensure_exists(weights):
            return self._fallback_or_error(
                run_input=run_input,
                stage="preflight",
                code="weights_missing",
                message=f"Missing MagicArticulate weights: {weights}",
            )

        backend_dir = output_root / self.name()
        ensure_dir(str(backend_dir))
        save_name = "magic_pred"

        cmd = [
            python_bin,
            "demo.py",
            "--input_path",
            input_mesh,
            "--pretrained_weights",
            weights,
            "--output_dir",
            str(backend_dir),
            "--save_name",
            save_name,
            "--input_pc_num",
            str(self._config.input_pc_num),
            "--seed",
            str(run_input.seed),
        ]
        if self._config.hier_order:
            cmd.append("--hier_order")

        start = time.perf_counter()
        infer_res = run_command(cmd, cwd=repo_dir, timeout_sec=self._config.timeout_sec)
        if infer_res.return_code != 0:
            return self._fallback_or_error(
                run_input=run_input,
                stage="inference",
                code="inference_failed",
                message=infer_res.stderr.strip() or infer_res.stdout.strip(),
            )

        stem = mesh_path.stem
        pred_txt = backend_dir / save_name / f"{stem}_pred.txt"
        if not pred_txt.exists():
            return self._fallback_or_error(
                run_input=run_input,
                stage="convert",
                code="pred_missing",
                message=f"MagicArticulate output missing: {pred_txt}",
            )

        skin_json_path = str(backend_dir / "skin_from_magicarticulate.json")
        converted = convert_magic_txt_to_skin_json(
            rig_txt_path=str(pred_txt),
            mesh_path=run_input.mesh_path,
            skin_json_path=skin_json_path,
        )
        if converted.is_err:
            return self._fallback_or_error(
                run_input=run_input,
                stage="convert",
                code="convert_failed",
                message=converted.error.message,
            )

        elapsed = time.perf_counter() - start
        return Result.ok(
            PredictedSkinArtifact(
                backend="magicarticulate",
                skin_json_path=converted.value,
                raw_prediction_path=str(pred_txt),
                notes=(
                    "skinning synthesized from predicted skeleton",
                    f"elapsed_sec={elapsed:.3f}",
                ),
            )
        )
