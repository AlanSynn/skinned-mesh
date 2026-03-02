from __future__ import annotations

import time
from pathlib import Path

from skinned_mesh.core.result import Result
from skinned_mesh.dl.backends.base import BackendRunInput, ensure_dir
from skinned_mesh.dl.converters import convert_riganything_npz_to_skin_json
from skinned_mesh.dl.errors import DLError
from skinned_mesh.dl.fallback import fallback_artifact
from skinned_mesh.dl.runner import ensure_exists, python_has_modules, run_command
from skinned_mesh.dl.spec import PredictedSkinArtifact, RigAnythingConfig


class RigAnythingAdapter:
    def __init__(self, config: RigAnythingConfig):
        self._config = config

    def name(self) -> str:
        return "riganything"

    def _fallback_or_error(
        self,
        run_input: BackendRunInput,
        stage: str,
        code: str,
        message: str,
    ) -> Result[PredictedSkinArtifact, DLError]:
        if self._config.fallback_if_unavailable:
            fallback = fallback_artifact(
                backend="riganything",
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
                    message="RigAnything backend is disabled in config",
                    backend=self.name(),
                    stage="preflight",
                )
            )

        repo_dir = self._config.repo_dir
        python_path = Path(self._config.python_bin).expanduser()
        if not python_path.is_absolute():
            python_path = Path.cwd() / python_path
        python_bin = str(python_path)
        if not ensure_exists(repo_dir):
            return self._fallback_or_error(
                run_input=run_input,
                stage="preflight",
                code="repo_missing",
                message=f"Missing RigAnything repo: {repo_dir}",
            )

        checkpoint = self._config.checkpoint_path
        if checkpoint is None:
            checkpoint = str(Path(repo_dir) / "ckpt" / "riganything_ckpt.pt")
        if not ensure_exists(checkpoint):
            return self._fallback_or_error(
                run_input=run_input,
                stage="preflight",
                code="checkpoint_missing",
                message=f"Missing RigAnything checkpoint: {checkpoint}",
            )
        has_mod, mod_msg = python_has_modules(
            python_bin=python_bin,
            modules=("torch", "bpy", "trimesh", "open3d", "pymeshlab"),
            cwd=repo_dir,
        )
        if not has_mod:
            return self._fallback_or_error(
                run_input=run_input,
                stage="preflight",
                code="deps_missing",
                message=mod_msg,
            )

        backend_dir = Path(run_input.output_dir) / self.name()
        ensure_dir(str(backend_dir))

        simplify_cmd = [
            python_bin,
            "inference_utils/mesh_simplify.py",
            "--data_path",
            run_input.mesh_path,
            "--mesh_simplify",
            "1" if self._config.simplify else "0",
            "--simplify_count",
            str(self._config.target_face_count),
            "--output_path",
            str(backend_dir),
        ]

        start = time.perf_counter()
        simplify_res = run_command(
            cmd=simplify_cmd,
            cwd=repo_dir,
            timeout_sec=self._config.timeout_sec,
        )
        if simplify_res.return_code != 0:
            return self._fallback_or_error(
                run_input=run_input,
                stage="simplify",
                code="simplify_failed",
                message=simplify_res.stderr.strip() or simplify_res.stdout.strip(),
            )

        glb_candidates = sorted(backend_dir.glob("*_simplified.glb"))
        if len(glb_candidates) == 0:
            return self._fallback_or_error(
                run_input=run_input,
                stage="simplify",
                code="simplified_missing",
                message=f"No simplified GLB generated in {backend_dir}",
            )
        simplified_glb = str(glb_candidates[0])

        infer_cmd = [
            python_bin,
            "inference.py",
            "--config",
            "config.yaml",
            "--load",
            checkpoint,
            "-s",
            "inference",
            "true",
            "-s",
            "inference_out_dir",
            str(backend_dir),
            "--mesh_path",
            simplified_glb,
        ]
        infer_res = run_command(infer_cmd, cwd=repo_dir, timeout_sec=self._config.timeout_sec)
        if infer_res.return_code != 0:
            return self._fallback_or_error(
                run_input=run_input,
                stage="inference",
                code="inference_failed",
                message=infer_res.stderr.strip() or infer_res.stdout.strip(),
            )

        npz_candidates = sorted(backend_dir.glob("*.npz"))
        if len(npz_candidates) == 0:
            return self._fallback_or_error(
                run_input=run_input,
                stage="convert",
                code="npz_missing",
                message=f"No RigAnything npz output found in {backend_dir}",
            )
        raw_npz = str(npz_candidates[0])

        skin_json_path = str(backend_dir / "skin_from_riganything.json")
        skin_json = convert_riganything_npz_to_skin_json(raw_npz, skin_json_path)
        if skin_json.is_err:
            return self._fallback_or_error(
                run_input=run_input,
                stage="convert",
                code="convert_failed",
                message=skin_json.error.message,
            )

        elapsed = time.perf_counter() - start
        return Result.ok(
            PredictedSkinArtifact(
                backend="riganything",
                skin_json_path=skin_json.value,
                raw_prediction_path=raw_npz,
                notes=(f"elapsed_sec={elapsed:.3f}",),
            )
        )
