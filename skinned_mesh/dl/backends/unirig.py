from __future__ import annotations

import time
from pathlib import Path

from skinned_mesh.core.result import Result
from skinned_mesh.dl.backends.base import BackendRunInput, ensure_dir
from skinned_mesh.dl.converters import convert_unirig_npz_to_skin_json
from skinned_mesh.dl.errors import DLError
from skinned_mesh.dl.fallback import fallback_artifact
from skinned_mesh.dl.runner import ensure_exists, python_has_modules, run_command
from skinned_mesh.dl.spec import PredictedSkinArtifact, UniRigConfig


class UniRigAdapter:
    def __init__(self, config: UniRigConfig):
        self._config = config

    def name(self) -> str:
        return "unirig"

    def _fallback_or_error(
        self,
        run_input: BackendRunInput,
        stage: str,
        code: str,
        message: str,
    ) -> Result[PredictedSkinArtifact, DLError]:
        if self._config.fallback_if_unavailable:
            fallback = fallback_artifact(
                backend="unirig",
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
                    message="UniRig backend is disabled in config",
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
                message=f"Missing UniRig repo: {repo_dir}",
            )
        skeleton_ckpt = (
            Path(repo_dir)
            / "experiments"
            / "skeleton"
            / "articulation-xl_quantization_256"
            / "model.ckpt"
        )
        skin_ckpt = Path(repo_dir) / "experiments" / "skin" / "articulation-xl" / "model.ckpt"
        if not skeleton_ckpt.exists() or not skin_ckpt.exists():
            return self._fallback_or_error(
                run_input=run_input,
                stage="preflight",
                code="checkpoint_missing",
                message=(
                    "UniRig checkpoints missing. expected: "
                    f"{skeleton_ckpt} and {skin_ckpt}"
                ),
            )
        has_mod, mod_msg = python_has_modules(
            python_bin=python_bin,
            modules=(
                "torch",
                "bpy",
                "lightning",
                "pytorch_lightning",
                "transformers",
                "flash_attn",
            ),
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

        stem = Path(run_input.mesh_path).stem
        skeleton_fbx = str(backend_dir / f"{stem}_skeleton.fbx")
        skin_fbx = str(backend_dir / f"{stem}_skin.fbx")
        infer_dir = str(backend_dir / "infer")
        ensure_dir(infer_dir)

        start = time.perf_counter()
        skeleton_cmd = [
            "bash",
            "launch/inference/generate_skeleton.sh",
            "--input",
            run_input.mesh_path,
            "--output",
            skeleton_fbx,
            "--seed",
            str(self._config.seed),
            "--output_dir",
            infer_dir,
        ]
        skel_res = run_command(skeleton_cmd, cwd=repo_dir, timeout_sec=self._config.timeout_sec)
        if skel_res.return_code != 0:
            return self._fallback_or_error(
                run_input=run_input,
                stage="skeleton",
                code="skeleton_failed",
                message=skel_res.stderr.strip() or skel_res.stdout.strip(),
            )
        if not Path(skeleton_fbx).exists():
            return self._fallback_or_error(
                run_input=run_input,
                stage="skeleton",
                code="skeleton_missing",
                message=(
                    "UniRig skeleton command finished but output was not found: "
                    f"{skeleton_fbx}"
                ),
            )

        skin_cmd = [
            "bash",
            "launch/inference/generate_skin.sh",
            "--input",
            skeleton_fbx,
            "--output",
            skin_fbx,
            "--seed",
            str(self._config.seed),
            "--output_dir",
            infer_dir,
        ]
        skin_res = run_command(skin_cmd, cwd=repo_dir, timeout_sec=self._config.timeout_sec)
        if skin_res.return_code != 0:
            return self._fallback_or_error(
                run_input=run_input,
                stage="skin",
                code="skin_failed",
                message=skin_res.stderr.strip() or skin_res.stdout.strip(),
            )
        if not Path(skin_fbx).exists():
            return self._fallback_or_error(
                run_input=run_input,
                stage="skin",
                code="skin_missing",
                message=f"UniRig skin command finished but output missing: {skin_fbx}",
            )

        npz_candidates = sorted(Path(infer_dir).rglob("predict_skin*.npz"))
        results_dir = Path(repo_dir) / "results"
        if results_dir.exists():
            npz_candidates.extend(sorted(results_dir.rglob("predict_skin*.npz")))
        if len(npz_candidates) == 0:
            return self._fallback_or_error(
                run_input=run_input,
                stage="convert",
                code="npz_missing",
                message=(
                    "No UniRig predict_skin npz found under "
                    f"{infer_dir} or {results_dir}"
                ),
            )
        raw_npz = str(npz_candidates[0])

        skin_json_path = str(backend_dir / "skin_from_unirig.json")
        skin_json = convert_unirig_npz_to_skin_json(raw_npz, skin_json_path)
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
                backend="unirig",
                skin_json_path=skin_json.value,
                raw_prediction_path=raw_npz,
                notes=(
                    f"elapsed_sec={elapsed:.3f}",
                    f"skeleton_fbx={skeleton_fbx}",
                    f"skin_fbx={skin_fbx}",
                ),
            )
        )
