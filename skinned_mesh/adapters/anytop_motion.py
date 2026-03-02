from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray

from skinned_mesh.core.errors import MotionError
from skinned_mesh.core.optimizer_domain import MotionTrace
from skinned_mesh.core.result import Result


def _load_cond(path: str) -> Result[dict[str, object], MotionError]:
    p = Path(path)
    if not p.exists():
        return Result.err(
            MotionError(code="motion.cond_missing", message=f"Missing AnyTop cond file: {path}")
        )
    try:
        loaded = np.load(str(p), allow_pickle=True)
    except (ValueError, OSError) as exc:
        return Result.err(MotionError(code="motion.cond_load_failed", message=str(exc)))
    if isinstance(loaded, np.ndarray) and loaded.shape == ():
        obj = loaded.item()
    else:
        obj = loaded
    if not isinstance(obj, dict):
        return Result.err(
            MotionError(
                code="motion.cond_invalid",
                message=f"AnyTop cond must be a dictionary, got {type(obj).__name__}",
            )
        )
    return Result.ok(cast(dict[str, object], obj))


def _resolve_object_type(
    cond: dict[str, object],
    object_type: str | None,
) -> Result[str, MotionError]:
    keys = sorted(k for k in cond.keys() if isinstance(k, str))
    if len(keys) == 0:
        return Result.err(
            MotionError(code="motion.cond_empty", message="AnyTop cond dictionary is empty")
        )
    if object_type is None:
        return Result.err(
            MotionError(
                code="motion.object_type_required",
                message="AnyTop object_type must be provided explicitly",
            )
        )
    if object_type == "":
        return Result.err(
            MotionError(
                code="motion.object_type_required",
                message="AnyTop object_type must be a non-empty string",
            )
        )
    if object_type not in cond:
        return Result.err(
            MotionError(
                code="motion.object_type_missing",
                message=f"AnyTop object type '{object_type}' not found in cond.npy",
            )
        )
    return Result.ok(object_type)


def _extract_meta(
    cond: dict[str, object],
    object_type: str,
) -> Result[tuple[tuple[str, ...], tuple[int, ...]], MotionError]:
    entry_obj = cond.get(object_type)
    if not isinstance(entry_obj, dict):
        return Result.err(
            MotionError(
                code="motion.cond_entry_invalid",
                message=f"AnyTop cond entry '{object_type}' must be an object",
            )
        )
    entry = cast(dict[str, object], entry_obj)
    parents_obj = entry.get("parents")
    if not isinstance(parents_obj, np.ndarray | list | tuple):
        return Result.err(
            MotionError(code="motion.parents_missing", message="AnyTop cond entry missing parents")
        )
    parents_arr = np.asarray(parents_obj, dtype=np.int64).reshape(-1)
    parents = tuple(int(x) for x in parents_arr.tolist())
    if len(parents) == 0:
        return Result.err(MotionError(code="motion.parents_empty", message="parents is empty"))

    names_obj = entry.get("joints_names")
    if isinstance(names_obj, list) and all(isinstance(x, str) for x in names_obj):
        names = tuple(cast(str, x) for x in names_obj)
    elif isinstance(names_obj, np.ndarray):
        names = tuple(str(x) for x in names_obj.reshape(-1).tolist())
    else:
        names = tuple(f"joint{i}" for i in range(len(parents)))

    if len(names) != len(parents):
        return Result.err(
            MotionError(
                code="motion.meta_mismatch",
                message=f"joints_names ({len(names)}) and parents ({len(parents)}) length mismatch",
            )
        )
    return Result.ok((names, parents))


def _load_motion_file(path: Path, joint_count: int) -> Result[NDArray[np.float64], MotionError]:
    if path.suffix.lower() != ".npy":
        return Result.err(
            MotionError(
                code="motion.file_unsupported",
                message=f"Unsupported AnyTop motion format: {path.suffix} (only .npy is supported)",
            )
        )
    try:
        arr = np.load(str(path), allow_pickle=True)
    except (ValueError, OSError) as exc:
        return Result.err(
            MotionError(code="motion.file_load_failed", message=f"{path.name}: {exc}")
        )
    if not isinstance(arr, np.ndarray):
        return Result.err(
            MotionError(code="motion.file_invalid", message=f"{path.name} is not a numpy array")
        )
    if arr.ndim != 3:
        return Result.err(
            MotionError(
                code="motion.file_shape",
                message=f"{path.name} must have shape (F, J, C), got {arr.shape}",
            )
        )
    frames = int(arr.shape[0])
    joints = int(arr.shape[1])
    channels = int(arr.shape[2])
    if frames < 2:
        return Result.err(
            MotionError(code="motion.file_short", message=f"{path.name} has fewer than 2 frames")
        )
    if joints != joint_count:
        return Result.err(
            MotionError(
                code="motion.file_joint_mismatch",
                message=(
                    f"{path.name} joint count mismatch: motion={joints}, cond={joint_count}"
                ),
            )
        )
    if channels < 3:
        return Result.err(
            MotionError(
                code="motion.file_channels",
                message=f"{path.name} requires >=3 channels, got {channels}",
            )
        )
    pos = np.asarray(arr[:, :, :3], dtype=np.float64)
    return Result.ok(pos)


def load_anytop_motion(
    cond_path: str,
    motion_files: tuple[str, ...],
    object_type: str | None,
    fps: float,
) -> Result[MotionTrace, MotionError]:
    if fps <= 0.0:
        return Result.err(MotionError(code="motion.invalid_fps", message="fps must be positive"))
    if len(motion_files) == 0:
        return Result.err(
            MotionError(
                code="motion.files_empty",
                message="At least one motion file is required for AnyTop motion loading",
            )
        )

    cond_res = _load_cond(cond_path)
    if cond_res.is_err:
        return Result.err(cond_res.error)
    object_res = _resolve_object_type(cond_res.value, object_type=object_type)
    if object_res.is_err:
        return Result.err(object_res.error)

    meta_res = _extract_meta(cond_res.value, object_type=object_res.value)
    if meta_res.is_err:
        return Result.err(meta_res.error)
    names, parents = meta_res.value

    chunks: list[NDArray[np.float64]] = []
    for file_path in motion_files:
        file_res = _load_motion_file(Path(file_path), joint_count=len(names))
        if file_res.is_err:
            return Result.err(file_res.error)
        chunks.append(file_res.value)

    positions = np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]
    if np.any(~np.isfinite(positions)):
        return Result.err(
            MotionError(
                code="motion.nan",
                message="AnyTop motion contains NaN/Inf values in the first three channels",
            )
        )

    return Result.ok(
        MotionTrace(
            joint_names=names,
            parents=parents,
            positions_xyz=positions,
            fps=fps,
        )
    )
