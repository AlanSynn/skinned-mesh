from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BackendMetric:
    backend: str
    status: str
    message: str
    transition_count: int | None
    optimized_joint_count: int | None
    excluded_joint_count: int | None
    rejected_transition_count: int | None
    report_path: str | None


@dataclass(frozen=True)
class ComparisonSummary:
    mesh_path: str
    metrics: tuple[BackendMetric, ...]


def _as_map(value: object, key: str) -> dict[str, object]:
    if isinstance(value, dict):
        return value
    raise ValueError(f"{key} must be an object")


def _as_list(value: object, key: str) -> list[object]:
    if isinstance(value, list):
        return value
    raise ValueError(f"{key} must be a list")


def _as_str(value: object, key: str) -> str:
    if isinstance(value, str):
        return value
    raise ValueError(f"{key} must be a string")


def _as_opt_str(value: object, key: str) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    raise ValueError(f"{key} must be string or null")


def _as_opt_int(value: object, key: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, int):
        return value
    raise ValueError(f"{key} must be int or null")


def _as_num(value: object, key: str) -> float:
    if isinstance(value, int | float):
        return float(value)
    raise ValueError(f"{key} must be numeric")


def load_summary(path: Path) -> ComparisonSummary:
    data = _as_map(json.loads(path.read_text()), "summary")
    mesh_path = _as_str(data.get("mesh_path"), "summary.mesh_path")
    raw_metrics = _as_list(data.get("metrics"), "summary.metrics")

    metrics: list[BackendMetric] = []
    for i, item in enumerate(raw_metrics):
        m = _as_map(item, f"summary.metrics[{i}]")
        metrics.append(
            BackendMetric(
                backend=_as_str(m.get("backend"), f"summary.metrics[{i}].backend"),
                status=_as_str(m.get("status"), f"summary.metrics[{i}].status"),
                message=_as_str(m.get("message"), f"summary.metrics[{i}].message"),
                transition_count=_as_opt_int(
                    m.get("transition_count"),
                    f"summary.metrics[{i}].transition_count",
                ),
                optimized_joint_count=_as_opt_int(
                    m.get("optimized_joint_count"),
                    f"summary.metrics[{i}].optimized_joint_count",
                ),
                excluded_joint_count=_as_opt_int(
                    m.get("excluded_joint_count"),
                    f"summary.metrics[{i}].excluded_joint_count",
                ),
                rejected_transition_count=_as_opt_int(
                    m.get("rejected_transition_count"),
                    f"summary.metrics[{i}].rejected_transition_count",
                ),
                report_path=_as_opt_str(m.get("report_path"), f"summary.metrics[{i}].report_path"),
            )
        )
    return ComparisonSummary(mesh_path=mesh_path, metrics=tuple(metrics))


def _parse_face_idx(token: str, vertex_count: int) -> int:
    token_head = token.split("/", 1)[0]
    if token_head == "":
        raise ValueError(f"Invalid face token: {token}")
    idx_raw = int(token_head)
    idx = idx_raw - 1 if idx_raw > 0 else vertex_count + idx_raw
    if idx < 0 or idx >= vertex_count:
        raise ValueError(f"Face index out of range: {token}")
    return idx


def load_obj(
    path: Path,
) -> tuple[tuple[tuple[float, float, float], ...], tuple[tuple[int, int], ...]]:
    vertices: list[tuple[float, float, float]] = []
    edges: set[tuple[int, int]] = set()
    for line in path.read_text().splitlines():
        s = line.strip()
        if s == "" or s.startswith("#"):
            continue
        if s.startswith("v "):
            parts = s.split()
            if len(parts) < 4:
                continue
            vertices.append((float(parts[1]), float(parts[2]), float(parts[3])))
            continue
        if s.startswith("f "):
            tokens = s.split()[1:]
            if len(tokens) < 3:
                continue
            idxs = [_parse_face_idx(tok, len(vertices)) for tok in tokens]
            for i in range(len(idxs)):
                a = idxs[i]
                b = idxs[(i + 1) % len(idxs)]
                if a != b:
                    edges.add((min(a, b), max(a, b)))
    if len(vertices) == 0 or len(edges) == 0:
        raise ValueError(f"OBJ has no drawable geometry: {path}")
    return tuple(vertices), tuple(sorted(edges))


def load_centers(path: Path) -> tuple[tuple[float, float, float], ...]:
    if not path.exists():
        return tuple()
    raw = _as_list(json.loads(path.read_text()), str(path))
    centers: list[tuple[float, float, float]] = []
    for i, item in enumerate(raw):
        m = _as_map(item, f"{path}[{i}]")
        c = _as_list(m.get("center"), f"{path}[{i}].center")
        if len(c) != 3:
            raise ValueError(f"{path}[{i}].center must have length 3")
        centers.append(
            (
                _as_num(c[0], f"{path}[{i}].center[0]"),
                _as_num(c[1], f"{path}[{i}].center[1]"),
                _as_num(c[2], f"{path}[{i}].center[2]"),
            )
        )
    return tuple(centers)
