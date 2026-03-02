from __future__ import annotations

import html as html_lib
import json
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any, cast
from urllib.request import urlopen

import numpy as np

# ruff: noqa: E501

# `examples/js/*` UMD addons exist up to older three.js releases and can be
# inlined into a standalone HTML file without module imports.
_THREE_VERSION = "0.126.1"
_THREE_ASSET_URLS: dict[str, str] = {
    "three.min.js": f"https://unpkg.com/three@{_THREE_VERSION}/build/three.min.js",
    "OrbitControls.js": f"https://unpkg.com/three@{_THREE_VERSION}/examples/js/controls/OrbitControls.js",
    "OBJLoader.js": f"https://unpkg.com/three@{_THREE_VERSION}/examples/js/loaders/OBJLoader.js",
}


@dataclass(frozen=True)
class _PartAsset:
    name: str
    obj_text: str
    color: str
    vertex_count: int
    face_count: int


@dataclass(frozen=True)
class _JointAsset:
    transition_id: str
    center: tuple[float, float, float]
    model_kind: str
    feasible: bool
    min_critical_area: float
    rmax: float


@dataclass(frozen=True)
class _TransitionAsset:
    transition_id: str
    center: tuple[float, float, float]
    normal: tuple[float, float, float]
    sampled_points: tuple[tuple[float, float, float], ...]
    point_count: int


@dataclass(frozen=True)
class _SatLocationAsset:
    transition_id: str
    center: tuple[float, float, float]
    normal: tuple[float, float, float]
    rmax: float


def _viewer_cache_dir() -> Path:
    return Path.home() / ".cache" / "skinned_mesh" / "threejs" / _THREE_VERSION


def _safe_inline_script(text: str) -> str:
    return text.replace("</script", "<\\/script")


def _load_three_asset(name: str, url: str) -> str:
    cache_dir = _viewer_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / name
    if cache_path.exists():
        return cache_path.read_text()

    with urlopen(url, timeout=20.0) as response:
        payload = response.read()
    if not isinstance(payload, bytes):
        raise RuntimeError(f"Unexpected asset payload type for {name}")
    text = payload.decode("utf-8")
    cache_path.write_text(text)
    return text


def _load_three_assets() -> dict[str, str]:
    loaded: dict[str, str] = {}
    failures: list[str] = []
    for name, url in _THREE_ASSET_URLS.items():
        try:
            loaded[name] = _safe_inline_script(_load_three_asset(name=name, url=url))
        except OSError:
            failures.append(name)
    if failures:
        missing = ", ".join(failures)
        raise RuntimeError(
            f"Failed to prepare offline 3D viewer assets ({missing}). "
            "Run once with network access so assets are cached in ~/.cache/skinned_mesh/threejs."
        )
    return loaded


def _hsl_color_for_name(name: str) -> str:
    seed = 0
    for idx, ch in enumerate(name):
        seed += (idx + 1) * ord(ch)
    hue = seed % 360
    return f"hsl({hue}, 76%, 44%)"


def _obj_counts(text: str) -> tuple[int, int]:
    v = 0
    f = 0
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("v "):
            v += 1
        elif s.startswith("f "):
            f += 1
    return (v, f)


def _obj_vertices(text: str) -> tuple[tuple[float, float, float], ...]:
    out: list[tuple[float, float, float]] = []
    for line in text.splitlines():
        s = line.strip()
        if not s.startswith("v "):
            continue
        toks = s.split()
        if len(toks) < 4:
            continue
        try:
            x = float(toks[1])
            y = float(toks[2])
            z = float(toks[3])
        except ValueError:
            continue
        out.append((x, y, z))
    return tuple(out)


def _load_parts(parts_dir: Path) -> tuple[_PartAsset, ...]:
    if not parts_dir.exists():
        return tuple()
    out: list[_PartAsset] = []
    for path in sorted(parts_dir.glob("*.obj")):
        text = path.read_text()
        vc, fc = _obj_counts(text)
        out.append(
            _PartAsset(
                name=path.stem,
                obj_text=text,
                color=_hsl_color_for_name(path.stem),
                vertex_count=vc,
                face_count=fc,
            )
        )
    return tuple(out)


def _as_float3(value: Any, key: str) -> tuple[float, float, float]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{key} must be [x,y,z]")
    a, b, c = value
    if not isinstance(a, int | float) or not isinstance(b, int | float) or not isinstance(c, int | float):
        raise ValueError(f"{key} entries must be numeric")
    return (float(a), float(b), float(c))


def _load_json_obj(path: Path) -> object | None:
    if not path.exists():
        return None
    loaded = cast(object, json.loads(path.read_text()))
    return loaded


def _load_joints(path: Path) -> tuple[_JointAsset, ...]:
    raw = _load_json_obj(path)
    if raw is None:
        return tuple()
    if not isinstance(raw, list):
        raise ValueError(f"{path.name} must be a list")

    out: list[_JointAsset] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"{path.name}[{idx}] must be an object")
        tid = item.get("transition_id")
        center_obj = item.get("center")
        model = item.get("model_kind")
        feasible = item.get("feasible")
        mca = item.get("min_critical_area")
        rmax_obj = item.get("rmax")
        if not isinstance(tid, str):
            raise ValueError(f"{path.name}[{idx}].transition_id must be string")
        if not isinstance(model, str):
            raise ValueError(f"{path.name}[{idx}].model_kind must be string")
        if not isinstance(feasible, bool):
            feasible = True
        if not isinstance(mca, int | float):
            mca = 0.0
        rmax = float(rmax_obj) if isinstance(rmax_obj, int | float) else 0.0
        out.append(
            _JointAsset(
                transition_id=tid,
                center=_as_float3(center_obj, f"{path.name}[{idx}].center"),
                model_kind=model,
                feasible=bool(feasible),
                min_critical_area=float(mca),
                rmax=rmax,
            )
        )
    return tuple(out)


def _sample_points(points: tuple[tuple[float, float, float], ...], max_count: int) -> tuple[tuple[float, float, float], ...]:
    if len(points) <= max_count:
        return points
    out: list[tuple[float, float, float]] = []
    n = len(points)
    for i in range(max_count):
        idx = int((i * n) / max_count)
        out.append(points[idx])
    return tuple(out)


def _load_transitions(path: Path) -> tuple[_TransitionAsset, ...]:
    raw = _load_json_obj(path)
    if raw is None:
        return tuple()
    if not isinstance(raw, list):
        raise ValueError("transitions.json must be a list")
    out: list[_TransitionAsset] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"transitions[{idx}] must be object")
        tid = item.get("transition_id")
        center = item.get("center")
        normal = item.get("normal")
        points_obj = item.get("points")
        if not isinstance(tid, str):
            raise ValueError(f"transitions[{idx}].transition_id must be string")
        if not isinstance(points_obj, list):
            points_obj = []
        pts: list[tuple[float, float, float]] = []
        for j, p in enumerate(points_obj):
            if not isinstance(p, list) or len(p) != 3:
                raise ValueError(f"transitions[{idx}].points[{j}] must be [x,y,z]")
            x, y, z = p
            if not isinstance(x, int | float) or not isinstance(y, int | float) or not isinstance(z, int | float):
                raise ValueError(f"transitions[{idx}].points[{j}] numeric required")
            pts.append((float(x), float(y), float(z)))
        sampled = _sample_points(tuple(pts), max_count=84)
        out.append(
            _TransitionAsset(
                transition_id=tid,
                center=_as_float3(center, f"transitions[{idx}].center"),
                normal=_as_float3(normal, f"transitions[{idx}].normal"),
                sampled_points=sampled,
                point_count=len(pts),
            )
        )
    return tuple(out)


def _load_sat_locations(path: Path) -> tuple[_SatLocationAsset, ...]:
    raw = _load_json_obj(path)
    if raw is None:
        return tuple()
    if not isinstance(raw, list):
        raise ValueError(f"{path.name} must be a list")
    out: list[_SatLocationAsset] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"{path.name}[{idx}] must be object")
        tid = item.get("transition_id")
        center = item.get("center")
        normal = item.get("normal")
        rmax = item.get("rmax")
        if not isinstance(tid, str):
            raise ValueError(f"{path.name}[{idx}].transition_id must be string")
        if not isinstance(rmax, int | float):
            raise ValueError(f"{path.name}[{idx}].rmax must be numeric")
        out.append(
            _SatLocationAsset(
                transition_id=tid,
                center=_as_float3(center, f"{path.name}[{idx}].center"),
                normal=_as_float3(normal, f"{path.name}[{idx}].normal"),
                rmax=float(rmax),
            )
        )
    return tuple(out)


def _load_report(report_path: Path) -> dict[str, object] | None:
    raw = _load_json_obj(report_path)
    if raw is None or not isinstance(raw, dict):
        return None
    return {
        "transition_count": raw.get("transition_count"),
        "optimized_joint_count": raw.get("optimized_joint_count"),
        "excluded_joint_count": raw.get("excluded_joint_count"),
        "rejected_transition_count": raw.get("rejected_transition_count"),
    }


def _load_skin_overview(skin_path: Path, mesh_obj_text: str) -> dict[str, object] | None:
    raw = _load_json_obj(skin_path)
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("skin_used.json must be an object")

    links_obj = raw.get("links")
    weights_obj = raw.get("weights")
    parents_obj = raw.get("parents")
    if not isinstance(links_obj, list) or not all(isinstance(x, str) for x in links_obj):
        raise ValueError("skin_used.json links must be string list")
    if not isinstance(weights_obj, list) or not isinstance(parents_obj, dict):
        raise ValueError("skin_used.json weights/parents missing")

    links = tuple(str(x) for x in links_obj)
    vertices = _obj_vertices(mesh_obj_text)
    if len(vertices) == 0:
        return {
            "source": str(skin_path),
            "link_count": len(links),
            "vertex_count": len(weights_obj),
            "centroid_count": 0,
            "nodes": [],
            "note": "Could not derive skin centroids (empty mesh vertices).",
        }
    if len(weights_obj) != len(vertices):
        return {
            "source": str(skin_path),
            "link_count": len(links),
            "vertex_count": len(weights_obj),
            "centroid_count": 0,
            "nodes": [],
            "note": (
                "Could not derive skin centroids (weights vertex count mismatch: "
                f"{len(weights_obj)} vs {len(vertices)})."
            ),
        }

    weights_np = np.asarray(weights_obj, dtype=np.float64)
    if weights_np.ndim != 2 or weights_np.shape[1] != len(links):
        raise ValueError("skin_used.json weights matrix shape mismatch")

    vert_np = np.asarray(vertices, dtype=np.float64)
    if vert_np.ndim != 2 or vert_np.shape[1] != 3:
        raise ValueError("mesh vertex parse shape mismatch")

    candidate_count = max(24, int(0.01 * len(vertices)))
    candidate_count = min(candidate_count, len(vertices))

    nodes: list[dict[str, object]] = []
    for li, name in enumerate(links):
        link_w = weights_np[:, li]
        w = float(np.sum(link_w))
        if w <= 1e-12:
            continue

        raw_center = np.sum(link_w[:, None] * vert_np, axis=0) / w
        if (
            not isfinite(float(raw_center[0]))
            or not isfinite(float(raw_center[1]))
            or not isfinite(float(raw_center[2]))
        ):
            continue

        if candidate_count >= len(vertices):
            candidate_idx = np.arange(len(vertices), dtype=np.int64)
        else:
            candidate_idx = np.argpartition(link_w, -candidate_count)[-candidate_count:]
        candidate_pos = vert_np[candidate_idx]
        d2 = np.sum((candidate_pos - raw_center[None, :]) ** 2, axis=1)
        snap_idx = int(np.argmin(d2))
        snapped_center = candidate_pos[snap_idx]

        cx = float(snapped_center[0])
        cy = float(snapped_center[1])
        cz = float(snapped_center[2])
        if not isfinite(cx) or not isfinite(cy) or not isfinite(cz):
            continue

        parent_obj = parents_obj.get(name)
        parent = parent_obj if isinstance(parent_obj, str) else None
        nodes.append(
            {
                "name": name,
                "parent": parent,
                "center": [float(raw_center[0]), float(raw_center[1]), float(raw_center[2])],
                "raw_center": [float(raw_center[0]), float(raw_center[1]), float(raw_center[2])],
                "snapped_center": [cx, cy, cz],
                "weight_sum": w,
            }
        )
    nodes.sort(key=lambda x: str(x.get("name")))
    return {
        "source": str(skin_path),
        "link_count": len(links),
        "vertex_count": len(weights_obj),
        "centroid_count": len(nodes),
        "centroid_mode": "weighted_raw",
        "nodes": nodes,
    }


def _build_payload(run_dir: Path) -> dict[str, object]:
    final_mesh_path = run_dir / "fabricated_mesh.obj"
    if not final_mesh_path.exists():
        raise FileNotFoundError(f"Missing mesh OBJ: {final_mesh_path}")
    final_parts_dir = run_dir / "parts"
    if not final_parts_dir.exists():
        raise FileNotFoundError(f"Missing parts directory: {final_parts_dir}")

    mesh_final_obj = final_mesh_path.read_text()
    stage_scaled = run_dir / "stage_00_scaled_mesh.obj"
    stage_fab = run_dir / "stage_01_fabrication_mesh.obj"
    mesh_scaled_obj = stage_scaled.read_text() if stage_scaled.exists() else mesh_final_obj
    mesh_fab_obj = stage_fab.read_text() if stage_fab.exists() else mesh_final_obj

    parts_final = _load_parts(final_parts_dir)
    parts_pre = _load_parts(run_dir / "stage_02_parts_pre_csg")

    if len(parts_final) == 0:
        raise ValueError(f"No part OBJ files found in {final_parts_dir}")

    joints_final = _load_joints(run_dir / "joints.json")
    joints_pre = _load_joints(run_dir / "stage_05_joints_pre_collision.json")
    transitions = _load_transitions(run_dir / "transitions.json")
    sat_locations = _load_sat_locations(run_dir / "stage_04_sat_locations.json")

    report = _load_report(run_dir / "report.json")
    manifest = _load_json_obj(run_dir / "stage_manifest.json")
    if manifest is not None and not isinstance(manifest, dict):
        manifest = None
    core_diagnostics = _load_json_obj(run_dir / "core_transition_diagnostics.json")
    if core_diagnostics is not None and not isinstance(core_diagnostics, dict):
        core_diagnostics = None
    stage_diagnostics = _load_json_obj(run_dir / "stage_diagnostics.json")
    if stage_diagnostics is not None and not isinstance(stage_diagnostics, dict):
        stage_diagnostics = None
    global_opt_diagnostics = _load_json_obj(run_dir / "global_opt_diagnostics.json")
    if global_opt_diagnostics is not None and not isinstance(global_opt_diagnostics, dict):
        global_opt_diagnostics = None

    skin_overview = _load_skin_overview(run_dir / "skin_used.json", mesh_scaled_obj)

    return {
        "run_dir": str(run_dir),
        "title": f"Pipeline Stage Viewer: {run_dir.name}",
        "mesh_scaled_obj": mesh_scaled_obj,
        "mesh_fabrication_obj": mesh_fab_obj,
        "mesh_final_obj": mesh_final_obj,
        "parts_pre": [
            {
                "name": p.name,
                "obj_text": p.obj_text,
                "color": p.color,
                "vertex_count": p.vertex_count,
                "face_count": p.face_count,
            }
            for p in parts_pre
        ],
        "parts_final": [
            {
                "name": p.name,
                "obj_text": p.obj_text,
                "color": p.color,
                "vertex_count": p.vertex_count,
                "face_count": p.face_count,
            }
            for p in parts_final
        ],
        "joints_pre": [
            {
                "transition_id": j.transition_id,
                "center": list(j.center),
                "model_kind": j.model_kind,
                "feasible": j.feasible,
                "min_critical_area": j.min_critical_area,
                "rmax": j.rmax,
            }
            for j in joints_pre
        ],
        "joints_final": [
            {
                "transition_id": j.transition_id,
                "center": list(j.center),
                "model_kind": j.model_kind,
                "feasible": j.feasible,
                "min_critical_area": j.min_critical_area,
                "rmax": j.rmax,
            }
            for j in joints_final
        ],
        "transitions": [
            {
                "transition_id": t.transition_id,
                "center": list(t.center),
                "normal": list(t.normal),
                "sampled_points": [list(p) for p in t.sampled_points],
                "point_count": t.point_count,
            }
            for t in transitions
        ],
        "sat_locations": [
            {
                "transition_id": s.transition_id,
                "center": list(s.center),
                "normal": list(s.normal),
                "rmax": s.rmax,
            }
            for s in sat_locations
        ],
        "skin_overview": skin_overview,
        "core_diagnostics": core_diagnostics,
        "stage_diagnostics": stage_diagnostics,
        "global_opt_diagnostics": global_opt_diagnostics,
        "report": report,
        "stage_manifest": manifest,
    }


def _initial_parts_rows(parts: list[dict[str, object]], prefix: str) -> str:
    rows: list[str] = []
    for item in parts:
        name_obj = item.get("name")
        face_obj = item.get("face_count")
        color_obj = item.get("color")
        if not isinstance(name_obj, str):
            continue
        face_text = str(face_obj) if isinstance(face_obj, int | float) else "-"
        color = color_obj if isinstance(color_obj, str) else "#cccccc"
        rows.append(
            "<div class='row'>"
            f"<label><input id='{html_lib.escape(prefix)}-{html_lib.escape(name_obj)}' type='checkbox' checked/> {html_lib.escape(name_obj)}</label>"
            f"<span class='chip' style='background:{html_lib.escape(color)}'></span>"
            f"<span style='margin-left:auto;color:#5d6e89'>{html_lib.escape(face_text)}f</span>"
            "</div>"
        )
    return "".join(rows)


def _initial_joint_rows(joints: list[dict[str, object]]) -> str:
    rows: list[str] = []
    for item in joints:
        tid = item.get("transition_id")
        model = item.get("model_kind")
        if not isinstance(tid, str):
            continue
        model_text = model if isinstance(model, str) else "-"
        rows.append(
            "<div class='row'>"
            f"<span>{html_lib.escape(tid)}</span>"
            f"<span style='margin-left:auto;color:#5d6e89'>{html_lib.escape(model_text)}</span>"
            "</div>"
        )
    return "".join(rows)


def _initial_skin_rows(skin_overview: dict[str, object] | None) -> str:
    if skin_overview is None:
        return "<div class='row'><span style='color:#5d6e89'>skin_used.json not found</span></div>"
    nodes_obj = skin_overview.get("nodes")
    if not isinstance(nodes_obj, list):
        return "<div class='row'><span style='color:#5d6e89'>No skin nodes</span></div>"
    rows: list[str] = []
    for item in nodes_obj:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        parent = item.get("parent")
        if not isinstance(name, str):
            continue
        parent_text = parent if isinstance(parent, str) else "root"
        rows.append(
            "<div class='row'>"
            f"<span>{html_lib.escape(name)}</span>"
            f"<span style='margin-left:auto;color:#5d6e89'>{html_lib.escape(parent_text)}</span>"
            "</div>"
        )
    if len(rows) == 0:
        rows.append("<div class='row'><span style='color:#5d6e89'>No centroid nodes</span></div>")
    return "".join(rows)


def _initial_core_rows(core_diag: dict[str, object] | None) -> str:
    if core_diag is None:
        return "<div class='row'><span style='color:#5d6e89'>No core diagnostics.</span></div>"
    left_obj = core_diag.get("arm_left_ids")
    right_obj = core_diag.get("arm_right_ids")
    neck_obj = core_diag.get("neck_id")
    left = len(left_obj) if isinstance(left_obj, list) else 0
    right = len(right_obj) if isinstance(right_obj, list) else 0
    neck = 1 if isinstance(neck_obj, str) and neck_obj else 0
    return (
        f"<div class='row'><span>Core L arm</span><span style='margin-left:auto;color:#5d6e89'>{left}</span></div>"
        f"<div class='row'><span>Core R arm</span><span style='margin-left:auto;color:#5d6e89'>{right}</span></div>"
        f"<div class='row'><span>Core neck</span><span style='margin-left:auto;color:#5d6e89'>{neck}</span></div>"
    )


def _initial_stage_diag_rows(stage_diag: dict[str, object] | None) -> str:
    if stage_diag is None:
        return "<div class='row'><span style='color:#5d6e89'>No stage diagnostics.</span></div>"
    dropped_sat = stage_diag.get("dropped_after_sat_details")
    dropped_global = stage_diag.get("dropped_after_global_opt_details")
    dropped_col = stage_diag.get("dropped_after_collision_ids")
    top = stage_diag.get("sat_quality_top_offset")
    rows: list[str] = []
    if isinstance(dropped_sat, list) and len(dropped_sat) > 0:
        for item in dropped_sat[:8]:
            if not isinstance(item, dict):
                continue
            tid = item.get("transition_id")
            reason = item.get("reason_code")
            area = item.get("min_critical_area")
            if not isinstance(tid, str):
                continue
            reason_text = reason if isinstance(reason, str) else "-"
            if isinstance(area, int | float):
                suffix = f"{reason_text} ({float(area):.3f})"
            else:
                suffix = reason_text
            rows.append(
                "<div class='row'>"
                f"<span>{html_lib.escape(tid)}</span>"
                f"<span style='margin-left:auto;color:#5d6e89'>{html_lib.escape(suffix)}</span>"
                "</div>"
            )
    else:
        rows.append(
            "<div class='row'><span style='color:#5d6e89'>No SAT->Optimize drops.</span></div>"
        )
    if isinstance(dropped_global, list) and len(dropped_global) > 0:
        rows.append(
            "<div class='row'><span style='color:#5d6e89'>GlobalOpt drops:"
            f" {len(dropped_global)}</span></div>"
        )
        for item in dropped_global[:8]:
            if not isinstance(item, dict):
                continue
            tid = item.get("transition_id")
            reason = item.get("reason_code")
            if not isinstance(tid, str):
                continue
            reason_text = reason if isinstance(reason, str) else "-"
            rows.append(
                "<div class='row'>"
                f"<span>{html_lib.escape(tid)}</span>"
                f"<span style='margin-left:auto;color:#5d6e89'>{html_lib.escape(reason_text)}</span>"
                "</div>"
            )
    else:
        rows.append(
            "<div class='row'><span style='color:#5d6e89'>No Optimize->GlobalOpt drops.</span></div>"
        )
    if isinstance(dropped_col, list) and len(dropped_col) > 0:
        rows.append(
            "<div class='row'><span style='color:#5d6e89'>Collision drops:"
            f" {len(dropped_col)}</span></div>"
        )
    if isinstance(top, list) and len(top) > 0:
        item = top[0]
        if isinstance(item, dict):
            tid = item.get("transition_id")
            off = item.get("center_offset_mm")
            if isinstance(tid, str) and isinstance(off, int | float):
                rows.append(
                    "<div class='row'><span style='color:#5d6e89'>Max SAT offset</span>"
                    f"<span style='margin-left:auto;color:#5d6e89'>{html_lib.escape(tid)} / {float(off):.3f}mm</span></div>"
                )
    return "".join(rows)


def _html(payload: dict[str, object], three_assets: dict[str, str]) -> str:
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    parts_final_obj = payload.get("parts_final")
    parts_pre_obj = payload.get("parts_pre")
    joints_final_obj = payload.get("joints_final")
    joints_pre_obj = payload.get("joints_pre")
    skin_overview_obj = payload.get("skin_overview")
    core_diag_obj = payload.get("core_diagnostics")
    stage_diag_obj = payload.get("stage_diagnostics")

    parts_final_initial = _initial_parts_rows(parts_final_obj if isinstance(parts_final_obj, list) else [], "final-part")
    parts_pre_initial = _initial_parts_rows(parts_pre_obj if isinstance(parts_pre_obj, list) else [], "pre-part")
    joints_final_initial = _initial_joint_rows(joints_final_obj if isinstance(joints_final_obj, list) else [])
    joints_pre_initial = _initial_joint_rows(joints_pre_obj if isinstance(joints_pre_obj, list) else [])
    skin_initial = _initial_skin_rows(skin_overview_obj if isinstance(skin_overview_obj, dict) else None)
    core_initial = _initial_core_rows(core_diag_obj if isinstance(core_diag_obj, dict) else None)
    stage_diag_initial = _initial_stage_diag_rows(
        stage_diag_obj if isinstance(stage_diag_obj, dict) else None
    )

    template = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>__TITLE__</title>
  <style>
    :root { --bg:#eef2f8; --panel:#ffffff; --line:#b8c6dd; --fg:#0f1d33; --muted:#3c5376; }
    html,body { margin:0; width:100%; height:100%; background:var(--bg); color:var(--fg); font-family: ui-sans-serif, -apple-system, Segoe UI, Helvetica, Arial, sans-serif; }
    .app { display:grid; grid-template-columns: 1fr 420px; height:100%; }
    #viewport { width:100%; height:100%; }
    .panel { background:linear-gradient(180deg,#ffffff 0%, #edf3fc 100%); border-left:1px solid var(--line); overflow:auto; padding:14px 14px 20px; }
    .title { font-size:18px; font-weight:700; margin:0 0 2px; }
    .sub { color:var(--muted); margin:0 0 12px; font-size:12px; word-break:break-all; }
    .badge { display:inline-block; background:#d8e8ff; border:1px solid #97b8ef; border-radius:999px; color:#17345f; font-size:11px; padding:2px 8px; margin:0 0 12px; font-weight:600; }
    .sec { border:1px solid var(--line); border-radius:10px; padding:10px; margin-top:10px; background:#f9fbff; }
    .sec h3 { margin:0 0 8px; font-size:13px; letter-spacing:.02em; color:#172f56; }
    .row { display:flex; align-items:center; gap:8px; margin:6px 0; font-size:12px; }
    .row button { margin-left:auto; }
    .list { max-height:220px; overflow:auto; border:1px solid var(--line); border-radius:8px; padding:6px; background:#ffffff; }
    .chip { width:11px; height:11px; border-radius:50%; display:inline-block; border:1px solid #0006; }
    .btns { display:flex; gap:6px; flex-wrap:wrap; }
    button { background:#d9e6ff; color:#132f58; border:1px solid #93b3e8; border-radius:8px; padding:5px 8px; cursor:pointer; font-size:12px; font-weight:600; }
    button:hover { background:#c9dbff; }
    input[type="range"] { width:100%; }
    select { width:100%; border:1px solid #93b3e8; border-radius:8px; background:#fff; color:#16365f; font-size:12px; padding:6px; font-weight:600; }
    .kpi { display:grid; grid-template-columns:1fr 1fr; gap:4px 8px; font-size:12px; color:#142f54; }
    .kpi .m { color:var(--muted); }
    .viewport-wrap { position:relative; width:100%; height:100%; }
    .status { position:absolute; top:10px; left:10px; right:10px; padding:8px 10px; font-size:12px; background:#fff9d8; border:1px solid #e6d889; color:#5c4d16; border-radius:8px; display:none; z-index:20; }
    .desc { color:var(--muted); font-size:12px; margin-top:6px; }
  </style>
</head>
<body>
  <div class="app">
    <div class="viewport-wrap">
      <div id="status" class="status"></div>
      <div id="viewport"></div>
    </div>
    <aside class="panel">
      <p class="title">__TITLE__</p>
      <p class="sub">__RUN_DIR__</p>
      <span id="axisBadge" class="badge">Coordinate: Y-up</span>

      <section class="sec">
        <h3>Stage</h3>
        <select id="stageSelect">
          <option value="final">Final Assembly</option>
          <option value="skin">MagicArticulate Skin</option>
          <option value="transitions">Transitions</option>
          <option value="sat">SAT Locations</option>
          <option value="pre_joints">Pre-Collision Joints</option>
          <option value="pre_parts">Pre-CSG Parts</option>
          <option value="fabrication">Fabrication Mesh</option>
          <option value="scaled">Scaled Input Mesh</option>
        </select>
        <div id="stageDesc" class="desc">Final mesh, final parts, and final joints.</div>
      </section>

      <section class="sec">
        <h3>Display</h3>
        <div class="row"><label><input id="showMesh" type="checkbox" checked /> Show Base Mesh</label></div>
        <div class="row"><label><input id="wireframe" type="checkbox" /> Wireframe</label></div>
        <div class="row"><label style="width:100%;">Opacity<input id="opacity" type="range" min="0.20" max="1" step="0.05" value="0.72" /></label></div>
        <div class="btns">
          <button id="fitAll">Fit All</button>
          <button id="showAllFinalParts">Show All Final Parts</button>
          <button id="showAllPreParts">Show All Pre Parts</button>
        </div>
      </section>

      <section class="sec">
        <h3>Layers</h3>
        <div class="row"><label><input id="layerPreParts" type="checkbox" /> Pre-CSG Parts</label></div>
        <div class="row"><label><input id="layerFinalParts" type="checkbox" checked /> Final Parts</label></div>
        <div class="row"><label><input id="layerTransitions" type="checkbox" /> Transition Samples</label></div>
        <div class="row"><label><input id="layerSat" type="checkbox" /> SAT Spheres</label></div>
        <div class="row"><label><input id="layerPreJoints" type="checkbox" /> Pre Joints</label></div>
        <div class="row"><label><input id="layerFinalJoints" type="checkbox" checked /> Final Joints</label></div>
        <div class="row"><label><input id="layerSkin" type="checkbox" /> Skin Centroids</label></div>
      </section>

      <section class="sec">
        <h3>Final Parts</h3>
        <div id="finalPartsList" class="list">__FINAL_PARTS_INITIAL__</div>
      </section>

      <section class="sec">
        <h3>Pre-CSG Parts</h3>
        <div id="prePartsList" class="list">__PRE_PARTS_INITIAL__</div>
      </section>

      <section class="sec">
        <h3>Final Joints</h3>
        <div id="finalJointsList" class="list">__FINAL_JOINTS_INITIAL__</div>
      </section>

      <section class="sec">
        <h3>Pre-Collision Joints</h3>
        <div id="preJointsList" class="list">__PRE_JOINTS_INITIAL__</div>
      </section>

      <section class="sec">
        <h3>MagicArticulate Skin Links</h3>
        <div id="skinList" class="list">__SKIN_INITIAL__</div>
      </section>

      <section class="sec">
        <h3>Core Diagnostics</h3>
        <div id="coreDiagList" class="list">__CORE_INITIAL__</div>
      </section>

      <section class="sec">
        <h3>Stage Diagnostics</h3>
        <div id="stageDiagList" class="list">__STAGE_DIAG_INITIAL__</div>
      </section>

      <section class="sec">
        <h3>Pipeline Metrics</h3>
        <div id="kpi" class="kpi"></div>
      </section>
    </aside>
  </div>

  <script id="viewer-data" type="application/json">__DATA__</script>
  <script>__THREE_MIN_JS__</script>
  <script>__ORBIT_JS__</script>
  <script>__OBJLOADER_JS__</script>
  <script>
    const status = document.getElementById("status");
    function setStatus(msg) {
      status.textContent = msg;
      status.style.display = "block";
    }

    const data = JSON.parse(document.getElementById("viewer-data").textContent);
    if (!window.THREE || !THREE.OrbitControls || !THREE.OBJLoader) {
      setStatus("3D library load failed. Check network/security settings.");
      throw new Error("three.js or addons failed to load");
    }
    const stageManifest = data.stage_manifest || {};
    const rawAxis = String(stageManifest.height_axis || "z").toLowerCase();
    const sourceAxis = rawAxis === "x" || rawAxis === "y" || rawAxis === "z" ? rawAxis : "z";
    const axisBadge = document.getElementById("axisBadge");
    axisBadge.textContent = sourceAxis === "y"
      ? "Coordinate: Y-up"
      : `Coordinate: source ${sourceAxis}-up -> viewer Y-up`;

    const viewport = document.getElementById("viewport");
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xeef2f8);
    const camera = new THREE.PerspectiveCamera(50, 1, 0.01, 100000);
    camera.up.set(0, 1, 0);
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    viewport.appendChild(renderer.domElement);
    const controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;

    scene.add(new THREE.HemisphereLight(0xffffff, 0xaebed6, 0.62));
    const d = new THREE.DirectionalLight(0xffffff, 0.95);
    d.position.set(120, 200, 130);
    d.intensity = 0.74;
    scene.add(d);
    scene.add(new THREE.AmbientLight(0xffffff, 0.26));

    const yUpRoot = new THREE.Group();
    if (sourceAxis === "z") {
      yUpRoot.rotation.x = -Math.PI / 2.0;
    } else if (sourceAxis === "x") {
      yUpRoot.rotation.z = Math.PI / 2.0;
    }
    scene.add(yUpRoot);
    const world = new THREE.Group();
    yUpRoot.add(world);

    const groups = {
      scaledMesh: new THREE.Group(),
      fabricationMesh: new THREE.Group(),
      finalMesh: new THREE.Group(),
      preParts: new THREE.Group(),
      finalParts: new THREE.Group(),
      transitions: new THREE.Group(),
      sat: new THREE.Group(),
      preJoints: new THREE.Group(),
      finalJoints: new THREE.Group(),
      skin: new THREE.Group(),
    };
    Object.values(groups).forEach((g) => world.add(g));

    const loader = new THREE.OBJLoader();

    function applyMaterial(root, color, opacity, wireframe) {
      root.traverse((obj) => {
        if (!obj.isMesh) return;
        obj.material = new THREE.MeshStandardMaterial({
          color,
          transparent: true,
          opacity,
          wireframe,
          side: THREE.DoubleSide,
          roughness: 0.72,
          metalness: 0.08,
        });
      });
    }

    function parseObj(text, color, opacity, wireframe) {
      const g = loader.parse(text || "");
      applyMaterial(g, color, opacity, wireframe);
      return g;
    }

    function boxOf(obj) {
      obj.updateWorldMatrix(true, true);
      return new THREE.Box3().setFromObject(obj);
    }

    function frameBox(box) {
      if (box.isEmpty()) return;
      const c = new THREE.Vector3();
      const s = new THREE.Vector3();
      box.getCenter(c);
      box.getSize(s);
      const maxDim = Math.max(s.x, s.y, s.z, 1e-3);
      const dist = maxDim * 1.6;
      camera.position.set(c.x + dist, c.y + dist * 0.66, c.z + dist);
      controls.target.copy(c);
      controls.update();
    }

    function frameObject(obj) {
      const b = boxOf(obj);
      frameBox(b);
    }

    const scaledMesh = parseObj(data.mesh_scaled_obj || "", "#6f89b3", 0.72, false);
    const fabMesh = parseObj(data.mesh_fabrication_obj || "", "#5f79a8", 0.72, false);
    const finalMesh = parseObj(data.mesh_final_obj || "", "#4f6896", 0.72, false);
    groups.scaledMesh.add(scaledMesh);
    groups.fabricationMesh.add(fabMesh);
    groups.finalMesh.add(finalMesh);

    const prePartEntries = (data.parts_pre || []).map((part) => {
      const obj = parseObj(part.obj_text || "", part.color || "#7d90ad", 0.90, false);
      groups.preParts.add(obj);
      return { ...part, obj };
    });
    const finalPartEntries = (data.parts_final || []).map((part) => {
      const obj = parseObj(part.obj_text || "", part.color || "#7d90ad", 0.90, false);
      groups.finalParts.add(obj);
      return { ...part, obj };
    });

    function buildJointEntries(raw, group, colorA, colorB) {
      const entries = [];
      for (const j of raw || []) {
        const color = j.model_kind === "hinge" ? colorA : colorB;
        const sphere = new THREE.Mesh(
          new THREE.SphereGeometry(0.58, 18, 14),
          new THREE.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: 0.22 })
        );
        sphere.position.set(j.center[0], j.center[1], j.center[2]);
        group.add(sphere);
        entries.push({ ...j, mesh: sphere });
      }
      return entries;
    }

    const preJointEntries = buildJointEntries(data.joints_pre, groups.preJoints, 0xd46916, 0xe68a2a);
    const finalJointEntries = buildJointEntries(data.joints_final, groups.finalJoints, 0x145dd3, 0xd63c2d);

    const satEntries = [];
    for (const s of data.sat_locations || []) {
      const r = Math.max(Number(s.rmax || 0.0), 0.15);
      const shell = new THREE.Mesh(
        new THREE.SphereGeometry(r, 20, 16),
        new THREE.MeshStandardMaterial({
          color: 0xb57d00,
          transparent: true,
          opacity: 0.20,
          wireframe: true,
          side: THREE.DoubleSide,
        })
      );
      shell.position.set(s.center[0], s.center[1], s.center[2]);
      groups.sat.add(shell);
      satEntries.push({ ...s, mesh: shell });
    }

    const transitionEntries = [];
    for (const t of data.transitions || []) {
      const c = new THREE.Vector3(t.center[0], t.center[1], t.center[2]);
      const n = new THREE.Vector3(t.normal[0], t.normal[1], t.normal[2]).normalize();
      const marker = new THREE.Mesh(
        new THREE.SphereGeometry(0.42, 14, 10),
        new THREE.MeshStandardMaterial({ color: 0x0b7f67, emissive: 0x09493b, emissiveIntensity: 0.25 })
      );
      marker.position.copy(c);
      groups.transitions.add(marker);

      const normalLen = 10.0;
      const p2 = c.clone().add(n.multiplyScalar(normalLen));
      const lineGeo = new THREE.BufferGeometry().setFromPoints([c, p2]);
      const line = new THREE.Line(
        lineGeo,
        new THREE.LineBasicMaterial({ color: 0x0f5f4f })
      );
      groups.transitions.add(line);

      const points = t.sampled_points || [];
      if (points.length > 0) {
        const arr = new Float32Array(points.length * 3);
        for (let i = 0; i < points.length; i += 1) {
          arr[i * 3 + 0] = points[i][0];
          arr[i * 3 + 1] = points[i][1];
          arr[i * 3 + 2] = points[i][2];
        }
        const pg = new THREE.BufferGeometry();
        pg.setAttribute("position", new THREE.BufferAttribute(arr, 3));
        const cloud = new THREE.Points(
          pg,
          new THREE.PointsMaterial({ color: 0x10947d, size: 0.86, sizeAttenuation: true })
        );
        groups.transitions.add(cloud);
      }
      transitionEntries.push({ ...t, marker });
    }

    const skinEntries = [];
    const skinMap = new Map();
    const skinOverview = data.skin_overview || null;
    const skinNodes = skinOverview && Array.isArray(skinOverview.nodes) ? skinOverview.nodes : [];
    for (const n of skinNodes) {
      const center = n.center || [0, 0, 0];
      const marker = new THREE.Mesh(
        new THREE.SphereGeometry(0.36, 14, 10),
        new THREE.MeshStandardMaterial({ color: 0x157f31, emissive: 0x0c4c1e, emissiveIntensity: 0.30 })
      );
      marker.position.set(center[0], center[1], center[2]);
      groups.skin.add(marker);
      const item = { ...n, marker };
      skinEntries.push(item);
      skinMap.set(String(n.name), item);
    }
    for (const n of skinEntries) {
      if (!n.parent || !skinMap.has(String(n.parent))) continue;
      const parent = skinMap.get(String(n.parent));
      const lineGeo = new THREE.BufferGeometry().setFromPoints([parent.marker.position, n.marker.position]);
      const line = new THREE.Line(
        lineGeo,
        new THREE.LineBasicMaterial({ color: 0x165226 })
      );
      groups.skin.add(line);
    }

    const stageDesc = document.getElementById("stageDesc");
    const stagePresets = {
      final: {
        mesh: "final",
        preParts: false,
        finalParts: true,
        transitions: false,
        sat: false,
        preJoints: false,
        finalJoints: true,
        skin: false,
        desc: "Final mesh, final parts, and final joints.",
      },
      skin: {
        mesh: "scaled",
        preParts: false,
        finalParts: false,
        transitions: false,
        sat: false,
        preJoints: false,
        finalJoints: false,
        skin: true,
        desc: "MagicArticulate weighted skin centroids and link tree over scaled mesh.",
      },
      transitions: {
        mesh: "fabrication",
        preParts: false,
        finalParts: false,
        transitions: true,
        sat: false,
        preJoints: false,
        finalJoints: false,
        skin: false,
        desc: "Transition samples, centers, and normals.",
      },
      sat: {
        mesh: "fabrication",
        preParts: false,
        finalParts: false,
        transitions: false,
        sat: true,
        preJoints: false,
        finalJoints: false,
        skin: false,
        desc: "SAT centers with rmax spheres.",
      },
      pre_joints: {
        mesh: "fabrication",
        preParts: false,
        finalParts: false,
        transitions: false,
        sat: false,
        preJoints: true,
        finalJoints: false,
        skin: false,
        desc: "Optimized joints before collision resolution.",
      },
      pre_parts: {
        mesh: "fabrication",
        preParts: true,
        finalParts: false,
        transitions: false,
        sat: false,
        preJoints: false,
        finalJoints: false,
        skin: false,
        desc: "Segmented parts before CSG carving.",
      },
      fabrication: {
        mesh: "fabrication",
        preParts: false,
        finalParts: false,
        transitions: false,
        sat: false,
        preJoints: false,
        finalJoints: false,
        skin: false,
        desc: "Fabrication mesh stage.",
      },
      scaled: {
        mesh: "scaled",
        preParts: false,
        finalParts: false,
        transitions: false,
        sat: false,
        preJoints: false,
        finalJoints: false,
        skin: false,
        desc: "Scaled input mesh.",
      },
    };

    const layerPreParts = document.getElementById("layerPreParts");
    const layerFinalParts = document.getElementById("layerFinalParts");
    const layerTransitions = document.getElementById("layerTransitions");
    const layerSat = document.getElementById("layerSat");
    const layerPreJoints = document.getElementById("layerPreJoints");
    const layerFinalJoints = document.getElementById("layerFinalJoints");
    const layerSkin = document.getElementById("layerSkin");
    const showMesh = document.getElementById("showMesh");

    function applyLayerVisibility() {
      const preset = stagePresets[document.getElementById("stageSelect").value] || stagePresets.final;
      groups.scaledMesh.visible = showMesh.checked && preset.mesh === "scaled";
      groups.fabricationMesh.visible = showMesh.checked && preset.mesh === "fabrication";
      groups.finalMesh.visible = showMesh.checked && preset.mesh === "final";
      groups.preParts.visible = layerPreParts.checked;
      groups.finalParts.visible = layerFinalParts.checked;
      groups.transitions.visible = layerTransitions.checked;
      groups.sat.visible = layerSat.checked;
      groups.preJoints.visible = layerPreJoints.checked;
      groups.finalJoints.visible = layerFinalJoints.checked;
      groups.skin.visible = layerSkin.checked;
    }

    function applyStagePreset(stageId) {
      const preset = stagePresets[stageId] || stagePresets.final;
      layerPreParts.checked = preset.preParts;
      layerFinalParts.checked = preset.finalParts;
      layerTransitions.checked = preset.transitions;
      layerSat.checked = preset.sat;
      layerPreJoints.checked = preset.preJoints;
      layerFinalJoints.checked = preset.finalJoints;
      layerSkin.checked = preset.skin;
      stageDesc.textContent = preset.desc;
      applyLayerVisibility();
    }

    function updateWireOpacity() {
      const opacity = Number(document.getElementById("opacity").value);
      const wire = document.getElementById("wireframe").checked;
      applyMaterial(scaledMesh, "#6f89b3", opacity, wire);
      applyMaterial(fabMesh, "#5f79a8", opacity, wire);
      applyMaterial(finalMesh, "#4f6896", opacity, wire);
      for (const p of prePartEntries) applyMaterial(p.obj, p.color || "#7d90ad", Math.max(opacity, 0.55), wire);
      for (const p of finalPartEntries) applyMaterial(p.obj, p.color || "#7d90ad", Math.max(opacity, 0.55), wire);
    }

    function createPartRows(container, entries, idPrefix) {
      container.innerHTML = "";
      for (const p of entries) {
        const row = document.createElement("div");
        row.className = "row";
        row.innerHTML = `
          <span class="chip" style="background:${p.color || "#c8d9f4"}"></span>
          <label><input id="${idPrefix}-${p.name}" type="checkbox" checked/> ${p.name}</label>
          <span style="color:#5d6e89">${p.face_count || 0}f</span>
          <button type="button">Focus</button>
        `;
        const check = row.querySelector("input");
        const btn = row.querySelector("button");
        check.addEventListener("change", () => { p.obj.visible = check.checked; });
        btn.addEventListener("click", () => frameObject(p.obj));
        container.appendChild(row);
      }
    }

    function createJointRows(container, entries) {
      container.innerHTML = "";
      for (const j of entries) {
        const row = document.createElement("div");
        row.className = "row";
        row.innerHTML = `
          <label><input type="checkbox" checked/> ${j.transition_id}</label>
          <span style="color:#5d6e89">${j.model_kind || "-"}</span>
          <button type="button">Focus</button>
        `;
        const check = row.querySelector("input");
        const btn = row.querySelector("button");
        check.addEventListener("change", () => { j.mesh.visible = check.checked; });
        btn.addEventListener("click", () => frameObject(j.mesh));
        container.appendChild(row);
      }
    }

    function createSkinRows(container, entries) {
      container.innerHTML = "";
      if (!entries.length) {
        const row = document.createElement("div");
        row.className = "row";
        row.innerHTML = "<span style='color:#5d6e89'>No skin centroid nodes.</span>";
        container.appendChild(row);
        return;
      }
      for (const n of entries) {
        const row = document.createElement("div");
        row.className = "row";
        const parent = n.parent ? String(n.parent) : "root";
        row.innerHTML = `
          <span>${n.name}</span>
          <span style="margin-left:auto;color:#5d6e89">${parent}</span>
          <button type="button">Focus</button>
        `;
        const btn = row.querySelector("button");
        btn.addEventListener("click", () => frameObject(n.marker));
        container.appendChild(row);
      }
    }

    createPartRows(document.getElementById("prePartsList"), prePartEntries, "pre-part");
    createPartRows(document.getElementById("finalPartsList"), finalPartEntries, "final-part");
    createJointRows(document.getElementById("preJointsList"), preJointEntries);
    createJointRows(document.getElementById("finalJointsList"), finalJointEntries);
    createSkinRows(document.getElementById("skinList"), skinEntries);

    document.getElementById("showAllFinalParts").addEventListener("click", () => {
      for (const p of finalPartEntries) {
        p.obj.visible = true;
        const c = document.getElementById(`final-part-${p.name}`);
        if (c) c.checked = true;
      }
      layerFinalParts.checked = true;
      applyLayerVisibility();
    });

    document.getElementById("showAllPreParts").addEventListener("click", () => {
      for (const p of prePartEntries) {
        p.obj.visible = true;
        const c = document.getElementById(`pre-part-${p.name}`);
        if (c) c.checked = true;
      }
      layerPreParts.checked = true;
      applyLayerVisibility();
    });

    document.getElementById("stageSelect").addEventListener("change", (e) => {
      applyStagePreset(e.target.value);
    });
    document.getElementById("showMesh").addEventListener("change", applyLayerVisibility);
    layerPreParts.addEventListener("change", applyLayerVisibility);
    layerFinalParts.addEventListener("change", applyLayerVisibility);
    layerTransitions.addEventListener("change", applyLayerVisibility);
    layerSat.addEventListener("change", applyLayerVisibility);
    layerPreJoints.addEventListener("change", applyLayerVisibility);
    layerFinalJoints.addEventListener("change", applyLayerVisibility);
    layerSkin.addEventListener("change", applyLayerVisibility);

    document.getElementById("wireframe").addEventListener("change", updateWireOpacity);
    document.getElementById("opacity").addEventListener("input", updateWireOpacity);
    document.getElementById("fitAll").addEventListener("click", () => frameObject(world));

    function resize() {
      const w = viewport.clientWidth;
      const h = viewport.clientHeight;
      camera.aspect = w / Math.max(h, 1);
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    }
    window.addEventListener("resize", resize);
    resize();

    const kpi = document.getElementById("kpi");
    const report = data.report || {};
    const coreDiag = data.core_diagnostics || null;
    const stageDiag = data.stage_diagnostics || null;
    const rows = [
      ["transitions", report.transition_count],
      ["optimized joints", report.optimized_joint_count],
      ["excluded joints", report.excluded_joint_count],
      ["rejected transitions", report.rejected_transition_count],
      ["pre parts", prePartEntries.length],
      ["final parts", finalPartEntries.length],
      ["pre joints", preJointEntries.length],
      ["final joints", finalJointEntries.length],
      ["sat centers", satEntries.length],
      ["skin centroids", skinEntries.length],
    ];
    if (coreDiag) {
      const fc = coreDiag.final_counts || {};
      rows.push(["core final L", fc.left ?? "-"]);
      rows.push(["core final R", fc.right ?? "-"]);
      rows.push(["core final neck", fc.neck ?? "-"]);
    }
    if (stageDiag) {
      rows.push(["drops SAT->opt", (stageDiag.dropped_after_sat_ids || []).length]);
      rows.push(["drops opt->global", (stageDiag.dropped_after_global_opt_ids || []).length]);
      rows.push(["drops coll", (stageDiag.dropped_after_collision_ids || []).length]);
      const s = stageDiag.sat_offset_stats_mm || {};
      rows.push(["sat offset p90(mm)", s.p90 ?? "-"]);
      const r = stageDiag.sat_offset_over_rmax_stats || {};
      rows.push(["sat offset/rmax p90", r.p90 ?? "-"]);
    }
    for (const [k, v] of rows) {
      const a = document.createElement("div");
      a.className = "m";
      a.textContent = k;
      const b = document.createElement("div");
      b.textContent = String(v ?? "-");
      kpi.appendChild(a);
      kpi.appendChild(b);
    }

    updateWireOpacity();
    applyStagePreset("final");
    frameObject(world);

    function loop() {
      controls.update();
      renderer.render(scene, camera);
      requestAnimationFrame(loop);
    }
    loop();
  </script>
</body>
</html>
"""
    return (
        template.replace("__TITLE__", html_lib.escape(str(payload["title"])))
        .replace("__RUN_DIR__", html_lib.escape(str(payload["run_dir"])))
        .replace("__FINAL_PARTS_INITIAL__", parts_final_initial)
        .replace("__PRE_PARTS_INITIAL__", parts_pre_initial)
        .replace("__FINAL_JOINTS_INITIAL__", joints_final_initial)
        .replace("__PRE_JOINTS_INITIAL__", joints_pre_initial)
        .replace("__SKIN_INITIAL__", skin_initial)
        .replace("__CORE_INITIAL__", core_initial)
        .replace("__STAGE_DIAG_INITIAL__", stage_diag_initial)
        .replace("__DATA__", data)
        .replace("__THREE_MIN_JS__", three_assets["three.min.js"])
        .replace("__ORBIT_JS__", three_assets["OrbitControls.js"])
        .replace("__OBJLOADER_JS__", three_assets["OBJLoader.js"])
    )


def render_parts_viewer(run_dir: str, output_html: str | None = None) -> Path:
    base = Path(run_dir)
    if not base.exists():
        raise FileNotFoundError(f"Missing run directory: {run_dir}")
    payload = _build_payload(base)
    three_assets = _load_three_assets()
    out = base / "parts_viewer.html" if output_html is None else Path(output_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_html(payload=payload, three_assets=three_assets))
    return out
