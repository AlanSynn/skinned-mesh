from __future__ import annotations

from pathlib import Path

from skinned_mesh.app.visualize_compare_io import load_centers, load_obj, load_summary


def _project_point(p: tuple[float, float, float]) -> tuple[float, float]:
    x, y, z = p
    return (x - 0.45 * y, z + 0.25 * y)


def _to_canvas_point(
    uv: tuple[float, float],
    min_u: float,
    min_v: float,
    scale: float,
    pad: float,
    height: float,
) -> tuple[float, float]:
    u, v = uv
    x = (u - min_u) * scale + pad
    y = height - ((v - min_v) * scale + pad)
    return x, y


def _sample_edges(
    edges: tuple[tuple[int, int], ...],
    max_edges: int,
) -> tuple[tuple[int, int], ...]:
    if len(edges) <= max_edges:
        return edges
    step = max(1, len(edges) // max_edges)
    sampled = [edges[i] for i in range(0, len(edges), step)]
    return tuple(sampled[:max_edges])


def _svg_for_backend(
    obj_path: Path,
    transitions_path: Path,
    joints_path: Path,
    out_svg_path: Path,
    max_edges: int,
) -> None:
    vertices, edges = load_obj(obj_path)
    transitions = load_centers(transitions_path)
    joints = load_centers(joints_path)

    projected = tuple(_project_point(v) for v in vertices)
    us = [p[0] for p in projected]
    vs = [p[1] for p in projected]
    min_u = min(us)
    max_u = max(us)
    min_v = min(vs)
    max_v = max(vs)

    width = 640.0
    height = 640.0
    pad = 24.0
    scale = min(
        (width - 2 * pad) / max(max_u - min_u, 1e-8),
        (height - 2 * pad) / max(max_v - min_v, 1e-8),
    )

    lines: list[str] = []
    for a, b in _sample_edges(edges, max_edges=max_edges):
        x1, y1 = _to_canvas_point(projected[a], min_u, min_v, scale, pad, height)
        x2, y2 = _to_canvas_point(projected[b], min_u, min_v, scale, pad, height)
        lines.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            'stroke="#818a94" stroke-opacity="0.55" stroke-width="0.8" />'
        )

    marks: list[str] = []
    for c in transitions:
        cx, cy = _to_canvas_point(_project_point(c), min_u, min_v, scale, pad, height)
        marks.append(
            f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="3.4" fill="#2e7d32" '
            'stroke="#ffffff" stroke-width="1.0" />'
        )
    for c in joints:
        cx, cy = _to_canvas_point(_project_point(c), min_u, min_v, scale, pad, height)
        marks.append(
            f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="4.4" fill="#d32f2f" '
            'stroke="#ffffff" stroke-width="1.0" />'
        )

    out_svg_path.parent.mkdir(parents=True, exist_ok=True)
    out_svg_path.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="640" '
        'viewBox="0 0 640 640">'
        '<rect x="0" y="0" width="640" height="640" fill="#111318" />'
        + "".join(lines)
        + "".join(marks)
        + "</svg>\n"
    )


def _metric_value(value: int | None) -> str:
    return "-" if value is None else str(value)


def render_comparison_visualization(
    compare_dir: str,
    output_html: str | None = None,
    max_edges: int = 7000,
) -> Path:
    base = Path(compare_dir)
    summary_path = base / "comparison_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing summary: {summary_path}")

    summary = load_summary(summary_path)
    html_out = base / "visualization.html" if output_html is None else Path(output_html)
    assets_dir = html_out.parent / "visualization_assets"

    cards: list[str] = []
    for metric in summary.metrics:
        image_rel = ""
        if metric.status == "ok" and metric.report_path is not None:
            backend_dir = Path(metric.report_path).parent
            svg_path = assets_dir / f"{metric.backend}_iso.svg"
            _svg_for_backend(
                obj_path=backend_dir / "fabricated_mesh.obj",
                transitions_path=backend_dir / "transitions.json",
                joints_path=backend_dir / "joints.json",
                out_svg_path=svg_path,
                max_edges=max_edges,
            )
            image_rel = str(svg_path.relative_to(html_out.parent))

        image_html = (
            f'<img src="{image_rel}" alt="{metric.backend} mesh projection" />'
            if image_rel != ""
            else "<div class='placeholder'>No render available</div>"
        )
        cards.append(
            "<section class='card'>"
            f"<h2>{metric.backend}</h2>"
            f"<p class='status'>status: <strong>{metric.status}</strong></p>"
            f"<p class='msg'>{metric.message}</p>"
            "<ul>"
            f"<li>transitions: {_metric_value(metric.transition_count)}</li>"
            f"<li>optimized joints: {_metric_value(metric.optimized_joint_count)}</li>"
            f"<li>excluded joints: {_metric_value(metric.excluded_joint_count)}</li>"
            f"<li>rejected transitions: {_metric_value(metric.rejected_transition_count)}</li>"
            "</ul>"
            f"{image_html}"
            "</section>"
        )

    html_out.parent.mkdir(parents=True, exist_ok=True)
    html_out.write_text(
        "<!doctype html><html><head><meta charset='utf-8' />"
        "<meta name='viewport' content='width=device-width, initial-scale=1' />"
        "<title>DL Compare Visualization</title>"
        "<style>"
        "body{margin:0;background:#0d0f14;color:#e9eef5;font-family:ui-sans-serif,system-ui,sans-serif;}"
        ".wrap{max-width:1400px;margin:24px auto;padding:0 16px;}"
        "h1{margin:0 0 8px;font-size:28px;} .sub{color:#a8b1bd;margin:0 0 20px;}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:16px;}"
        ".card{background:#151922;border:1px solid #262d3a;border-radius:12px;padding:14px;}"
        "h2{margin:0 0 6px;font-size:20px;} .status,.msg{margin:4px 0;color:#b6c0cc;}"
        "ul{margin:8px 0 12px;padding-left:18px;} li{margin:2px 0;}"
        "img{display:block;width:100%;height:auto;border-radius:8px;"
        "border:1px solid #293241;background:#111318;}"
        ".placeholder{height:320px;display:flex;align-items:center;justify-content:center;"
        "border:1px dashed #3e495c;border-radius:8px;color:#8e99a8;background:#111318;}"
        "</style></head><body><div class='wrap'>"
        "<h1>DL Backend Compare Visualization</h1>"
        f"<p class='sub'>mesh: {summary.mesh_path}</p>"
        "<div class='grid'>"
        + "".join(cards)
        + "</div></div></body></html>\n"
    )
    return html_out
