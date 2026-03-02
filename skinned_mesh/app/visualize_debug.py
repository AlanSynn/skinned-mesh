from __future__ import annotations

from pathlib import Path

from skinned_mesh.core.domain import OptimizedJoint, Transition


def write_debug_summary(
    path: str,
    transitions: tuple[Transition, ...],
    joints: tuple[OptimizedJoint, ...],
) -> None:
    lines = [
        "# Debug Summary",
        "",
        f"Transitions: {len(transitions)}",
        f"Joints: {len(joints)}",
        "",
        "## Joints",
    ]
    for joint in joints:
        lines.append(
            f"- {joint.transition_id}: "
            f"model={joint.model_kind}, min_area={joint.min_critical_area:.4f}"
        )
    Path(path).write_text("\n".join(lines) + "\n")
