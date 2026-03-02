from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from skinned_mesh.algorithms.joint_hulls import build_joint_hull, hulls_collide
from skinned_mesh.algorithms.joint_optimize import optimize_joint_at_location
from skinned_mesh.core.domain import (
    AMProfile,
    CollisionEvent,
    CollisionResolutionReport,
    JointRangeSpec,
    OptimizedJoint,
    OrientedJointLocation,
)
from skinned_mesh.core.errors import CollisionResolveError
from skinned_mesh.core.result import Result


@dataclass(frozen=True)
class CollisionResolutionOutput:
    joints: tuple[OptimizedJoint, ...]
    report: CollisionResolutionReport


def _build_graph(joints: dict[str, OptimizedJoint], am: AMProfile) -> dict[str, set[str]]:
    ids = list(joints.keys())
    hulls = {joint_id: build_joint_hull(joint, am) for joint_id, joint in joints.items()}
    graph: dict[str, set[str]] = {joint_id: set() for joint_id in ids}

    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a = ids[i]
            b = ids[j]
            if hulls_collide(hulls[a], hulls[b], min_offset=am.min_clearance_mm / 2.0):
                graph[a].add(b)
                graph[b].add(a)

    return graph


def _connected_components(graph: dict[str, set[str]]) -> list[tuple[str, ...]]:
    visited: set[str] = set()
    groups: list[tuple[str, ...]] = []

    for node in graph:
        if node in visited:
            continue
        stack = [node]
        component: list[str] = []
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            component.append(cur)
            for nxt in graph[cur]:
                if nxt not in visited:
                    stack.append(nxt)
        if len(component) > 1:
            groups.append(tuple(sorted(component)))

    groups.sort(key=lambda g: (len(g), g), reverse=True)
    return groups


def _subgraph(graph: dict[str, set[str]], members: Iterable[str]) -> dict[str, set[str]]:
    member_set = set(members)
    return {
        node: {nbr for nbr in graph.get(node, set()) if nbr in member_set}
        for node in member_set
        if node in graph
    }


def resolve_joint_collisions(
    joints: tuple[OptimizedJoint, ...],
    am: AMProfile,
    ranges_by_transition: dict[str, JointRangeSpec],
    protected_transition_ids: tuple[str, ...] = tuple(),
    alternate_specs_by_transition: dict[str, tuple[JointRangeSpec, ...]] | None = None,
    preserve_core_first: bool = False,
    core_rmax_decay_schedule: tuple[float, ...] = (0.93,),
    allow_model_flip_for_core: bool = False,
    max_steps: int = 1200,
) -> Result[CollisionResolutionOutput, CollisionResolveError]:
    protected = set(protected_transition_ids)
    alt_specs = (
        alternate_specs_by_transition
        if alternate_specs_by_transition is not None
        else {}
    )
    if len(core_rmax_decay_schedule) == 0:
        return Result.err(
            CollisionResolveError(
                code="collision.invalid_schedule",
                message="core_rmax_decay_schedule cannot be empty",
            )
        )

    active: dict[str, OptimizedJoint] = {
        j.transition_id: j for j in joints if j.feasible and j.min_critical_area >= am.amin_mm2
    }
    initial_strength = {j.transition_id: j.min_critical_area for j in joints}

    events: list[CollisionEvent] = []
    excluded: list[str] = []
    step = 0

    graph = _build_graph(active, am)
    stack = _connected_components(graph)

    while stack:
        step += 1
        if step > max_steps:
            return Result.err(
                CollisionResolveError(
                    code="collision.max_steps",
                    message="Collision resolution reached max iterations",
                )
            )

        group = stack.pop()
        members = [m for m in group if m in active]
        if len(members) < 2:
            continue

        graph = _build_graph(active, am)
        sub = _subgraph(graph, members)
        before_groups = _connected_components(sub)
        if len(before_groups) == 0:
            events.append(
                CollisionEvent(
                    step=step,
                    action="done",
                    group_members=tuple(members),
                    target_transition_id=None,
                )
            )
            continue

        strongest = max(members, key=lambda m: active[m].min_critical_area)
        strong_joint = active[strongest]

        ranges = ranges_by_transition.get(strongest)
        if ranges is None:
            return Result.err(
                CollisionResolveError(
                    code="collision.missing_range",
                    message=f"Missing range spec for transition {strongest}",
                )
            )

        decay_schedule = (
            core_rmax_decay_schedule
            if (preserve_core_first and strongest in protected)
            else (core_rmax_decay_schedule[0],)
        )
        spec_candidates: tuple[JointRangeSpec, ...]
        if preserve_core_first and allow_model_flip_for_core and strongest in protected:
            spec_candidates = (ranges, *alt_specs.get(strongest, tuple()))
        else:
            spec_candidates = (ranges,)

        reduced = False
        for decay in decay_schedule:
            if decay <= 0.0:
                continue
            loc = OrientedJointLocation(
                transition_id=strongest,
                center=strong_joint.center,
                normal=strong_joint.normal,
                rmax=strong_joint.rmax * decay,
            )
            for spec in spec_candidates:
                maybe_updated = optimize_joint_at_location(loc, am=am, ranges=spec)
                if maybe_updated.is_err or not maybe_updated.value.feasible:
                    continue

                updated_joint = maybe_updated.value
                updated_hull = build_joint_hull(updated_joint, am)
                outside_collision = False
                for other_id, other_joint in active.items():
                    if other_id in members or other_id == strongest:
                        continue
                    other_hull = build_joint_hull(other_joint, am)
                    if hulls_collide(
                        updated_hull,
                        other_hull,
                        min_offset=am.min_clearance_mm / 2.0,
                    ):
                        outside_collision = True
                        break
                if outside_collision:
                    continue

                active[strongest] = updated_joint
                events.append(
                    CollisionEvent(
                        step=step,
                        action="reduce",
                        group_members=tuple(sorted(members)),
                        target_transition_id=strongest,
                    )
                )
                graph = _build_graph(active, am)
                after_sub = _subgraph(graph, members)
                after_groups = _connected_components(after_sub)
                no_progress = (
                    len(before_groups) == 1
                    and len(after_groups) == 1
                    and before_groups[0] == after_groups[0]
                    and updated_joint == strong_joint
                )
                if no_progress:
                    continue
                if len(after_groups) == 0:
                    events.append(
                        CollisionEvent(
                            step=step,
                            action="done",
                            group_members=tuple(sorted(members)),
                            target_transition_id=None,
                        )
                    )
                elif len(after_groups) > 1:
                    for subgroup in after_groups:
                        stack.append(subgroup)
                    events.append(
                        CollisionEvent(
                            step=step,
                            action="split",
                            group_members=tuple(sorted(members)),
                            target_transition_id=strongest,
                        )
                    )
                else:
                    stack.append(after_groups[0])
                reduced = True
                break
            if reduced:
                break
        if reduced:
            continue

        if preserve_core_first:
            unprotected = [m for m in members if m not in protected]
            if len(unprotected) > 0:
                weakest = min(
                    unprotected,
                    key=lambda m: initial_strength.get(m, active[m].min_critical_area),
                )
            else:
                weakest = min(
                    members,
                    key=lambda m: initial_strength.get(m, active[m].min_critical_area),
                )
        else:
            weakest = min(
                members,
                key=lambda m: initial_strength.get(m, active[m].min_critical_area),
            )
        if weakest in active:
            del active[weakest]
            excluded.append(weakest)
        events.append(
            CollisionEvent(
                step=step,
                action="exclude",
                group_members=tuple(sorted(members)),
                target_transition_id=weakest,
            )
        )
        graph = _build_graph(active, am)
        stack = _connected_components(graph)

    resolved = tuple(sorted(active.values(), key=lambda j: j.transition_id))
    report = CollisionResolutionReport(
        events=tuple(events),
        excluded_transition_ids=tuple(sorted(excluded)),
    )
    return Result.ok(CollisionResolutionOutput(joints=resolved, report=report))
