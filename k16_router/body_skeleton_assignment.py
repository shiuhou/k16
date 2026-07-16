from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha1
from itertools import combinations
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence, Tuple

from .geometry import path_length, polyline_to_grid_edges, polyline_to_grid_vertices, validate_polyline
from .problem import GRID_COORDS

Coordinate = Tuple[int, int]
Edge = Tuple[int, int]
GridEdge = Tuple[Coordinate, Coordinate]


@dataclass(frozen=True)
class MacroBodySkeleton:
    skeleton_id: str
    edge: Edge
    skeleton_family: str
    body_entry_vertex: Coordinate
    body_exit_vertex: Coordinate
    body_vertices: frozenset[Coordinate]
    body_grid_edges: frozenset[GridEdge]
    funnel_vertices: frozenset[Coordinate]
    body_entry_corridor_id: str
    body_channel_lane_id: str
    outer_lane_used: bool
    estimated_length: int
    estimated_bend_count: int
    estimated_pressure_score: int
    compatible_route_family_hints: Tuple[str, ...]
    skeleton_template_id: str = ""
    demand_class: str = ""
    ordered_body_waypoints: Tuple[Coordinate, ...] = ()
    ordered_body_segments: Tuple[GridEdge, ...] = ()
    skeleton_polyline_points: Tuple[Coordinate, ...] = ()
    skeleton_direction_sequence: Tuple[str, ...] = ()
    skeleton_source: str = "generated_palette"
    full_route_points_ordered: Tuple[Coordinate, ...] = ()
    full_route_segments_ordered: Tuple[GridEdge, ...] = ()
    terminal_prefix_points: Tuple[Coordinate, ...] = ()
    terminal_suffix_points: Tuple[Coordinate, ...] = ()
    full_route_grid_edges: frozenset[GridEdge] = frozenset()
    full_route_grid_vertices: frozenset[Coordinate] = frozenset()
    terminal_stub_vertices: frozenset[Coordinate] = frozenset()
    terminal_adjacent_vertices: frozenset[Coordinate] = frozenset()
    edge_orientation: str = "forward"
    source_edge: Edge | None = None
    normalized_edge: Edge | None = None
    source_template_transform: str = ""

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        data["edge"] = list(self.edge)
        if self.source_edge is not None:
            data["source_edge"] = list(self.source_edge)
        if self.normalized_edge is not None:
            data["normalized_edge"] = list(self.normalized_edge)
        data["body_entry_vertex"] = list(self.body_entry_vertex)
        data["body_exit_vertex"] = list(self.body_exit_vertex)
        data["body_vertices"] = [list(vertex) for vertex in sorted(self.body_vertices)]
        data["body_grid_edges"] = [[list(a), list(b)] for a, b in sorted(self.body_grid_edges)]
        data["funnel_vertices"] = [list(vertex) for vertex in sorted(self.funnel_vertices)]
        data["ordered_body_waypoints"] = [list(vertex) for vertex in self.ordered_body_waypoints]
        data["ordered_body_segments"] = [[list(a), list(b)] for a, b in self.ordered_body_segments]
        data["skeleton_polyline_points"] = [list(vertex) for vertex in self.skeleton_polyline_points]
        data["skeleton_direction_sequence"] = list(self.skeleton_direction_sequence)
        data["full_route_points_ordered"] = [list(vertex) for vertex in self.full_route_points_ordered]
        data["full_route_segments_ordered"] = [[list(a), list(b)] for a, b in self.full_route_segments_ordered]
        data["terminal_prefix_points"] = [list(vertex) for vertex in self.terminal_prefix_points]
        data["terminal_suffix_points"] = [list(vertex) for vertex in self.terminal_suffix_points]
        data["full_route_grid_edges"] = [[list(a), list(b)] for a, b in sorted(self.full_route_grid_edges)]
        data["full_route_grid_vertices"] = [list(vertex) for vertex in sorted(self.full_route_grid_vertices)]
        data["terminal_stub_vertices"] = [list(vertex) for vertex in sorted(self.terminal_stub_vertices)]
        data["terminal_adjacent_vertices"] = [list(vertex) for vertex in sorted(self.terminal_adjacent_vertices)]
        return data


@dataclass(frozen=True)
class BodySkeletonAssignmentConfig:
    max_skeletons_per_edge: int = 20
    enforce_body_grid_edge_capacity: bool = False
    enforce_funnel_vertex_capacity: bool = True
    lane_capacity_hint: int = 3
    branch_limit: int = 20000
    hotspot_penalty: int = 20
    enable_actual_derived_skeleton_palette: bool = False
    actual_derived_template_file: str = ""
    max_actual_derived_skeletons_per_edge: int = 50
    preserve_actual_derived_skeletons_in_selection: bool = False
    enable_skeleton_constrained_routing: bool = False
    grid_margin: int = 120
    use_cpsat_fallback: bool = False
    cpsat_time_limit_seconds: float = 2.0
    max_alternative_macro_assignments: int = 1


def edge_key(edge: Sequence[int]) -> str:
    left, right = normalize_edge(edge)
    return f"({left},{right})"


def normalize_edge(edge: Sequence[int]) -> Edge:
    left, right = int(edge[0]), int(edge[1])
    return (left, right) if left <= right else (right, left)


def generate_body_skeletons_for_layer(
    layer_edges: Sequence[Edge],
    coords: Sequence[Coordinate] = GRID_COORDS,
    *,
    hotspots: Mapping[str, Any] | None = None,
    max_skeletons_per_edge: int = 20,
    actual_derived_templates: Sequence[Mapping[str, Any]] | None = None,
    config: BodySkeletonAssignmentConfig | Any | None = None,
) -> dict[Edge, list[MacroBodySkeleton]]:
    hotspot_vertices = _hotspot_vertices(hotspots)
    templates = _templates_for_config(actual_derived_templates, config)
    return {
        normalize_edge(edge): generate_body_skeletons_for_edge(
            normalize_edge(edge),
            coords,
            hotspots=hotspot_vertices,
            max_skeletons_per_edge=max_skeletons_per_edge,
            actual_derived_templates=templates,
            config=config,
        )
        for edge in layer_edges
    }


def generate_body_skeletons_for_edge(
    edge: Edge,
    coords: Sequence[Coordinate] = GRID_COORDS,
    *,
    hotspots: Iterable[Coordinate] | None = None,
    max_skeletons_per_edge: int = 20,
    actual_derived_templates: Sequence[Mapping[str, Any]] | None = None,
    config: BodySkeletonAssignmentConfig | Any | None = None,
) -> list[MacroBodySkeleton]:
    normalized = normalize_edge(edge)
    start = _coord(coords, normalized[0])
    end = _coord(coords, normalized[1])
    edge_length = path_length((start, end))
    hot = {tuple(map(int, vertex)) for vertex in hotspots or []}
    raw_polylines = _macro_polylines(start, end, edge_length)
    skeletons: list[MacroBodySkeleton] = []
    seen: set[Tuple[Coordinate, ...]] = set()
    for family, polyline in raw_polylines:
        simplified = _simplify_polyline(polyline)
        if simplified in seen or len(simplified) < 2 or not validate_polyline(simplified):
            continue
        seen.add(simplified)
        skeleton = _build_skeleton(normalized, family, simplified, coords, hot)
        if skeleton.body_vertices:
            skeletons.append(skeleton)
    templates = _templates_for_config(actual_derived_templates, config)
    if templates:
        derived_limit = int(getattr(config, "max_actual_derived_skeletons_per_edge", 50) if config is not None else 50)
        skeletons.extend(
            generate_actual_derived_skeletons_for_edge(
                normalized,
                coords,
                templates,
                config=config,
                max_skeletons=derived_limit,
            )
        )
    prefer_actual = bool(getattr(config, "enable_skeleton_constrained_routing", False) if config is not None else False)
    skeletons.sort(
        key=lambda item: (
            0 if prefer_actual and item.skeleton_source == "actual_derived" else 1,
            item.estimated_pressure_score,
            item.estimated_length,
            item.estimated_bend_count,
            item.skeleton_id,
        )
    )
    limit = max(int(max_skeletons_per_edge), int(getattr(config, "max_actual_derived_skeletons_per_edge", 0) or 0))
    return _dedupe_skeletons(skeletons)[:limit]


def load_actual_derived_skeleton_templates(path: str | Path | None) -> list[dict[str, Any]]:
    if not path:
        return []
    file_path = Path(path)
    if not file_path.exists():
        return []
    return [json.loads(line) for line in file_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def generate_actual_derived_skeletons_for_edge(
    edge: Edge,
    coords: Sequence[Coordinate] = GRID_COORDS,
    templates: Sequence[Mapping[str, Any]] = (),
    *,
    config: BodySkeletonAssignmentConfig | Any | None = None,
    max_skeletons: int | None = None,
) -> list[MacroBodySkeleton]:
    normalized = normalize_edge(edge)
    start = _coord(coords, normalized[0])
    end = _coord(coords, normalized[1])
    target_delta = (end[0] - start[0], end[1] - start[1])
    fixed_points = {_coord(coords, node) for node in range(len(coords))}
    endpoint_points = {start, end}
    grid_margin = int(getattr(config, "grid_margin", 30) if config is not None else 30)
    bounds = _body_bounds(coords, grid_margin)
    skeletons: list[MacroBodySkeleton] = []
    for template in templates:
        for transform_name, transform in _D4_TRANSFORMS.items():
            template_delta = transform(_point(template.get("endpoint_delta", (0, 0))))
            if template_delta != target_delta:
                continue
            body_vertices = frozenset(_add(start, transform(_point(vertex))) for vertex in template.get("relative_body_vertices", []))
            if not body_vertices:
                continue
            if any(vertex in endpoint_points for vertex in body_vertices):
                continue
            if any(_terminal_local_distance(vertex, endpoint_points) <= 1 for vertex in body_vertices):
                continue
            if any(vertex in fixed_points - endpoint_points for vertex in body_vertices):
                continue
            if any(not _inside_bounds(vertex, bounds) for vertex in body_vertices):
                continue
            body_grid_edges = frozenset(
                _canonical_grid_edge((_add(start, transform(_point(edge[0]))), _add(start, transform(_point(edge[1])))))
                for edge in template.get("relative_body_grid_edges", [])
            )
            if any(edge[0] not in body_vertices or edge[1] not in body_vertices for edge in body_grid_edges):
                continue
            funnel_vertices = frozenset(
                _add(start, transform(_point(vertex)))
                for vertex in template.get("relative_funnel_vertices", [])
                if _add(start, transform(_point(vertex))) in body_vertices
            )
            ordered_waypoints = tuple(
                _add(start, transform(_point(vertex)))
                for vertex in template.get("relative_ordered_body_waypoints", template.get("relative_skeleton_polyline_points", []))
            )
            ordered_segments = tuple(
                _canonical_grid_edge((_add(start, transform(_point(segment[0]))), _add(start, transform(_point(segment[1])))))
                for segment in template.get("relative_ordered_body_segments", [])
            )
            skeleton_points = tuple(
                _add(start, transform(_point(vertex)))
                for vertex in template.get("relative_skeleton_polyline_points", template.get("relative_ordered_body_waypoints", []))
            )
            entry = _add(start, transform(_point(template.get("body_entry_relative", (0, 0)))))
            exit_vertex = _add(start, transform(_point(template.get("body_exit_relative", (0, 0)))))
            if entry not in body_vertices:
                entry = sorted(body_vertices)[0]
            if exit_vertex not in body_vertices:
                exit_vertex = sorted(body_vertices)[-1]
            if not ordered_waypoints:
                ordered_waypoints = _ordered_points_from_grid_edges(body_grid_edges, entry, exit_vertex)
            if not skeleton_points:
                skeleton_points = ordered_waypoints
            if not ordered_segments:
                ordered_segments = tuple(_canonical_grid_edge(segment) for segment in zip(ordered_waypoints, ordered_waypoints[1:]))
            template_id = str(template.get("template_id") or "actual_template")
            demand = str(template.get("demand_class") or _demand_class(target_delta))
            family = f"ACTUAL_DERIVED_{str(template.get('skeleton_shape_type', 'template')).upper()}"
            skeleton_id = _actual_derived_skeleton_id(normalized, template_id, transform_name, body_vertices, body_grid_edges)
            skeletons.append(
                MacroBodySkeleton(
                    skeleton_id=skeleton_id,
                    edge=normalized,
                    skeleton_family=family,
                    body_entry_vertex=entry,
                    body_exit_vertex=exit_vertex,
                    body_vertices=body_vertices,
                    body_grid_edges=body_grid_edges,
                    funnel_vertices=funnel_vertices,
                    body_entry_corridor_id=f"actual_derived_{template_id}_{entry}",
                    body_channel_lane_id=_derived_lane_id(body_grid_edges, body_vertices),
                    outer_lane_used=bool(template.get("outer_lane_used", False)),
                    estimated_length=max(1, len(body_grid_edges)),
                    estimated_bend_count=0,
                    estimated_pressure_score=len(body_vertices) + 2 * len(funnel_vertices),
                    compatible_route_family_hints=(family, str(template.get("original_route_family", ""))),
                    skeleton_template_id=template_id,
                    demand_class=demand,
                    ordered_body_waypoints=tuple(point for point in ordered_waypoints if point in body_vertices),
                    ordered_body_segments=ordered_segments,
                    skeleton_polyline_points=skeleton_points,
                    skeleton_direction_sequence=_direction_sequence(skeleton_points),
                    skeleton_source=str(template.get("skeleton_source", "actual_derived")),
                    source_template_transform=transform_name,
                )
            )
    skeletons = _dedupe_skeletons(skeletons)
    skeletons.sort(key=lambda item: (item.estimated_pressure_score, item.estimated_length, item.skeleton_id))
    if max_skeletons is not None:
        return skeletons[: int(max_skeletons)]
    return skeletons


def _macro_polylines(start: Coordinate, end: Coordinate, edge_length: int) -> list[tuple[str, tuple[Coordinate, ...]]]:
    sx, sy = start
    ex, ey = end
    mid_x = (sx + ex) // 2
    mid_y = (sy + ey) // 2
    raw: list[tuple[str, tuple[Coordinate, ...]]] = [
        ("DIRECT_BODY_SKELETON", (start, (sx, ey), end)),
        ("DIRECT_BODY_SKELETON", (start, (ex, sy), end)),
    ]
    offsets = (3, 5) if edge_length < 30 else (3, 5, 8, 12)
    for index, offset in enumerate(offsets[:2], start=1):
        raw.append((f"OFFSET_BODY_SKELETON_H{index}", (start, (sx, mid_y + offset), (ex, mid_y + offset), end)))
        raw.append((f"OFFSET_BODY_SKELETON_H{index}", (start, (sx, mid_y - offset), (ex, mid_y - offset), end)))
        raw.append((f"OFFSET_BODY_SKELETON_V{index}", (start, (mid_x + offset, sy), (mid_x + offset, ey), end)))
        raw.append((f"OFFSET_BODY_SKELETON_V{index}", (start, (mid_x - offset, sy), (mid_x - offset, ey), end)))
    if edge_length >= 20:
        for level, margin in enumerate((8, 12), start=1):
            outer_y = min(sy, ey) - margin
            outer_x = min(sx, ex) - margin
            raw.append((f"OUTER_BODY_SKELETON_{level}", (start, (sx, outer_y), (ex, outer_y), end)))
            raw.append((f"OUTER_BODY_SKELETON_{level}", (start, (outer_x, sy), (outer_x, ey), end)))
        raw.append(("PERIMETER_BODY_SKELETON", (start, (sx, min(sy, ey) - 10), (min(sx, ex) - 10, min(sy, ey) - 10), (min(sx, ex) - 10, ey), end)))
        raw.append(("FUNNEL_AVOIDING_SKELETON", (start, (sx, mid_y + 6), (mid_x + 6, mid_y + 6), (mid_x + 6, ey), end)))
        raw.append(("HOTSPOT_AVOIDING_SKELETON", (start, (mid_x - 6, sy), (mid_x - 6, mid_y - 6), (ex, mid_y - 6), end)))
    return raw


def _build_skeleton(
    edge: Edge,
    family: str,
    polyline: Sequence[Coordinate],
    coords: Sequence[Coordinate],
    hotspots: set[Coordinate],
) -> MacroBodySkeleton:
    fixed_endpoints = {_coord(coords, edge[0]), _coord(coords, edge[1])}
    vertices = set(polyline_to_grid_vertices(polyline, track_step=1))
    body_vertices = frozenset(vertex for vertex in vertices if vertex not in fixed_endpoints and _terminal_local_distance(vertex, fixed_endpoints) > 1)
    grid_edges = frozenset(polyline_to_grid_edges(polyline, track_step=1))
    body_grid_edges = frozenset(
        grid_edge for grid_edge in grid_edges if grid_edge[0] in body_vertices and grid_edge[1] in body_vertices
    )
    ordered_body_points = [point for point in _ordered_polyline_vertices(polyline, track_step=1) if point in body_vertices]
    entry = ordered_body_points[0] if ordered_body_points else tuple(map(int, polyline[0]))
    exit_vertex = ordered_body_points[-1] if ordered_body_points else tuple(map(int, polyline[-1]))
    funnel_vertices = frozenset(ordered_body_points[:2] + ordered_body_points[-2:]) if ordered_body_points else frozenset()
    lane_axis, lane_coord = _skeleton_lane(polyline)
    hotspot_hits = len(body_vertices & hotspots)
    skeleton_id = _skeleton_id(edge, family, polyline)
    return MacroBodySkeleton(
        skeleton_id=skeleton_id,
        edge=edge,
        skeleton_family=family,
        body_entry_vertex=entry,
        body_exit_vertex=exit_vertex,
        body_vertices=body_vertices,
        body_grid_edges=body_grid_edges,
        funnel_vertices=funnel_vertices,
        body_entry_corridor_id=f"{lane_axis}_{lane_coord}_{entry}",
        body_channel_lane_id=f"{lane_axis}_{lane_coord}",
        outer_lane_used=family.startswith("OUTER") or family.startswith("PERIMETER"),
        estimated_length=path_length(polyline),
        estimated_bend_count=_bend_count(polyline),
        estimated_pressure_score=path_length(polyline) + 3 * _bend_count(polyline) + hotspot_hits * 20 + len(body_vertices) // 4,
        compatible_route_family_hints=(family, "BODY_SKELETON_ROUTE"),
        ordered_body_waypoints=tuple(ordered_body_points),
        ordered_body_segments=tuple(_canonical_grid_edge(segment) for segment in zip(ordered_body_points, ordered_body_points[1:])),
        skeleton_polyline_points=tuple(point for point in _simplify_polyline(ordered_body_points) if point in body_vertices),
        skeleton_direction_sequence=_direction_sequence(_simplify_polyline(ordered_body_points)),
        skeleton_source="generated_palette",
    )


def assign_body_skeletons_for_layer(
    layer_edges: Sequence[Edge],
    skeletons_by_edge: Mapping[Edge, Sequence[MacroBodySkeleton]],
    config: BodySkeletonAssignmentConfig | None = None,
) -> dict[str, Any]:
    cfg = config or BodySkeletonAssignmentConfig()
    normalized_edges = [normalize_edge(edge) for edge in layer_edges]
    ordered_edges = sorted(normalized_edges, key=lambda edge: (len(skeletons_by_edge.get(edge, [])), edge))
    selected: dict[Edge, MacroBodySkeleton] = {}
    best_selected: dict[Edge, MacroBodySkeleton] = {}
    used_vertices: set[Coordinate] = set()
    used_funnels: set[Coordinate] = set()
    used_grid_edges: set[GridEdge] = set()
    lane_usage: Counter[str] = Counter()
    branch_count = 0
    assignment_pressure = _assignment_candidate_pressure(normalized_edges, skeletons_by_edge, cfg)
    if cfg.use_cpsat_fallback:
        cp_result = _assign_body_skeletons_cp_sat(normalized_edges, skeletons_by_edge, cfg)
        if cp_result is not None and cp_result.get("macro_status") in {"OPTIMAL", "FEASIBLE"}:
            return cp_result

    def compatible(skeleton: MacroBodySkeleton) -> bool:
        if used_vertices & skeleton.body_vertices:
            return False
        if cfg.enforce_funnel_vertex_capacity and used_funnels & skeleton.funnel_vertices:
            return False
        if cfg.enforce_body_grid_edge_capacity and used_grid_edges & skeleton.body_grid_edges:
            return False
        if lane_usage[skeleton.body_channel_lane_id] >= cfg.lane_capacity_hint:
            return False
        return True

    def choose(edge_index: int) -> bool:
        nonlocal branch_count, best_selected
        if len(selected) > len(best_selected):
            best_selected = dict(selected)
        if edge_index >= len(ordered_edges):
            return True
        if branch_count >= cfg.branch_limit:
            return False
        edge = ordered_edges[edge_index]
        for skeleton in sorted(
            skeletons_by_edge.get(edge, []),
            key=lambda item: (
                0 if (cfg.preserve_actual_derived_skeletons_in_selection or cfg.enable_skeleton_constrained_routing) and item.skeleton_source == "actual_derived" else 1,
                assignment_pressure.get(item.skeleton_id, 0),
                item.estimated_pressure_score,
                item.estimated_length,
                item.skeleton_id,
            ),
        ):
            branch_count += 1
            if not compatible(skeleton):
                continue
            selected[edge] = skeleton
            used_vertices.update(skeleton.body_vertices)
            used_funnels.update(skeleton.funnel_vertices)
            used_grid_edges.update(skeleton.body_grid_edges)
            lane_usage[skeleton.body_channel_lane_id] += 1
            if choose(edge_index + 1):
                return True
            lane_usage[skeleton.body_channel_lane_id] -= 1
            used_grid_edges.difference_update(skeleton.body_grid_edges)
            used_funnels.difference_update(skeleton.funnel_vertices)
            used_vertices.difference_update(skeleton.body_vertices)
            selected.pop(edge, None)
        return False

    feasible = choose(0)
    if not feasible and cfg.use_cpsat_fallback:
        cp_result = _assign_body_skeletons_cp_sat(normalized_edges, skeletons_by_edge, cfg)
        if cp_result is not None and cp_result.get("macro_status") in {"OPTIMAL", "FEASIBLE"}:
            return cp_result
    diagnostics = _macro_infeasibility_diagnostics(normalized_edges, skeletons_by_edge, cfg, best_selected)
    selected_items = [selected[edge] for edge in normalized_edges if edge in selected]
    objective = sum(item.estimated_pressure_score for item in selected_items)
    status = "OPTIMAL" if feasible else "INFEASIBLE"
    return {
        "macro_status": status,
        "selected_skeletons": [item.to_json() for item in selected_items],
        "selected_skeleton_by_edge": {edge_key(item.edge): item.to_json() for item in selected_items},
        "selected_body_vertex_count": len(set().union(*(item.body_vertices for item in selected_items))) if selected_items else 0,
        "body_vertex_conflict_count": 0 if feasible else int(diagnostics.get("body_vertex_conflict_count", 0)),
        "funnel_conflict_count": 0 if feasible else int(diagnostics.get("funnel_conflict_count", 0)),
        "overloaded_vertices": diagnostics.get("top_blocking_body_vertices", []),
        "macro_objective_score": int(objective),
        "macro_max_assignable_edge_count": len(selected_items) if feasible else int(diagnostics.get("macro_max_assignable_edge_count", len(selected_items))),
        "unassigned_edges": [] if feasible else diagnostics.get("unassigned_edges", []),
        "top_blocking_body_vertices": diagnostics.get("top_blocking_body_vertices", []),
        "top_blocking_funnel_vertices": diagnostics.get("top_blocking_funnel_vertices", []),
        "edge_pairs_with_high_skeleton_conflict_ratio": diagnostics.get("edge_pairs_with_high_skeleton_conflict_ratio", []),
        "skeleton_count_by_edge": {edge_key(edge): len(skeletons_by_edge.get(edge, [])) for edge in normalized_edges},
        "edges_with_low_skeleton_diversity": [
            edge_key(edge) for edge in normalized_edges if len(skeletons_by_edge.get(edge, [])) < 3
        ],
        "branch_count": branch_count,
    }


def enumerate_alternative_body_skeleton_assignments(
    layer_edges: Sequence[Edge],
    skeletons_by_edge: Mapping[Edge, Sequence[MacroBodySkeleton]],
    config: BodySkeletonAssignmentConfig | None = None,
    *,
    max_alternative_macro_assignments: int | None = None,
) -> list[dict[str, Any]]:
    """Backward-compatible list-only view of the top-K enumeration result."""
    return enumerate_top_k_body_skeleton_assignments(
        layer_edges,
        skeletons_by_edge,
        config,
        max_assignments=max_alternative_macro_assignments,
    )["assignments"]


def enumerate_top_k_body_skeleton_assignments(
    layer_edges: Sequence[Edge],
    skeletons_by_edge: Mapping[Edge, Sequence[MacroBodySkeleton]],
    config: BodySkeletonAssignmentConfig | None = None,
    *,
    max_assignments: int | None = None,
) -> dict[str, Any]:
    """Enumerate distinct feasible macro assignments with explicit pool/failure status."""
    edges = [normalize_edge(edge) for edge in layer_edges]
    cfg = config or BodySkeletonAssignmentConfig()
    limit = max(1, int(max_assignments or cfg.max_alternative_macro_assignments or 1))
    pool_counts = {edge_key(edge): len(skeletons_by_edge.get(edge, [])) for edge in edges}
    base = {
        "alternative_assignment_generation_attempted": True,
        "skeleton_pool_edge_count": len(pool_counts),
        "skeleton_pool_total_count": sum(pool_counts.values()),
        "edges_with_single_skeleton_only": [key for key, count in pool_counts.items() if count == 1],
        "edges_with_multiple_skeletons": [key for key, count in pool_counts.items() if count > 1],
        "top_k_requested": limit,
        "top_k_generated": 0,
        "assignments": [],
    }
    try:
        from ortools.sat.python import cp_model
    except Exception:
        return {**base, "status": "TOP_K_SOLVER_INFEASIBLE", "alternative_assignment_failure_reason": "TOP_K_SOLVER_INFEASIBLE"}
    if any(not skeletons_by_edge.get(edge) for edge in edges):
        return {**base, "status": "SKELETON_POOL_INCOMPLETE", "alternative_assignment_failure_reason": "SKELETON_POOL_INCOMPLETE"}
    model = cp_model.CpModel()
    variables: dict[tuple[Edge, int], Any] = {}
    for edge in edges:
        edge_vars = []
        for index, _skeleton in enumerate(skeletons_by_edge[edge]):
            variable = model.NewBoolVar(f"s_{edge[0]}_{edge[1]}_{index}")
            variables[(edge, index)] = variable
            edge_vars.append(variable)
        model.Add(sum(edge_vars) == 1)

    def add_capacity(resource_getter: Any, capacity: int = 1) -> None:
        resources: dict[Any, list[Any]] = {}
        for edge in edges:
            for index, skeleton in enumerate(skeletons_by_edge[edge]):
                for resource in resource_getter(skeleton):
                    resources.setdefault(resource, []).append(variables[(edge, index)])
        for resource_vars in resources.values():
            if len(resource_vars) > capacity:
                model.Add(sum(resource_vars) <= capacity)

    add_capacity(lambda skeleton: skeleton.body_vertices)
    if cfg.enforce_funnel_vertex_capacity:
        add_capacity(lambda skeleton: skeleton.funnel_vertices)
    if cfg.enforce_body_grid_edge_capacity:
        add_capacity(lambda skeleton: skeleton.body_grid_edges)
    if cfg.lane_capacity_hint > 0:
        add_capacity(lambda skeleton: (f"lane:{skeleton.body_channel_lane_id}",), cfg.lane_capacity_hint)

    objective = sum(
        variables[(edge, index)] * int(skeleton.estimated_pressure_score + skeleton.estimated_length)
        for edge in edges
        for index, skeleton in enumerate(skeletons_by_edge[edge])
    )
    model.Minimize(objective)
    assignments: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    terminal_status = "EXHAUSTED_ALL_ASSIGNMENTS"
    for assignment_index in range(limit):
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = float(cfg.cpsat_time_limit_seconds)
        solver.parameters.num_search_workers = 8
        status_code = solver.Solve(model)
        if status_code not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            terminal_status = "TOP_K_SOLVER_TIMEOUT" if solver.StatusName(status_code) == "UNKNOWN" else "EXHAUSTED_ALL_ASSIGNMENTS" if assignments else "TOP_K_SOLVER_INFEASIBLE"
            break
        selected_items = [
            skeleton
            for edge in edges
            for index, skeleton in enumerate(skeletons_by_edge[edge])
            if solver.BooleanValue(variables[(edge, index)])
        ]
        selected_by_edge = {edge_key(item.edge): item.to_json() for item in selected_items}
        assignment_hash = _selected_skeleton_map_hash(selected_by_edge)
        if assignment_hash in seen_hashes:
            return {
                **base,
                "status": "NO_GOOD_CUT_INVALID",
                "alternative_assignment_failure_reason": "NO_GOOD_CUT_INVALID",
                "top_k_generated": len(assignments),
                "assignments": assignments,
            }
        seen_hashes.add(assignment_hash)
        assignments.append(
            {
                "assignment_id": f"macro_assignment_{assignment_index}",
                "macro_status": "OPTIMAL" if status_code == cp_model.OPTIMAL else "FEASIBLE",
                "selected_skeletons": [item.to_json() for item in selected_items],
                "selected_skeleton_by_edge": selected_by_edge,
                "selected_skeleton_ids_by_edge": {
                    edge_key(item.edge): item.skeleton_id for item in selected_items
                },
                "selected_skeleton_map_hash": assignment_hash,
                "macro_objective_score": sum(item.estimated_pressure_score for item in selected_items),
                "body_vertex_count": len(set().union(*(item.body_vertices for item in selected_items))),
                "funnel_vertex_count": len(set().union(*(item.funnel_vertices for item in selected_items))),
                "skeleton_family_histogram": dict(Counter(item.skeleton_family for item in selected_items)),
                "actual_derived_template_histogram": dict(
                    Counter(item.skeleton_template_id for item in selected_items if item.skeleton_template_id)
                ),
            }
        )
        selected_vars = [
            variables[(edge, index)]
            for edge in edges
            for index, _skeleton in enumerate(skeletons_by_edge[edge])
            if solver.BooleanValue(variables[(edge, index)])
        ]
        model.Add(sum(selected_vars) <= len(edges) - 1)
    if len(assignments) >= limit:
        terminal_status = "OPTIMAL" if all(item["macro_status"] == "OPTIMAL" for item in assignments) else "FEASIBLE"
    return {
        **base,
        "status": terminal_status,
        "alternative_assignment_failure_reason": "" if assignments else terminal_status,
        "top_k_generated": len(assignments),
        "assignments": assignments,
    }


def _macro_infeasibility_diagnostics(
    layer_edges: Sequence[Edge],
    skeletons_by_edge: Mapping[Edge, Sequence[MacroBodySkeleton]],
    cfg: BodySkeletonAssignmentConfig,
    partial_selection: Mapping[Edge, MacroBodySkeleton],
) -> dict[str, Any]:
    vertex_counts: Counter[Coordinate] = Counter()
    funnel_counts: Counter[Coordinate] = Counter()
    for skeletons in skeletons_by_edge.values():
        for skeleton in skeletons:
            vertex_counts.update(skeleton.body_vertices)
            funnel_counts.update(skeleton.funnel_vertices)
    conflict_pairs = []
    for left, right in combinations(layer_edges, 2):
        left_skeletons = list(skeletons_by_edge.get(left, []))
        right_skeletons = list(skeletons_by_edge.get(right, []))
        total = len(left_skeletons) * len(right_skeletons)
        if not total:
            continue
        conflicts = sum(
            1 for a in left_skeletons for b in right_skeletons if (a.body_vertices & b.body_vertices) or (a.funnel_vertices & b.funnel_vertices)
        )
        ratio = conflicts / total
        if ratio >= 0.75:
            conflict_pairs.append({"edge_a": list(left), "edge_b": list(right), "conflict_ratio": ratio})
    assigned = set(partial_selection)
    return {
        "macro_max_assignable_edge_count": len(assigned),
        "unassigned_edges": [list(edge) for edge in layer_edges if edge not in assigned],
        "top_blocking_body_vertices": [
            {"body_vertex": list(vertex), "candidate_skeleton_usage": count}
            for vertex, count in vertex_counts.most_common(20)
            if count > 1
        ],
        "top_blocking_funnel_vertices": [
            {"funnel_vertex": list(vertex), "candidate_skeleton_usage": count}
            for vertex, count in funnel_counts.most_common(20)
            if count > 1
        ],
        "edge_pairs_with_high_skeleton_conflict_ratio": conflict_pairs[:20],
        "body_vertex_conflict_count": sum(1 for count in vertex_counts.values() if count > 1),
        "funnel_conflict_count": sum(1 for count in funnel_counts.values() if count > 1),
    }


def _assignment_candidate_pressure(
    layer_edges: Sequence[Edge],
    skeletons_by_edge: Mapping[Edge, Sequence[MacroBodySkeleton]],
    cfg: BodySkeletonAssignmentConfig,
) -> dict[str, int]:
    body_counts: Counter[Coordinate] = Counter()
    funnel_counts: Counter[Coordinate] = Counter()
    grid_edge_counts: Counter[GridEdge] = Counter()
    for edge in layer_edges:
        for skeleton in skeletons_by_edge.get(edge, []):
            body_counts.update(skeleton.body_vertices)
            if cfg.enforce_funnel_vertex_capacity:
                funnel_counts.update(skeleton.funnel_vertices)
            if cfg.enforce_body_grid_edge_capacity:
                grid_edge_counts.update(skeleton.body_grid_edges)
    pressure: dict[str, int] = {}
    for edge in layer_edges:
        for skeleton in skeletons_by_edge.get(edge, []):
            pressure[skeleton.skeleton_id] = (
                sum(max(0, body_counts[vertex] - 1) for vertex in skeleton.body_vertices)
                + sum(max(0, funnel_counts[vertex] - 1) for vertex in skeleton.funnel_vertices)
                + sum(max(0, grid_edge_counts[grid_edge] - 1) for grid_edge in skeleton.body_grid_edges)
            )
    return pressure


def _assign_body_skeletons_cp_sat(
    layer_edges: Sequence[Edge],
    skeletons_by_edge: Mapping[Edge, Sequence[MacroBodySkeleton]],
    cfg: BodySkeletonAssignmentConfig,
) -> dict[str, Any] | None:
    try:
        from ortools.sat.python import cp_model
    except Exception:
        return None
    model = cp_model.CpModel()
    variables: dict[tuple[Edge, int], Any] = {}
    for edge in layer_edges:
        options = list(skeletons_by_edge.get(edge, []))
        if not options:
            return None
        edge_vars = []
        for index, _skeleton in enumerate(options):
            var = model.NewBoolVar(f"s_{edge[0]}_{edge[1]}_{index}")
            variables[(edge, index)] = var
            edge_vars.append(var)
        model.Add(sum(edge_vars) == 1)

    def add_capacity(resource_getter: Any, capacity: int = 1) -> None:
        usage: dict[Any, list[Any]] = {}
        for edge in layer_edges:
            for index, skeleton in enumerate(skeletons_by_edge.get(edge, [])):
                for resource in resource_getter(skeleton):
                    usage.setdefault(resource, []).append(variables[(edge, index)])
        for vars_for_resource in usage.values():
            if len(vars_for_resource) > capacity:
                model.Add(sum(vars_for_resource) <= capacity)

    add_capacity(lambda skeleton: skeleton.body_vertices)
    if cfg.enforce_funnel_vertex_capacity:
        add_capacity(lambda skeleton: skeleton.funnel_vertices)
    if cfg.enforce_body_grid_edge_capacity:
        add_capacity(lambda skeleton: skeleton.body_grid_edges)
    if cfg.lane_capacity_hint > 0:
        lane_usage: dict[str, list[Any]] = {}
        for edge in layer_edges:
            for index, skeleton in enumerate(skeletons_by_edge.get(edge, [])):
                lane_usage.setdefault(skeleton.body_channel_lane_id, []).append(variables[(edge, index)])
        for vars_for_lane in lane_usage.values():
            if len(vars_for_lane) > cfg.lane_capacity_hint:
                model.Add(sum(vars_for_lane) <= cfg.lane_capacity_hint)

    model.Minimize(
        sum(
            variables[(edge, index)] * int(skeleton.estimated_pressure_score + skeleton.estimated_length)
            for edge in layer_edges
            for index, skeleton in enumerate(skeletons_by_edge.get(edge, []))
        )
    )
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(cfg.cpsat_time_limit_seconds)
    solver.parameters.num_search_workers = 8
    status_code = solver.Solve(model)
    if status_code not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    selected_items: list[MacroBodySkeleton] = []
    for edge in layer_edges:
        for index, skeleton in enumerate(skeletons_by_edge.get(edge, [])):
            if solver.BooleanValue(variables[(edge, index)]):
                selected_items.append(skeleton)
                break
    objective = sum(item.estimated_pressure_score for item in selected_items)
    status = "OPTIMAL" if status_code == cp_model.OPTIMAL else "FEASIBLE"
    return {
        "macro_status": status,
        "selected_skeletons": [item.to_json() for item in selected_items],
        "selected_skeleton_by_edge": {edge_key(item.edge): item.to_json() for item in selected_items},
        "selected_body_vertex_count": len(set().union(*(item.body_vertices for item in selected_items))) if selected_items else 0,
        "body_vertex_conflict_count": 0,
        "funnel_conflict_count": 0,
        "overloaded_vertices": [],
        "macro_objective_score": int(objective),
        "macro_max_assignable_edge_count": len(selected_items),
        "unassigned_edges": [],
        "top_blocking_body_vertices": [],
        "top_blocking_funnel_vertices": [],
        "edge_pairs_with_high_skeleton_conflict_ratio": [],
        "skeleton_count_by_edge": {edge_key(edge): len(skeletons_by_edge.get(edge, [])) for edge in layer_edges},
        "edges_with_low_skeleton_diversity": [
            edge_key(edge) for edge in layer_edges if len(skeletons_by_edge.get(edge, [])) < 3
        ],
        "branch_count": 0,
        "assignment_solver": "CP_SAT_FALLBACK",
    }


def selected_skeleton_for_edge(assign_report: Mapping[str, Any], edge: Edge) -> dict[str, Any] | None:
    selected = assign_report.get("selected_skeleton_by_edge", {}) if isinstance(assign_report, Mapping) else {}
    value = selected.get(edge_key(edge))
    return dict(value) if isinstance(value, Mapping) else None


def macro_body_skeleton_from_json(record: Mapping[str, Any]) -> MacroBodySkeleton:
    """Rehydrate a selected macro record so re-enumeration includes the original assignment."""
    edge = normalize_edge(record.get("edge") or record.get("normalized_edge"))
    body_vertices = frozenset(_point(vertex) for vertex in record.get("body_vertices", []) or [])
    body_grid_edges = frozenset(_canonical_grid_edge(edge) for edge in record.get("body_grid_edges", []) or [])
    entry = _point(record.get("body_entry_vertex")) if record.get("body_entry_vertex") else min(body_vertices)
    exit_vertex = _point(record.get("body_exit_vertex")) if record.get("body_exit_vertex") else max(body_vertices)
    return MacroBodySkeleton(
        skeleton_id=str(record.get("skeleton_id", "")),
        edge=edge,
        skeleton_family=str(record.get("skeleton_family", "SELECTED_MACRO_SKELETON")),
        body_entry_vertex=entry,
        body_exit_vertex=exit_vertex,
        body_vertices=body_vertices,
        body_grid_edges=body_grid_edges,
        funnel_vertices=frozenset(_point(vertex) for vertex in record.get("funnel_vertices", []) or []),
        body_entry_corridor_id=str(record.get("body_entry_corridor_id", "selected_macro")),
        body_channel_lane_id=str(record.get("body_channel_lane_id", "selected_macro")),
        outer_lane_used=bool(record.get("outer_lane_used", False)),
        estimated_length=int(record.get("estimated_length", len(body_grid_edges)) or len(body_grid_edges)),
        estimated_bend_count=int(record.get("estimated_bend_count", 0) or 0),
        estimated_pressure_score=int(record.get("estimated_pressure_score", len(body_vertices)) or len(body_vertices)),
        compatible_route_family_hints=tuple(record.get("compatible_route_family_hints", ()) or ()),
        skeleton_template_id=str(record.get("skeleton_template_id", "")),
        demand_class=str(record.get("demand_class", "")),
        ordered_body_waypoints=tuple(_point(vertex) for vertex in record.get("ordered_body_waypoints", []) or []),
        ordered_body_segments=tuple(_canonical_grid_edge(segment) for segment in record.get("ordered_body_segments", []) or []),
        skeleton_polyline_points=tuple(_point(vertex) for vertex in record.get("skeleton_polyline_points", []) or []),
        skeleton_direction_sequence=tuple(record.get("skeleton_direction_sequence", []) or ()),
        skeleton_source=str(record.get("skeleton_source", "selected_macro")),
    )


def include_selected_macro_skeletons_in_pool(
    skeletons_by_edge: Mapping[Edge, Sequence[MacroBodySkeleton]],
    selected_skeletons: Sequence[Mapping[str, Any]],
) -> dict[Edge, list[MacroBodySkeleton]]:
    merged = {normalize_edge(edge): list(skeletons) for edge, skeletons in skeletons_by_edge.items()}
    for record in selected_skeletons:
        if not record.get("edge"):
            continue
        skeleton = macro_body_skeleton_from_json(record)
        edge = skeleton.edge
        existing = {item.skeleton_id for item in merged.get(edge, [])}
        if skeleton.skeleton_id not in existing:
            merged.setdefault(edge, []).insert(0, skeleton)
    return merged


def _selected_skeleton_map_hash(selected_by_edge: Mapping[str, Mapping[str, Any]]) -> str:
    payload = [
        {
            "edge": key,
            "skeleton_id": str(value.get("skeleton_id", "")),
        }
        for key, value in sorted(selected_by_edge.items())
    ]
    return sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


_D4_TRANSFORMS = {
    "identity": lambda p: (p[0], p[1]),
    "rotate_90": lambda p: (-p[1], p[0]),
    "rotate_180": lambda p: (-p[0], -p[1]),
    "rotate_270": lambda p: (p[1], -p[0]),
    "reflect_x": lambda p: (p[0], -p[1]),
    "reflect_y": lambda p: (-p[0], p[1]),
    "reflect_diag": lambda p: (p[1], p[0]),
    "reflect_anti_diag": lambda p: (-p[1], -p[0]),
}


def _templates_for_config(
    actual_derived_templates: Sequence[Mapping[str, Any]] | None,
    config: BodySkeletonAssignmentConfig | Any | None,
) -> list[Mapping[str, Any]]:
    if actual_derived_templates is not None:
        return list(actual_derived_templates)
    if config is None or not getattr(config, "enable_actual_derived_skeleton_palette", False):
        return []
    return load_actual_derived_skeleton_templates(getattr(config, "actual_derived_template_file", ""))


def _dedupe_skeletons(skeletons: Sequence[MacroBodySkeleton]) -> list[MacroBodySkeleton]:
    deduped: list[MacroBodySkeleton] = []
    seen: set[tuple[Any, ...]] = set()
    for skeleton in skeletons:
        key = (
            skeleton.edge,
            tuple(sorted(skeleton.body_vertices)),
            tuple(sorted(skeleton.body_grid_edges)),
            skeleton.skeleton_template_id,
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(skeleton)
    return deduped


def _body_bounds(coords: Sequence[Coordinate], margin: int) -> tuple[int, int, int, int]:
    xs = [int(point[0]) for point in coords]
    ys = [int(point[1]) for point in coords]
    return min(xs) - margin, min(ys) - margin, max(xs) + margin, max(ys) + margin


def _inside_bounds(vertex: Coordinate, bounds: tuple[int, int, int, int]) -> bool:
    return bounds[0] <= vertex[0] <= bounds[2] and bounds[1] <= vertex[1] <= bounds[3]


def _add(origin: Coordinate, relative: Coordinate) -> Coordinate:
    return (int(origin[0] + relative[0]), int(origin[1] + relative[1]))


def _point(point: Any) -> Coordinate:
    return (int(point[0]), int(point[1]))


def _canonical_grid_edge(edge: Sequence[Sequence[int]]) -> GridEdge:
    a, b = _point(edge[0]), _point(edge[1])
    return (a, b) if a <= b else (b, a)


def _actual_derived_skeleton_id(
    edge: Edge,
    template_id: str,
    transform_name: str,
    body_vertices: Iterable[Coordinate],
    body_grid_edges: Iterable[GridEdge],
) -> str:
    payload = json.dumps(
        {
            "edge": list(edge),
            "template_id": template_id,
            "transform": transform_name,
            "body_vertices": [list(vertex) for vertex in sorted(body_vertices)],
            "body_grid_edges": [[list(a), list(b)] for a, b in sorted(body_grid_edges)],
        },
        sort_keys=True,
    )
    return "actual_derived_" + sha1(payload.encode("utf-8")).hexdigest()[:12]


def _derived_lane_id(body_grid_edges: Iterable[GridEdge], body_vertices: Iterable[Coordinate]) -> str:
    horizontal = Counter()
    vertical = Counter()
    for a, b in body_grid_edges:
        if a[1] == b[1]:
            horizontal[int(a[1])] += abs(a[0] - b[0])
        elif a[0] == b[0]:
            vertical[int(a[0])] += abs(a[1] - b[1])
    if horizontal and (not vertical or max(horizontal.values()) >= max(vertical.values())):
        return f"actual_derived_Y_{horizontal.most_common(1)[0][0]}"
    if vertical:
        return f"actual_derived_X_{vertical.most_common(1)[0][0]}"
    points = sorted(body_vertices)
    return f"actual_derived_mixed_{points[0] if points else (0, 0)}"


def _ordered_points_from_grid_edges(
    grid_edges: Iterable[GridEdge],
    entry: Coordinate,
    exit_vertex: Coordinate,
) -> Tuple[Coordinate, ...]:
    adjacency: dict[Coordinate, list[Coordinate]] = {}
    for a, b in grid_edges:
        adjacency.setdefault(a, []).append(b)
        adjacency.setdefault(b, []).append(a)
    if not adjacency:
        return tuple()
    path = [entry]
    seen = {entry}
    current = entry
    while current != exit_vertex:
        choices = [point for point in sorted(adjacency.get(current, [])) if point not in seen]
        if not choices:
            break
        current = min(choices, key=lambda point: abs(point[0] - exit_vertex[0]) + abs(point[1] - exit_vertex[1]))
        path.append(current)
        seen.add(current)
    return tuple(path)


def _ordered_polyline_vertices(polyline: Sequence[Coordinate], track_step: int = 1) -> Tuple[Coordinate, ...]:
    ordered: list[Coordinate] = []
    for start, end in zip(polyline, polyline[1:]):
        segment = _segment_points(start, end, track_step)
        if ordered:
            segment = segment[1:]
        ordered.extend(segment)
    return tuple(ordered)


def _segment_points(start: Coordinate, end: Coordinate, track_step: int) -> list[Coordinate]:
    if start == end:
        return [start]
    length = abs(end[0] - start[0]) + abs(end[1] - start[1])
    if length % track_step != 0:
        raise ValueError("polyline segment length must be a multiple of track_step")
    steps = length // track_step
    if start[0] == end[0]:
        step = track_step if end[1] > start[1] else -track_step
        return [(start[0], start[1] + step * index) for index in range(steps + 1)]
    step = track_step if end[0] > start[0] else -track_step
    return [(start[0] + step * index, start[1]) for index in range(steps + 1)]


def _direction_sequence(points: Sequence[Coordinate]) -> Tuple[str, ...]:
    directions: list[str] = []
    for a, b in zip(points, points[1:]):
        if a == b:
            continue
        if a[0] == b[0]:
            direction = "N" if b[1] > a[1] else "S"
        elif a[1] == b[1]:
            direction = "E" if b[0] > a[0] else "W"
        else:
            direction = "?"
        if not directions or directions[-1] != direction:
            directions.append(direction)
    return tuple(directions)


def _demand_class(endpoint_delta: Coordinate) -> str:
    length = abs(endpoint_delta[0]) + abs(endpoint_delta[1])
    if endpoint_delta[1] == 0:
        topology = "same_row"
    elif endpoint_delta[0] == 0:
        topology = "same_col"
    else:
        topology = "diagonal_like"
    return f"length_{length}_{topology}"


def _hotspot_vertices(hotspots: Mapping[str, Any] | None) -> set[Coordinate]:
    result: set[Coordinate] = set()
    for key in ("body_vertices", "hotspot_vertices", "forbidden_hotspot_vertices"):
        for value in (hotspots or {}).get(key, []):
            if isinstance(value, (list, tuple)) and len(value) == 2:
                result.add((int(value[0]), int(value[1])))
    return result


def _coord(coords: Sequence[Coordinate], node: int) -> Coordinate:
    point = coords[int(node)]
    return (int(point[0]), int(point[1]))


def _terminal_local_distance(vertex: Coordinate, endpoints: set[Coordinate]) -> int:
    return min(abs(vertex[0] - endpoint[0]) + abs(vertex[1] - endpoint[1]) for endpoint in endpoints)


def _skeleton_id(edge: Edge, family: str, polyline: Sequence[Coordinate]) -> str:
    payload = f"{edge}:{family}:{tuple(polyline)}"
    return "skel_" + sha1(payload.encode("utf-8")).hexdigest()[:12]


def _skeleton_lane(polyline: Sequence[Coordinate]) -> tuple[str, int]:
    horizontal_lengths: Counter[int] = Counter()
    vertical_lengths: Counter[int] = Counter()
    for a, b in zip(polyline, polyline[1:]):
        if a[1] == b[1]:
            horizontal_lengths[int(a[1])] += abs(int(a[0]) - int(b[0]))
        elif a[0] == b[0]:
            vertical_lengths[int(a[0])] += abs(int(a[1]) - int(b[1]))
    if horizontal_lengths and (not vertical_lengths or max(horizontal_lengths.values()) >= max(vertical_lengths.values())):
        coord, _ = horizontal_lengths.most_common(1)[0]
        return "horizontal", int(coord)
    if vertical_lengths:
        coord, _ = vertical_lengths.most_common(1)[0]
        return "vertical", int(coord)
    return "mixed", 0


def _bend_count(polyline: Sequence[Coordinate]) -> int:
    count = 0
    for a, b, c in zip(polyline, polyline[1:], polyline[2:]):
        if (a[0] == b[0]) != (b[0] == c[0]):
            count += 1
    return count


def _simplify_polyline(polyline: Sequence[Coordinate]) -> Tuple[Coordinate, ...]:
    points = [tuple(map(int, point)) for point in polyline]
    if not points:
        return tuple()
    simplified: list[Coordinate] = []
    for point in points:
        if simplified and simplified[-1] == point:
            continue
        simplified.append(point)
    changed = True
    while changed and len(simplified) >= 3:
        changed = False
        compact: list[Coordinate] = [simplified[0]]
        for index in range(1, len(simplified) - 1):
            point = simplified[index]
            prev = compact[-1]
            nxt = simplified[index + 1]
            if (prev[0] == point[0] == nxt[0]) or (prev[1] == point[1] == nxt[1]):
                changed = True
                continue
            compact.append(point)
        compact.append(simplified[-1])
        simplified = compact
    return tuple(simplified)
