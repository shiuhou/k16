from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .geometry import polyline_to_grid_edges, polyline_to_grid_vertices, route_to_resources
from .problem import GRID_COORDS, RouterConfig
from .resources import build_resource_map, normalize_routes
from .terminal import TerminalBox, segment_intersects_terminal_box, terminal_boxes_forbidden_regions

Coordinate = Tuple[int, int]
Edge = Tuple[int, int]
GridEdge = Tuple[Coordinate, Coordinate]
RouteRecord = Tuple[Edge, Tuple[Coordinate, ...]]


def verify_layer_solution(solution: Dict[str, Any], config: Optional[RouterConfig] = None) -> bool:
    """Check whether a layer solution satisfies the minimum structural requirements."""
    cfg = config or RouterConfig()
    if not solution:
        return False
    if len(solution.get("edges", [])) > cfg.edges_per_layer:
        return False
    return True


def routes_conflict(route_a: Sequence[Coordinate], route_b: Sequence[Coordinate], allowed_shared_points: Optional[Set[Coordinate]] = None) -> bool:
    """Detect whether two Manhattan routes overlap, cross, or share a non-allowed point."""
    allowed = allowed_shared_points or set()
    resources_a = route_to_resources(route_a, track_step=1)
    resources_b = route_to_resources(route_b, track_step=1)

    grid_edges_a = resources_a["grid_edges"]
    grid_edges_b = resources_b["grid_edges"]
    if set(grid_edges_a) & set(grid_edges_b):
        return True

    vertices_a = resources_a["grid_vertices"]
    vertices_b = resources_b["grid_vertices"]
    shared_vertices = vertices_a & vertices_b
    if not shared_vertices:
        return False

    for point in shared_vertices:
        if point in allowed:
            continue
        if point in {route_a[0], route_a[-1]} and point in {route_b[0], route_b[-1]}:
            continue
        return True

    return False


def _edge_to_json(edge: Edge) -> List[int]:
    return [edge[0], edge[1]]


def _point_to_json(point: Coordinate) -> List[int]:
    return [point[0], point[1]]


def _grid_edge_to_json(grid_edge: GridEdge) -> List[List[int]]:
    return [_point_to_json(grid_edge[0]), _point_to_json(grid_edge[1])]


def validate_route_endpoints(
    edge: Edge,
    polyline: Sequence[Coordinate],
    coords: Sequence[Coordinate],
) -> Dict[str, Any]:
    """Validate that a route starts and ends at the two endpoints of its edge."""
    normalized_edge = (int(edge[0]), int(edge[1]))
    normalized_polyline = tuple((int(point[0]), int(point[1])) for point in polyline)
    expected_endpoints = [
        _point_to_json((int(coords[normalized_edge[0]][0]), int(coords[normalized_edge[0]][1]))),
        _point_to_json((int(coords[normalized_edge[1]][0]), int(coords[normalized_edge[1]][1]))),
    ]
    actual_start = normalized_polyline[0]
    actual_end = normalized_polyline[-1]
    actual_endpoints = [_point_to_json(actual_start), _point_to_json(actual_end)]

    expected_points = {
        (expected_endpoints[0][0], expected_endpoints[0][1]),
        (expected_endpoints[1][0], expected_endpoints[1][1]),
    }
    actual_points = {actual_start, actual_end}
    if (
        normalized_edge[0] != normalized_edge[1]
        and actual_start != actual_end
        and actual_points == expected_points
    ):
        return {"valid": True}

    return {
        "valid": False,
        "type": "route_endpoint_mismatch",
        "edge": _edge_to_json(normalized_edge),
        "expected_endpoints": expected_endpoints,
        "actual_endpoints": actual_endpoints,
    }


def _point_on_segment(point: Coordinate, start: Coordinate, end: Coordinate) -> bool:
    if start[0] == end[0]:
        return (
            point[0] == start[0]
            and min(start[1], end[1]) <= point[1] <= max(start[1], end[1])
        )

    return (
        point[1] == start[1]
        and min(start[0], end[0]) <= point[0] <= max(start[0], end[0])
    )


def _is_allowed_route_endpoint_occurrence(
    point: Coordinate,
    polyline: Tuple[Coordinate, ...],
    segment_index: int,
    segment_start: Coordinate,
    segment_end: Coordinate,
) -> bool:
    if point == polyline[0] and segment_index == 0 and point == segment_start:
        return True

    last_segment_index = len(polyline) - 2
    if point == polyline[-1] and segment_index == last_segment_index and point == segment_end:
        return True

    return False


def _terminal_legality_violations(
    route_index: int,
    edge: Edge,
    route: Sequence[Coordinate],
    coords: Sequence[Coordinate],
) -> List[Dict[str, Any]]:
    polyline = tuple((int(point[0]), int(point[1])) for point in route)
    edge_nodes = {int(edge[0]), int(edge[1])}
    violations: List[Dict[str, Any]] = []

    for node, coord in enumerate(coords):
        fixed_point = (int(coord[0]), int(coord[1]))
        is_route_endpoint_node = node in edge_nodes

        for segment_index, (segment_start, segment_end) in enumerate(zip(polyline, polyline[1:])):
            if segment_start == segment_end:
                continue
            if not _point_on_segment(fixed_point, segment_start, segment_end):
                continue
            if is_route_endpoint_node and _is_allowed_route_endpoint_occurrence(
                fixed_point,
                polyline,
                segment_index,
                segment_start,
                segment_end,
            ):
                continue

            violations.append(
                {
                    "type": "illegal_self_endpoint_reentry"
                    if is_route_endpoint_node
                    else "illegal_terminal_pass_through",
                    "route_index": route_index,
                    "edge": _edge_to_json((int(edge[0]), int(edge[1]))),
                    "illegal_node": node,
                    "illegal_coord": _point_to_json(fixed_point),
                    "segment_where_it_occurs": [
                        _point_to_json(segment_start),
                        _point_to_json(segment_end),
                    ],
                }
            )
            break

    return violations


def route_passes_through_illegal_terminal(
    route: Sequence[Coordinate],
    edge: Edge,
    coords: Sequence[Coordinate],
) -> List[int]:
    """Return fixed node indices illegally touched by this route."""
    return [
        violation["illegal_node"]
        for violation in _terminal_legality_violations(0, edge, route, coords)
    ]


def route_intersects_forbidden_terminal_box(
    route: Sequence[Coordinate],
    edge: Edge,
    terminal_boxes: Dict[int, TerminalBox] | Sequence[TerminalBox],
) -> bool:
    """Return true if a route touches a non-endpoint terminal box."""
    allowed_nodes = {int(edge[0]), int(edge[1])}
    forbidden_boxes = terminal_boxes_forbidden_regions(terminal_boxes, allowed_nodes=allowed_nodes)
    for segment in zip(route, route[1:]):
        if segment[0] == segment[1]:
            continue
        for box in forbidden_boxes:
            if segment_intersects_terminal_box(segment, box):
                return True
    return False


def detect_route_terminal_violations(
    routes: Any,
    coords: Sequence[Coordinate] = GRID_COORDS,
) -> List[Dict[str, Any]]:
    """Return route-specific fixed terminal legality violations."""
    violations: List[Dict[str, Any]] = []
    for route_index, (edge, polyline) in enumerate(normalize_routes(routes)):
        violations.extend(_terminal_legality_violations(route_index, edge, polyline, coords))
    return violations


def detect_route_endpoint_mismatches(
    routes: Any,
    coords: Sequence[Coordinate] = GRID_COORDS,
) -> List[Dict[str, Any]]:
    """Return routes whose polyline endpoints do not match the route edge."""
    mismatches: List[Dict[str, Any]] = []
    for route_index, (edge, polyline) in enumerate(normalize_routes(routes)):
        validation = validate_route_endpoints(edge, polyline, coords)
        if validation["valid"]:
            continue

        mismatches.append(
            {
                **validation,
                "route_index": route_index,
            }
        )
    return mismatches


def detect_edge_overlap(routes: Any, track_step: int = 1) -> List[Dict[str, Any]]:
    """Return pairwise grid-edge overlap conflicts for route records."""
    normalized_routes = normalize_routes(routes)
    resources = [
        polyline_to_grid_edges(polyline, track_step=track_step)
        for _edge, polyline in normalized_routes
    ]

    conflicts: List[Dict[str, Any]] = []
    for left_index, (left_edge, _left_polyline) in enumerate(normalized_routes):
        for right_index in range(left_index + 1, len(normalized_routes)):
            right_edge, _right_polyline = normalized_routes[right_index]
            shared_grid_edges = sorted(resources[left_index] & resources[right_index])
            if not shared_grid_edges:
                continue

            conflicts.append(
                {
                    "type": "edge_overlap",
                    "route_indices": [left_index, right_index],
                    "edges": [_edge_to_json(left_edge), _edge_to_json(right_edge)],
                    "shared_grid_edges": [_grid_edge_to_json(edge) for edge in shared_grid_edges],
                }
            )
    return conflicts


def _is_allowed_shared_route_endpoint(
    point: Coordinate,
    left_edge: Edge,
    left_polyline: Tuple[Coordinate, ...],
    right_edge: Edge,
    right_polyline: Tuple[Coordinate, ...],
    coords: Sequence[Coordinate],
) -> bool:
    if point not in {left_polyline[0], left_polyline[-1]}:
        return False
    if point not in {right_polyline[0], right_polyline[-1]}:
        return False

    common_nodes = set(left_edge) & set(right_edge)
    return any(
        node < len(coords) and (int(coords[node][0]), int(coords[node][1])) == point
        for node in common_nodes
    )


def detect_vertex_conflict(
    routes: Any,
    track_step: int = 1,
    coords: Sequence[Coordinate] = GRID_COORDS,
) -> List[Dict[str, Any]]:
    """Return pairwise vertex conflicts, excluding pairs already sharing a grid edge."""
    normalized_routes = normalize_routes(routes)
    vertex_resources = [
        polyline_to_grid_vertices(polyline, track_step=track_step)
        for _edge, polyline in normalized_routes
    ]
    edge_resources = [
        polyline_to_grid_edges(polyline, track_step=track_step)
        for _edge, polyline in normalized_routes
    ]

    conflicts: List[Dict[str, Any]] = []
    for left_index, (left_edge, left_polyline) in enumerate(normalized_routes):
        for right_index in range(left_index + 1, len(normalized_routes)):
            if edge_resources[left_index] & edge_resources[right_index]:
                continue

            right_edge, right_polyline = normalized_routes[right_index]
            shared_vertices = [
                point
                for point in sorted(vertex_resources[left_index] & vertex_resources[right_index])
                if not _is_allowed_shared_route_endpoint(
                    point,
                    left_edge,
                    left_polyline,
                    right_edge,
                    right_polyline,
                    coords,
                )
            ]
            if not shared_vertices:
                continue

            conflicts.append(
                {
                    "type": "vertex_conflict",
                    "route_indices": [left_index, right_index],
                    "edges": [_edge_to_json(left_edge), _edge_to_json(right_edge)],
                    "shared_vertices": [_point_to_json(point) for point in shared_vertices],
                }
            )
    return conflicts


def generate_conflict_report(
    routes: Any,
    track_step: int = 1,
    coords: Sequence[Coordinate] = GRID_COORDS,
) -> Dict[str, Any]:
    """Build a JSON-friendly conflict report for MVP route records."""
    normalized_routes = normalize_routes(routes)
    edge_overlaps = detect_edge_overlap(normalized_routes, track_step=track_step)
    vertex_conflicts = detect_vertex_conflict(normalized_routes, track_step=track_step, coords=coords)
    terminal_violations = detect_route_terminal_violations(normalized_routes, coords=coords)
    route_endpoint_mismatch_routes = detect_route_endpoint_mismatches(normalized_routes, coords=coords)
    illegal_terminal_pass_through_routes = [
        violation
        for violation in terminal_violations
        if violation["type"] == "illegal_terminal_pass_through"
    ]
    illegal_self_endpoint_reentry_routes = [
        violation
        for violation in terminal_violations
        if violation["type"] == "illegal_self_endpoint_reentry"
    ]
    grid_edge_conflicts = [
        {**conflict, "type": "grid_edge_conflict"}
        for conflict in edge_overlaps
    ]
    conflicts = grid_edge_conflicts + vertex_conflicts
    atomic_grid_edge_overlap_count = sum(
        len(conflict["shared_grid_edges"])
        for conflict in grid_edge_conflicts
    )
    invalid_route_indices = {
        violation["route_index"]
        for violation in (
            illegal_terminal_pass_through_routes
            + illegal_self_endpoint_reentry_routes
            + route_endpoint_mismatch_routes
        )
    }
    has_illegal_routes = bool(terminal_violations)
    is_legal = (
        not bool(conflicts)
        and not has_illegal_routes
        and len(route_endpoint_mismatch_routes) == 0
    )
    resource_map = build_resource_map(normalized_routes, track_step=track_step)

    conflict_edges = sorted(
        {
            tuple(edge)
            for conflict in conflicts
            for edge in conflict["edges"]
        }
    )

    conflict_rate = len(conflicts) / len(normalized_routes) if normalized_routes else 0.0
    conflict_route_rate = len(conflict_edges) / len(normalized_routes) if normalized_routes else 0.0
    non_conflicting_route_ratio = (
        (len(normalized_routes) - len(conflict_edges)) / len(normalized_routes)
        if normalized_routes
        else 1.0
    )

    conflict_summary = {
        "total_conflicts": len(conflicts),
        "grid_edge_conflict_count": len(grid_edge_conflicts),
        "vertex_conflict_count": len(vertex_conflicts),
        "illegal_terminal_pass_through_count": len(illegal_terminal_pass_through_routes),
        "illegal_self_endpoint_reentry_count": len(illegal_self_endpoint_reentry_routes),
        "route_endpoint_mismatch_count": len(route_endpoint_mismatch_routes),
        "invalid_route_count": len(invalid_route_indices),
        "is_legal": is_legal,
        "atomic_grid_edge_overlap_count": atomic_grid_edge_overlap_count,
        "conflict_route_count": len(conflict_edges),
        "conflict_rate": conflict_rate,
        "conflict_route_rate": conflict_route_rate,
        "non_conflicting_route_ratio": non_conflicting_route_ratio,
        "top_congested_edges": resource_map.top_congested_edges(limit=5),
        "top_congested_vertices": resource_map.top_congested_vertices(limit=5),
    }

    return {
        "route_count": len(normalized_routes),
        "has_conflicts": bool(conflicts),
        "has_illegal_routes": has_illegal_routes,
        "is_legal": is_legal,
        "invalid_route_count": len(invalid_route_indices),
        "atomic_grid_edge_overlap_count": atomic_grid_edge_overlap_count,
        "illegal_terminal_pass_through_count": len(illegal_terminal_pass_through_routes),
        "illegal_terminal_pass_through_routes": illegal_terminal_pass_through_routes,
        "illegal_self_endpoint_reentry_count": len(illegal_self_endpoint_reentry_routes),
        "illegal_self_endpoint_reentry_routes": illegal_self_endpoint_reentry_routes,
        "route_endpoint_mismatch_count": len(route_endpoint_mismatch_routes),
        "route_endpoint_mismatch_routes": route_endpoint_mismatch_routes,
        "conflict_summary": conflict_summary,
        "summary": {
            "edge_overlap_count": len(grid_edge_conflicts),
            "grid_edge_conflict_count": len(grid_edge_conflicts),
            "vertex_conflict_count": len(vertex_conflicts),
            "illegal_terminal_pass_through_count": len(illegal_terminal_pass_through_routes),
            "illegal_self_endpoint_reentry_count": len(illegal_self_endpoint_reentry_routes),
            "route_endpoint_mismatch_count": len(route_endpoint_mismatch_routes),
            "invalid_route_count": len(invalid_route_indices),
            "is_legal": is_legal,
            "atomic_grid_edge_overlap_count": atomic_grid_edge_overlap_count,
            "conflict_route_count": len(conflict_edges),
            "total_conflicts": len(conflicts),
            "conflict_rate": conflict_rate,
            "conflict_route_rate": conflict_route_rate,
            "non_conflicting_route_ratio": non_conflicting_route_ratio,
        },
        "conflict_edges": [_edge_to_json(edge) for edge in conflict_edges],
        "conflicts": conflicts,
    }
