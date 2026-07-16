from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
from typing import Any, Mapping, Sequence

from .problem import GRID_COORDS
from .route_generation import RouteOption
from .terminal import TerminalBox

Coordinate = tuple[int, int]
Edge = tuple[int, int]

SIDES = ("N", "E", "S", "W")


def extract_body_entry_signature(option: RouteOption, terminal_node: int) -> dict[str, Any]:
    """Extract terminal-to-body transition signature for one endpoint."""
    node = int(terminal_node)
    existing = (
        getattr(option, "start_body_entry_signature", {})
        if option.start_port.node == node
        else getattr(option, "end_body_entry_signature", {})
        if option.end_port.node == node
        else {}
    )
    if existing:
        return dict(existing)
    if option.start_port.node == node:
        terminal_signature = dict(getattr(option, "start_terminal_escape_signature", {}) or {})
        port = option.start_port
    elif option.end_port.node == node:
        terminal_signature = dict(getattr(option, "end_terminal_escape_signature", {}) or {})
        port = option.end_port
    else:
        raise ValueError(f"node {node} is not an endpoint of route edge {option.edge}")

    body_entry = terminal_signature.get("body_entry_vertex") or _first_body_entry_vertex(option, port.coord)
    body_entry_tuple = tuple(body_entry) if body_entry else None
    funnel_vertices = _funnel_vertices(option, port.coord, body_entry_tuple)
    funnel_edges = _funnel_edges(option, funnel_vertices)
    direction = terminal_signature.get("body_entry_direction") or _direction(port.coord, body_entry_tuple)
    lane_id = _lane_id(port.coord, body_entry_tuple)
    depth = _depth(port.coord, body_entry_tuple)
    corridor_id = f"n{node}_{direction}_{lane_id}_{depth}"
    return {
        "terminal_node": node,
        "incident_edge": list(normalize_edge(option.edge)),
        "terminal_pattern_id": getattr(option, "terminal_pattern_id", ""),
        "body_entry_pattern_id": getattr(option, "body_entry_pattern_id", ""),
        "body_entry_vertex": list(body_entry_tuple) if body_entry_tuple else None,
        "body_entry_direction": direction,
        "body_entry_lane_id": lane_id,
        "body_entry_depth": depth,
        "body_entry_corridor_id": corridor_id,
        "terminal_to_body_funnel_vertices": [list(vertex) for vertex in funnel_vertices],
        "terminal_to_body_funnel_edges": [[list(edge[0]), list(edge[1])] for edge in funnel_edges],
        "near_terminal_region": _near_terminal_region(port.coord, body_entry_tuple),
        "route_family": option.route_family,
    }


def analyze_body_entry_compatibility(
    layer_edges: Sequence[Edge],
    route_options_by_edge: Mapping[Edge, Sequence[RouteOption]],
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox] | None = None,
    *,
    max_signatures_per_edge: int = 32,
) -> dict[str, Any]:
    del terminal_boxes
    normalized_edges = [normalize_edge(edge) for edge in layer_edges]
    incident = _incident_edges_by_node(normalized_edges)
    feasible_by_node: dict[int, bool] = {}
    deficient_nodes: list[int] = []
    conflicts_by_node: dict[int, list[dict[str, Any]]] = {}
    missing_lanes: dict[int, list[str]] = {}
    for node, edges in sorted(incident.items()):
        signatures_by_edge: dict[Edge, list[dict[str, Any]]] = {}
        for edge in edges:
            options = route_options_by_edge.get(edge) or route_options_by_edge.get((edge[1], edge[0])) or []
            signatures = []
            seen = set()
            for option in options:
                signature = extract_body_entry_signature(option, node)
                key = _signature_key(signature)
                if key in seen:
                    continue
                seen.add(key)
                signatures.append(signature)
                if len(signatures) >= max_signatures_per_edge:
                    break
            signatures_by_edge[edge] = signatures
        matched, selected = _max_compatible_selection(edges, signatures_by_edge)
        feasible = matched >= len(edges)
        feasible_by_node[node] = feasible
        if not feasible:
            deficient_nodes.append(node)
        conflicts_by_node[node] = _body_entry_conflicts(edges, signatures_by_edge)
        missing_lanes[node] = _recommended_missing_lanes(edges, selected)
    return {
        "local_body_entry_feasible_by_node": feasible_by_node,
        "deficient_body_entry_nodes": deficient_nodes,
        "top_body_entry_conflicts": [item for node in sorted(conflicts_by_node) for item in conflicts_by_node[node]][:50],
        "recommended_missing_body_entry_lanes": missing_lanes,
    }


def generate_body_entry_patterns(
    node: int,
    incident_edges: Sequence[Edge],
    coords: Sequence[Coordinate] = GRID_COORDS,
    *,
    max_patterns: int = 12,
) -> list[dict[str, Any]]:
    normalized_edges = [normalize_edge(edge) for edge in incident_edges if int(node) in normalize_edge(edge)]
    normalized_edges.sort(key=lambda edge: (_target_side(node, edge, coords), edge))
    pattern_specs = [
        ("BODY_ENTRY_PATTERN_CLOCKWISE_SPLIT", ("N", "E", "S", "W"), (2, 3, 4, 5)),
        ("BODY_ENTRY_PATTERN_COUNTERCLOCKWISE_SPLIT", ("N", "W", "S", "E"), (2, 3, 4, 5)),
        ("BODY_ENTRY_PATTERN_OPPOSITE_SIDE_SPLIT", ("N", "S", "E", "W"), (2, 4, 3, 5)),
        ("BODY_ENTRY_PATTERN_STAGGERED_DEPTH_SPLIT", ("N", "E", "S", "W"), (2, 4, 3, 5)),
        ("BODY_ENTRY_PATTERN_TARGET_QUADRANT_SPLIT", tuple(_target_side(node, edge, coords) for edge in normalized_edges) or SIDES, (3, 4, 5, 2)),
    ]
    patterns: list[dict[str, Any]] = []
    for index, (pattern_type, side_order, depths) in enumerate(pattern_specs):
        assignments: dict[str, dict[str, Any]] = {}
        for edge_index, edge in enumerate(normalized_edges):
            assignments[_edge_key(edge)] = {
                "edge": list(edge),
                "terminal_node": int(node),
                "body_entry_direction": side_order[edge_index % len(side_order)],
                "body_entry_lane_id": 1 + (edge_index % 3),
                "body_entry_depth": depths[edge_index % len(depths)],
                "body_entry_corridor_id": f"n{int(node)}_{pattern_type}_{edge_index}",
            }
        patterns.append(
            {
                "pattern_id": f"n{int(node)}_{pattern_type}_{index}",
                "pattern_type": pattern_type,
                "node": int(node),
                "assignments": assignments,
            }
        )
        if len(patterns) >= max_patterns:
            break
    return patterns


def normalize_edge(edge: Sequence[int]) -> Edge:
    left, right = int(edge[0]), int(edge[1])
    return (left, right) if left <= right else (right, left)


def _max_compatible_selection(edges: Sequence[Edge], signatures_by_edge: Mapping[Edge, Sequence[Mapping[str, Any]]]) -> tuple[int, dict[Edge, Mapping[str, Any]]]:
    edge_order = sorted(edges, key=lambda edge: len(signatures_by_edge.get(edge, [])))
    best: dict[Edge, Mapping[str, Any]] = {}

    def backtrack(index: int, selected: dict[Edge, Mapping[str, Any]]) -> None:
        nonlocal best
        if len(selected) + (len(edge_order) - index) <= len(best):
            return
        if index >= len(edge_order):
            if len(selected) > len(best):
                best = dict(selected)
            return
        edge = edge_order[index]
        backtrack(index + 1, selected)
        for signature in signatures_by_edge.get(edge, []):
            if all(_compatible(signature, existing) for existing in selected.values()):
                selected[edge] = signature
                backtrack(index + 1, selected)
                selected.pop(edge, None)

    backtrack(0, {})
    return len(best), best


def _compatible(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    return (
        left.get("body_entry_vertex") != right.get("body_entry_vertex")
        and left.get("body_entry_corridor_id") != right.get("body_entry_corridor_id")
        and _json_vertices(left.get("terminal_to_body_funnel_vertices", [])).isdisjoint(_json_vertices(right.get("terminal_to_body_funnel_vertices", [])))
    )


def _body_entry_conflicts(edges: Sequence[Edge], signatures_by_edge: Mapping[Edge, Sequence[Mapping[str, Any]]]) -> list[dict[str, Any]]:
    conflicts = []
    for left_edge, right_edge in combinations(sorted(edges), 2):
        for left in signatures_by_edge.get(left_edge, [])[:8]:
            for right in signatures_by_edge.get(right_edge, [])[:8]:
                if not _compatible(left, right):
                    conflicts.append(
                        {
                            "edges": [list(left_edge), list(right_edge)],
                            "body_entry_vertex": left.get("body_entry_vertex"),
                            "corridors": [left.get("body_entry_corridor_id"), right.get("body_entry_corridor_id")],
                            "conflict_type": _conflict_type(left, right),
                        }
                    )
                    if len(conflicts) >= 50:
                        return conflicts
    return conflicts


def _conflict_type(left: Mapping[str, Any], right: Mapping[str, Any]) -> str:
    if left.get("body_entry_vertex") == right.get("body_entry_vertex"):
        return "BODY_ENTRY_MERGE_HOTSPOT"
    if left.get("body_entry_corridor_id") == right.get("body_entry_corridor_id"):
        return "BODY_CHANNEL_HOTSPOT"
    return "TERMINAL_TO_BODY_FUNNEL_HOTSPOT"


def _recommended_missing_lanes(edges: Sequence[Edge], selected: Mapping[Edge, Mapping[str, Any]]) -> list[str]:
    if len(selected) >= len(edges):
        return []
    used = {str(signature.get("body_entry_direction")) for signature in selected.values()}
    return [f"{side}_lane_{lane}" for side in SIDES if side not in used for lane in (2, 3, 4)]


def _first_body_entry_vertex(option: RouteOption, endpoint: Coordinate) -> Coordinate | None:
    local = set(option.terminal_stub_vertices) | set(option.terminal_adjacent_vertices) | {endpoint}
    ordered = list(option.resource_polyline)
    if endpoint == option.end_port.coord:
        ordered = list(reversed(ordered))
    for point in ordered:
        normalized = (int(point[0]), int(point[1]))
        if normalized not in local:
            return normalized
    for point in ordered[1:]:
        normalized = (int(point[0]), int(point[1]))
        if normalized != endpoint:
            return normalized
    return None


def _funnel_vertices(option: RouteOption, endpoint: Coordinate, body_entry: Coordinate | None) -> list[Coordinate]:
    if body_entry is None:
        return []
    ordered = list(option.resource_polyline)
    if endpoint == option.end_port.coord:
        ordered = list(reversed(ordered))
    vertices = []
    for point in ordered:
        normalized = (int(point[0]), int(point[1]))
        vertices.append(normalized)
        if normalized == body_entry:
            break
    return sorted(set(vertices))


def _funnel_edges(option: RouteOption, funnel_vertices: Sequence[Coordinate]) -> list[tuple[Coordinate, Coordinate]]:
    funnel = set(funnel_vertices)
    return sorted(edge for edge in option.grid_edges if edge[0] in funnel and edge[1] in funnel)


def _incident_edges_by_node(edges: Sequence[Edge]) -> dict[int, list[Edge]]:
    incident: dict[int, list[Edge]] = defaultdict(list)
    for edge in edges:
        left, right = normalize_edge(edge)
        incident[left].append((left, right))
        incident[right].append((left, right))
    return incident


def _signature_key(signature: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        tuple(signature.get("body_entry_vertex") or []),
        signature.get("body_entry_corridor_id"),
        tuple(_json_vertices(signature.get("terminal_to_body_funnel_vertices", []))),
        signature.get("body_entry_pattern_id", ""),
    )


def _json_vertices(vertices: Sequence[Sequence[int]]) -> set[Coordinate]:
    return {(int(point[0]), int(point[1])) for point in vertices if point is not None}


def _direction(start: Coordinate, end: Coordinate | None) -> str:
    if end is None:
        return ""
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    if abs(dx) >= abs(dy):
        return "E" if dx > 0 else "W" if dx < 0 else ""
    return "N" if dy > 0 else "S" if dy < 0 else ""


def _lane_id(start: Coordinate, end: Coordinate | None) -> int:
    if end is None:
        return 0
    return abs(end[0] - start[0]) + abs(end[1] - start[1])


def _depth(start: Coordinate, end: Coordinate | None) -> int:
    return _lane_id(start, end)


def _near_terminal_region(start: Coordinate, end: Coordinate | None) -> str:
    if end is None:
        return "UNKNOWN"
    return "NEAR" if abs(end[0] - start[0]) + abs(end[1] - start[1]) <= 6 else "BODY"


def _target_side(node: int, edge: Edge, coords: Sequence[Coordinate]) -> str:
    left, right = edge
    other = right if left == int(node) else left
    node_coord = coords[int(node)]
    other_coord = coords[int(other)]
    dx = other_coord[0] - node_coord[0]
    dy = other_coord[1] - node_coord[1]
    if abs(dx) >= abs(dy):
        return "E" if dx >= 0 else "W"
    return "N" if dy >= 0 else "S"


def _edge_key(edge: Edge) -> str:
    return f"({edge[0]},{edge[1]})"
