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
PATTERN_TYPES = (
    "TERMINAL_PATTERN_CLOCKWISE",
    "TERMINAL_PATTERN_COUNTERCLOCKWISE",
    "TERMINAL_PATTERN_OPPOSITE_SIDES",
    "TERMINAL_PATTERN_OUTWARD_BIASED",
    "TERMINAL_PATTERN_TARGET_QUADRANT",
    "TERMINAL_PATTERN_DEGREE4_SPLIT_NESW",
    "TERMINAL_PATTERN_DEGREE3_THREE_SIDE",
    "TERMINAL_PATTERN_DEGREE4_TWO_LANE",
)


def extract_terminal_escape_signature(option: RouteOption, terminal_node: int) -> dict[str, Any]:
    """Return the terminal-local resources used by an option at one endpoint."""
    node = int(terminal_node)
    edge = normalize_edge(option.edge)
    if option.start_port.node == node:
        port = option.start_port
        lane = option.start_escape_lane
        peer = option.end_port
    elif option.end_port.node == node:
        port = option.end_port
        lane = option.end_escape_lane
        peer = option.start_port
    else:
        raise ValueError(f"node {node} is not an endpoint of route edge {edge}")

    endpoint = (int(port.coord[0]), int(port.coord[1]))
    body_entry = _body_entry_vertex(option, endpoint)
    return {
        "terminal_node": node,
        "incident_edge": list(edge),
        "port_id": port.port_id,
        "port_side": port.side,
        "escape_lane_id": int(lane or 0),
        "escape_depth": int(option.terminal_escape_depth or 0),
        "dogleg_direction": _dogleg_direction(option.route_family),
        "terminal_stub_edges": _edges_to_json(option.terminal_stub_edges),
        "terminal_stub_vertices": _vertices_to_json(option.terminal_stub_vertices),
        "terminal_adjacent_edges": _edges_to_json(option.terminal_adjacent_edges),
        "terminal_adjacent_vertices": _vertices_to_json(option.terminal_adjacent_vertices),
        "body_entry_vertex": list(body_entry) if body_entry else None,
        "body_entry_direction": _direction(endpoint, body_entry) if body_entry else "",
        "terminal_pattern_id": getattr(option, "terminal_pattern_id", ""),
        "terminal_pattern_type": getattr(option, "terminal_pattern_type", ""),
        "route_family": option.route_family,
        "peer_port_side": peer.side,
    }


def analyze_terminal_stub_compatibility(
    layer_edges: Sequence[Edge],
    route_options_by_edge: Mapping[Edge, Sequence[RouteOption]],
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox] | None = None,
    *,
    max_signatures_per_edge: int = 32,
) -> dict[str, Any]:
    """Diagnose whether each terminal can assign mutually compatible local escapes."""
    del terminal_boxes
    normalized_edges = [normalize_edge(edge) for edge in layer_edges]
    incident = _incident_edges_by_node(normalized_edges)
    feasible_by_node: dict[int, bool] = {}
    max_matched_by_node: dict[int, int] = {}
    deficient_nodes: list[int] = []
    deficits: dict[int, dict[str, Any]] = {}
    conflicts_by_node: dict[int, list[dict[str, Any]]] = {}
    missing_lanes_by_node: dict[int, list[str]] = {}

    for node, edges in sorted(incident.items()):
        signatures_by_edge: dict[Edge, list[dict[str, Any]]] = {}
        for edge in edges:
            edge_options = route_options_by_edge.get(edge) or route_options_by_edge.get((edge[1], edge[0])) or []
            signatures = []
            seen = set()
            for option in edge_options:
                signature = extract_terminal_escape_signature(option, node)
                key = _signature_key(signature)
                if key in seen:
                    continue
                seen.add(key)
                signatures.append(signature)
                if len(signatures) >= max_signatures_per_edge:
                    break
            signatures_by_edge[edge] = signatures

        max_matched, selected = _max_compatible_selection(edges, signatures_by_edge)
        degree = len(edges)
        feasible = max_matched >= degree
        feasible_by_node[node] = feasible
        max_matched_by_node[node] = max_matched
        if not feasible:
            deficient_nodes.append(node)
            deficits[node] = {
                "node": node,
                "degree": degree,
                "max_matched_incident_edges": max_matched,
                "deficit": degree - max_matched,
                "incident_edges": [list(edge) for edge in edges],
            }
        conflicts_by_node[node] = _conflicting_signatures(edges, signatures_by_edge)
        missing_lanes_by_node[node] = _recommended_missing_lanes(edges, selected)

    return {
        "local_stub_feasible_by_node": feasible_by_node,
        "max_matched_incident_edges_by_node": max_matched_by_node,
        "deficient_nodes": deficient_nodes,
        "hall_like_deficits": deficits,
        "conflicting_escape_signatures": conflicts_by_node,
        "recommended_missing_lanes": missing_lanes_by_node,
    }


def generate_terminal_escape_patterns(
    node: int,
    incident_edges: Sequence[Edge],
    coords: Sequence[Coordinate] = GRID_COORDS,
    *,
    max_patterns: int = 12,
) -> list[dict[str, Any]]:
    """Enumerate terminal-local escape assignment templates for one node."""
    normalized_edges = [normalize_edge(edge) for edge in incident_edges if int(node) in normalize_edge(edge)]
    normalized_edges.sort(key=lambda edge: (_target_angle_bucket(node, edge, coords), edge))
    degree = len(normalized_edges)
    patterns: list[dict[str, Any]] = []
    if degree == 0:
        return patterns

    side_orders = [
        ("TERMINAL_PATTERN_CLOCKWISE", ("N", "E", "S", "W")),
        ("TERMINAL_PATTERN_COUNTERCLOCKWISE", ("N", "W", "S", "E")),
        ("TERMINAL_PATTERN_OPPOSITE_SIDES", ("N", "S", "E", "W")),
        ("TERMINAL_PATTERN_OUTWARD_BIASED", _outward_side_order(node, normalized_edges, coords)),
        ("TERMINAL_PATTERN_TARGET_QUADRANT", _target_quadrant_side_order(node, normalized_edges, coords)),
    ]
    if degree >= 4:
        side_orders.append(("TERMINAL_PATTERN_DEGREE4_SPLIT_NESW", ("N", "E", "S", "W")))
        side_orders.append(("TERMINAL_PATTERN_DEGREE4_TWO_LANE", ("N", "E", "N", "E")))
    elif degree == 3:
        side_orders.append(("TERMINAL_PATTERN_DEGREE3_THREE_SIDE", ("N", "E", "S", "W")))

    for index, (pattern_type, side_order) in enumerate(side_orders):
        assignments: dict[str, dict[str, Any]] = {}
        for edge_index, edge in enumerate(normalized_edges):
            side = side_order[edge_index % len(side_order)]
            assignments[_edge_key(edge)] = {
                "edge": list(edge),
                "terminal_node": int(node),
                "port_side": side,
                "escape_lane_id": 1 + (edge_index // max(1, len(set(side_order)))),
                "escape_depth": 1 + (edge_index % 3),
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


def _max_compatible_selection(
    edges: Sequence[Edge],
    signatures_by_edge: Mapping[Edge, Sequence[Mapping[str, Any]]],
) -> tuple[int, dict[Edge, Mapping[str, Any]]]:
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
    if left.get("incident_edge") == right.get("incident_edge"):
        return True
    left_endpoint = _endpoint_vertex(left)
    right_endpoint = _endpoint_vertex(right)
    return (
        _json_edges(left.get("terminal_stub_edges", [])).isdisjoint(_json_edges(right.get("terminal_stub_edges", [])))
        and (_json_vertices(left.get("terminal_stub_vertices", [])) - {left_endpoint}).isdisjoint(_json_vertices(right.get("terminal_stub_vertices", [])) - {right_endpoint})
        and _json_edges(left.get("terminal_adjacent_edges", [])).isdisjoint(_json_edges(right.get("terminal_adjacent_edges", [])))
        and (_json_vertices(left.get("terminal_adjacent_vertices", [])) - {left_endpoint}).isdisjoint(_json_vertices(right.get("terminal_adjacent_vertices", [])) - {right_endpoint})
    )


def _conflicting_signatures(
    edges: Sequence[Edge],
    signatures_by_edge: Mapping[Edge, Sequence[Mapping[str, Any]]],
    *,
    limit: int = 20,
) -> list[dict[str, Any]]:
    conflicts: list[dict[str, Any]] = []
    for left_edge, right_edge in combinations(sorted(edges), 2):
        for left in signatures_by_edge.get(left_edge, [])[:8]:
            for right in signatures_by_edge.get(right_edge, [])[:8]:
                if not _compatible(left, right):
                    conflicts.append(
                        {
                            "edges": [list(left_edge), list(right_edge)],
                            "left_signature": _compact_signature(left),
                            "right_signature": _compact_signature(right),
                        }
                    )
                    if len(conflicts) >= limit:
                        return conflicts
    return conflicts


def _recommended_missing_lanes(edges: Sequence[Edge], selected: Mapping[Edge, Mapping[str, Any]]) -> list[str]:
    used = Counter(str(signature.get("port_side", "")) for signature in selected.values())
    missing = [side for side in SIDES if used[side] == 0]
    if len(selected) < len(edges):
        missing.extend(f"extra_lane_depth_{depth}" for depth in (2, 3, 4))
    return missing


def _incident_edges_by_node(edges: Sequence[Edge]) -> dict[int, list[Edge]]:
    incident: dict[int, list[Edge]] = defaultdict(list)
    for edge in edges:
        left, right = normalize_edge(edge)
        incident[left].append((left, right))
        incident[right].append((left, right))
    return incident


def _body_entry_vertex(option: RouteOption, endpoint: Coordinate) -> Coordinate | None:
    local_vertices = set(option.terminal_stub_vertices) | set(option.terminal_adjacent_vertices) | {endpoint}
    ordered = list(option.resource_polyline)
    if endpoint == option.end_port.coord:
        ordered = list(reversed(ordered))
    for point in ordered:
        normalized = (int(point[0]), int(point[1]))
        if normalized not in local_vertices:
            return normalized
    return None


def _dogleg_direction(route_family: str) -> str:
    if route_family.endswith("_LEFT") or route_family.endswith("LEFT"):
        return "LEFT"
    if route_family.endswith("_RIGHT") or route_family.endswith("RIGHT"):
        return "RIGHT"
    return ""


def _direction(start: Coordinate, end: Coordinate | None) -> str:
    if end is None:
        return ""
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    if abs(dx) >= abs(dy):
        return "E" if dx > 0 else "W" if dx < 0 else ""
    return "N" if dy > 0 else "S" if dy < 0 else ""


def _target_angle_bucket(node: int, edge: Edge, coords: Sequence[Coordinate]) -> tuple[int, int]:
    left, right = edge
    other = right if left == int(node) else left
    node_coord = coords[int(node)]
    other_coord = coords[int(other)]
    dx = other_coord[0] - node_coord[0]
    dy = other_coord[1] - node_coord[1]
    if abs(dx) >= abs(dy):
        return (0 if dx >= 0 else 2, abs(dx) + abs(dy))
    return (1 if dy >= 0 else 3, abs(dx) + abs(dy))


def _outward_side_order(node: int, edges: Sequence[Edge], coords: Sequence[Coordinate]) -> tuple[str, ...]:
    preferred = [_target_side(node, edge, coords) for edge in edges]
    return tuple(_dedupe_preserve_order([*preferred, *SIDES]))


def _target_quadrant_side_order(node: int, edges: Sequence[Edge], coords: Sequence[Coordinate]) -> tuple[str, ...]:
    preferred = []
    for edge in edges:
        side = _target_side(node, edge, coords)
        preferred.extend([side, _opposite_side(side)])
    return tuple(_dedupe_preserve_order([*preferred, *SIDES]))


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


def _opposite_side(side: str) -> str:
    return {"N": "S", "S": "N", "E": "W", "W": "E"}.get(side, side)


def _dedupe_preserve_order(values: Sequence[str]) -> list[str]:
    seen = set()
    output = []
    for value in values:
        if value not in seen:
            seen.add(value)
            output.append(value)
    return output


def _signature_key(signature: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        signature.get("port_id"),
        signature.get("escape_lane_id"),
        signature.get("escape_depth"),
        signature.get("dogleg_direction"),
        tuple(_json_edges(signature.get("terminal_stub_edges", []))),
        tuple(_json_vertices(signature.get("terminal_stub_vertices", []))),
        signature.get("terminal_pattern_id", ""),
    )


def _compact_signature(signature: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "terminal_node": signature.get("terminal_node"),
        "incident_edge": signature.get("incident_edge"),
        "port_id": signature.get("port_id"),
        "port_side": signature.get("port_side"),
        "escape_lane_id": signature.get("escape_lane_id"),
        "escape_depth": signature.get("escape_depth"),
        "terminal_pattern_id": signature.get("terminal_pattern_id"),
        "terminal_pattern_type": signature.get("terminal_pattern_type"),
    }


def _endpoint_vertex(signature: Mapping[str, Any]) -> Coordinate:
    vertices = _json_vertices(signature.get("terminal_stub_vertices", []))
    if vertices:
        return min(vertices)
    return (10**9, 10**9)


def _vertices_to_json(vertices: Sequence[Coordinate] | set[Coordinate]) -> list[list[int]]:
    return [list(vertex) for vertex in sorted({(int(point[0]), int(point[1])) for point in vertices})]


def _edges_to_json(edges: Sequence[tuple[Coordinate, Coordinate]] | set[tuple[Coordinate, Coordinate]]) -> list[list[list[int]]]:
    return [[list(edge[0]), list(edge[1])] for edge in sorted(edges)]


def _json_vertices(vertices: Sequence[Sequence[int]]) -> set[Coordinate]:
    return {(int(point[0]), int(point[1])) for point in vertices}


def _json_edges(edges: Sequence[Sequence[Sequence[int]]]) -> set[tuple[Coordinate, Coordinate]]:
    return {
        ((int(edge[0][0]), int(edge[0][1])), (int(edge[1][0]), int(edge[1][1])))
        for edge in edges
    }


def _edge_key(edge: Edge) -> str:
    return f"({edge[0]},{edge[1]})"
