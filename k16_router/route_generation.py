from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Set, Tuple

from .geometry import (
    path_length,
    polyline_to_grid_edges,
    polyline_to_grid_vertices,
    route_to_polyline_L_shape,
    shortest_path_candidates,
    validate_polyline,
)
from .problem import GRID_COORDS
from .terminal import Port, TerminalBox, compute_node_degrees, get_ports_for_node
from .verifier import route_intersects_forbidden_terminal_box

Coordinate = Tuple[int, int]
Edge = Tuple[int, int]
CHANNEL_OFFSETS: Tuple[int, ...] = (3, 5, 7, 9, 12)


@dataclass(frozen=True)
class CandidateRouteConfig:
    config_name: str = ""
    track_step: int = 1
    box_radius: int = 1
    grid_margin: int = 10
    outer_margin_levels: int = 2
    outer_ring_levels: Tuple[int, ...] = ()
    internal_track_offsets: Tuple[int, ...] = (-1, 1)
    ports_per_side: int = 1
    port_slack: int = 0
    max_routes_per_edge: int = 50
    time_limit_seconds: float = 10.0
    num_workers: int = 8
    feasibility_only: bool = True
    enforce_grid_edge_capacity: bool = True
    enforce_grid_vertex_capacity: bool = True
    enforce_port_capacity: bool = True
    length_weight: int = 1
    bend_weight: int = 1
    outside_weight: int = 1
    score_weight: int = 1
    run_optimization_after_feasible: bool = True
    required_endpoint_port_coverage: int = 6
    force_port_pair_enumeration: bool = False
    enforce_terminal_stub_edge_capacity: bool = False
    enforce_terminal_adjacent_edge_capacity: bool = False
    enforce_body_grid_edge_capacity: bool = False


@dataclass(frozen=True)
class RouteOption:
    edge: Edge
    start_port: Port
    end_port: Port
    polyline: Tuple[Coordinate, ...]
    grid_edges: Set[Tuple[Coordinate, Coordinate]]
    grid_vertices: Set[Coordinate]
    used_ports: Tuple[str, str]
    length: int
    bend_count: int
    outside_penalty: int
    score: int
    legality_report: Dict[str, Any]
    resource_polyline: Tuple[Coordinate, ...]
    centerline_penalty: int = 0
    terminal_proximity_penalty: int = 0
    route_family: str = "UNKNOWN"
    terminal_stub_edges: Set[Tuple[Coordinate, Coordinate]] = field(default_factory=set)
    terminal_adjacent_edges: Set[Tuple[Coordinate, Coordinate]] = field(default_factory=set)
    body_grid_edges: Set[Tuple[Coordinate, Coordinate]] = field(default_factory=set)


def generate_candidate_paths(start: Coordinate, end: Coordinate) -> List[Tuple[Coordinate, ...]]:
    """Generate Stage 0 L-shape-only route candidates for a route request."""
    return shortest_path_candidates(start, end)


def generate_layer_candidates(edges: Sequence[Edge], terminals: Sequence[Coordinate]) -> List[Tuple[Edge, Tuple[Coordinate, ...]]]:
    """Generate one naive Stage 0 route per edge by selecting the first L-shape."""
    routes: List[Tuple[Edge, Tuple[Coordinate, ...]]] = []
    for edge in edges:
        start = terminals[edge[0]]
        end = terminals[edge[1]]
        routes.append((edge, generate_candidate_paths(start, end)[0]))
    return routes


def generate_route_options_for_layer(
    layer_edges: Sequence[Edge],
    coords: Sequence[Coordinate] = GRID_COORDS,
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox] | None = None,
    config: CandidateRouteConfig | None = None,
    candidate_diagnostics: Dict[str, Any] | None = None,
) -> Dict[Edge, List[RouteOption]]:
    """Generate scored legal route options for each layer edge."""
    cfg = config or CandidateRouteConfig()
    if terminal_boxes is None:
        from .terminal import build_terminal_boxes

        terminal_boxes = build_terminal_boxes(coords, layer_edges, cfg)

    tracks = build_routing_tracks(coords, cfg)
    node_degrees = compute_node_degrees(layer_edges)
    available_ports_by_node = _available_ports_by_node(terminal_boxes)
    raw_route_options: Dict[Edge, List[RouteOption]] = {}
    route_options: Dict[Edge, List[RouteOption]] = {}
    for edge in layer_edges:
        normalized_edge = (int(edge[0]), int(edge[1]))
        raw_options = generate_raw_route_options_for_edge(
            normalized_edge,
            coords,
            terminal_boxes,
            cfg,
            tracks,
        )
        options = balanced_prune_route_options(
            raw_options,
            cfg.max_routes_per_edge,
            normalized_edge,
            terminal_boxes,
            cfg,
            node_degrees=node_degrees,
            available_ports_by_node=available_ports_by_node,
        )
        raw_route_options[normalized_edge] = raw_options
        route_options[normalized_edge] = options
    if candidate_diagnostics is not None:
        candidate_diagnostics.update(
            build_candidate_diversity_report(
                normalized_edges=[(int(edge[0]), int(edge[1])) for edge in layer_edges],
                raw_route_options=raw_route_options,
                final_route_options=route_options,
                terminal_boxes=terminal_boxes,
                config=cfg,
                node_degrees=node_degrees,
                available_ports_by_node=available_ports_by_node,
            )
        )
    return route_options


def generate_route_options_for_edge(
    edge: Edge,
    coords: Sequence[Coordinate],
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox],
    config: CandidateRouteConfig,
    tracks: Dict[str, List[int]] | None = None,
) -> List[RouteOption]:
    """Generate legal route options from every port pair for one edge."""
    raw_options = generate_raw_route_options_for_edge(edge, coords, terminal_boxes, config, tracks)
    available_ports_by_node = _available_ports_by_node(terminal_boxes)
    return balanced_prune_route_options(
        raw_options,
        config.max_routes_per_edge,
        edge,
        terminal_boxes,
        config,
        node_degrees=None,
        available_ports_by_node=available_ports_by_node,
    )


def generate_raw_route_options_for_edge(
    edge: Edge,
    coords: Sequence[Coordinate],
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox],
    config: CandidateRouteConfig,
    tracks: Dict[str, List[int]] | None = None,
) -> List[RouteOption]:
    """Generate the unpruned legal candidate pool for one edge."""
    if edge[0] == edge[1]:
        return []

    routing_tracks = tracks or build_routing_tracks(coords, config)
    fixed_xs = sorted({int(point[0]) for point in coords})
    fixed_ys = sorted({int(point[1]) for point in coords})
    seen_polylines: Set[Tuple[Coordinate, ...]] = set()
    options: List[RouteOption] = []

    for start_port in get_ports_for_node(terminal_boxes, edge[0]):
        for end_port in get_ports_for_node(terminal_boxes, edge[1]):
            if start_port.port_id == end_port.port_id:
                continue
            candidate_polylines = _candidate_polylines(
                start_port.stub_end,
                end_port.stub_end,
                routing_tracks["x_tracks"],
                routing_tracks["y_tracks"],
                routing_tracks["outer_x_tracks"],
                routing_tracks["outer_y_tracks"],
                config.track_step,
                config.force_port_pair_enumeration,
            )
            candidate_polylines.extend(
                _channel_polylines_for_edge(edge, start_port.stub_end, end_port.stub_end, coords)
            )
            candidate_polylines.extend(
                _terminal_escape_polylines(start_port, end_port)
            )
            for route_family, polyline in candidate_polylines:
                if polyline in seen_polylines:
                    continue
                seen_polylines.add(polyline)

                legality_report = is_route_legal(
                    edge,
                    start_port,
                    end_port,
                    polyline,
                    coords,
                    terminal_boxes,
                    config,
                )
                if not legality_report["valid"]:
                    continue

                option = _build_route_option(
                    edge,
                    start_port,
                    end_port,
                    polyline,
                    legality_report,
                    coords,
                    terminal_boxes,
                    fixed_xs,
                    fixed_ys,
                    config,
                    route_family,
                )
                options.append(option)

    return _sorted_route_options(options)


def build_routing_tracks(coords: Sequence[Coordinate], config: CandidateRouteConfig) -> Dict[str, List[int]]:
    """Build offset and outer tracks around fixed node centerlines."""
    fixed_xs = sorted({int(point[0]) for point in coords})
    fixed_ys = sorted({int(point[1]) for point in coords})

    x_tracks = sorted(
        {
            x + offset
            for x in fixed_xs
            for offset in config.internal_track_offsets
        }
    )
    y_tracks = sorted(
        {
            y + offset
            for y in fixed_ys
            for offset in config.internal_track_offsets
        }
    )

    outer_x_tracks = _outer_tracks(
        fixed_xs,
        config.grid_margin,
        config.outer_margin_levels,
        getattr(config, "outer_ring_levels", ()),
    )
    outer_y_tracks = _outer_tracks(
        fixed_ys,
        config.grid_margin,
        config.outer_margin_levels,
        getattr(config, "outer_ring_levels", ()),
    )
    return {
        "x_tracks": sorted(set(x_tracks + outer_x_tracks)),
        "y_tracks": sorted(set(y_tracks + outer_y_tracks)),
        "outer_x_tracks": outer_x_tracks,
        "outer_y_tracks": outer_y_tracks,
    }


def _sorted_route_options(options: Sequence[RouteOption]) -> List[RouteOption]:
    return sorted(options, key=lambda option: (option.score, option.length, option.bend_count, option.polyline))


def is_route_legal(
    edge: Edge,
    start_port: Port,
    end_port: Port,
    polyline: Sequence[Coordinate],
    coords: Sequence[Coordinate],
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox],
    config: CandidateRouteConfig,
) -> Dict[str, Any]:
    """Check centerline candidate legality before it becomes a RouteOption."""
    normalized = _simplify_polyline(polyline)
    if tuple(polyline) != normalized:
        return {"valid": False, "reason": "polyline_not_simplified"}
    if len(normalized) < 2:
        return {"valid": False, "reason": "too_few_points"}
    if normalized[0] != start_port.stub_end or normalized[-1] != end_port.stub_end:
        return {"valid": False, "reason": "stub_endpoint_mismatch"}
    if start_port.port_id == end_port.port_id:
        return {"valid": False, "reason": "duplicate_port"}
    if any(start == end for start, end in zip(normalized, normalized[1:])):
        return {"valid": False, "reason": "zero_length_segment"}
    if not validate_polyline(normalized):
        return {"valid": False, "reason": "non_manhattan_polyline"}
    if path_length(normalized) <= 0:
        return {"valid": False, "reason": "zero_length_route"}

    illegal_node = _first_non_endpoint_node_on_route(edge, normalized, coords)
    if illegal_node is not None:
        return {"valid": False, "reason": "fixed_node_pass_through", "illegal_node": illegal_node}

    resource_polyline = route_resource_polyline(start_port, normalized, end_port)
    if route_intersects_forbidden_terminal_box(resource_polyline, edge, terminal_boxes):
        return {"valid": False, "reason": "terminal_box_intersection"}

    if _has_self_intersection(resource_polyline, config.track_step):
        return {"valid": False, "reason": "self_intersection"}

    try:
        polyline_to_grid_edges(resource_polyline, track_step=config.track_step)
    except ValueError as exc:
        return {"valid": False, "reason": "resourceization_failed", "detail": str(exc)}

    return {"valid": True}


def route_resource_polyline(
    start_port: Port,
    polyline: Sequence[Coordinate],
    end_port: Port,
) -> Tuple[Coordinate, ...]:
    """Include start/end stub segments in the resourceized candidate path."""
    return _simplify_polyline((start_port.coord, *polyline, end_port.coord))


def route_score(route: RouteOption) -> int:
    """Return the already-computed scalar score for a route option."""
    return route.score


def generate_route_candidate_report(
    layer_edges: Sequence[Edge],
    route_options: Mapping[Edge, Sequence[RouteOption]],
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox],
) -> Dict[str, Any]:
    """Build a JSON-friendly candidate diagnostics report."""
    normalized_edges = [(int(edge[0]), int(edge[1])) for edge in layer_edges]
    route_option_counts = {
        _edge_key(edge): len(route_options.get(edge, []))
        for edge in normalized_edges
    }
    minimum_count = min(route_option_counts.values(), default=0)
    min_route_option_edges = [
        _edge_to_json(edge)
        for edge in normalized_edges
        if route_option_counts[_edge_key(edge)] == minimum_count
    ]
    zero_route_edges = [
        _edge_to_json(edge)
        for edge in normalized_edges
        if route_option_counts[_edge_key(edge)] == 0
    ]

    node_degrees = {
        str(node): degree
        for node, degree in sorted(_node_degrees_with_zeroes(normalized_edges, terminal_boxes).items())
    }
    node_port_counts = {
        str(box.node): len(box.ports)
        for box in sorted(_iter_boxes(terminal_boxes), key=lambda item: item.node)
    }
    port_saturation_ratio = {
        node: (node_degrees[node] / node_port_counts[node] if node_port_counts[node] else 0.0)
        for node in node_port_counts
    }

    edge_usage: Counter[Tuple[Coordinate, Coordinate]] = Counter()
    vertex_usage: Counter[Coordinate] = Counter()
    for options in route_options.values():
        for option in options:
            edge_usage.update(option.grid_edges)
            vertex_usage.update(option.grid_vertices)

    return {
        "route_option_counts": route_option_counts,
        "min_route_option_edges": min_route_option_edges,
        "zero_route_edges": zero_route_edges,
        "node_degrees": node_degrees,
        "node_port_counts": node_port_counts,
        "port_saturation_ratio": port_saturation_ratio,
        "endpoint_port_coverage": _endpoint_port_coverage(normalized_edges, route_options, terminal_boxes),
        "endpoint_port_coverage_by_edge": _endpoint_port_coverage(normalized_edges, route_options, terminal_boxes),
        "top_candidate_resource_edges": [
            {"grid_edge": _grid_edge_to_json(edge), "usage_count": count}
            for edge, count in edge_usage.most_common(10)
        ],
        "top_candidate_resource_vertices": [
            {"grid_vertex": _point_to_json(vertex), "usage_count": count}
            for vertex, count in vertex_usage.most_common(10)
        ],
    }


def _build_route_option(
    edge: Edge,
    start_port: Port,
    end_port: Port,
    polyline: Tuple[Coordinate, ...],
    legality_report: Dict[str, Any],
    coords: Sequence[Coordinate],
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox],
    fixed_xs: Sequence[int],
    fixed_ys: Sequence[int],
    config: CandidateRouteConfig,
    route_family: str,
) -> RouteOption:
    resource_polyline = route_resource_polyline(start_port, polyline, end_port)
    grid_edges = polyline_to_grid_edges(resource_polyline, track_step=config.track_step)
    grid_vertices = polyline_to_grid_vertices(resource_polyline, track_step=config.track_step)
    length = path_length(resource_polyline)
    bend_count = _bend_count(resource_polyline)
    outside_penalty = _outside_penalty(resource_polyline, coords)
    centerline_penalty = _centerline_penalty(polyline, fixed_xs, fixed_ys)
    terminal_proximity_penalty = _terminal_proximity_penalty(grid_vertices, coords, edge)
    classified_edges = classify_route_grid_edges(
        grid_edges,
        start_port,
        end_port,
        terminal_boxes,
        config.track_step,
    )
    score = (
        length
        + 2 * bend_count
        + 5 * outside_penalty
        + 20 * centerline_penalty
        + 3 * terminal_proximity_penalty
    )
    return RouteOption(
        edge=edge,
        start_port=start_port,
        end_port=end_port,
        polyline=polyline,
        grid_edges=grid_edges,
        grid_vertices=grid_vertices,
        used_ports=(start_port.port_id, end_port.port_id),
        length=length,
        bend_count=bend_count,
        outside_penalty=outside_penalty,
        score=score,
        legality_report=legality_report,
        resource_polyline=resource_polyline,
        centerline_penalty=centerline_penalty,
        terminal_proximity_penalty=terminal_proximity_penalty,
        route_family=route_family,
        terminal_stub_edges=classified_edges["terminal_stub_edges"],
        terminal_adjacent_edges=classified_edges["terminal_adjacent_edges"],
        body_grid_edges=classified_edges["body_grid_edges"],
    )


def _candidate_polylines(
    start: Coordinate,
    end: Coordinate,
    x_tracks: Sequence[int],
    y_tracks: Sequence[int],
    outer_x_tracks: Sequence[int],
    outer_y_tracks: Sequence[int],
    track_step: int,
    force_port_pair_enumeration: bool = False,
) -> List[Tuple[str, Tuple[Coordinate, ...]]]:
    raw: List[Tuple[str, Sequence[Coordinate]]] = [
        ("L_HORIZONTAL_FIRST", route_to_polyline_L_shape(start, end)),
        ("L_VERTICAL_FIRST", (start, (start[0], end[1]), end)),
    ]

    if force_port_pair_enumeration:
        if x_tracks:
            x_track = _representative_track(x_tracks, start[0], end[0])
            raw.append(("Z_X", (start, (x_track, start[1]), (x_track, end[1]), end)))
        if y_tracks:
            y_track = _representative_track(y_tracks, start[1], end[1])
            raw.append(("Z_Y", (start, (start[0], y_track), (end[0], y_track), end)))
    else:
        for x_track in x_tracks:
            raw.append(("Z_X", (start, (x_track, start[1]), (x_track, end[1]), end)))
        for y_track in y_tracks:
            raw.append(("Z_Y", (start, (start[0], y_track), (end[0], y_track), end)))

    for x_track in outer_x_tracks:
        for y_track in outer_y_tracks:
            raw.append(("PERIMETER", (start, (x_track, start[1]), (x_track, y_track), (end[0], y_track), end)))
            raw.append(("PERIMETER", (start, (start[0], y_track), (x_track, y_track), (x_track, end[1]), end)))
            if force_port_pair_enumeration:
                break
        if force_port_pair_enumeration:
            break

    escape = max(track_step * 2, 2)
    raw.extend(
        [
            ("ESCAPE_N_THEN_ROUTE", (start, (start[0], start[1] + escape), (end[0], start[1] + escape), end)),
            ("ESCAPE_E_THEN_ROUTE", (start, (start[0] + escape, start[1]), (start[0] + escape, end[1]), end)),
            ("ESCAPE_S_THEN_ROUTE", (start, (start[0], start[1] - escape), (end[0], start[1] - escape), end)),
            ("ESCAPE_W_THEN_ROUTE", (start, (start[0] - escape, start[1]), (start[0] - escape, end[1]), end)),
        ]
    )
    for level, bottom, top in _outer_ring_y_pairs(outer_y_tracks):
        raw.append((f"OUTER_RING_{level}_CLOCKWISE", (start, (start[0], top), (end[0], top), end)))
        raw.append((f"OUTER_RING_{level}_COUNTERCLOCKWISE", (start, (start[0], bottom), (end[0], bottom), end)))

    unique: List[Tuple[str, Tuple[Coordinate, ...]]] = []
    seen: Set[Tuple[Coordinate, ...]] = set()
    for family, polyline in raw:
        simplified = _simplify_polyline(polyline)
        if simplified not in seen and len(simplified) >= 2:
            seen.add(simplified)
            unique.append((family, simplified))
    return unique


def _channel_polylines_for_edge(
    edge: Edge,
    start: Coordinate,
    end: Coordinate,
    coords: Sequence[Coordinate],
) -> List[Tuple[str, Tuple[Coordinate, ...]]]:
    """Generate row/column channel detours for fixed same-row or same-column edges."""
    start_node, end_node = int(edge[0]), int(edge[1])
    start_coord = (int(coords[start_node][0]), int(coords[start_node][1]))
    end_coord = (int(coords[end_node][0]), int(coords[end_node][1]))
    raw: List[Tuple[str, Sequence[Coordinate]]] = []

    if start_coord[1] == end_coord[1]:
        row_y = start_coord[1]
        direction = 1 if end[0] >= start[0] else -1
        midpoint_x = (start[0] + end[0]) // 2
        for index, offset in enumerate(CHANNEL_OFFSETS):
            level = min(index + 1, 3)
            above_y = row_y + offset
            below_y = row_y - offset
            raw.append((f"ROW_CHANNEL_ABOVE_{level}", (start, (start[0], above_y), (end[0], above_y), end)))
            raw.append((f"ROW_CHANNEL_BELOW_{level}", (start, (start[0], below_y), (end[0], below_y), end)))
            for channel_y, lane_delta in ((above_y, 1), (below_y, -1)):
                lane_y = channel_y + lane_delta
                raw.append(
                    (
                        "ROW_CHANNEL_LANE_SHIFT",
                        (
                            start,
                            (start[0], channel_y),
                            (midpoint_x, channel_y),
                            (midpoint_x, lane_y),
                            (end[0], lane_y),
                            (end[0], channel_y),
                            end,
                        ),
                    )
                )
                raw.append(
                    (
                        "BEND_AVOIDANCE_JOG",
                        (
                            start,
                            (start[0] + direction, start[1]),
                            (start[0] + direction, channel_y),
                            (end[0] - direction, channel_y),
                            (end[0] - direction, end[1]),
                            end,
                        ),
                    )
                )
                raw.append(
                    (
                        "TOUCH_AVOIDANCE_JOG",
                        (
                            start,
                            (start[0], channel_y),
                            (midpoint_x, channel_y),
                            (midpoint_x, lane_y),
                            (midpoint_x + direction, lane_y),
                            (midpoint_x + direction, channel_y),
                            (end[0], channel_y),
                            end,
                        ),
                    )
                )
                raw.append(
                    (
                        "STUB_SEPARATION_JOG",
                        (
                            start,
                            (start[0] + direction, start[1]),
                            (start[0] + direction, channel_y),
                            (end[0] - direction, channel_y),
                            (end[0] - direction, end[1]),
                            end,
                        ),
                    )
                )

    if start_coord[0] == end_coord[0]:
        col_x = start_coord[0]
        direction = 1 if end[1] >= start[1] else -1
        midpoint_y = (start[1] + end[1]) // 2
        for index, offset in enumerate(CHANNEL_OFFSETS):
            level = min(index + 1, 2)
            left_x = col_x - offset
            right_x = col_x + offset
            raw.append((f"COL_CHANNEL_LEFT_{level}", (start, (left_x, start[1]), (left_x, end[1]), end)))
            raw.append((f"COL_CHANNEL_RIGHT_{level}", (start, (right_x, start[1]), (right_x, end[1]), end)))
            for channel_x, lane_delta in ((left_x, -1), (right_x, 1)):
                lane_x = channel_x + lane_delta
                raw.append(
                    (
                        "COL_CHANNEL_LANE_SHIFT",
                        (
                            start,
                            (channel_x, start[1]),
                            (channel_x, midpoint_y),
                            (lane_x, midpoint_y),
                            (lane_x, end[1]),
                            (channel_x, end[1]),
                            end,
                        ),
                    )
                )
                raw.append(
                    (
                        "BEND_AVOIDANCE_JOG",
                        (
                            start,
                            (start[0], start[1] + direction),
                            (channel_x, start[1] + direction),
                            (channel_x, end[1] - direction),
                            (end[0], end[1] - direction),
                            end,
                        ),
                    )
                )
                raw.append(
                    (
                        "TOUCH_AVOIDANCE_JOG",
                        (
                            start,
                            (channel_x, start[1]),
                            (channel_x, midpoint_y),
                            (lane_x, midpoint_y),
                            (lane_x, midpoint_y + direction),
                            (channel_x, midpoint_y + direction),
                            (channel_x, end[1]),
                            end,
                        ),
                    )
                )
                raw.append(
                    (
                        "STUB_SEPARATION_JOG",
                        (
                            start,
                            (start[0], start[1] + direction),
                            (channel_x, start[1] + direction),
                            (channel_x, end[1] - direction),
                            (end[0], end[1] - direction),
                            end,
                        ),
                    )
                )

    unique: List[Tuple[str, Tuple[Coordinate, ...]]] = []
    seen: Set[Tuple[Coordinate, ...]] = set()
    for family, polyline in raw:
        simplified = _simplify_polyline(polyline)
        if simplified not in seen and len(simplified) >= 2:
            seen.add(simplified)
            unique.append((family, simplified))
    return unique


def _terminal_escape_polylines(start_port: Port, end_port: Port) -> List[Tuple[str, Tuple[Coordinate, ...]]]:
    """Generate short terminal-access lane variants before entering the body grid."""
    start = start_port.stub_end
    end = end_port.stub_end
    raw: List[Tuple[str, Sequence[Coordinate]]] = []

    for lane in (1, 2, 3):
        start_escape = _port_escape_point(start_port, lane, 0)
        end_escape = _port_escape_point(end_port, lane, 0)
        raw.append(
            (
                f"TERMINAL_ESCAPE_LANE_{lane}",
                (start, start_escape, (start_escape[0], end_escape[1]), end_escape, end),
            )
        )

    for direction_name, tangent_shift in (("LEFT", 1), ("RIGHT", -1)):
        start_tangent = _port_tangent_point(start_port, tangent_shift)
        start_escape = _port_escape_point(start_port, 1, tangent_shift)
        end_tangent = _port_tangent_point(end_port, tangent_shift)
        end_escape = _port_escape_point(end_port, 1, tangent_shift)
        raw.append(
            (
                f"PORT_STUB_DOGLEG_{direction_name}",
                (
                    start,
                    start_tangent,
                    start_escape,
                    (start_escape[0], end_escape[1]),
                    end_escape,
                    end_tangent,
                    end,
                ),
            )
        )

    for tangent_shift in (-1, 1):
        start_escape = _port_escape_point(start_port, 2, tangent_shift)
        end_escape = _port_escape_point(end_port, 2, -tangent_shift)
        raw.append(
            (
                f"STUB_SEPARATION_JOG_{start_port.side}",
                (
                    start,
                    _port_tangent_point(start_port, tangent_shift),
                    start_escape,
                    (start_escape[0], end_escape[1]),
                    end_escape,
                    _port_tangent_point(end_port, -tangent_shift),
                    end,
                ),
            )
        )

    unique: List[Tuple[str, Tuple[Coordinate, ...]]] = []
    seen: Set[Tuple[Coordinate, ...]] = set()
    for family, polyline in raw:
        simplified = _simplify_polyline(polyline)
        if simplified not in seen and len(simplified) >= 2:
            seen.add(simplified)
            unique.append((family, simplified))
    return unique


def _port_escape_point(port: Port, lane: int, tangent_shift: int) -> Coordinate:
    outward = _side_vector(port.side)
    tangent = _side_tangent(port.side)
    return (
        port.stub_end[0] + outward[0] * lane + tangent[0] * tangent_shift,
        port.stub_end[1] + outward[1] * lane + tangent[1] * tangent_shift,
    )


def _port_tangent_point(port: Port, tangent_shift: int) -> Coordinate:
    tangent = _side_tangent(port.side)
    return (
        port.stub_end[0] + tangent[0] * tangent_shift,
        port.stub_end[1] + tangent[1] * tangent_shift,
    )


def _side_vector(side: str) -> Coordinate:
    if side == "N":
        return (0, 1)
    if side == "E":
        return (1, 0)
    if side == "S":
        return (0, -1)
    if side == "W":
        return (-1, 0)
    return (0, 0)


def _side_tangent(side: str) -> Coordinate:
    if side in {"N", "S"}:
        return (1, 0)
    if side in {"E", "W"}:
        return (0, 1)
    return (0, 0)


def _representative_track(tracks: Sequence[int], start_value: int, end_value: int) -> int:
    midpoint = (start_value + end_value) / 2
    return min(tracks, key=lambda track: (abs(track - midpoint), track))


def balanced_prune_route_options(
    options: Sequence[RouteOption],
    max_routes_per_edge: int,
    edge: Edge,
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox] | Mapping[Any, Any],
    config: CandidateRouteConfig,
    node_degrees: Mapping[int, int] | None = None,
    available_ports_by_node: Mapping[int, Sequence[str]] | None = None,
) -> List[RouteOption]:
    """Keep low-cost routes while preserving endpoint port and route-family diversity."""
    sorted_options = _sorted_route_options(options)
    if len(sorted_options) <= max_routes_per_edge:
        return sorted_options

    selected: List[RouteOption] = []
    selected_keys: Set[Tuple[str, str, Tuple[Coordinate, ...]]] = set()
    available = available_ports_by_node or _available_ports_by_node(terminal_boxes)
    degrees = node_degrees or {}
    start_target = _endpoint_port_coverage_target(edge[0], available, degrees, config)
    end_target = _endpoint_port_coverage_target(edge[1], available, degrees, config)

    def append_unique(option: RouteOption) -> None:
        if len(selected) >= max_routes_per_edge:
            return
        key = (option.start_port.port_id, option.end_port.port_id, option.resource_polyline)
        if key in selected_keys:
            return
        selected.append(option)
        selected_keys.add(key)

    start_groups: Dict[str, List[RouteOption]] = {}
    end_groups: Dict[str, List[RouteOption]] = {}
    port_pair_groups: Dict[Tuple[str, str], List[RouteOption]] = {}
    family_groups_all: Dict[str, List[RouteOption]] = {}
    for option in sorted_options:
        start_groups.setdefault(option.start_port.port_id, []).append(option)
        end_groups.setdefault(option.end_port.port_id, []).append(option)
        port_pair_groups.setdefault((option.start_port.port_id, option.end_port.port_id), []).append(option)
        family_groups_all.setdefault(option.route_family, []).append(option)

    for group in sorted(start_groups.values(), key=lambda group: (group[0].score, group[0].length, group[0].polyline)):
        if len({option.start_port.port_id for option in selected}) >= start_target:
            break
        append_unique(group[0])

    for group in sorted(end_groups.values(), key=lambda group: (group[0].score, group[0].length, group[0].polyline)):
        if len({option.end_port.port_id for option in selected}) >= end_target:
            break
        append_unique(group[0])

    for group in sorted(port_pair_groups.values(), key=lambda group: (group[0].score, group[0].length, group[0].polyline)):
        start_covered = len({option.start_port.port_id for option in selected})
        end_covered = len({option.end_port.port_id for option in selected})
        if start_covered >= start_target and end_covered >= end_target:
            break
        append_unique(group[0])

    priority_family_order = (
        "ROW_CHANNEL_ABOVE_1",
        "ROW_CHANNEL_BELOW_1",
        "COL_CHANNEL_LEFT_1",
        "COL_CHANNEL_RIGHT_1",
        "ROW_CHANNEL_LANE_SHIFT",
        "COL_CHANNEL_LANE_SHIFT",
        "STUB_SEPARATION_JOG_N",
        "STUB_SEPARATION_JOG_E",
        "STUB_SEPARATION_JOG_S",
        "STUB_SEPARATION_JOG_W",
        "TERMINAL_ESCAPE_LANE_1",
        "TERMINAL_ESCAPE_LANE_2",
        "TERMINAL_ESCAPE_LANE_3",
        "PORT_STUB_DOGLEG_LEFT",
        "PORT_STUB_DOGLEG_RIGHT",
        "BEND_AVOIDANCE_JOG",
        "TOUCH_AVOIDANCE_JOG",
        "STUB_SEPARATION_JOG",
    )
    for family in priority_family_order:
        group = family_groups_all.get(family, [])
        if group:
            append_unique(group[0])

    family_order = (
        "L_HORIZONTAL_FIRST",
        "L_VERTICAL_FIRST",
        "Z_X",
        "Z_Y",
        "ROW_CHANNEL_ABOVE_1",
        "ROW_CHANNEL_BELOW_1",
        "ROW_CHANNEL_ABOVE_2",
        "ROW_CHANNEL_BELOW_2",
        "ROW_CHANNEL_ABOVE_3",
        "ROW_CHANNEL_BELOW_3",
        "COL_CHANNEL_LEFT_1",
        "COL_CHANNEL_RIGHT_1",
        "COL_CHANNEL_LEFT_2",
        "COL_CHANNEL_RIGHT_2",
        "BEND_AVOIDANCE_JOG",
        "TOUCH_AVOIDANCE_JOG",
        "STUB_SEPARATION_JOG",
        "STUB_SEPARATION_JOG_N",
        "STUB_SEPARATION_JOG_E",
        "STUB_SEPARATION_JOG_S",
        "STUB_SEPARATION_JOG_W",
        "TERMINAL_ESCAPE_LANE_1",
        "TERMINAL_ESCAPE_LANE_2",
        "TERMINAL_ESCAPE_LANE_3",
        "PORT_STUB_DOGLEG_LEFT",
        "PORT_STUB_DOGLEG_RIGHT",
        "ROW_CHANNEL_LANE_SHIFT",
        "COL_CHANNEL_LANE_SHIFT",
        "U",
        "PERIMETER",
        "ESCAPE_N_THEN_ROUTE",
        "ESCAPE_E_THEN_ROUTE",
        "ESCAPE_S_THEN_ROUTE",
        "ESCAPE_W_THEN_ROUTE",
        "OUTER_RING_CLOCKWISE",
        "OUTER_RING_COUNTERCLOCKWISE",
        "OUTER_RING_1_CLOCKWISE",
        "OUTER_RING_1_COUNTERCLOCKWISE",
        "OUTER_RING_2_CLOCKWISE",
        "OUTER_RING_2_COUNTERCLOCKWISE",
        "OUTER_RING_3_CLOCKWISE",
        "OUTER_RING_3_COUNTERCLOCKWISE",
        "OUTER_RING_4_CLOCKWISE",
        "OUTER_RING_4_COUNTERCLOCKWISE",
        "AVOID_HOT_VERTEX_Z",
        "AVOID_HOT_VERTEX_U",
        "SECOND_RING_PERIMETER",
        "THIRD_RING_PERIMETER",
        "OFFSET_CHANNEL_ROUTE",
    )
    family_groups: Dict[str, List[RouteOption]] = {family: [] for family in family_order}
    for option in sorted_options:
        family_groups.setdefault(option.route_family, []).append(option)

    for family in family_order:
        for option in family_groups.get(family, [])[:2]:
            append_unique(option)

    for option in sorted_options:
        append_unique(option)
        if len(selected) >= max_routes_per_edge:
            break

    return _sorted_route_options(selected)


def classify_route_grid_edges(
    grid_edges: Set[Tuple[Coordinate, Coordinate]],
    start_port: Port,
    end_port: Port,
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox],
    track_step: int,
) -> Dict[str, Set[Tuple[Coordinate, Coordinate]]]:
    """Split route grid edges into terminal stub, terminal-adjacent, and body resources."""
    stub_edges = set()
    for segment in ((start_port.coord, start_port.stub_end), (end_port.stub_end, end_port.coord)):
        try:
            stub_edges.update(polyline_to_grid_edges(segment, track_step=track_step))
        except ValueError:
            continue
    stub_edges &= set(grid_edges)

    boxes = [
        box
        for box in (_iter_boxes(terminal_boxes) if terminal_boxes else [])
        if getattr(box, "node", None) in {start_port.node, end_port.node}
    ]
    adjacent_edges = {
        edge
        for edge in grid_edges
        if edge not in stub_edges and any(_grid_edge_distance_to_box(edge, box) <= track_step for box in boxes)
    }
    body_edges = set(grid_edges) - stub_edges - adjacent_edges
    return {
        "terminal_stub_edges": stub_edges,
        "terminal_adjacent_edges": adjacent_edges,
        "body_grid_edges": body_edges,
    }


def build_candidate_diversity_report(
    normalized_edges: Sequence[Edge],
    raw_route_options: Mapping[Edge, Sequence[Any]],
    final_route_options: Mapping[Edge, Sequence[Any]],
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox] | Mapping[Any, Any],
    config: CandidateRouteConfig,
    node_degrees: Mapping[int, int] | None = None,
    available_ports_by_node: Mapping[int, Sequence[str]] | None = None,
) -> Dict[str, Any]:
    available = available_ports_by_node or _available_ports_by_node(terminal_boxes)
    degrees = node_degrees or {}
    edge_reports = []
    diversity_loss_edges = []
    for edge in normalized_edges:
        raw = list(raw_route_options.get(edge, []))
        final = list(final_route_options.get(edge, []))
        raw_start = {option.start_port.port_id for option in raw if option.start_port.node == edge[0]}
        final_start = {option.start_port.port_id for option in final if option.start_port.node == edge[0]}
        raw_end = {option.end_port.port_id for option in raw if option.end_port.node == edge[1]}
        final_end = {option.end_port.port_id for option in final if option.end_port.node == edge[1]}
        raw_pairs = {(option.start_port.port_id, option.end_port.port_id) for option in raw}
        final_pairs = {(option.start_port.port_id, option.end_port.port_id) for option in final}
        start_target = _endpoint_port_coverage_target(edge[0], available, degrees, config)
        end_target = _endpoint_port_coverage_target(edge[1], available, degrees, config)
        raw_insufficient = len(raw_start) < start_target or len(raw_end) < end_target
        final_insufficient = len(final_start) < min(start_target, len(raw_start)) or len(final_end) < min(end_target, len(raw_end))
        if raw_insufficient:
            loss_type = "RAW_GENERATOR_NARROW"
        elif final_insufficient:
            loss_type = "PRUNING_COLLAPSE"
        else:
            loss_type = "OK"
        edge_report = {
            "edge": _edge_to_json(edge),
            "raw_candidate_count": len(raw),
            "final_candidate_count": len(final),
            "raw_start_port_count": len(raw_start),
            "final_start_port_count": len(final_start),
            "raw_end_port_count": len(raw_end),
            "final_end_port_count": len(final_end),
            "raw_port_pair_count": len(raw_pairs),
            "final_port_pair_count": len(final_pairs),
            "raw_route_family_counts": dict(Counter(option.route_family for option in raw)),
            "final_route_family_counts": dict(Counter(option.route_family for option in final)),
            "start_port_coverage_target": start_target,
            "end_port_coverage_target": end_target,
            "raw_generation_port_coverage_insufficient": raw_insufficient,
            "loss_type": loss_type,
        }
        edge_reports.append(edge_report)
        if loss_type != "OK":
            diversity_loss_edges.append(edge_report)
    return {
        "edges": edge_reports,
        "diversity_loss_edges": diversity_loss_edges,
    }


def _endpoint_port_coverage(
    layer_edges: Sequence[Edge],
    route_options: Mapping[Edge, Sequence[RouteOption]],
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox],
) -> Dict[str, Any]:
    ports_by_node = {
        box.node: [port.port_id for port in box.ports]
        for box in _iter_boxes(terminal_boxes)
    }
    degrees = _node_degrees_with_zeroes(layer_edges, terminal_boxes)
    coverage: Dict[str, Any] = {}
    for edge in layer_edges:
        edge_options = route_options.get(edge, [])
        coverage[_edge_key(edge)] = {
            "edge": _edge_to_json(edge),
            "u": _endpoint_coverage_for_node(edge[0], edge_options, ports_by_node, degrees),
            "v": _endpoint_coverage_for_node(edge[1], edge_options, ports_by_node, degrees),
        }
    return coverage


def _endpoint_coverage_for_node(
    node: int,
    edge_options: Sequence[RouteOption],
    ports_by_node: Mapping[int, Sequence[str]],
    degrees: Mapping[int, int],
) -> Dict[str, Any]:
    available = sorted(ports_by_node.get(int(node), []))
    covered = sorted(
        {
            port.port_id
            for option in edge_options
            for port in (option.start_port, option.end_port)
            if port.node == int(node)
        }
    )
    return {
        "node": int(node),
        "degree": degrees.get(int(node), 0),
        "port_count": len(available),
        "available_ports": available,
        "covered_ports": covered,
        "covered_port_count": len(covered),
        "coverage_ratio": (len(covered) / len(available) if available else 0.0),
    }


def _available_ports_by_node(
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox] | Mapping[Any, Any],
) -> Dict[int, List[str]]:
    if not terminal_boxes:
        return {}
    boxes = _iter_boxes(terminal_boxes)  # type: ignore[arg-type]
    return {
        int(box.node): [port.port_id for port in box.ports]
        for box in boxes
        if hasattr(box, "ports")
    }


def _endpoint_port_coverage_target(
    node: int,
    available_ports_by_node: Mapping[int, Sequence[str]],
    node_degrees: Mapping[int, int],
    config: CandidateRouteConfig,
) -> int:
    port_count = len(available_ports_by_node.get(int(node), []))
    if port_count == 0:
        return 0
    degree = int(node_degrees.get(int(node), 0))
    base_target = max(int(config.required_endpoint_port_coverage), degree + 2 if degree > 3 else 0)
    return min(port_count, max(1, base_target))


def _grid_edge_distance_to_box(edge: Tuple[Coordinate, Coordinate], box: TerminalBox) -> int:
    return min(_point_distance_to_box(point, box) for point in edge)


def _point_distance_to_box(point: Coordinate, box: TerminalBox) -> int:
    x, y = point
    x_min, y_min, x_max, y_max = box.bbox
    dx = 0 if x_min <= x <= x_max else min(abs(x - x_min), abs(x - x_max))
    dy = 0 if y_min <= y <= y_max else min(abs(y - y_min), abs(y - y_max))
    return dx + dy


def _simplify_polyline(polyline: Sequence[Coordinate]) -> Tuple[Coordinate, ...]:
    deduped: List[Coordinate] = []
    for point in polyline:
        normalized = (int(point[0]), int(point[1]))
        if not deduped or deduped[-1] != normalized:
            deduped.append(normalized)

    simplified: List[Coordinate] = []
    for point in deduped:
        simplified.append(point)
        while len(simplified) >= 3:
            a, b, c = simplified[-3:]
            if (a[0] == b[0] == c[0]) or (a[1] == b[1] == c[1]):
                simplified.pop(-2)
            else:
                break
    return tuple(simplified)


def _first_non_endpoint_node_on_route(
    edge: Edge,
    polyline: Sequence[Coordinate],
    coords: Sequence[Coordinate],
) -> int | None:
    endpoint_nodes = {int(edge[0]), int(edge[1])}
    for node, coord in enumerate(coords):
        if node in endpoint_nodes:
            continue
        point = (int(coord[0]), int(coord[1]))
        for segment in zip(polyline, polyline[1:]):
            if _point_on_segment(point, segment[0], segment[1]):
                return node
    return None


def _point_on_segment(point: Coordinate, start: Coordinate, end: Coordinate) -> bool:
    if start[0] == end[0]:
        return point[0] == start[0] and min(start[1], end[1]) <= point[1] <= max(start[1], end[1])
    if start[1] == end[1]:
        return point[1] == start[1] and min(start[0], end[0]) <= point[0] <= max(start[0], end[0])
    return False


def _has_self_intersection(polyline: Sequence[Coordinate], track_step: int) -> bool:
    seen: Dict[Coordinate, int] = {}
    sequence_index = 0
    for segment_start, segment_end in zip(polyline, polyline[1:]):
        for point in _atomic_points(segment_start, segment_end, track_step):
            previous_index = seen.get(point)
            if previous_index is not None and previous_index < sequence_index - 1:
                return True
            seen[point] = sequence_index
            sequence_index += 1
    return False


def _atomic_points(start: Coordinate, end: Coordinate, track_step: int) -> List[Coordinate]:
    distance = path_length((start, end))
    if distance == 0:
        return [start]
    if distance % track_step != 0:
        raise ValueError("segment length must be a multiple of track_step")
    step_count = distance // track_step
    if start[0] == end[0]:
        step = track_step if end[1] > start[1] else -track_step
        return [(start[0], start[1] + index * step) for index in range(step_count + 1)]
    step = track_step if end[0] > start[0] else -track_step
    return [(start[0] + index * step, start[1]) for index in range(step_count + 1)]


def _outer_tracks(
    fixed_tracks: Sequence[int],
    grid_margin: int,
    outer_margin_levels: int,
    outer_ring_levels: Sequence[int] = (),
) -> List[int]:
    minimum = min(fixed_tracks)
    maximum = max(fixed_tracks)
    tracks: List[int] = []
    levels = sorted({int(level) for level in outer_ring_levels if int(level) > 0}) or list(range(1, outer_margin_levels + 1))
    for level in levels:
        margin = grid_margin * level
        tracks.extend([minimum - margin, maximum + margin])
    return sorted(tracks)


def _outer_ring_y_pairs(outer_y_tracks: Sequence[int]) -> List[Tuple[int, int, int]]:
    if len(outer_y_tracks) < 2:
        return []
    sorted_tracks = sorted(set(outer_y_tracks))
    pairs = []
    for index in range(len(sorted_tracks) // 2):
        pairs.append((index + 1, sorted_tracks[index], sorted_tracks[-index - 1]))
    return pairs


def _bend_count(polyline: Sequence[Coordinate]) -> int:
    bends = 0
    for a, b, c in zip(polyline, polyline[1:], polyline[2:]):
        if (a[0] == b[0] == c[0]) or (a[1] == b[1] == c[1]):
            continue
        bends += 1
    return bends


def _outside_penalty(polyline: Sequence[Coordinate], coords: Sequence[Coordinate]) -> int:
    xs = [point[0] for point in coords]
    ys = [point[1] for point in coords]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    return sum(
        1
        for point in polyline
        if point[0] < x_min or point[0] > x_max or point[1] < y_min or point[1] > y_max
    )


def _centerline_penalty(
    polyline: Sequence[Coordinate],
    fixed_xs: Sequence[int],
    fixed_ys: Sequence[int],
) -> int:
    fixed_x_set = set(fixed_xs)
    fixed_y_set = set(fixed_ys)
    penalty = 0
    for start, end in zip(polyline, polyline[1:]):
        if start[0] == end[0] and start[0] in fixed_x_set:
            penalty += 1
        if start[1] == end[1] and start[1] in fixed_y_set:
            penalty += 1
    return penalty


def _terminal_proximity_penalty(
    grid_vertices: Iterable[Coordinate],
    coords: Sequence[Coordinate],
    edge: Edge,
) -> int:
    endpoint_nodes = {int(edge[0]), int(edge[1])}
    fixed_points = [
        (int(point[0]), int(point[1]))
        for node, point in enumerate(coords)
        if node not in endpoint_nodes
    ]
    penalty = 0
    for vertex in grid_vertices:
        if any(abs(vertex[0] - fixed[0]) + abs(vertex[1] - fixed[1]) <= 1 for fixed in fixed_points):
            penalty += 1
    return penalty


def _node_degrees_with_zeroes(
    layer_edges: Sequence[Edge],
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox],
) -> Dict[int, int]:
    degrees = {box.node: 0 for box in _iter_boxes(terminal_boxes)}
    for left, right in layer_edges:
        degrees[int(left)] = degrees.get(int(left), 0) + 1
        degrees[int(right)] = degrees.get(int(right), 0) + 1
    return degrees


def _iter_boxes(terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox]) -> List[TerminalBox]:
    if isinstance(terminal_boxes, Mapping):
        return list(terminal_boxes.values())
    return list(terminal_boxes)


def _edge_key(edge: Edge) -> str:
    return f"({int(edge[0])},{int(edge[1])})"


def _edge_to_json(edge: Edge) -> List[int]:
    return [int(edge[0]), int(edge[1])]


def _point_to_json(point: Coordinate) -> List[int]:
    return [int(point[0]), int(point[1])]


def _grid_edge_to_json(edge: Tuple[Coordinate, Coordinate]) -> List[List[int]]:
    return [_point_to_json(edge[0]), _point_to_json(edge[1])]
