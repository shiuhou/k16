from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, is_dataclass, replace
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
from .terminal import Port, TerminalBox, build_terminal_boxes, compute_node_degrees, get_ports_for_node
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
    enable_pin_access_upgrade: bool = False
    terminal_escape_depths: Tuple[int, ...] = (1, 2, 3)
    terminal_lane_offsets: Tuple[int, ...] = (1, 2)
    preserve_pin_access_families_in_pruning: bool = False
    enable_terminal_stub_pattern_generation: bool = False
    terminal_escape_pattern_count_per_node: int = 8
    terminal_lane_depths: Tuple[int, ...] = (1, 2, 3, 4)
    preserve_terminal_pattern_candidates_in_pruning: bool = False
    enable_body_entry_dispersion: bool = False
    body_entry_lane_depths: Tuple[int, ...] = (2, 3, 4, 5)
    body_entry_lane_offsets: Tuple[int, ...] = (1, 2, 3)
    preserve_body_entry_patterns_in_pruning: bool = False
    body_entry_hotspot_penalty: float = 0.0
    enable_body_channel_dispersion: bool = False
    body_channel_offsets: Tuple[int, ...] = (2, 4, 6, 8)
    body_channel_depths: Tuple[int, ...] = (1, 2, 3)
    body_hotspot_penalty: float = 0.0
    preserve_body_channel_families_in_pruning: bool = False
    min_body_channel_patterns_per_edge: int = 2
    max_body_channel_candidates_per_edge: int = 24
    enable_conflict_aware_pruning: bool = False
    body_pressure_weight: float = 1.0
    pairwise_conflict_weight: float = 1.0
    funnel_hotspot_weight: float = 2.0
    preserve_low_conflict_body_channel_candidates: bool = False
    min_low_conflict_candidates_per_edge: int = 4
    max_conflict_aware_candidates_per_edge: int = 24
    enable_coordinated_body_channel_assignment: bool = False
    max_lane_assignments_per_layer: int = 1
    lane_assignment_strategy: str = "greedy"
    lane_capacity_penalty: float = 1.0
    funnel_reuse_penalty: float = 1.0
    body_vertex_reuse_penalty: float = 1.0
    preserve_lane_assignment_candidates_in_pruning: bool = False
    enable_body_skeleton_assignment: bool = False
    max_skeletons_per_edge: int = 20
    preserve_body_skeleton_candidates_in_pruning: bool = False
    filter_to_selected_body_skeleton: bool = False
    enable_actual_derived_skeleton_palette: bool = False
    actual_derived_template_file: str = ""
    max_actual_derived_skeletons_per_edge: int = 50
    preserve_actual_derived_skeletons_in_selection: bool = False
    enable_skeleton_constrained_routing: bool = False
    preserve_selected_skeleton_candidates_in_pruning: bool = False
    preserve_actual_replay_candidates_in_pruning: bool = True
    preserve_template_generated_skeleton_candidates_in_pruning: bool = True
    min_skeleton_candidates_per_edge: int = 1
    min_template_skeleton_candidates_per_edge: int = 1
    max_skeleton_realizations_per_edge: int = 8
    max_template_skeleton_realization_attempts: int = 32
    skeleton_candidate_score_bonus: float = 0.0
    skeleton_realization_template_file: str = ""
    skeleton_envelope_policy: str = "OFF"
    skeleton_envelope_radius: int = 0
    reject_body_resource_leakage: bool = False
    preserve_envelope_compliant_candidates_in_pruning: bool = False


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
    start_pin_side: str = ""
    end_pin_side: str = ""
    start_escape_lane: int = 0
    end_escape_lane: int = 0
    terminal_stub_vertices: Set[Coordinate] = field(default_factory=set)
    terminal_adjacent_vertices: Set[Coordinate] = field(default_factory=set)
    terminal_escape_direction: str = ""
    terminal_escape_depth: int = 0
    terminal_access_score: int = 0
    terminal_pattern_id: str = ""
    terminal_pattern_type: str = ""
    start_terminal_escape_signature: Dict[str, Any] = field(default_factory=dict)
    end_terminal_escape_signature: Dict[str, Any] = field(default_factory=dict)
    body_entry_pattern_id: str = ""
    body_entry_pattern_type: str = ""
    start_body_entry_signature: Dict[str, Any] = field(default_factory=dict)
    end_body_entry_signature: Dict[str, Any] = field(default_factory=dict)
    body_channel_id: str = ""
    body_channel_family: str = ""
    body_lane_axis: str = ""
    body_lane_coordinate: int = 0
    body_lane_offset: int = 0
    body_channel_depth: int = 0
    body_corridor_id: str = ""
    lane_assignment_id: str = ""
    body_channel_lane_id: str = ""
    body_skeleton_id: str = ""
    body_skeleton_family: str = ""
    skeleton_template_id: str = ""
    skeleton_realization_family: str = ""
    skeleton_match_score: float = 0.0
    skeleton_realization_waypoint_count: int = 0
    follows_selected_skeleton: bool = False
    skeleton_realization_failure_reason: str = ""
    replay_from_source_route: bool = False
    actual_replay_exact: bool = False
    body_skeleton_retention: bool = False
    skeleton_envelope_policy: str = "OFF"
    body_vertices_inside_envelope: Set[Coordinate] = field(default_factory=set)
    body_vertices_outside_envelope: Set[Coordinate] = field(default_factory=set)
    body_edges_outside_envelope: Set[Tuple[Coordinate, Coordinate]] = field(default_factory=set)
    envelope_compliant: bool = True
    leakage_reason: str = ""
    joint_option_id: str = ""
    connector_option_id: str = ""
    follows_joint_assignment: bool = False
    body_vertices: Set[Coordinate] = field(default_factory=set)
    body_hotspot_vertices_touched: Set[Coordinate] = field(default_factory=set)
    body_entry_vertex: Coordinate | None = None
    body_exit_vertex: Coordinate | None = None
    outer_lane_used: bool = False
    long_edge_body_route: bool = False
    body_vertex_count: int = 0
    body_hotspot_hit_count: int = 0
    terminal_to_body_funnel_hotspot_hit_count: int = 0
    body_entry_merge_hotspot_hit_count: int = 0
    body_channel_hotspot_hit_count: int = 0
    outer_lane_hotspot_hit_count: int = 0
    body_vertex_pressure_score: float = 0.0
    body_entry_funnel_score: float = 0.0
    total_body_pressure_score: float = 0.0
    pairwise_body_conflict_degree: int = 0
    pairwise_funnel_conflict_degree: int = 0
    pairwise_channel_conflict_degree: int = 0
    compatible_candidate_count_estimate: int = 0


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
    selected_body_skeleton_by_edge_override: Mapping[Any, Mapping[str, Any]] | None = None,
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
    normalized_layer_edges = [(int(edge[0]), int(edge[1])) for edge in layer_edges]
    coordinated_body_channel_report: Dict[str, Any] | None = None
    coordinated_edge_assignments: Dict[str, Dict[str, Any]] = {}
    if getattr(cfg, "enable_coordinated_body_channel_assignment", False):
        from . import body_channel_assignment as lane_assignment

        lane_palette = lane_assignment.build_body_channel_lane_palette(coords)
        edge_features = lane_assignment.classify_layer_edge_demands(normalized_layer_edges, coords)
        coordinated_body_channel_report = lane_assignment.assign_body_channels_for_layer(
            normalized_layer_edges,
            lane_palette,
            edge_features,
            hotspots={},
        )
        coordinated_edge_assignments = {
            str(edge_key): dict(data)
            for edge_key, data in coordinated_body_channel_report.get("edge_to_lane_assignment", {}).items()
        }
    body_skeleton_report: Dict[str, Any] | None = None
    selected_body_skeleton_by_edge: Dict[str, Dict[str, Any]] = {}
    if getattr(cfg, "enable_body_skeleton_assignment", False):
        from . import body_skeleton_assignment

        skeletons_by_edge = body_skeleton_assignment.generate_body_skeletons_for_layer(
            normalized_layer_edges,
            coords,
            max_skeletons_per_edge=int(getattr(cfg, "max_skeletons_per_edge", 20) or 20),
            config=cfg,
        )
        body_skeleton_report = body_skeleton_assignment.assign_body_skeletons_for_layer(
            normalized_layer_edges,
            skeletons_by_edge,
            body_skeleton_assignment.BodySkeletonAssignmentConfig(
                max_skeletons_per_edge=int(getattr(cfg, "max_skeletons_per_edge", 20) or 20),
                enable_actual_derived_skeleton_palette=bool(getattr(cfg, "enable_actual_derived_skeleton_palette", False)),
                actual_derived_template_file=str(getattr(cfg, "actual_derived_template_file", "") or ""),
                max_actual_derived_skeletons_per_edge=int(getattr(cfg, "max_actual_derived_skeletons_per_edge", 50) or 50),
                preserve_actual_derived_skeletons_in_selection=bool(getattr(cfg, "preserve_actual_derived_skeletons_in_selection", False)),
                enable_skeleton_constrained_routing=bool(getattr(cfg, "enable_skeleton_constrained_routing", False)),
            ),
        )
        selected_body_skeleton_by_edge = {
            str(edge_key): dict(data)
            for edge_key, data in body_skeleton_report.get("selected_skeleton_by_edge", {}).items()
        }
    if selected_body_skeleton_by_edge_override:
        for raw_edge, skeleton in selected_body_skeleton_by_edge_override.items():
            edge_key = _selected_skeleton_override_edge_key(raw_edge)
            if edge_key:
                selected_body_skeleton_by_edge[edge_key] = dict(skeleton)
    for edge in normalized_layer_edges:
        normalized_edge = (int(edge[0]), int(edge[1]))
        raw_route_options[normalized_edge] = generate_raw_route_options_for_edge(
            normalized_edge,
            coords,
            terminal_boxes,
            cfg,
            tracks,
            layer_edges=layer_edges,
            coordinated_lane_assignment=coordinated_edge_assignments.get(_edge_key(normalized_edge)),
            selected_body_skeleton=selected_body_skeleton_by_edge.get(_edge_key(normalized_edge)),
        )
    if getattr(cfg, "enable_conflict_aware_pruning", False) or candidate_diagnostics is not None:
        raw_route_options = annotate_conflict_aware_scores(raw_route_options, cfg)
    for normalized_edge in normalized_layer_edges:
        raw_options = raw_route_options.get(normalized_edge, [])
        options = balanced_prune_route_options(
            raw_options,
            cfg.max_routes_per_edge,
            normalized_edge,
            terminal_boxes,
            cfg,
            node_degrees=node_degrees,
            available_ports_by_node=available_ports_by_node,
        )
        route_options[normalized_edge] = options
    if candidate_diagnostics is not None:
        if coordinated_body_channel_report is not None:
            candidate_diagnostics["coordinated_body_channel"] = coordinated_body_channel_report
        if body_skeleton_report is not None:
            candidate_diagnostics["body_skeleton_assignment"] = body_skeleton_report
        candidate_diagnostics.update(
            build_candidate_diversity_report(
                normalized_edges=[(int(edge[0]), int(edge[1])) for edge in layer_edges],
                raw_route_options=raw_route_options,
                final_route_options=route_options,
                terminal_boxes=terminal_boxes,
                config=cfg,
                node_degrees=node_degrees,
                available_ports_by_node=available_ports_by_node,
                selected_skeleton_edge_keys=set(selected_body_skeleton_by_edge),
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
    layer_edges: Sequence[Edge] | None = None,
    coordinated_lane_assignment: Mapping[str, Any] | None = None,
    selected_body_skeleton: Mapping[str, Any] | None = None,
) -> List[RouteOption]:
    """Generate the unpruned legal candidate pool for one edge."""
    if edge[0] == edge[1]:
        return []

    routing_tracks = tracks or build_routing_tracks(coords, config)
    fixed_xs = sorted({int(point[0]) for point in coords})
    fixed_ys = sorted({int(point[1]) for point in coords})
    seen_polylines: Set[Any] = set()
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
            if getattr(config, "enable_pin_access_upgrade", False):
                candidate_polylines.extend(
                    _pin_access_upgrade_polylines(edge, start_port, end_port, coords, config)
                )
            if getattr(config, "enable_terminal_stub_pattern_generation", False):
                candidate_polylines.extend(
                    _terminal_pattern_polylines_for_edge(edge, start_port, end_port, coords, config, layer_edges)
                )
            if getattr(config, "enable_body_entry_dispersion", False):
                candidate_polylines.extend(
                    _body_entry_dispersion_polylines_for_edge(edge, start_port, end_port, coords, config, layer_edges)
                )
            if getattr(config, "enable_body_channel_dispersion", False):
                candidate_polylines.extend(
                    _body_channel_dispersion_polylines_for_edge(edge, start_port, end_port, coords, config)
                )
            if getattr(config, "enable_coordinated_body_channel_assignment", False) and coordinated_lane_assignment:
                candidate_polylines.extend(
                    _coordinated_body_channel_polylines_for_edge(
                        edge,
                        start_port,
                        end_port,
                        coords,
                        config,
                        coordinated_lane_assignment,
                    )
                )
            if (
                getattr(config, "enable_body_skeleton_assignment", False)
                and selected_body_skeleton
                and _actual_replay_ports_match(edge, start_port, end_port, selected_body_skeleton)
            ):
                replay_option = make_actual_replay_route_option(
                    selected_body_skeleton,
                    edge,
                    config,
                    coords=coords,
                    terminal_boxes=terminal_boxes,
                    start_port=start_port,
                    end_port=end_port,
                    fixed_xs=fixed_xs,
                    fixed_ys=fixed_ys,
                )
                if replay_option:
                    replay_option, accepted = _apply_skeleton_envelope(
                        replay_option,
                        selected_body_skeleton,
                        coords,
                        config,
                    )
                    if not accepted:
                        replay_option = None
                if replay_option:
                    replay_seen_key = (replay_option.resource_polyline, replay_option.route_family)
                    if replay_seen_key not in seen_polylines:
                        seen_polylines.add(replay_seen_key)
                        options.append(replay_option)
            if getattr(config, "enable_body_skeleton_assignment", False) and selected_body_skeleton:
                candidate_polylines.extend(
                    _body_skeleton_polylines_for_edge(
                        edge,
                        start_port,
                        end_port,
                        selected_body_skeleton,
                        skeleton_constrained=bool(getattr(config, "enable_skeleton_constrained_routing", False)),
                        coords=coords,
                        terminal_boxes=terminal_boxes,
                        config=config,
                        max_realizations=int(
                            getattr(config, "max_template_skeleton_realization_attempts", getattr(config, "max_skeleton_realizations_per_edge", 8))
                            if getattr(config, "enable_skeleton_constrained_routing", False)
                            else getattr(config, "max_skeleton_realizations_per_edge", 8)
                            or 8
                        ),
                    )
                )
            for item in candidate_polylines:
                route_family, polyline, terminal_pattern_id, terminal_pattern_type, body_entry_pattern_id, body_entry_pattern_type = _normalize_candidate_polyline_item(item)
                if terminal_pattern_id or body_entry_pattern_id or route_family.startswith("COORDINATED_BODY_CHANNEL") or route_family.startswith("BODY_SKELETON"):
                    seen_key = (polyline, terminal_pattern_id, body_entry_pattern_id, route_family)
                else:
                    seen_key = polyline
                if seen_key in seen_polylines:
                    continue
                seen_polylines.add(seen_key)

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
                    terminal_pattern_id=terminal_pattern_id,
                    terminal_pattern_type=terminal_pattern_type,
                    body_entry_pattern_id=body_entry_pattern_id,
                    body_entry_pattern_type=body_entry_pattern_type,
                )
                if selected_body_skeleton and option.follows_selected_skeleton:
                    option, accepted = _apply_skeleton_envelope(option, selected_body_skeleton, coords, config)
                    if not accepted:
                        continue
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


def is_resource_route_legal(
    edge: Edge,
    resource_polyline: Sequence[Coordinate],
    coords: Sequence[Coordinate],
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox],
    config: CandidateRouteConfig,
    *,
    preserve_collinear_points: bool = False,
) -> Dict[str, Any]:
    normalized = _dedupe_consecutive_points(resource_polyline) if preserve_collinear_points else _simplify_polyline(resource_polyline)
    if tuple(resource_polyline) != normalized:
        return {"valid": False, "reason": "polyline_not_simplified"}
    if len(normalized) < 2:
        return {"valid": False, "reason": "too_few_points"}
    if any(start == end for start, end in zip(normalized, normalized[1:])):
        return {"valid": False, "reason": "zero_length_segment"}
    if not validate_polyline(normalized):
        return {"valid": False, "reason": "non_manhattan_polyline"}
    if path_length(normalized) <= 0:
        return {"valid": False, "reason": "zero_length_route"}

    illegal_node = _first_non_endpoint_node_on_route(edge, normalized, coords)
    if illegal_node is not None:
        return {"valid": False, "reason": "fixed_node_pass_through", "illegal_node": illegal_node}

    if route_intersects_forbidden_terminal_box(normalized, edge, terminal_boxes):
        return {"valid": False, "reason": "terminal_box_intersection"}

    if _has_self_intersection(normalized, config.track_step):
        return {"valid": False, "reason": "self_intersection"}

    try:
        polyline_to_grid_edges(normalized, track_step=config.track_step)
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
    terminal_pattern_id: str = "",
    terminal_pattern_type: str = "",
    body_entry_pattern_id: str = "",
    body_entry_pattern_type: str = "",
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
    classified_vertices = classify_route_grid_vertices(
        grid_vertices,
        start_port,
        end_port,
        terminal_boxes,
        config.track_step,
    )
    body_vertices = set(grid_vertices) - classified_vertices["terminal_stub_vertices"] - classified_vertices["terminal_adjacent_vertices"]
    body_channel_metadata = _body_channel_metadata(
        edge,
        route_family,
        resource_polyline,
        body_vertices,
        classified_edges["body_grid_edges"],
        coords,
    )
    body_skeleton_metadata = _body_skeleton_metadata(route_family)
    access_metadata = _terminal_access_metadata(
        route_family,
        start_port,
        end_port,
        polyline,
    )
    terminal_access_score = _terminal_access_score(route_family, access_metadata)
    score = (
        length
        + 2 * bend_count
        + 5 * outside_penalty
        + 20 * centerline_penalty
        + 3 * terminal_proximity_penalty
        + terminal_access_score
    )
    body_skeleton_metadata = _body_skeleton_metadata(route_family)
    if body_skeleton_metadata["follows_selected_skeleton"]:
        score += int(getattr(config, "skeleton_candidate_score_bonus", 0.0) or 0)
    option = RouteOption(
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
        start_pin_side=start_port.side,
        end_pin_side=end_port.side,
        start_escape_lane=access_metadata["start_escape_lane"],
        end_escape_lane=access_metadata["end_escape_lane"],
        terminal_stub_vertices=classified_vertices["terminal_stub_vertices"],
        terminal_adjacent_vertices=classified_vertices["terminal_adjacent_vertices"],
        terminal_escape_direction=access_metadata["terminal_escape_direction"],
        terminal_escape_depth=access_metadata["terminal_escape_depth"],
        terminal_access_score=terminal_access_score,
        terminal_pattern_id=terminal_pattern_id,
        terminal_pattern_type=terminal_pattern_type,
        body_entry_pattern_id=body_entry_pattern_id,
        body_entry_pattern_type=body_entry_pattern_type,
        body_channel_id=body_channel_metadata["body_channel_id"],
        body_channel_family=body_channel_metadata["body_channel_family"],
        body_lane_axis=body_channel_metadata["body_lane_axis"],
        body_lane_coordinate=body_channel_metadata["body_lane_coordinate"],
        body_lane_offset=body_channel_metadata["body_lane_offset"],
        body_channel_depth=body_channel_metadata["body_channel_depth"],
        body_corridor_id=body_channel_metadata["body_corridor_id"],
        lane_assignment_id=body_channel_metadata["lane_assignment_id"],
        body_channel_lane_id=body_channel_metadata["body_channel_lane_id"],
        body_skeleton_id=body_skeleton_metadata["body_skeleton_id"],
        body_skeleton_family=body_skeleton_metadata["body_skeleton_family"],
        skeleton_template_id=body_skeleton_metadata["skeleton_template_id"],
        skeleton_realization_family=body_skeleton_metadata["skeleton_realization_family"],
        skeleton_match_score=body_skeleton_metadata["skeleton_match_score"],
        skeleton_realization_waypoint_count=body_skeleton_metadata["skeleton_realization_waypoint_count"],
        follows_selected_skeleton=body_skeleton_metadata["follows_selected_skeleton"],
        skeleton_realization_failure_reason=body_skeleton_metadata["skeleton_realization_failure_reason"],
        replay_from_source_route=route_family.startswith("SKELETON_REALIZATION_ACTUAL_REPLAY"),
        actual_replay_exact=route_family.startswith("SKELETON_REALIZATION_ACTUAL_REPLAY"),
        body_skeleton_retention=body_skeleton_metadata["follows_selected_skeleton"],
        body_vertices=body_vertices,
        body_hotspot_vertices_touched=body_channel_metadata["body_hotspot_vertices_touched"],
        body_entry_vertex=body_channel_metadata["body_entry_vertex"],
        body_exit_vertex=body_channel_metadata["body_exit_vertex"],
        outer_lane_used=body_channel_metadata["outer_lane_used"],
        long_edge_body_route=body_channel_metadata["long_edge_body_route"],
    )
    try:
        from .terminal_stub_compatibility import extract_terminal_escape_signature
        from .body_entry_compatibility import extract_body_entry_signature

        start_signature = extract_terminal_escape_signature(option, edge[0])
        end_signature = extract_terminal_escape_signature(option, edge[1])
        start_body_signature = extract_body_entry_signature(option, edge[0])
        end_body_signature = extract_body_entry_signature(option, edge[1])
        return RouteOption(
            **{
                **option.__dict__,
                "start_terminal_escape_signature": start_signature,
                "end_terminal_escape_signature": end_signature,
                "start_body_entry_signature": start_body_signature,
                "end_body_entry_signature": end_body_signature,
            }
        )
    except Exception:
        return option


def _apply_skeleton_envelope(
    option: RouteOption,
    selected_skeleton: Mapping[str, Any],
    coords: Sequence[Coordinate],
    config: CandidateRouteConfig,
) -> Tuple[RouteOption, bool]:
    policy = str(getattr(config, "skeleton_envelope_policy", "OFF") or "OFF").upper()
    if policy == "OFF" or not option.follows_selected_skeleton:
        return option, True
    from .macro_to_detailed import build_skeleton_envelope, evaluate_route_against_envelope

    envelope = build_skeleton_envelope(
        selected_skeleton,
        option.edge,
        coords,
        policy=policy,
        radius=int(getattr(config, "skeleton_envelope_radius", 0) or 0) or None,
    )
    report = evaluate_route_against_envelope(option.edge, option, selected_skeleton, coords, envelope)
    enriched = replace(
        option,
        skeleton_envelope_policy=policy,
        body_vertices_inside_envelope={tuple(point) for point in report["body_vertices_inside_envelope"]},
        body_vertices_outside_envelope={tuple(point) for point in report["body_vertices_outside_envelope"]},
        body_edges_outside_envelope={
            _canonical_grid_edge((tuple(edge[0]), tuple(edge[1])))
            for edge in report["body_edges_outside_envelope"]
        },
        envelope_compliant=bool(report["envelope_compliant"]),
        leakage_reason=str(report["leakage_reason"]),
    )
    if bool(getattr(config, "reject_body_resource_leakage", False)) and not enriched.envelope_compliant:
        return enriched, False
    return enriched, True


def _build_route_option_from_resource_polyline(
    edge: Edge,
    start_port: Port,
    end_port: Port,
    resource_polyline: Sequence[Coordinate],
    legality_report: Mapping[str, Any],
    coords: Sequence[Coordinate],
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox],
    fixed_xs: Sequence[int],
    fixed_ys: Sequence[int],
    config: CandidateRouteConfig,
    route_family: str,
) -> RouteOption:
    if route_family.startswith("SKELETON_REALIZATION_ACTUAL_REPLAY"):
        normalized_resource = _dedupe_consecutive_points(resource_polyline)
    else:
        normalized_resource = _simplify_polyline(resource_polyline)
    grid_edges = polyline_to_grid_edges(normalized_resource, track_step=config.track_step)
    grid_vertices = polyline_to_grid_vertices(normalized_resource, track_step=config.track_step)
    length = path_length(normalized_resource)
    bend_count = _bend_count(normalized_resource)
    outside_penalty = _outside_penalty(normalized_resource, coords)
    centerline_penalty = _centerline_penalty(normalized_resource, fixed_xs, fixed_ys)
    terminal_proximity_penalty = _terminal_proximity_penalty(
        grid_vertices,
        coords,
        edge,
    )
    classified_edges = classify_route_grid_edges(
        grid_edges,
        start_port,
        end_port,
        terminal_boxes,
        config.track_step,
    )
    classified_vertices = classify_route_grid_vertices(
        grid_vertices,
        start_port,
        end_port,
        terminal_boxes,
        config.track_step,
    )
    body_vertices = set(grid_vertices) - classified_vertices["terminal_stub_vertices"] - classified_vertices["terminal_adjacent_vertices"]
    body_channel_metadata = _body_channel_metadata(
        edge,
        route_family,
        normalized_resource,
        body_vertices,
        classified_edges["body_grid_edges"],
        coords,
    )
    body_skeleton_metadata = _body_skeleton_metadata(route_family)
    access_metadata = _terminal_access_metadata(
        route_family,
        start_port,
        end_port,
        normalized_resource,
    )
    terminal_access_score = _terminal_access_score(route_family, access_metadata)
    score = (
        length
        + 2 * bend_count
        + 5 * outside_penalty
        + 20 * centerline_penalty
        + 3 * terminal_proximity_penalty
        + terminal_access_score
    )
    if body_skeleton_metadata["follows_selected_skeleton"]:
        score += int(getattr(config, "skeleton_candidate_score_bonus", 0.0) or 0)
    return RouteOption(
        edge=edge,
        start_port=start_port,
        end_port=end_port,
        polyline=normalized_resource,
        grid_edges=grid_edges,
        grid_vertices=grid_vertices,
        used_ports=(start_port.port_id, end_port.port_id),
        length=length,
        bend_count=bend_count,
        outside_penalty=outside_penalty,
        score=score,
        legality_report=dict(legality_report),
        resource_polyline=normalized_resource,
        centerline_penalty=centerline_penalty,
        terminal_proximity_penalty=terminal_proximity_penalty,
        route_family=route_family,
        terminal_stub_edges=classified_edges["terminal_stub_edges"],
        terminal_adjacent_edges=classified_edges["terminal_adjacent_edges"],
        body_grid_edges=classified_edges["body_grid_edges"],
        start_pin_side=start_port.side,
        end_pin_side=end_port.side,
        start_escape_lane=access_metadata["start_escape_lane"],
        end_escape_lane=access_metadata["end_escape_lane"],
        terminal_stub_vertices=classified_vertices["terminal_stub_vertices"],
        terminal_adjacent_vertices=classified_vertices["terminal_adjacent_vertices"],
        terminal_escape_direction=access_metadata["terminal_escape_direction"],
        terminal_escape_depth=access_metadata["terminal_escape_depth"],
        terminal_access_score=terminal_access_score,
        body_channel_id=body_channel_metadata["body_channel_id"],
        body_channel_family=body_channel_metadata["body_channel_family"],
        body_lane_axis=body_channel_metadata["body_lane_axis"],
        body_lane_coordinate=body_channel_metadata["body_lane_coordinate"],
        body_lane_offset=body_channel_metadata["body_lane_offset"],
        body_channel_depth=body_channel_metadata["body_channel_depth"],
        body_corridor_id=body_channel_metadata["body_corridor_id"],
        body_channel_lane_id=body_channel_metadata["body_channel_lane_id"],
        body_skeleton_id=body_skeleton_metadata["body_skeleton_id"],
        body_skeleton_family=body_skeleton_metadata["body_skeleton_family"],
        skeleton_template_id=body_skeleton_metadata["skeleton_template_id"],
        skeleton_realization_family=body_skeleton_metadata["skeleton_realization_family"],
        skeleton_match_score=body_skeleton_metadata["skeleton_match_score"],
        skeleton_realization_waypoint_count=body_skeleton_metadata["skeleton_realization_waypoint_count"],
        follows_selected_skeleton=body_skeleton_metadata["follows_selected_skeleton"],
        replay_from_source_route=route_family.startswith("SKELETON_REALIZATION_ACTUAL_REPLAY"),
        actual_replay_exact=route_family.startswith("SKELETON_REALIZATION_ACTUAL_REPLAY"),
        body_skeleton_retention=body_skeleton_metadata["follows_selected_skeleton"],
        body_vertices=body_vertices,
        body_entry_vertex=body_channel_metadata["body_entry_vertex"],
        body_exit_vertex=body_channel_metadata["body_exit_vertex"],
        outer_lane_used=body_channel_metadata["outer_lane_used"],
        long_edge_body_route=body_channel_metadata["long_edge_body_route"],
        body_vertex_count=len(body_vertices),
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


def _pin_access_upgrade_polylines(
    edge: Edge,
    start_port: Port,
    end_port: Port,
    coords: Sequence[Coordinate],
    config: CandidateRouteConfig,
) -> List[Tuple[str, Tuple[Coordinate, ...]]]:
    """Generate pin-access fanout routes that separate terminal-adjacent vertices."""
    start = start_port.stub_end
    end = end_port.stub_end
    edge_length = path_length((coords[int(edge[0])], coords[int(edge[1])]))
    depths = tuple(int(depth) for depth in getattr(config, "terminal_escape_depths", (1, 2, 3)) if int(depth) > 0)
    lanes = tuple(int(offset) for offset in getattr(config, "terminal_lane_offsets", (1, 2)) if int(offset) > 0)
    raw: List[Tuple[str, Sequence[Coordinate]]] = []

    for depth in depths:
        for lane in lanes:
            lane_index = min(lane, 2)
            for start_shift, end_shift in ((lane, -lane), (-lane, lane)):
                start_path = _pin_escape_sequence(start_port, depth, start_shift)
                end_path = _pin_return_sequence(end_port, depth, end_shift)
                start_escape = start_path[-1]
                end_escape = end_path[0]
                raw.append(
                    (
                        f"PIN_ESCAPE_LANE_{start_port.side}{lane_index}",
                        (start, *start_path, (start_escape[0], end_escape[1]), *end_path, end),
                    )
                )
                raw.append(
                    (
                        f"PIN_ESCAPE_LANE_{end_port.side}{lane_index}",
                        (start, *start_path, (end_escape[0], start_escape[1]), *end_path, end),
                    )
                )

    for direction_name, shift in (("LEFT", 1), ("RIGHT", -1)):
        for depth in depths:
            lane = lanes[0] if lanes else 1
            start_tangent = _port_tangent_point(start_port, shift * lane)
            end_tangent = _port_tangent_point(end_port, -shift * lane)
            start_escape = _port_escape_point(start_port, depth, shift * lane)
            end_escape = _port_escape_point(end_port, depth, -shift * lane)
            raw.append(
                (
                    f"PIN_DOGLEG_{direction_name}",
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

    for step_count in (2, 3):
        if step_count not in depths:
            continue
        for lane in lanes or (1,):
            start_escape = _port_escape_point(start_port, step_count, lane)
            end_escape = _port_escape_point(end_port, step_count, -lane)
            raw.append(
                (
                    f"PIN_STUB_SEPARATION_{step_count}STEP",
                    (
                        start,
                        _port_tangent_point(start_port, lane),
                        start_escape,
                        (start_escape[0], end_escape[1]),
                        end_escape,
                        _port_tangent_point(end_port, -lane),
                        end,
                    ),
                )
            )

    if edge_length in {20, 30}:
        family = f"LENGTH{edge_length}_TERMINAL_ESCAPE"
        for depth in depths:
            for start_shift in (0, *(lanes or (1,))):
                for end_shift in (0, *((-lane for lane in lanes) or (-1,))):
                    start_path = _pin_escape_sequence(start_port, depth, int(start_shift))
                    end_path = _pin_return_sequence(end_port, depth, int(end_shift))
                    start_escape = start_path[-1]
                    end_escape = end_path[0]
                    raw.append(
                        (
                            family,
                            (start, *start_path, (start_escape[0], end_escape[1]), *end_path, end),
                        )
                    )
                    raw.append(
                        (
                            family,
                            (start, *start_path, (end_escape[0], start_escape[1]), *end_path, end),
                        )
                    )

    if edge_length >= 20:
        for depth in depths:
            for start_shift in (-(lanes[-1] if lanes else 1), lanes[-1] if lanes else 1):
                for end_shift in (-(lanes[0] if lanes else 1), lanes[0] if lanes else 1):
                    start_escape = _port_escape_point(start_port, depth, start_shift)
                    end_escape = _port_escape_point(end_port, depth, end_shift)
                    raw.append(
                        (
                            "LONG_EDGE_PIN_FANOUT",
                            (
                                start,
                                _port_tangent_point(start_port, start_shift),
                                start_escape,
                                (start_escape[0], end_escape[1]),
                                end_escape,
                                _port_tangent_point(end_port, end_shift),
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


def _terminal_pattern_polylines_for_edge(
    edge: Edge,
    start_port: Port,
    end_port: Port,
    coords: Sequence[Coordinate],
    config: CandidateRouteConfig,
    layer_edges: Sequence[Edge] | None,
) -> List[Tuple[str, Tuple[Coordinate, ...], str, str]]:
    """Generate terminal escape routes tagged with node-local compatibility patterns."""
    try:
        from .terminal_stub_compatibility import generate_terminal_escape_patterns
    except Exception:
        return []

    normalized_edges = [(int(item[0]), int(item[1])) for item in (layer_edges or [edge])]
    start_patterns = generate_terminal_escape_patterns(
        edge[0],
        [item for item in normalized_edges if edge[0] in item],
        coords,
        max_patterns=int(getattr(config, "terminal_escape_pattern_count_per_node", 8)),
    )
    end_patterns = generate_terminal_escape_patterns(
        edge[1],
        [item for item in normalized_edges if edge[1] in item],
        coords,
        max_patterns=int(getattr(config, "terminal_escape_pattern_count_per_node", 8)),
    )
    depths = tuple(int(depth) for depth in getattr(config, "terminal_lane_depths", (1, 2, 3, 4)) if int(depth) > 0)
    raw: List[Tuple[str, Sequence[Coordinate], str, str]] = []
    edge_key = f"({min(edge)},{max(edge)})"
    start = start_port.stub_end
    end = end_port.stub_end

    for start_pattern in start_patterns:
        start_assignment = start_pattern.get("assignments", {}).get(edge_key)
        if not start_assignment:
            continue
        for end_pattern in end_patterns:
            end_assignment = end_pattern.get("assignments", {}).get(edge_key)
            if not end_assignment:
                continue
            start_depth = int(start_assignment.get("escape_depth", 1))
            end_depth = int(end_assignment.get("escape_depth", 1))
            depth = max(1, min(max(depths) if depths else 4, max(start_depth, end_depth)))
            start_lane = int(start_assignment.get("escape_lane_id", 1))
            end_lane = int(end_assignment.get("escape_lane_id", 1))
            for start_shift, end_shift in ((start_lane, -end_lane), (-start_lane, end_lane)):
                start_path = _pin_escape_sequence(start_port, depth, start_shift)
                end_path = _pin_return_sequence(end_port, depth, end_shift)
                start_escape = start_path[-1]
                end_escape = end_path[0]
                pattern_type = str(start_pattern.get("pattern_type", "TERMINAL_PATTERN_OUTWARD_BIASED"))
                pattern_id = f"{start_pattern.get('pattern_id')}|{end_pattern.get('pattern_id')}"
                raw.append(
                    (
                        pattern_type,
                        (start, *start_path, (start_escape[0], end_escape[1]), *end_path, end),
                        pattern_id,
                        pattern_type,
                    )
                )
                raw.append(
                    (
                        str(end_pattern.get("pattern_type", pattern_type)),
                        (start, *start_path, (end_escape[0], start_escape[1]), *end_path, end),
                        pattern_id,
                        str(end_pattern.get("pattern_type", pattern_type)),
                    )
                )

    unique: List[Tuple[str, Tuple[Coordinate, ...], str, str]] = []
    seen: Set[Tuple[Coordinate, ...]] = set()
    for family, polyline, pattern_id, pattern_type in raw:
        simplified = _simplify_polyline(polyline)
        if simplified not in seen and len(simplified) >= 2:
            seen.add(simplified)
            unique.append((family, simplified, pattern_id, pattern_type))
    return unique


def _body_entry_dispersion_polylines_for_edge(
    edge: Edge,
    start_port: Port,
    end_port: Port,
    coords: Sequence[Coordinate],
    config: CandidateRouteConfig,
    layer_edges: Sequence[Edge] | None,
) -> List[Tuple[str, Tuple[Coordinate, ...], str, str, str, str]]:
    """Generate deeper terminal-to-body lane variants that split body entry vertices."""
    try:
        from .body_entry_compatibility import generate_body_entry_patterns
    except Exception:
        return []

    normalized_edges = [(int(item[0]), int(item[1])) for item in (layer_edges or [edge])]
    start_patterns = generate_body_entry_patterns(
        edge[0],
        [item for item in normalized_edges if edge[0] in item],
        coords,
        max_patterns=5,
    )
    end_patterns = generate_body_entry_patterns(
        edge[1],
        [item for item in normalized_edges if edge[1] in item],
        coords,
        max_patterns=5,
    )
    depths = tuple(int(depth) for depth in getattr(config, "body_entry_lane_depths", (2, 3, 4, 5)) if int(depth) > 0)
    offsets = tuple(int(offset) for offset in getattr(config, "body_entry_lane_offsets", (1, 2, 3)) if int(offset) > 0)
    edge_key = f"({min(edge)},{max(edge)})"
    start = start_port.stub_end
    end = end_port.stub_end
    raw: List[Tuple[str, Sequence[Coordinate], str, str, str, str]] = []

    for start_pattern in start_patterns:
        start_assignment = start_pattern.get("assignments", {}).get(edge_key)
        if not start_assignment:
            continue
        for end_pattern in end_patterns:
            end_assignment = end_pattern.get("assignments", {}).get(edge_key)
            if not end_assignment:
                continue
            start_depth = _select_body_depth(edge, coords, start_assignment, depths)
            end_depth = _select_body_depth(edge, coords, end_assignment, depths)
            start_lane = int(start_assignment.get("body_entry_lane_id", 1))
            end_lane = int(end_assignment.get("body_entry_lane_id", 1))
            start_shift = offsets[(start_lane - 1) % len(offsets)] if offsets else start_lane
            end_shift = offsets[(end_lane - 1) % len(offsets)] if offsets else end_lane
            pattern_type = str(start_pattern.get("pattern_type", "BODY_ENTRY_PATTERN_CLOCKWISE_SPLIT"))
            pattern_id = f"{start_pattern.get('pattern_id')}|{end_pattern.get('pattern_id')}"
            for start_sign, end_sign in ((1, -1), (-1, 1)):
                start_path = _pin_escape_sequence(start_port, start_depth, start_sign * start_shift)
                end_path = _pin_return_sequence(end_port, end_depth, end_sign * end_shift)
                start_entry = start_path[-1]
                end_entry = end_path[0]
                family = f"BODY_ENTRY_LANE_{start_port.side}{min(start_lane, 3)}"
                raw.append(
                    (
                        family,
                        (start, *start_path, (start_entry[0], end_entry[1]), *end_path, end),
                        "",
                        "",
                        pattern_id,
                        pattern_type,
                    )
                )
                raw.append(
                    (
                        f"BODY_ENTRY_LANE_{end_port.side}{min(end_lane, 3)}",
                        (start, *start_path, (end_entry[0], start_entry[1]), *end_path, end),
                        "",
                        "",
                        pattern_id,
                        str(end_pattern.get("pattern_type", pattern_type)),
                    )
                )

    edge_length = path_length((coords[int(edge[0])], coords[int(edge[1])]))
    extra_depth = max(depths) if depths else 5
    for direction_name, shift in (("LEFT", 1), ("RIGHT", -1)):
        for offset in offsets or (1,):
            start_path = _pin_escape_sequence(start_port, extra_depth if edge_length >= 20 else max(2, extra_depth - 1), shift * offset)
            end_path = _pin_return_sequence(end_port, extra_depth if edge_length >= 20 else max(2, extra_depth - 1), -shift * offset)
            start_entry = start_path[-1]
            end_entry = end_path[0]
            raw.append(
                (
                    f"BODY_ENTRY_FANOUT_{direction_name}",
                    (start, *start_path, (start_entry[0], end_entry[1]), *end_path, end),
                    "",
                    "",
                    f"fanout_{direction_name}_{offset}",
                    "BODY_ENTRY_PATTERN_STAGGERED_DEPTH_SPLIT",
                )
            )
            raw.append(
                (
                    "ENTRY_MERGE_AVOIDANCE_JOG",
                    (
                        start,
                        *start_path,
                        (start_entry[0] + shift, start_entry[1]),
                        (start_entry[0] + shift, end_entry[1]),
                        *end_path,
                        end,
                    ),
                    "",
                    "",
                    f"merge_avoid_{direction_name}_{offset}",
                    "BODY_ENTRY_PATTERN_OPPOSITE_SIDE_SPLIT",
                )
            )

    for depth in depths[:2] or (2, 3):
        start_entry = _port_escape_point(start_port, depth, offsets[-1] if offsets else 2)
        end_entry = _port_escape_point(end_port, depth + 1, -(offsets[-1] if offsets else 2))
        raw.append(("BODY_ENTRY_STAGGERED_CORRIDOR", (start, start_entry, (start_entry[0], end_entry[1]), end_entry, end), "", "", f"staggered_{depth}", "BODY_ENTRY_PATTERN_STAGGERED_DEPTH_SPLIT"))
        raw.append(("BODY_ENTRY_ARC_CORRIDOR", (start, (start_entry[0], start[1]), start_entry, (end_entry[0], start_entry[1]), end_entry, (end_entry[0], end[1]), end), "", "", f"arc_{depth}", "BODY_ENTRY_PATTERN_TARGET_QUADRANT_SPLIT"))
        raw.append(("FUNNEL_SPLIT_PATTERN", (start, start_entry, (start_entry[0], end_entry[1]), end_entry, end), "", "", f"funnel_split_{depth}", "BODY_ENTRY_PATTERN_CLOCKWISE_SPLIT"))

    unique: List[Tuple[str, Tuple[Coordinate, ...], str, str, str, str]] = []
    seen: Set[Tuple[Any, ...]] = set()
    for family, polyline, terminal_pattern_id, terminal_pattern_type, body_pattern_id, body_pattern_type in raw:
        simplified = _simplify_polyline(polyline)
        key = (simplified, body_pattern_id, family)
        if key not in seen and len(simplified) >= 2:
            seen.add(key)
            unique.append((family, simplified, terminal_pattern_id, terminal_pattern_type, body_pattern_id, body_pattern_type))
    return unique


def _body_channel_dispersion_polylines_for_edge(
    edge: Edge,
    start_port: Port,
    end_port: Port,
    coords: Sequence[Coordinate],
    config: CandidateRouteConfig,
) -> List[Tuple[str, Tuple[Coordinate, ...]]]:
    """Generate mid-grid lane variants after terminal/body-entry escape."""
    start_node, end_node = int(edge[0]), int(edge[1])
    node_start = (int(coords[start_node][0]), int(coords[start_node][1]))
    node_end = (int(coords[end_node][0]), int(coords[end_node][1]))
    edge_length = path_length((node_start, node_end))
    if edge_length < 20:
        return []

    offsets = tuple(int(offset) for offset in getattr(config, "body_channel_offsets", (2, 4, 6)) if int(offset) > 0)
    depths = tuple(int(depth) for depth in getattr(config, "body_channel_depths", (1, 2, 3)) if int(depth) > 0)
    if not offsets:
        offsets = (2, 4, 6)
    if not depths:
        depths = (1, 2, 3)
    max_candidates = int(getattr(config, "max_body_channel_candidates_per_edge", 24) or 24)
    start = start_port.stub_end
    end = end_port.stub_end
    mid_x = (start[0] + end[0]) // 2
    mid_y = (start[1] + end[1]) // 2
    raw: List[Tuple[str, Sequence[Coordinate]]] = []

    for index, offset in enumerate(offsets[:3]):
        level = index + 1
        up_y = mid_y + offset
        down_y = mid_y - offset
        left_x = mid_x - offset
        right_x = mid_x + offset
        raw.append((f"BODY_CHANNEL_HORIZONTAL_LANE_UP_{level}", (start, (start[0], up_y), (end[0], up_y), end)))
        raw.append((f"BODY_CHANNEL_HORIZONTAL_LANE_DOWN_{level}", (start, (start[0], down_y), (end[0], down_y), end)))
        raw.append((f"BODY_CHANNEL_VERTICAL_LANE_LEFT_{level}", (start, (left_x, start[1]), (left_x, end[1]), end)))
        raw.append((f"BODY_CHANNEL_VERTICAL_LANE_RIGHT_{level}", (start, (right_x, start[1]), (right_x, end[1]), end)))

    for depth in depths[:2]:
        offset = offsets[min(len(offsets) - 1, depth - 1)]
        h_y = mid_y + offset
        v_x = mid_x - offset
        raw.append(("BODY_CHANNEL_STAGGERED_H", (start, (start[0], h_y), (mid_x, h_y), (mid_x, h_y + depth), (end[0], h_y + depth), end)))
        raw.append(("BODY_CHANNEL_STAGGERED_V", (start, (v_x, start[1]), (v_x, mid_y), (v_x + depth, mid_y), (v_x + depth, end[1]), end)))
        raw.append(("BODY_CHANNEL_PARALLEL_TRACK", (start, (start[0], h_y), (mid_x, h_y), (mid_x, mid_y - offset), (end[0], mid_y - offset), end)))
        raw.append(("MIDGRID_DETOUR_ARC", (start, (start[0], h_y), (v_x, h_y), (v_x, end[1]), end)))
        raw.append(("MIDGRID_BOX_DETOUR", (start, (start[0], h_y), (v_x, h_y), (v_x, mid_y - offset), (end[0], mid_y - offset), end)))

    if edge_length >= 30:
        for offset in offsets[:2]:
            raw.append(("LONG_EDGE_BODY_CHANNEL", (start, (start[0], mid_y + offset), (mid_x, mid_y + offset), (mid_x, mid_y - offset), (end[0], mid_y - offset), end)))
            raw.append(("BODY_CHANNEL_HOTSPOT_AVOIDANCE", (start, (start[0], mid_y - offset), (mid_x + offset, mid_y - offset), (mid_x + offset, mid_y + offset), (end[0], mid_y + offset), end)))

    unique: List[Tuple[str, Tuple[Coordinate, ...]]] = []
    seen: Set[Tuple[Coordinate, ...]] = set()
    for family, polyline in raw:
        simplified = _simplify_polyline(polyline)
        if simplified not in seen and len(simplified) >= 2:
            seen.add(simplified)
            unique.append((family, simplified))
        if len(unique) >= max_candidates:
            break
    return unique


def _coordinated_body_channel_polylines_for_edge(
    edge: Edge,
    start_port: Port,
    end_port: Port,
    coords: Sequence[Coordinate],
    config: CandidateRouteConfig,
    lane_assignment: Mapping[str, Any],
) -> List[Tuple[str, Tuple[Coordinate, ...]]]:
    """Generate route candidates that honor a layer-level macro lane assignment."""
    del config
    start = start_port.stub_end
    end = end_port.stub_end
    lane_id = str(lane_assignment.get("lane_id") or lane_assignment.get("body_channel_lane_id") or "unassigned")
    assignment_id = str(lane_assignment.get("lane_assignment_id") or "assignment_unknown")
    lane_type = str(lane_assignment.get("lane_type") or "MIXED_DETOUR")
    axis = str(lane_assignment.get("axis") or "mixed")
    coordinate = int(lane_assignment.get("coordinate", 0) or 0)
    family = f"COORDINATED_BODY_CHANNEL__{assignment_id}__{lane_id}__{lane_type}"
    start_node, end_node = int(edge[0]), int(edge[1])
    node_start = (int(coords[start_node][0]), int(coords[start_node][1]))
    node_end = (int(coords[end_node][0]), int(coords[end_node][1]))
    mid_x = (node_start[0] + node_end[0]) // 2
    mid_y = (node_start[1] + node_end[1]) // 2
    polylines: List[Tuple[str, Sequence[Coordinate]]] = []
    if axis == "horizontal":
        lane_y = coordinate
        polylines.append((family, (start, (start[0], lane_y), (end[0], lane_y), end)))
        polylines.append((family, (start, (mid_x, start[1]), (mid_x, lane_y), (end[0], lane_y), end)))
    elif axis == "vertical":
        lane_x = coordinate
        polylines.append((family, (start, (lane_x, start[1]), (lane_x, end[1]), end)))
        polylines.append((family, (start, (start[0], mid_y), (lane_x, mid_y), (lane_x, end[1]), end)))
    else:
        offset = int(lane_assignment.get("offset", 4) or 4)
        lane_x = mid_x + offset
        lane_y = mid_y - offset
        if lane_type == "PERIMETER":
            lane_x = min(node_start[0], node_end[0]) - abs(offset)
            lane_y = min(node_start[1], node_end[1]) - abs(offset)
        polylines.append((family, (start, (start[0], lane_y), (lane_x, lane_y), (lane_x, end[1]), end)))
        polylines.append((family, (start, (lane_x, start[1]), (lane_x, lane_y), (end[0], lane_y), end)))

    unique: List[Tuple[str, Tuple[Coordinate, ...]]] = []
    seen: Set[Tuple[Coordinate, ...]] = set()
    for route_family, polyline in polylines:
        simplified = _simplify_polyline(polyline)
        if simplified not in seen and len(simplified) >= 2:
            seen.add(simplified)
            unique.append((route_family, simplified))
    return unique


def _body_skeleton_polylines_for_edge(
    edge: Edge,
    start_port: Port,
    end_port: Port,
    selected_body_skeleton: Mapping[str, Any],
    *,
    skeleton_constrained: bool = False,
    coords: Sequence[Coordinate] | None = None,
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox] | None = None,
    config: CandidateRouteConfig | None = None,
    max_realizations: int = 8,
) -> List[Tuple[str, Tuple[Coordinate, ...]]]:
    skeleton_id = str(selected_body_skeleton.get("skeleton_id") or "skeleton_unknown")
    skeleton_family = str(selected_body_skeleton.get("skeleton_family") or "BODY_SKELETON_ROUTE")
    lane_id = str(selected_body_skeleton.get("body_channel_lane_id") or "body_lane_unknown")
    template_id = str(selected_body_skeleton.get("skeleton_template_id") or "")
    entry_raw = selected_body_skeleton.get("body_entry_vertex")
    exit_raw = selected_body_skeleton.get("body_exit_vertex")
    if not _point_like(entry_raw) or not _point_like(exit_raw):
        return []
    entry = (int(entry_raw[0]), int(entry_raw[1]))
    exit_vertex = (int(exit_raw[0]), int(exit_raw[1]))
    start = start_port.stub_end
    end = end_port.stub_end
    actual_replay = _actual_replay_polyline_for_edge(edge, start, end, selected_body_skeleton)
    if actual_replay:
        family = f"SKELETON_REALIZATION_ACTUAL_REPLAY__{skeleton_id}__{skeleton_family}__{lane_id}__{template_id}__{len(actual_replay)}"
        return [(family, actual_replay)]
    legacy_family = f"BODY_SKELETON__{skeleton_id}__{skeleton_family}__{lane_id}"
    if skeleton_constrained:
        route_config = config or CandidateRouteConfig()
        body_variants = _template_skeleton_body_path_variants(
            selected_body_skeleton,
            start,
            end,
            fallback_entry=entry,
            fallback_exit=exit_vertex,
            edge=edge,
            coords=coords or (),
            terminal_boxes=terminal_boxes,
            config=route_config,
            max_variants=4,
        )
        polylines = []
        attempt_limit = max(1, max_realizations)
        for body_index, ordered_points in enumerate(body_variants):
            route_entry = ordered_points[0]
            route_exit = ordered_points[-1]
            body_family = (
                "TEMPLATE_GENERATED_SKELETON_FOLLOW"
                if body_index == 0
                else "TEMPLATE_GENERATED_SKELETON_FOLLOW_BODY_PATH_REPAIRED"
            )
            entry_variants = _terminal_connection_variants(
                start,
                route_entry,
                start_port.side,
                edge=edge,
                coords=coords or (),
                terminal_boxes=terminal_boxes,
                config=route_config,
                max_variants=4,
            )
            exit_variants = _terminal_connection_variants(
                end,
                route_exit,
                end_port.side,
                edge=edge,
                coords=coords or (),
                terminal_boxes=terminal_boxes,
                config=route_config,
                max_variants=4,
                reverse_from_terminal=True,
            )
            for entry_index, entry_path in enumerate(entry_variants):
                for exit_index, exit_path in enumerate(exit_variants):
                    if len(polylines) >= attempt_limit:
                        break
                    realization_family = body_family
                    if entry_index or exit_index:
                        realization_family = "TEMPLATE_GENERATED_SKELETON_FOLLOW_ENTRY_EXIT_REPAIRED"
                    family = f"{realization_family}__{skeleton_id}__{skeleton_family}__{lane_id}__{template_id}__{len(ordered_points)}"
                    polyline = (*entry_path[:-1], *ordered_points, *exit_path[1:])
                    polylines.append((family, polyline))
                if len(polylines) >= attempt_limit:
                    break
            if len(polylines) >= attempt_limit:
                break
    else:
        ordered_points = _ordered_template_skeleton_points(
            selected_body_skeleton,
            start,
            end,
            fallback_entry=entry,
            fallback_exit=exit_vertex,
        )
        if not ordered_points:
            ordered_points = (entry, exit_vertex)
        route_entry = ordered_points[0]
        route_exit = ordered_points[-1]
        polylines = [
            (legacy_family, (start, (start[0], route_entry[1]), route_entry, route_exit, (end[0], route_exit[1]), end)),
            (legacy_family, (start, (route_entry[0], start[1]), route_entry, route_exit, (route_exit[0], end[1]), end)),
        ]
    unique: List[Tuple[str, Tuple[Coordinate, ...]]] = []
    seen: Set[Tuple[Coordinate, ...]] = set()
    for route_family, polyline in polylines:
        simplified = _simplify_polyline(polyline)
        if simplified not in seen and len(simplified) >= 2:
            seen.add(simplified)
            unique.append((route_family, simplified))
        if len(unique) >= max(1, max_realizations):
            break
    return unique


def template_generated_skeleton_candidate_polylines(
    edge: Edge,
    selected_skeleton: Mapping[str, Any],
    start_port: Port,
    end_port: Port,
    coords: Sequence[Coordinate],
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox],
    config: CandidateRouteConfig,
) -> List[Tuple[str, Tuple[Coordinate, ...]]]:
    """Return bounded template-generated skeleton realization attempts before legality filtering."""
    return _body_skeleton_polylines_for_edge(
        edge,
        start_port,
        end_port,
        selected_skeleton,
        skeleton_constrained=True,
        coords=coords,
        terminal_boxes=terminal_boxes,
        config=config,
        max_realizations=int(getattr(config, "max_template_skeleton_realization_attempts", 32) or 32),
    )


def make_template_generated_skeleton_route_options(
    edge: Edge,
    selected_skeleton: Mapping[str, Any],
    coords: Sequence[Coordinate],
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox],
    config: CandidateRouteConfig,
) -> List[RouteOption]:
    fixed_xs = sorted({int(point[0]) for point in coords})
    fixed_ys = sorted({int(point[1]) for point in coords})
    options: List[RouteOption] = []
    for start_port in get_ports_for_node(terminal_boxes, edge[0]):
        for end_port in get_ports_for_node(terminal_boxes, edge[1]):
            for route_family, polyline in _body_skeleton_polylines_for_edge(
                edge,
                start_port,
                end_port,
                selected_skeleton,
                skeleton_constrained=True,
                coords=coords,
                terminal_boxes=terminal_boxes,
                config=config,
                max_realizations=int(getattr(config, "max_template_skeleton_realization_attempts", getattr(config, "max_skeleton_realizations_per_edge", 8)) or 8),
            ):
                if not route_family.startswith("TEMPLATE_GENERATED_SKELETON_FOLLOW") and not route_family.startswith("SKELETON_REALIZATION"):
                    continue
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
                option, accepted = _apply_skeleton_envelope(option, selected_skeleton, coords, config)
                if accepted:
                    options.append(option)
    return _sorted_route_options(options)


def diagnose_template_generated_skeleton_route_failure(
    edge: Edge,
    selected_skeleton: Mapping[str, Any] | None,
    coords: Sequence[Coordinate],
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox],
    config: CandidateRouteConfig,
) -> Dict[str, Any]:
    """Explain why a selected template-generated skeleton failed realization."""
    if not selected_skeleton:
        return {
            "failure_reason": "NO_SELECTED_SKELETON",
            "verifier_reason": "",
            "verifier_message": "No selected skeleton was provided for this edge.",
        }
    if not selected_skeleton.get("body_entry_vertex") or not selected_skeleton.get("body_exit_vertex"):
        return {
            "failure_reason": "ENTRY_CONNECTION_FAILED",
            "verifier_reason": "missing_entry_or_exit",
            "verifier_message": "Selected skeleton is missing body_entry_vertex or body_exit_vertex.",
        }
    if not (
        selected_skeleton.get("ordered_body_waypoints")
        or selected_skeleton.get("skeleton_polyline_points")
        or selected_skeleton.get("body_grid_edges")
    ):
        return {
            "failure_reason": "BODY_PATH_ORDERING_FAILED",
            "verifier_reason": "missing_ordered_geometry",
            "verifier_message": "Selected skeleton has no ordered waypoints, polyline points, or body grid edges.",
        }

    attempts: List[Dict[str, Any]] = []
    valid_attempt_seen = False
    generated_any = False
    fixed_xs = sorted({int(point[0]) for point in coords})
    fixed_ys = sorted({int(point[1]) for point in coords})
    attempt_limit = max(1, int(getattr(config, "max_template_skeleton_realization_attempts", 32) or 32))
    for start_port in get_ports_for_node(terminal_boxes, edge[0]):
        for end_port in get_ports_for_node(terminal_boxes, edge[1]):
            if len(attempts) >= attempt_limit:
                break
            candidate_polylines = template_generated_skeleton_candidate_polylines(
                edge,
                selected_skeleton,
                start_port,
                end_port,
                coords,
                terminal_boxes,
                config,
            )
            generated_any = generated_any or bool(candidate_polylines)
            for route_family, polyline in candidate_polylines:
                if len(attempts) >= attempt_limit:
                    break
                legality_report = is_route_legal(edge, start_port, end_port, polyline, coords, terminal_boxes, config)
                if legality_report.get("valid"):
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
                    option, envelope_accepted = _apply_skeleton_envelope(option, selected_skeleton, coords, config)
                    if not envelope_accepted:
                        attempts.append(
                            {
                                "failure_reason": option.leakage_reason or "NO_ENVELOPE_COMPLIANT_REALIZATION",
                                "route_family": route_family,
                                "route_points": _points_to_json(polyline),
                                "verifier_reason": "skeleton_envelope",
                                "verifier_message": option.leakage_reason or "NO_ENVELOPE_COMPLIANT_REALIZATION",
                            }
                        )
                        continue
                    valid_attempt_seen = True
                    attempts.append(
                        {
                            "failure_reason": "OK",
                            "route_family": route_family,
                            "route_points": _points_to_json(polyline),
                            "verifier_reason": "OK",
                        }
                    )
                    continue
                rejected_segment = _rejected_segment(polyline, legality_report, coords)
                mapped = _map_skeleton_legality_reason(
                    legality_report,
                    selected_skeleton=selected_skeleton,
                    start_port=start_port,
                    end_port=end_port,
                    rejected_segment=rejected_segment,
                )
                attempts.append(
                    {
                        "failure_reason": mapped,
                        "route_family": route_family,
                        "route_points": _points_to_json(polyline),
                        "rejected_segment": rejected_segment,
                        "verifier_reason": legality_report.get("reason", ""),
                        "verifier_message": legality_report.get("detail") or legality_report.get("reason", ""),
                        "illegal_node": legality_report.get("illegal_node"),
                    }
                )
        if len(attempts) >= attempt_limit:
            break
    if valid_attempt_seen:
        return {
            "failure_reason": "OK",
            "attempt_count": len(attempts),
            "attempts": attempts[:8],
        }
    if not generated_any:
        reason = "BODY_PATH_DISCONNECTED" if _skeleton_grid_edges(selected_skeleton) else "BODY_PATH_ORDERING_FAILED"
        return {
            "failure_reason": reason,
            "attempt_count": 0,
            "attempts": [],
            "verifier_reason": "no_realization_attempts",
            "verifier_message": "No template-generated skeleton realization polylines were generated.",
        }
    histogram = Counter(str(attempt.get("failure_reason")) for attempt in attempts)
    primary = histogram.most_common(1)[0][0] if histogram else "UNKNOWN_LEGALITY_REJECT"
    first = next((attempt for attempt in attempts if attempt.get("failure_reason") == primary), attempts[0] if attempts else {})
    return {
        "failure_reason": primary,
        "failure_reason_histogram": dict(histogram.most_common()),
        "attempt_count": len(attempts),
        "attempts": attempts[:8],
        "route_family": first.get("route_family", ""),
        "route_points": first.get("route_points", []),
        "rejected_segment": first.get("rejected_segment"),
        "verifier_reason": first.get("verifier_reason", ""),
        "verifier_message": first.get("verifier_message", ""),
        "illegal_node": first.get("illegal_node"),
    }


def _map_skeleton_legality_reason(
    legality_report: Mapping[str, Any],
    *,
    selected_skeleton: Mapping[str, Any] | None = None,
    start_port: Port | None = None,
    end_port: Port | None = None,
    rejected_segment: Sequence[Sequence[int]] | None = None,
) -> str:
    reason = str(legality_report.get("reason") or "")
    if reason == "fixed_node_pass_through":
        return _fixed_node_failure_reason(
            selected_skeleton,
            start_port,
            end_port,
            rejected_segment,
        )
    return {
        "stub_endpoint_mismatch": "ENDPOINT_MISMATCH",
        "duplicate_port": "ENDPOINT_MISMATCH",
        "polyline_not_simplified": "DUPLICATE_OR_ZERO_LENGTH_SEGMENT",
        "too_few_points": "DUPLICATE_OR_ZERO_LENGTH_SEGMENT",
        "zero_length_segment": "DUPLICATE_OR_ZERO_LENGTH_SEGMENT",
        "zero_length_route": "DUPLICATE_OR_ZERO_LENGTH_SEGMENT",
        "non_manhattan_polyline": "NON_MANHATTAN_SEGMENT",
        "terminal_box_intersection": "TERMINAL_BOX_VIOLATION",
        "self_intersection": "SELF_INTERSECTION",
        "resourceization_failed": "RESOURCE_EXTRACTION_FAILED",
    }.get(reason, "UNKNOWN_LEGALITY_REJECT")


def _fixed_node_failure_reason(
    selected_skeleton: Mapping[str, Any] | None,
    start_port: Port | None,
    end_port: Port | None,
    rejected_segment: Sequence[Sequence[int]] | None,
) -> str:
    segment = _json_segment_to_coordinates(rejected_segment)
    if not segment:
        return "PASSES_THROUGH_FIXED_NODE"
    start, end = segment
    if selected_skeleton:
        body_points = _raw_selected_skeleton_points(selected_skeleton)
        for body_start, body_end in zip(body_points, body_points[1:]):
            if _axis_segments_overlap(start, end, body_start, body_end):
                return "BODY_SEGMENT_PASSES_FIXED_NODE"
    if start_port and (start_port.stub_end in segment):
        return "ENTRY_SEGMENT_PASSES_FIXED_NODE"
    if end_port and (end_port.stub_end in segment):
        return "EXIT_SEGMENT_PASSES_FIXED_NODE"
    return "PASSES_THROUGH_FIXED_NODE"


def _raw_selected_skeleton_points(selected_skeleton: Mapping[str, Any]) -> Tuple[Coordinate, ...]:
    raw_points = (
        selected_skeleton.get("skeleton_polyline_points")
        or selected_skeleton.get("ordered_body_waypoints")
        or ()
    )
    points = tuple((int(point[0]), int(point[1])) for point in raw_points if _point_like(point))
    if len(points) >= 2:
        return _dedupe_consecutive_points(points)
    return tuple(point for edge in _skeleton_grid_edges(selected_skeleton) for point in edge)


def _json_segment_to_coordinates(segment: Sequence[Sequence[int]] | None) -> Tuple[Coordinate, Coordinate] | None:
    if not segment or len(segment) != 2 or not _point_like(segment[0]) or not _point_like(segment[1]):
        return None
    return (
        (int(segment[0][0]), int(segment[0][1])),
        (int(segment[1][0]), int(segment[1][1])),
    )


def _axis_segments_overlap(a: Coordinate, b: Coordinate, c: Coordinate, d: Coordinate) -> bool:
    if a[0] == b[0] == c[0] == d[0]:
        return max(min(a[1], b[1]), min(c[1], d[1])) <= min(max(a[1], b[1]), max(c[1], d[1]))
    if a[1] == b[1] == c[1] == d[1]:
        return max(min(a[0], b[0]), min(c[0], d[0])) <= min(max(a[0], b[0]), max(c[0], d[0]))
    return False


def _rejected_segment(
    polyline: Sequence[Coordinate],
    legality_report: Mapping[str, Any],
    coords: Sequence[Coordinate],
) -> List[List[int]] | None:
    points = tuple((int(point[0]), int(point[1])) for point in polyline if _point_like(point))
    reason = str(legality_report.get("reason") or "")
    if len(points) < 2:
        return None
    if reason in {"zero_length_segment", "polyline_not_simplified"}:
        for a, b in zip(points, points[1:]):
            if a == b:
                return [_point_to_json(a), _point_to_json(b)]
    if reason == "non_manhattan_polyline":
        for a, b in zip(points, points[1:]):
            if a[0] != b[0] and a[1] != b[1]:
                return [_point_to_json(a), _point_to_json(b)]
    if reason == "fixed_node_pass_through":
        illegal_node = legality_report.get("illegal_node")
        if isinstance(illegal_node, int) and 0 <= illegal_node < len(coords):
            coord = (int(coords[illegal_node][0]), int(coords[illegal_node][1]))
            for a, b in zip(points, points[1:]):
                if _point_on_axis_segment(coord, a, b):
                    return [_point_to_json(a), _point_to_json(b)]
    return [_point_to_json(points[0]), _point_to_json(points[1])]


def _point_on_axis_segment(point: Coordinate, start: Coordinate, end: Coordinate) -> bool:
    if start[0] == end[0] == point[0]:
        y0, y1 = sorted((start[1], end[1]))
        return y0 <= point[1] <= y1
    if start[1] == end[1] == point[1]:
        x0, x1 = sorted((start[0], end[0]))
        return x0 <= point[0] <= x1
    return False


def _ordered_template_skeleton_points(
    selected_body_skeleton: Mapping[str, Any],
    start: Coordinate,
    end: Coordinate,
    *,
    fallback_entry: Coordinate,
    fallback_exit: Coordinate,
) -> Tuple[Coordinate, ...]:
    raw_points = (
        selected_body_skeleton.get("skeleton_polyline_points")
        or selected_body_skeleton.get("ordered_body_waypoints")
        or ()
    )
    points = tuple((int(point[0]), int(point[1])) for point in raw_points if _point_like(point))
    if len(points) < 2:
        points = _ordered_points_from_skeleton_grid_edges(
            selected_body_skeleton,
            start,
            end,
            fallback_entry=fallback_entry,
            fallback_exit=fallback_exit,
        )
    if not points:
        return ()
    if path_length((start, points[0])) + path_length((points[-1], end)) > path_length((start, points[-1])) + path_length((points[0], end)):
        points = tuple(reversed(points))
    return _dedupe_consecutive_points(points)


def _template_skeleton_body_path_variants(
    selected_body_skeleton: Mapping[str, Any],
    start: Coordinate,
    end: Coordinate,
    *,
    fallback_entry: Coordinate,
    fallback_exit: Coordinate,
    edge: Edge,
    coords: Sequence[Coordinate],
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox] | None,
    config: CandidateRouteConfig,
    max_variants: int = 4,
) -> Tuple[Tuple[Coordinate, ...], ...]:
    variants: List[Tuple[Coordinate, ...]] = []

    raw_points = (
        selected_body_skeleton.get("skeleton_polyline_points")
        or selected_body_skeleton.get("ordered_body_waypoints")
        or ()
    )
    points = tuple((int(point[0]), int(point[1])) for point in raw_points if _point_like(point))
    if len(points) >= 2:
        variants.append(_orient_skeleton_points(points, start, end))

    grid_edges = _skeleton_grid_edges(selected_body_skeleton)
    vertices = _skeleton_vertices(selected_body_skeleton, grid_edges)
    if grid_edges and vertices:
        endpoint_pairs = _body_path_endpoint_pairs(vertices, grid_edges, start, end, fallback_entry, fallback_exit)
        for entry, exit_vertex in endpoint_pairs:
            path = _shortest_path_on_grid_edges(grid_edges, entry, exit_vertex)
            if not path:
                continue
            variants.append(_orient_skeleton_points(path, start, end))

    if not variants and fallback_entry != fallback_exit:
        variants.append(_orient_skeleton_points((fallback_entry, fallback_exit), start, end))

    repaired_variants: List[Tuple[Coordinate, ...]] = []
    for raw_variant in variants:
        repaired_variants.extend(
            fixed_node_aware_polyline_variants(
                raw_variant,
                edge,
                coords,
                terminal_boxes,
                config,
                max_variants=max_variants,
            )
        )

    unique: Dict[Tuple[Coordinate, ...], Tuple[int, int, int]] = {}
    target_edges = set(grid_edges)
    for raw_variant in repaired_variants:
        variant = _dedupe_consecutive_points(raw_variant)
        if len(variant) < 2:
            continue
        variant_edges = {
            _canonical_grid_edge((a, b))
            for a, b in zip(variant, variant[1:])
            if a != b and (a[0] == b[0] or a[1] == b[1])
        }
        coverage = len(variant_edges & target_edges)
        score = (-coverage, _bend_count(variant), path_length(variant))
        if variant not in unique or score < unique[variant]:
            unique[variant] = score
    return tuple(sorted(unique, key=lambda item: unique[item])[: max(1, max_variants)])


def _orient_skeleton_points(points: Sequence[Coordinate], start: Coordinate, end: Coordinate) -> Tuple[Coordinate, ...]:
    normalized = _dedupe_consecutive_points(points)
    if len(normalized) < 2:
        return normalized
    forward = path_length((start, normalized[0])) + path_length((normalized[-1], end))
    backward = path_length((start, normalized[-1])) + path_length((normalized[0], end))
    return tuple(reversed(normalized)) if backward < forward else normalized


def _skeleton_grid_edges(selected_body_skeleton: Mapping[str, Any]) -> Set[Tuple[Coordinate, Coordinate]]:
    grid_edges: Set[Tuple[Coordinate, Coordinate]] = set()
    for raw_edge in selected_body_skeleton.get("body_grid_edges") or ():
        if not isinstance(raw_edge, (list, tuple)) or len(raw_edge) != 2:
            continue
        a, b = raw_edge
        if _point_like(a) and _point_like(b):
            point_a = (int(a[0]), int(a[1]))
            point_b = (int(b[0]), int(b[1]))
            if point_a != point_b and (point_a[0] == point_b[0] or point_a[1] == point_b[1]):
                grid_edges.add(_canonical_grid_edge((point_a, point_b)))
    return grid_edges


def _skeleton_vertices(
    selected_body_skeleton: Mapping[str, Any],
    grid_edges: Set[Tuple[Coordinate, Coordinate]],
) -> Set[Coordinate]:
    vertices = {vertex for edge in grid_edges for vertex in edge}
    for point in selected_body_skeleton.get("body_vertices") or ():
        if _point_like(point):
            vertices.add((int(point[0]), int(point[1])))
    return vertices


def _body_path_endpoint_pairs(
    vertices: Set[Coordinate],
    grid_edges: Set[Tuple[Coordinate, Coordinate]],
    start: Coordinate,
    end: Coordinate,
    fallback_entry: Coordinate,
    fallback_exit: Coordinate,
) -> List[Tuple[Coordinate, Coordinate]]:
    adjacency: Dict[Coordinate, Set[Coordinate]] = {}
    for a, b in grid_edges:
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)
    leaves = [vertex for vertex in vertices if len(adjacency.get(vertex, set())) <= 1]
    entry_candidates = _unique_points(
        [
            fallback_entry,
            *sorted(vertices, key=lambda point: (path_length((start, point)), point))[:4],
            *sorted(leaves, key=lambda point: (path_length((start, point)), point))[:4],
        ]
    )
    exit_candidates = _unique_points(
        [
            fallback_exit,
            *sorted(vertices, key=lambda point: (path_length((point, end)), point))[:4],
            *sorted(leaves, key=lambda point: (path_length((point, end)), point))[:4],
        ]
    )
    pairs: List[Tuple[Coordinate, Coordinate]] = []
    for entry in entry_candidates:
        for exit_vertex in exit_candidates:
            if entry != exit_vertex:
                pairs.append((entry, exit_vertex))
    pairs.sort(key=lambda pair: (path_length((start, pair[0])) + path_length((pair[1], end)), pair))
    return pairs[:24]


def _unique_points(points: Sequence[Coordinate]) -> List[Coordinate]:
    result: List[Coordinate] = []
    seen: Set[Coordinate] = set()
    for point in points:
        if not _point_like(point):
            continue
        normalized = (int(point[0]), int(point[1]))
        if normalized not in seen:
            seen.add(normalized)
            result.append(normalized)
    return result


def _terminal_connection_variants(
    terminal_point: Coordinate,
    body_point: Coordinate,
    side: str,
    *,
    edge: Edge,
    coords: Sequence[Coordinate],
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox] | None,
    config: CandidateRouteConfig,
    max_variants: int = 4,
    reverse_from_terminal: bool = False,
) -> List[Tuple[Coordinate, ...]]:
    """Build Manhattan connector variants between a terminal stub end and a body vertex."""
    if terminal_point == body_point:
        return [(terminal_point,)]
    polylines: List[Tuple[Coordinate, ...]] = [
        (terminal_point, (terminal_point[0], body_point[1]), body_point),
        (terminal_point, (body_point[0], terminal_point[1]), body_point),
    ]
    normal = _side_unit_vector(side)
    for depth in (1, 2, 3):
        if normal[1]:
            lane_y = terminal_point[1] + normal[1] * depth
            polylines.append((terminal_point, (terminal_point[0], lane_y), (body_point[0], lane_y), body_point))
        if normal[0]:
            lane_x = terminal_point[0] + normal[0] * depth
            polylines.append((terminal_point, (lane_x, terminal_point[1]), (lane_x, body_point[1]), body_point))
    repaired_polylines: List[Tuple[Coordinate, ...]] = []
    for polyline in polylines:
        repaired_polylines.extend(
            fixed_node_aware_polyline_variants(
                polyline,
                edge,
                coords,
                terminal_boxes,
                config,
                max_variants=max_variants,
            )
        )

    unique: List[Tuple[Coordinate, ...]] = []
    seen: Set[Tuple[Coordinate, ...]] = set()
    for polyline in repaired_polylines:
        simplified = _simplify_polyline(polyline)
        if reverse_from_terminal:
            simplified = tuple(reversed(simplified))
        if simplified not in seen and len(simplified) >= 2:
            seen.add(simplified)
            unique.append(simplified)
        if len(unique) >= max(1, max_variants):
            break
    return unique


def fixed_node_aware_segment_variants(
    start: Coordinate,
    end: Coordinate,
    edge: Edge,
    coords: Sequence[Coordinate],
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox] | None,
    config: CandidateRouteConfig,
    *,
    max_variants: int = 6,
) -> List[Tuple[Coordinate, ...]]:
    """Return direct or bounded dogleg variants that avoid non-endpoint fixed nodes."""
    start = (int(start[0]), int(start[1]))
    end = (int(end[0]), int(end[1]))
    if start == end or (start[0] != end[0] and start[1] != end[1]):
        return [(start, end)]
    blocked = [
        (int(coord[0]), int(coord[1]))
        for node, coord in enumerate(coords)
        if node not in {int(edge[0]), int(edge[1])} and _point_on_axis_segment((int(coord[0]), int(coord[1])), start, end)
    ]
    if not blocked:
        return [(start, end)]

    step = max(1, int(config.track_step))
    variants: List[Tuple[Coordinate, ...]] = []
    for distance in (step, 2 * step, 3 * step):
        for sign in (-1, 1):
            if start[1] == end[1]:
                lane = start[1] + sign * distance
                candidate = (start, (start[0], lane), (end[0], lane), end)
            else:
                lane = start[0] + sign * distance
                candidate = (start, (lane, start[1]), (lane, end[1]), end)
            simplified = _simplify_polyline(candidate)
            if _first_non_endpoint_node_on_route(edge, simplified, coords) is not None:
                continue
            if terminal_boxes is not None and route_intersects_forbidden_terminal_box(simplified, edge, terminal_boxes):
                continue
            if simplified not in variants:
                variants.append(simplified)
            if len(variants) >= max(1, max_variants):
                return variants
    return variants


def fixed_node_aware_polyline_variants(
    polyline: Sequence[Coordinate],
    edge: Edge,
    coords: Sequence[Coordinate],
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox] | None,
    config: CandidateRouteConfig,
    *,
    max_variants: int = 6,
) -> List[Tuple[Coordinate, ...]]:
    """Repair each axis-aligned segment with a bounded Cartesian product of doglegs."""
    points = _dedupe_consecutive_points(polyline)
    if len(points) < 2:
        return []
    variants: List[Tuple[Coordinate, ...]] = [(points[0],)]
    for start, end in zip(points, points[1:]):
        segment_variants = fixed_node_aware_segment_variants(
            start,
            end,
            edge,
            coords,
            terminal_boxes,
            config,
            max_variants=max_variants,
        )
        if not segment_variants:
            return []
        expanded: List[Tuple[Coordinate, ...]] = []
        for prefix in variants:
            for segment in segment_variants:
                expanded.append(_simplify_polyline((*prefix, *segment[1:])))
                if len(expanded) >= max(1, max_variants):
                    break
            if len(expanded) >= max(1, max_variants):
                break
        variants = expanded
    return variants


def _side_unit_vector(side: str) -> Coordinate:
    if side == "N":
        return (0, 1)
    if side == "S":
        return (0, -1)
    if side == "E":
        return (1, 0)
    if side == "W":
        return (-1, 0)
    return (0, 0)


def _ordered_points_from_skeleton_grid_edges(
    selected_body_skeleton: Mapping[str, Any],
    start: Coordinate,
    end: Coordinate,
    *,
    fallback_entry: Coordinate,
    fallback_exit: Coordinate,
) -> Tuple[Coordinate, ...]:
    grid_edges = _skeleton_grid_edges(selected_body_skeleton)
    vertices = _skeleton_vertices(selected_body_skeleton, grid_edges)
    if not vertices:
        return ()
    entry = min(vertices, key=lambda point: (path_length((start, point)), point))
    exit_vertex = min(vertices - {entry} if len(vertices) > 1 else vertices, key=lambda point: (path_length((point, end)), point))
    path = _shortest_path_on_grid_edges(grid_edges, entry, exit_vertex)
    if path:
        return path
    return _dedupe_consecutive_points((fallback_entry, fallback_exit))


def _shortest_path_on_grid_edges(
    grid_edges: Set[Tuple[Coordinate, Coordinate]],
    start: Coordinate,
    end: Coordinate,
) -> Tuple[Coordinate, ...]:
    if start == end:
        return (start,)
    adjacency: Dict[Coordinate, Set[Coordinate]] = {}
    for a, b in grid_edges:
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)
    queue: List[Tuple[Coordinate, ...]] = [(start,)]
    seen = {start}
    while queue:
        path = queue.pop(0)
        for neighbor in sorted(adjacency.get(path[-1], ())):
            if neighbor in seen:
                continue
            next_path = (*path, neighbor)
            if neighbor == end:
                return next_path
            seen.add(neighbor)
            queue.append(next_path)
    return ()


def _actual_replay_polyline_for_edge(
    edge: Edge,
    start_stub: Coordinate,
    end_stub: Coordinate,
    selected_body_skeleton: Mapping[str, Any],
) -> Tuple[Coordinate, ...] | None:
    raw_points = selected_body_skeleton.get("full_route_points_ordered") or ()
    if not raw_points:
        return None
    points = tuple((int(point[0]), int(point[1])) for point in raw_points if _point_like(point))
    if len(points) < 2:
        return None

    source_edge_raw = selected_body_skeleton.get("source_edge") or selected_body_skeleton.get("edge") or edge
    if _point_like(source_edge_raw):
        source_edge = (int(source_edge_raw[0]), int(source_edge_raw[1]))
        if source_edge == (int(edge[1]), int(edge[0])):
            points = tuple(reversed(points))
    if points[0] == start_stub and points[-1] == end_stub:
        return _dedupe_consecutive_points(points)
    if points[0] == end_stub and points[-1] == start_stub:
        reversed_points = tuple(reversed(points))
        if reversed_points[0] == start_stub and reversed_points[-1] == end_stub:
            return _dedupe_consecutive_points(reversed_points)
    return None


def make_actual_replay_route_option(
    selected_actual_skeleton: Mapping[str, Any],
    edge: Edge,
    config: CandidateRouteConfig,
    *,
    coords: Sequence[Coordinate] = GRID_COORDS,
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox] | None = None,
    start_port: Port | None = None,
    end_port: Port | None = None,
    fixed_xs: Sequence[int] | None = None,
    fixed_ys: Sequence[int] | None = None,
) -> RouteOption | None:
    """Create an exact replay candidate from a stored selected-route resource polyline."""
    normalized_edge = (int(edge[0]), int(edge[1]))
    boxes = terminal_boxes or build_terminal_boxes(coords, [normalized_edge], config)
    xs = tuple(fixed_xs) if fixed_xs is not None else tuple(sorted({int(point[0]) for point in coords}))
    ys = tuple(fixed_ys) if fixed_ys is not None else tuple(sorted({int(point[1]) for point in coords}))

    start_ports = [start_port] if start_port is not None else list(get_ports_for_node(boxes, normalized_edge[0]))
    end_ports = [end_port] if end_port is not None else list(get_ports_for_node(boxes, normalized_edge[1]))
    for candidate_start in start_ports:
        for candidate_end in end_ports:
            if candidate_start is None or candidate_end is None:
                continue
            if candidate_start.port_id == candidate_end.port_id:
                continue
            if not _actual_replay_ports_match(normalized_edge, candidate_start, candidate_end, selected_actual_skeleton):
                continue
            replay_resource_polyline = _actual_replay_polyline_for_edge(
                normalized_edge,
                candidate_start.coord,
                candidate_end.coord,
                selected_actual_skeleton,
            )
            if not replay_resource_polyline:
                continue
            replay_family = _actual_replay_family(selected_actual_skeleton, len(replay_resource_polyline))
            legality_report = is_resource_route_legal(
                normalized_edge,
                replay_resource_polyline,
                coords,
                boxes,
                config,
                preserve_collinear_points=True,
            )
            if not legality_report["valid"]:
                continue
            return _build_route_option_from_resource_polyline(
                normalized_edge,
                candidate_start,
                candidate_end,
                replay_resource_polyline,
                legality_report,
                coords,
                boxes,
                xs,
                ys,
                config,
                replay_family,
            )
    return None


def _actual_replay_expected_port_ids(
    edge: Edge,
    selected_body_skeleton: Mapping[str, Any],
) -> Tuple[str, str]:
    start_id = str(
        selected_body_skeleton.get("start_port_id")
        or selected_body_skeleton.get("start_port")
        or ""
    )
    end_id = str(
        selected_body_skeleton.get("end_port_id")
        or selected_body_skeleton.get("end_port")
        or ""
    )
    source_edge_raw = selected_body_skeleton.get("source_edge") or selected_body_skeleton.get("edge") or edge
    if _point_like(source_edge_raw):
        source_edge = (int(source_edge_raw[0]), int(source_edge_raw[1]))
        if source_edge == (int(edge[1]), int(edge[0])):
            return end_id, start_id
    return start_id, end_id


def _actual_replay_ports_match(
    edge: Edge,
    start_port: Port,
    end_port: Port,
    selected_body_skeleton: Mapping[str, Any],
) -> bool:
    expected_start, expected_end = _actual_replay_expected_port_ids(edge, selected_body_skeleton)
    if expected_start and start_port.port_id != expected_start:
        return False
    if expected_end and end_port.port_id != expected_end:
        return False
    return True


def _actual_replay_family(selected_body_skeleton: Mapping[str, Any], waypoint_count: int) -> str:
    skeleton_id = str(selected_body_skeleton.get("skeleton_id") or "skeleton_unknown")
    skeleton_family = str(selected_body_skeleton.get("skeleton_family") or "BODY_SKELETON_ROUTE")
    lane_id = str(selected_body_skeleton.get("body_channel_lane_id") or "body_lane_unknown")
    template_id = str(selected_body_skeleton.get("skeleton_template_id") or selected_body_skeleton.get("skeleton_id") or "")
    return f"SKELETON_REALIZATION_ACTUAL_REPLAY__{skeleton_id}__{skeleton_family}__{lane_id}__{template_id}__{waypoint_count}"


def _select_body_depth(
    edge: Edge,
    coords: Sequence[Coordinate],
    assignment: Mapping[str, Any],
    depths: Sequence[int],
) -> int:
    if not depths:
        return int(assignment.get("body_entry_depth", 3))
    edge_length = path_length((coords[int(edge[0])], coords[int(edge[1])]))
    preferred = int(assignment.get("body_entry_depth", depths[0]))
    if edge_length >= 30:
        preferred = max(preferred, depths[-1])
    elif edge_length >= 20:
        preferred = max(preferred, depths[min(len(depths) - 1, 2)])
    return min(max(preferred, depths[0]), depths[-1])


def _is_body_channel_family(route_family: str) -> bool:
    return (
        route_family.startswith("BODY_CHANNEL_")
        or route_family.startswith("MIDGRID_")
        or route_family.startswith("COORDINATED_BODY_CHANNEL")
        or route_family.startswith("BODY_SKELETON")
        or route_family.startswith("SKELETON_REALIZATION")
        or route_family.startswith("ACTUAL_DERIVED_SKELETON_FOLLOW")
        or route_family.startswith("TEMPLATE_GENERATED_SKELETON_FOLLOW")
        or route_family == "LONG_EDGE_BODY_CHANNEL"
    )


def _body_channel_metadata(
    edge: Edge,
    route_family: str,
    resource_polyline: Sequence[Coordinate],
    body_vertices: Set[Coordinate],
    body_grid_edges: Set[Tuple[Coordinate, Coordinate]],
    coords: Sequence[Coordinate],
) -> Dict[str, Any]:
    coordinated = _coordinated_body_channel_metadata(route_family)
    lane_axis = "mixed"
    lane_coordinate = 0
    if coordinated:
        lane_axis = str(coordinated.get("axis") or "mixed")
        lane_coordinate = int(coordinated.get("coordinate", 0) or 0)
        if lane_coordinate == 0 and body_vertices:
            if lane_axis == "horizontal":
                ys = [point[1] for point in body_vertices]
                lane_coordinate = sorted(ys)[len(ys) // 2]
            elif lane_axis == "vertical":
                xs = [point[0] for point in body_vertices]
                lane_coordinate = sorted(xs)[len(xs) // 2]
    elif "HORIZONTAL" in route_family or route_family.endswith("_H"):
        lane_axis = "horizontal"
        ys = [point[1] for point in body_vertices]
        lane_coordinate = sorted(ys)[len(ys) // 2] if ys else 0
    elif "VERTICAL" in route_family or route_family.endswith("_V"):
        lane_axis = "vertical"
        xs = [point[0] for point in body_vertices]
        lane_coordinate = sorted(xs)[len(xs) // 2] if xs else 0
    elif body_grid_edges:
        horizontal = sum(1 for a, b in body_grid_edges if a[1] == b[1])
        vertical = sum(1 for a, b in body_grid_edges if a[0] == b[0])
        if horizontal > vertical:
            lane_axis = "horizontal"
            ys = [point[1] for point in body_vertices]
            lane_coordinate = sorted(ys)[len(ys) // 2] if ys else 0
        elif vertical > horizontal:
            lane_axis = "vertical"
            xs = [point[0] for point in body_vertices]
            lane_coordinate = sorted(xs)[len(xs) // 2] if xs else 0
    edge_length = path_length((coords[int(edge[0])], coords[int(edge[1])]))
    node_mid_x = (int(coords[int(edge[0])][0]) + int(coords[int(edge[1])][0])) // 2
    node_mid_y = (int(coords[int(edge[0])][1]) + int(coords[int(edge[1])][1])) // 2
    offset = abs(lane_coordinate - (node_mid_y if lane_axis == "horizontal" else node_mid_x)) if lane_coordinate else 0
    body_points = [point for point in resource_polyline if point in body_vertices]
    entry_vertex = body_points[0] if body_points else None
    exit_vertex = body_points[-1] if body_points else None
    body_channel_family = route_family if _is_body_channel_family(route_family) else ""
    body_channel_id = f"{body_channel_family}:{lane_axis}:{lane_coordinate}:{offset}" if body_channel_family else ""
    lane_assignment_id = str(coordinated.get("lane_assignment_id", "")) if coordinated else ""
    body_channel_lane_id = str(coordinated.get("body_channel_lane_id", "")) if coordinated else ""
    if body_channel_lane_id:
        body_channel_id = f"{body_channel_family}:{body_channel_lane_id}:{lane_axis}:{lane_coordinate}:{offset}"
    return {
        "body_channel_id": body_channel_id,
        "body_channel_family": body_channel_family,
        "body_lane_axis": lane_axis if body_channel_family else "",
        "body_lane_coordinate": int(lane_coordinate or 0),
        "body_lane_offset": int(offset or 0),
        "body_channel_depth": max(1, min(3, int(offset // 2) if offset else 0)) if body_channel_family else 0,
        "body_corridor_id": f"{lane_axis}_{lane_coordinate}" if body_channel_family else "",
        "lane_assignment_id": lane_assignment_id,
        "body_channel_lane_id": body_channel_lane_id,
        "body_hotspot_vertices_touched": set(),
        "body_entry_vertex": entry_vertex,
        "body_exit_vertex": exit_vertex,
        "outer_lane_used": route_family.startswith("OUTER_RING") or route_family == "PERIMETER",
        "long_edge_body_route": bool(edge_length >= 20 and body_channel_family),
    }


def _coordinated_body_channel_metadata(route_family: str) -> Dict[str, Any]:
    if not route_family.startswith("COORDINATED_BODY_CHANNEL"):
        return {}
    parts = route_family.split("__", 3)
    if len(parts) < 4:
        return {"lane_assignment_id": "", "body_channel_lane_id": "", "lane_type": ""}
    _, assignment_id, lane_id, lane_type = parts
    axis = "mixed"
    if lane_id.startswith("H_"):
        axis = "horizontal"
    elif lane_id.startswith("V_"):
        axis = "vertical"
    return {
        "lane_assignment_id": assignment_id,
        "body_channel_lane_id": lane_id,
        "lane_type": lane_type,
        "axis": axis,
    }


def _body_skeleton_metadata(route_family: str) -> Dict[str, str]:
    if not (
        route_family.startswith("BODY_SKELETON")
        or route_family.startswith("SKELETON_REALIZATION")
        or route_family.startswith("ACTUAL_DERIVED_SKELETON_FOLLOW")
        or route_family.startswith("TEMPLATE_GENERATED_SKELETON_FOLLOW")
    ):
        return {
            "body_skeleton_id": "",
            "body_skeleton_family": "",
            "skeleton_template_id": "",
            "skeleton_realization_family": "",
            "skeleton_match_score": 0.0,
            "skeleton_realization_waypoint_count": 0,
            "follows_selected_skeleton": False,
            "skeleton_realization_failure_reason": "",
        }
    parts = route_family.split("__")
    if len(parts) < 3:
        return {
            "body_skeleton_id": "",
            "body_skeleton_family": "BODY_SKELETON",
            "skeleton_template_id": "",
            "skeleton_realization_family": parts[0],
            "skeleton_match_score": 0.0,
            "skeleton_realization_waypoint_count": 0,
            "follows_selected_skeleton": (
                route_family.startswith("SKELETON_REALIZATION")
                or route_family.startswith("ACTUAL_DERIVED_SKELETON_FOLLOW")
                or route_family.startswith("TEMPLATE_GENERATED_SKELETON_FOLLOW")
            ),
            "skeleton_realization_failure_reason": "",
        }
    waypoint_count = 0
    if len(parts) >= 6:
        try:
            waypoint_count = int(parts[5])
        except ValueError:
            waypoint_count = 0
    return {
        "body_skeleton_id": parts[1],
        "body_skeleton_family": parts[2],
        "skeleton_template_id": parts[4] if len(parts) >= 5 else "",
        "skeleton_realization_family": parts[0],
        "skeleton_match_score": 1.0 if route_family.startswith(("ACTUAL_DERIVED_SKELETON_FOLLOW", "TEMPLATE_GENERATED_SKELETON_FOLLOW")) else 0.75,
        "skeleton_realization_waypoint_count": waypoint_count,
        "follows_selected_skeleton": (
            route_family.startswith("SKELETON_REALIZATION")
            or route_family.startswith("ACTUAL_DERIVED_SKELETON_FOLLOW")
            or route_family.startswith("TEMPLATE_GENERATED_SKELETON_FOLLOW")
        ),
        "skeleton_realization_failure_reason": "",
    }


def _normalize_candidate_polyline_item(item: Any) -> Tuple[str, Tuple[Coordinate, ...], str, str, str, str]:
    if len(item) == 2:
        family, polyline = item
        return str(family), tuple(polyline), "", "", "", ""
    if len(item) == 4:
        family, polyline, pattern_id, pattern_type = item
        return str(family), tuple(polyline), str(pattern_id), str(pattern_type), "", ""
    family, polyline, terminal_pattern_id, terminal_pattern_type, body_entry_pattern_id, body_entry_pattern_type = item
    return str(family), tuple(polyline), str(terminal_pattern_id), str(terminal_pattern_type), str(body_entry_pattern_id), str(body_entry_pattern_type)


def compute_body_pressure_score(
    option: Any,
    *,
    hotspot_vertices: Iterable[Coordinate] = (),
    funnel_hotspots: Iterable[Coordinate] = (),
    body_entry_merge_hotspots: Iterable[Coordinate] = (),
    body_channel_hotspots: Iterable[str] = (),
    outer_lane_hotspots: Iterable[str] = (),
    config: CandidateRouteConfig | None = None,
) -> Dict[str, float | int]:
    """Compute diagnostic body-grid pressure for a route candidate."""
    cfg = config or CandidateRouteConfig()
    body_vertices = {tuple(vertex) for vertex in getattr(option, "body_vertices", set())}
    hotspot_set = {tuple(vertex) for vertex in hotspot_vertices}
    funnel_set = {tuple(vertex) for vertex in funnel_hotspots}
    merge_set = {tuple(vertex) for vertex in body_entry_merge_hotspots}
    channel_hotspot_set = {str(item) for item in body_channel_hotspots}
    outer_hotspot_set = {str(item) for item in outer_lane_hotspots}
    entry_vertices = {
        tuple(vertex)
        for vertex in (getattr(option, "body_entry_vertex", None), getattr(option, "body_exit_vertex", None))
        if vertex is not None
    }
    channel_ids = {
        str(value)
        for value in (getattr(option, "body_channel_id", ""), getattr(option, "body_corridor_id", ""))
        if value
    }
    body_hotspot_hit_count = len(body_vertices & hotspot_set)
    funnel_hit_count = len(entry_vertices & funnel_set)
    merge_hit_count = len(entry_vertices & merge_set)
    channel_hit_count = len(channel_ids & channel_hotspot_set)
    outer_hit_count = len(channel_ids & outer_hotspot_set)
    body_score = len(body_vertices) + 5 * body_hotspot_hit_count
    funnel_score = float(getattr(cfg, "funnel_hotspot_weight", 2.0)) * (funnel_hit_count + merge_hit_count)
    total_score = (
        float(getattr(cfg, "body_pressure_weight", 1.0)) * body_score
        + funnel_score
        + 4 * channel_hit_count
        + 2 * outer_hit_count
    )
    return {
        "body_vertex_count": len(body_vertices),
        "body_hotspot_hit_count": body_hotspot_hit_count,
        "terminal_to_body_funnel_hotspot_hit_count": funnel_hit_count,
        "body_entry_merge_hotspot_hit_count": merge_hit_count,
        "body_channel_hotspot_hit_count": channel_hit_count,
        "outer_lane_hotspot_hit_count": outer_hit_count,
        "body_vertex_pressure_score": float(body_score),
        "body_entry_funnel_score": float(funnel_score),
        "total_body_pressure_score": float(total_score),
    }


def annotate_conflict_aware_scores(
    route_options: Mapping[Edge, Sequence[Any]],
    config: CandidateRouteConfig | None = None,
) -> Dict[Edge, List[Any]]:
    """Annotate route candidates with approximate body/funnel/channel pressure."""
    cfg = config or CandidateRouteConfig()
    normalized: Dict[Edge, List[Any]] = {
        (int(edge[0]), int(edge[1])): list(options)
        for edge, options in route_options.items()
    }
    all_options = [option for options in normalized.values() for option in options]
    body_vertex_counts: Counter[Coordinate] = Counter()
    funnel_counts: Counter[Coordinate] = Counter()
    channel_counts: Counter[str] = Counter()
    for option in all_options:
        body_vertex_counts.update({tuple(vertex) for vertex in getattr(option, "body_vertices", set())})
        for vertex in (getattr(option, "body_entry_vertex", None), getattr(option, "body_exit_vertex", None)):
            if vertex is not None:
                funnel_counts[tuple(vertex)] += 1
        channel_id = str(getattr(option, "body_channel_id", "") or getattr(option, "body_corridor_id", ""))
        if channel_id:
            channel_counts[channel_id] += 1

    hotspot_vertices = {vertex for vertex, count in body_vertex_counts.items() if count > 1}
    funnel_hotspots = {vertex for vertex, count in funnel_counts.items() if count > 1}
    channel_hotspots = {channel for channel, count in channel_counts.items() if count > 1}
    annotated: Dict[Edge, List[Any]] = {}
    for edge, options in normalized.items():
        edge_annotated: List[Any] = []
        for option in options:
            pressure = compute_body_pressure_score(
                option,
                hotspot_vertices=hotspot_vertices,
                funnel_hotspots=funnel_hotspots,
                body_entry_merge_hotspots=funnel_hotspots,
                body_channel_hotspots=channel_hotspots,
                config=cfg,
            )
            pairwise = _pairwise_conflict_score_for_option(
                edge,
                option,
                normalized,
                body_vertex_counts=body_vertex_counts,
                funnel_counts=funnel_counts,
                channel_counts=channel_counts,
                total_option_count=len(all_options),
            )
            edge_annotated.append(_copy_route_option_with(option, **pressure, **pairwise))
        annotated[edge] = edge_annotated
    return annotated


def _pairwise_conflict_score_for_option(
    edge: Edge,
    option: Any,
    route_options: Mapping[Edge, Sequence[Any]],
    *,
    body_vertex_counts: Counter[Coordinate] | None = None,
    funnel_counts: Counter[Coordinate] | None = None,
    channel_counts: Counter[str] | None = None,
    total_option_count: int | None = None,
) -> Dict[str, int]:
    body_vertices = {tuple(vertex) for vertex in getattr(option, "body_vertices", set())}
    funnel_vertices = {
        tuple(vertex)
        for vertex in (getattr(option, "body_entry_vertex", None), getattr(option, "body_exit_vertex", None))
        if vertex is not None
    }
    channel_ids = {
        str(value)
        for value in (getattr(option, "body_channel_id", ""), getattr(option, "body_corridor_id", ""))
        if value
    }
    if body_vertex_counts is None or funnel_counts is None or channel_counts is None:
        body_vertex_counts = Counter()
        funnel_counts = Counter()
        channel_counts = Counter()
        for options in route_options.values():
            for other in options:
                body_vertex_counts.update({tuple(vertex) for vertex in getattr(other, "body_vertices", set())})
                for vertex in (getattr(other, "body_entry_vertex", None), getattr(other, "body_exit_vertex", None)):
                    if vertex is not None:
                        funnel_counts[tuple(vertex)] += 1
                for value in (getattr(other, "body_channel_id", ""), getattr(other, "body_corridor_id", "")):
                    if value:
                        channel_counts[str(value)] += 1
    total_count = total_option_count if total_option_count is not None else sum(len(options) for options in route_options.values())
    body_conflict = sum(max(0, int(body_vertex_counts.get(vertex, 0)) - 1) for vertex in body_vertices)
    funnel_conflict = sum(max(0, int(funnel_counts.get(vertex, 0)) - 1) for vertex in funnel_vertices)
    channel_conflict = sum(max(0, int(channel_counts.get(channel, 0)) - 1) for channel in channel_ids)
    compatible = max(0, int(total_count or 0) - 1 - body_conflict - funnel_conflict - channel_conflict)
    return {
        "pairwise_body_conflict_degree": body_conflict,
        "pairwise_funnel_conflict_degree": funnel_conflict,
        "pairwise_channel_conflict_degree": channel_conflict,
        "compatible_candidate_count_estimate": compatible,
    }


def _copy_route_option_with(option: Any, **updates: Any) -> Any:
    if is_dataclass(option):
        return replace(option, **updates)
    values = dict(getattr(option, "__dict__", {}))
    values.update(updates)
    try:
        from types import SimpleNamespace

        return SimpleNamespace(**values)
    except Exception:
        for key, value in updates.items():
            setattr(option, key, value)
        return option


def _conflict_pressure_key(option: Any, config: CandidateRouteConfig | None = None) -> Tuple[float, float, int, int, Any]:
    cfg = config or CandidateRouteConfig()
    pairwise = int(getattr(option, "pairwise_body_conflict_degree", 0) or 0) + int(
        getattr(option, "pairwise_channel_conflict_degree", 0) or 0
    )
    funnel = int(getattr(option, "pairwise_funnel_conflict_degree", 0) or 0) + int(
        getattr(option, "terminal_to_body_funnel_hotspot_hit_count", 0) or 0
    )
    pressure = float(getattr(option, "total_body_pressure_score", 0.0) or 0.0)
    combined = (
        float(getattr(cfg, "body_pressure_weight", 1.0)) * pressure
        + float(getattr(cfg, "pairwise_conflict_weight", 1.0)) * pairwise
        + float(getattr(cfg, "funnel_hotspot_weight", 2.0)) * funnel
    )
    return (combined, pressure, pairwise, int(getattr(option, "score", 0) or 0), getattr(option, "resource_polyline", ()))


def conflict_aware_prune_route_options(
    options: Sequence[Any],
    max_routes_per_edge: int,
    config: CandidateRouteConfig | None = None,
) -> List[Any]:
    """Return low-pressure candidates for diagnostics/pruning without emptying the edge."""
    if not options or max_routes_per_edge <= 0:
        return []
    cfg = config or CandidateRouteConfig()
    ordered = sorted(options, key=lambda option: _conflict_pressure_key(option, cfg))
    return list(ordered[: max(1, min(max_routes_per_edge, len(ordered)))])


def _pin_escape_sequence(port: Port, depth: int, tangent_shift: int) -> Tuple[Coordinate, ...]:
    if tangent_shift == 0:
        return (_port_escape_point(port, depth, 0),)
    tangent_point = _port_tangent_point(port, tangent_shift)
    return (tangent_point, _port_escape_point(port, depth, tangent_shift))


def _pin_return_sequence(port: Port, depth: int, tangent_shift: int) -> Tuple[Coordinate, ...]:
    if tangent_shift == 0:
        return (_port_escape_point(port, depth, 0),)
    return (_port_escape_point(port, depth, tangent_shift), _port_tangent_point(port, tangent_shift))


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

    if getattr(config, "preserve_actual_replay_candidates_in_pruning", True):
        for option in sorted_options:
            if getattr(option, "actual_replay_exact", False) or getattr(option, "replay_from_source_route", False):
                append_unique(option)

    if getattr(config, "preserve_envelope_compliant_candidates_in_pruning", False):
        for option in sorted_options:
            if getattr(option, "follows_selected_skeleton", False) and getattr(option, "envelope_compliant", False):
                append_unique(option)

    if getattr(config, "preserve_selected_skeleton_candidates_in_pruning", False):
        selected_skeleton_options = [
            option
            for option in sorted_options
            if getattr(option, "follows_selected_skeleton", False)
            or option.route_family.startswith("SKELETON_REALIZATION")
            or option.route_family.startswith("ACTUAL_DERIVED_SKELETON_FOLLOW")
            or option.route_family.startswith("TEMPLATE_GENERATED_SKELETON_FOLLOW")
        ]
        if getattr(config, "preserve_template_generated_skeleton_candidates_in_pruning", True):
            template_target = max(1, int(getattr(config, "min_template_skeleton_candidates_per_edge", 1) or 1))
            kept_template = 0
            for option in selected_skeleton_options:
                if not option.route_family.startswith("TEMPLATE_GENERATED_SKELETON_FOLLOW"):
                    continue
                before = len(selected)
                append_unique(option)
                if len(selected) > before:
                    kept_template += 1
                if kept_template >= template_target:
                    break
        for option in selected_skeleton_options:
            if getattr(option, "skeleton_realization_family", "") == "SKELETON_REALIZATION_ACTUAL_REPLAY" or option.route_family.startswith("SKELETON_REALIZATION_ACTUAL_REPLAY"):
                append_unique(option)
        min_count = max(1, int(getattr(config, "min_skeleton_candidates_per_edge", 1) or 1))
        grouped: Dict[Tuple[str, str, str], List[RouteOption]] = {}
        for option in selected_skeleton_options:
            key = (
                getattr(option, "body_skeleton_id", ""),
                getattr(option, "skeleton_realization_family", "") or option.route_family.split("__", 1)[0],
                option.start_port.port_id,
            )
            grouped.setdefault(key, []).append(option)
        kept = 0
        for group in sorted(grouped.values(), key=lambda group: (group[0].score, group[0].length, group[0].polyline)):
            before = len(selected)
            append_unique(group[0])
            if len(selected) > before:
                kept += 1
            if kept >= min_count:
                break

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

    if getattr(config, "enable_conflict_aware_pruning", False):
        low_conflict_target = int(getattr(config, "min_low_conflict_candidates_per_edge", 4) or 4)
        low_conflict_limit = min(
            max_routes_per_edge,
            int(getattr(config, "max_conflict_aware_candidates_per_edge", max_routes_per_edge) or max_routes_per_edge),
        )
        for option in conflict_aware_prune_route_options(sorted_options, low_conflict_limit, config):
            append_unique(option)
            if sum(1 for selected_option in selected if getattr(selected_option, "total_body_pressure_score", 0.0) <= getattr(option, "total_body_pressure_score", 0.0)) >= low_conflict_target:
                break

    if getattr(config, "preserve_lane_assignment_candidates_in_pruning", False) or getattr(config, "enable_coordinated_body_channel_assignment", False):
        lane_groups: Dict[Tuple[str, str, str, str], List[RouteOption]] = {}
        for option in sorted_options:
            if not getattr(option, "lane_assignment_id", "") and not option.route_family.startswith("COORDINATED_BODY_CHANNEL"):
                continue
            key = (
                getattr(option, "lane_assignment_id", ""),
                getattr(option, "body_channel_lane_id", ""),
                getattr(option, "body_lane_axis", ""),
                getattr(option, "route_family", ""),
            )
            lane_groups.setdefault(key, []).append(option)
        for group in sorted(lane_groups.values(), key=lambda group: (group[0].score, group[0].length, group[0].polyline)):
            append_unique(group[0])

    if getattr(config, "preserve_body_skeleton_candidates_in_pruning", False) or getattr(config, "enable_body_skeleton_assignment", False):
        skeleton_groups: Dict[Tuple[str, str, str], List[RouteOption]] = {}
        for option in sorted_options:
            if not getattr(option, "body_skeleton_id", "") and not option.route_family.startswith("BODY_SKELETON"):
                continue
            key = (
                getattr(option, "body_skeleton_id", ""),
                getattr(option, "body_skeleton_family", ""),
                getattr(option, "body_channel_id", ""),
            )
            skeleton_groups.setdefault(key, []).append(option)
        for group in sorted(skeleton_groups.values(), key=lambda group: (group[0].score, group[0].length, group[0].polyline)):
            append_unique(group[0])

    if getattr(config, "preserve_selected_skeleton_candidates_in_pruning", False):
        selected_skeleton_options = [
            option
            for option in sorted_options
            if getattr(option, "follows_selected_skeleton", False)
            or option.route_family.startswith("SKELETON_REALIZATION")
            or option.route_family.startswith("ACTUAL_DERIVED_SKELETON_FOLLOW")
            or option.route_family.startswith("TEMPLATE_GENERATED_SKELETON_FOLLOW")
        ]
        min_count = max(1, int(getattr(config, "min_skeleton_candidates_per_edge", 1) or 1))
        kept = 0
        grouped: Dict[Tuple[str, str, str], List[RouteOption]] = {}
        for option in selected_skeleton_options:
            key = (
                getattr(option, "body_skeleton_id", ""),
                getattr(option, "skeleton_realization_family", "") or option.route_family.split("__", 1)[0],
                getattr(option, "start_port", None).port_id if getattr(option, "start_port", None) else "",
            )
            grouped.setdefault(key, []).append(option)
        for group in sorted(grouped.values(), key=lambda group: (group[0].score, group[0].length, group[0].polyline)):
            before = len(selected)
            append_unique(group[0])
            if len(selected) > before:
                kept += 1
            if kept >= min_count:
                break

    priority_family_order = (
        "BODY_ENTRY_LANE_N1",
        "BODY_ENTRY_LANE_N2",
        "BODY_ENTRY_LANE_N3",
        "BODY_ENTRY_LANE_E1",
        "BODY_ENTRY_LANE_E2",
        "BODY_ENTRY_LANE_E3",
        "BODY_ENTRY_LANE_S1",
        "BODY_ENTRY_LANE_S2",
        "BODY_ENTRY_LANE_S3",
        "BODY_ENTRY_LANE_W1",
        "BODY_ENTRY_LANE_W2",
        "BODY_ENTRY_LANE_W3",
        "BODY_ENTRY_FANOUT_LEFT",
        "BODY_ENTRY_FANOUT_RIGHT",
        "BODY_ENTRY_STAGGERED_CORRIDOR",
        "BODY_ENTRY_ARC_CORRIDOR",
        "FUNNEL_SPLIT_PATTERN",
        "ENTRY_MERGE_AVOIDANCE_JOG",
        "BODY_CHANNEL_HORIZONTAL_LANE_UP_1",
        "BODY_CHANNEL_HORIZONTAL_LANE_UP_2",
        "BODY_CHANNEL_HORIZONTAL_LANE_UP_3",
        "BODY_CHANNEL_HORIZONTAL_LANE_DOWN_1",
        "BODY_CHANNEL_HORIZONTAL_LANE_DOWN_2",
        "BODY_CHANNEL_HORIZONTAL_LANE_DOWN_3",
        "BODY_CHANNEL_VERTICAL_LANE_LEFT_1",
        "BODY_CHANNEL_VERTICAL_LANE_LEFT_2",
        "BODY_CHANNEL_VERTICAL_LANE_LEFT_3",
        "BODY_CHANNEL_VERTICAL_LANE_RIGHT_1",
        "BODY_CHANNEL_VERTICAL_LANE_RIGHT_2",
        "BODY_CHANNEL_VERTICAL_LANE_RIGHT_3",
        "BODY_CHANNEL_STAGGERED_H",
        "BODY_CHANNEL_STAGGERED_V",
        "BODY_CHANNEL_HOTSPOT_AVOIDANCE",
        "BODY_CHANNEL_PARALLEL_TRACK",
        "MIDGRID_DETOUR_ARC",
        "MIDGRID_BOX_DETOUR",
        "LONG_EDGE_BODY_CHANNEL",
        "COORDINATED_BODY_CHANNEL",
        "BODY_SKELETON",
        "ACTUAL_DERIVED_SKELETON_FOLLOW",
        "TEMPLATE_GENERATED_SKELETON_FOLLOW",
        "SKELETON_REALIZATION_DIRECT",
        "SKELETON_REALIZATION_DOGLEG_ENTRY",
        "SKELETON_REALIZATION_DOGLEG_EXIT",
        "SKELETON_REALIZATION_STAGGERED_ENTRY",
        "SKELETON_REALIZATION_STAGGERED_EXIT",
        "TERMINAL_PATTERN_DEGREE4_SPLIT_NESW",
        "TERMINAL_PATTERN_DEGREE3_THREE_SIDE",
        "TERMINAL_PATTERN_DEGREE4_TWO_LANE",
        "TERMINAL_PATTERN_CLOCKWISE",
        "TERMINAL_PATTERN_COUNTERCLOCKWISE",
        "TERMINAL_PATTERN_OPPOSITE_SIDES",
        "TERMINAL_PATTERN_OUTWARD_BIASED",
        "TERMINAL_PATTERN_TARGET_QUADRANT",
        "PIN_ESCAPE_LANE_N1",
        "PIN_ESCAPE_LANE_N2",
        "PIN_ESCAPE_LANE_E1",
        "PIN_ESCAPE_LANE_E2",
        "PIN_ESCAPE_LANE_S1",
        "PIN_ESCAPE_LANE_S2",
        "PIN_ESCAPE_LANE_W1",
        "PIN_ESCAPE_LANE_W2",
        "PIN_DOGLEG_LEFT",
        "PIN_DOGLEG_RIGHT",
        "PIN_STUB_SEPARATION_2STEP",
        "PIN_STUB_SEPARATION_3STEP",
        "LONG_EDGE_PIN_FANOUT",
        "LENGTH20_TERMINAL_ESCAPE",
        "LENGTH30_TERMINAL_ESCAPE",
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

    if getattr(config, "preserve_pin_access_families_in_pruning", False):
        pin_groups: Dict[Tuple[str, str, str, int, int, int], List[RouteOption]] = {}
        for option in sorted_options:
            if not _is_pin_access_family(option.route_family):
                continue
            key = (
                option.route_family,
                option.start_pin_side,
                option.end_pin_side,
                option.start_escape_lane,
                option.end_escape_lane,
                option.terminal_escape_depth,
            )
            pin_groups.setdefault(key, []).append(option)
        for group in sorted(pin_groups.values(), key=lambda group: (group[0].score, group[0].length, group[0].polyline)):
            append_unique(group[0])

    if getattr(config, "preserve_terminal_pattern_candidates_in_pruning", False):
        pattern_groups: Dict[Tuple[str, str, str, int, int], List[RouteOption]] = {}
        for option in sorted_options:
            if not _is_terminal_pattern_family(option.route_family) and not option.terminal_pattern_id:
                continue
            key = (
                option.terminal_pattern_id,
                option.terminal_pattern_type,
                option.route_family,
                option.start_escape_lane,
                option.end_escape_lane,
            )
            pattern_groups.setdefault(key, []).append(option)
        for group in sorted(pattern_groups.values(), key=lambda group: (group[0].score, group[0].length, group[0].polyline)):
            append_unique(group[0])

    if getattr(config, "preserve_body_entry_patterns_in_pruning", False):
        body_groups: Dict[Tuple[str, str, str, int, int], List[RouteOption]] = {}
        for option in sorted_options:
            if not _is_body_entry_family(option.route_family) and not option.body_entry_pattern_id:
                continue
            key = (
                option.body_entry_pattern_id,
                option.body_entry_pattern_type,
                option.route_family,
                option.start_escape_lane,
                option.end_escape_lane,
            )
            body_groups.setdefault(key, []).append(option)
        for group in sorted(body_groups.values(), key=lambda group: (group[0].score, group[0].length, group[0].polyline)):
            append_unique(group[0])

    if getattr(config, "preserve_body_channel_families_in_pruning", False):
        channel_groups: Dict[Tuple[str, str, str, int], List[RouteOption]] = {}
        for option in sorted_options:
            if not _is_body_channel_family(option.route_family) and not option.body_channel_id:
                continue
            key = (
                option.body_channel_id,
                option.body_channel_family or option.route_family,
                option.body_lane_axis,
                option.body_lane_offset,
            )
            channel_groups.setdefault(key, []).append(option)
        min_patterns = int(getattr(config, "min_body_channel_patterns_per_edge", 2) or 2)
        kept = 0
        for group in sorted(channel_groups.values(), key=lambda group: (group[0].score, group[0].length, group[0].polyline)):
            append_unique(group[0])
            kept += 1
            if kept >= max(min_patterns, len(channel_groups)):
                break

    if getattr(config, "preserve_lane_assignment_candidates_in_pruning", False) or getattr(config, "enable_coordinated_body_channel_assignment", False):
        lane_groups: Dict[Tuple[str, str, str, str], List[RouteOption]] = {}
        for option in sorted_options:
            if not getattr(option, "lane_assignment_id", "") and not option.route_family.startswith("COORDINATED_BODY_CHANNEL"):
                continue
            key = (
                getattr(option, "lane_assignment_id", ""),
                getattr(option, "body_channel_lane_id", ""),
                getattr(option, "body_lane_axis", ""),
                getattr(option, "route_family", ""),
            )
            lane_groups.setdefault(key, []).append(option)
        for group in sorted(lane_groups.values(), key=lambda group: (group[0].score, group[0].length, group[0].polyline)):
            append_unique(group[0])

    family_order = (
        "BODY_ENTRY_LANE_N1",
        "BODY_ENTRY_LANE_N2",
        "BODY_ENTRY_LANE_N3",
        "BODY_ENTRY_LANE_E1",
        "BODY_ENTRY_LANE_E2",
        "BODY_ENTRY_LANE_E3",
        "BODY_ENTRY_LANE_S1",
        "BODY_ENTRY_LANE_S2",
        "BODY_ENTRY_LANE_S3",
        "BODY_ENTRY_LANE_W1",
        "BODY_ENTRY_LANE_W2",
        "BODY_ENTRY_LANE_W3",
        "BODY_ENTRY_FANOUT_LEFT",
        "BODY_ENTRY_FANOUT_RIGHT",
        "BODY_ENTRY_STAGGERED_CORRIDOR",
        "BODY_ENTRY_ARC_CORRIDOR",
        "FUNNEL_SPLIT_PATTERN",
        "ENTRY_MERGE_AVOIDANCE_JOG",
        "BODY_CHANNEL_HORIZONTAL_LANE_UP_1",
        "BODY_CHANNEL_HORIZONTAL_LANE_UP_2",
        "BODY_CHANNEL_HORIZONTAL_LANE_UP_3",
        "BODY_CHANNEL_HORIZONTAL_LANE_DOWN_1",
        "BODY_CHANNEL_HORIZONTAL_LANE_DOWN_2",
        "BODY_CHANNEL_HORIZONTAL_LANE_DOWN_3",
        "BODY_CHANNEL_VERTICAL_LANE_LEFT_1",
        "BODY_CHANNEL_VERTICAL_LANE_LEFT_2",
        "BODY_CHANNEL_VERTICAL_LANE_LEFT_3",
        "BODY_CHANNEL_VERTICAL_LANE_RIGHT_1",
        "BODY_CHANNEL_VERTICAL_LANE_RIGHT_2",
        "BODY_CHANNEL_VERTICAL_LANE_RIGHT_3",
        "BODY_CHANNEL_STAGGERED_H",
        "BODY_CHANNEL_STAGGERED_V",
        "BODY_CHANNEL_HOTSPOT_AVOIDANCE",
        "BODY_CHANNEL_PARALLEL_TRACK",
        "MIDGRID_DETOUR_ARC",
        "MIDGRID_BOX_DETOUR",
        "LONG_EDGE_BODY_CHANNEL",
        "COORDINATED_BODY_CHANNEL",
        "BODY_SKELETON",
        "ACTUAL_DERIVED_SKELETON_FOLLOW",
        "TEMPLATE_GENERATED_SKELETON_FOLLOW",
        "SKELETON_REALIZATION_DIRECT",
        "SKELETON_REALIZATION_DOGLEG_ENTRY",
        "SKELETON_REALIZATION_DOGLEG_EXIT",
        "SKELETON_REALIZATION_STAGGERED_ENTRY",
        "SKELETON_REALIZATION_STAGGERED_EXIT",
        "TERMINAL_PATTERN_DEGREE4_SPLIT_NESW",
        "TERMINAL_PATTERN_DEGREE3_THREE_SIDE",
        "TERMINAL_PATTERN_DEGREE4_TWO_LANE",
        "TERMINAL_PATTERN_CLOCKWISE",
        "TERMINAL_PATTERN_COUNTERCLOCKWISE",
        "TERMINAL_PATTERN_OPPOSITE_SIDES",
        "TERMINAL_PATTERN_OUTWARD_BIASED",
        "TERMINAL_PATTERN_TARGET_QUADRANT",
        "PIN_ESCAPE_LANE_N1",
        "PIN_ESCAPE_LANE_N2",
        "PIN_ESCAPE_LANE_E1",
        "PIN_ESCAPE_LANE_E2",
        "PIN_ESCAPE_LANE_S1",
        "PIN_ESCAPE_LANE_S2",
        "PIN_ESCAPE_LANE_W1",
        "PIN_ESCAPE_LANE_W2",
        "PIN_DOGLEG_LEFT",
        "PIN_DOGLEG_RIGHT",
        "PIN_STUB_SEPARATION_2STEP",
        "PIN_STUB_SEPARATION_3STEP",
        "LONG_EDGE_PIN_FANOUT",
        "LENGTH20_TERMINAL_ESCAPE",
        "LENGTH30_TERMINAL_ESCAPE",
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


def classify_route_grid_vertices(
    grid_vertices: Set[Coordinate],
    start_port: Port,
    end_port: Port,
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox],
    track_step: int,
) -> Dict[str, Set[Coordinate]]:
    """Split route grid vertices into terminal stub and terminal-adjacent vertices."""
    stub_vertices = set()
    for segment in ((start_port.coord, start_port.stub_end), (end_port.stub_end, end_port.coord)):
        try:
            stub_vertices.update(polyline_to_grid_vertices(segment, track_step=track_step))
        except ValueError:
            continue
    stub_vertices &= set(grid_vertices)

    boxes = [
        box
        for box in (_iter_boxes(terminal_boxes) if terminal_boxes else [])
        if getattr(box, "node", None) in {start_port.node, end_port.node}
    ]
    adjacent_vertices = {
        vertex
        for vertex in grid_vertices
        if vertex not in stub_vertices
        and any(_point_distance_to_box(vertex, box) <= track_step * 2 for box in boxes)
    }
    return {
        "terminal_stub_vertices": stub_vertices,
        "terminal_adjacent_vertices": adjacent_vertices,
    }


def _terminal_access_metadata(
    route_family: str,
    start_port: Port,
    end_port: Port,
    polyline: Sequence[Coordinate],
) -> Dict[str, Any]:
    start_points = tuple(polyline[1:min(len(polyline), 4)])
    end_points = tuple(polyline[max(0, len(polyline) - 4):-1])
    start_lane = _max_escape_lane_for_port(start_port, start_points)
    end_lane = _max_escape_lane_for_port(end_port, end_points)
    return {
        "start_escape_lane": start_lane,
        "end_escape_lane": end_lane,
        "terminal_escape_direction": f"{start_port.side}->{end_port.side}",
        "terminal_escape_depth": min(
            3,
            max(
                _max_escape_depth_for_port(start_port, start_points),
                _max_escape_depth_for_port(end_port, end_points),
            ),
        ),
        "pin_access_family": _is_pin_access_family(route_family),
    }


def _terminal_access_score(route_family: str, metadata: Mapping[str, Any]) -> int:
    if _is_body_entry_family(route_family):
        depth = int(metadata.get("terminal_escape_depth", 0))
        return max(-18, -12 + depth)
    if _is_terminal_pattern_family(route_family):
        depth = int(metadata.get("terminal_escape_depth", 0))
        return max(-16, -10 + depth)
    if not _is_pin_access_family(route_family):
        return 0
    depth = int(metadata.get("terminal_escape_depth", 0))
    lane_diversity_bonus = 2 if int(metadata.get("start_escape_lane", 0)) != int(metadata.get("end_escape_lane", 0)) else 0
    return max(-12, -8 - lane_diversity_bonus + depth)


def _escape_lane_for_port(port: Port, point: Coordinate) -> int:
    tangent = _side_tangent(port.side)
    return abs((int(point[0]) - port.stub_end[0]) * tangent[0] + (int(point[1]) - port.stub_end[1]) * tangent[1])


def _max_escape_lane_for_port(port: Port, points: Sequence[Coordinate]) -> int:
    return max((_escape_lane_for_port(port, point) for point in points), default=0)


def _escape_depth_for_port(port: Port, point: Coordinate) -> int:
    outward = _side_vector(port.side)
    return abs((int(point[0]) - port.stub_end[0]) * outward[0] + (int(point[1]) - port.stub_end[1]) * outward[1])


def _max_escape_depth_for_port(port: Port, points: Sequence[Coordinate]) -> int:
    return max((_escape_depth_for_port(port, point) for point in points), default=0)


def _is_pin_access_family(route_family: str) -> bool:
    return (
        route_family.startswith("PIN_")
        or route_family.startswith("LENGTH20_TERMINAL_ESCAPE")
        or route_family.startswith("LENGTH30_TERMINAL_ESCAPE")
        or route_family == "LONG_EDGE_PIN_FANOUT"
    )


def _is_terminal_pattern_family(route_family: str) -> bool:
    return route_family.startswith("TERMINAL_PATTERN_")


def _is_body_entry_family(route_family: str) -> bool:
    return (
        route_family.startswith("BODY_ENTRY_")
        or route_family.startswith("FUNNEL_SPLIT")
        or route_family.startswith("ENTRY_MERGE")
    )


def build_candidate_diversity_report(
    normalized_edges: Sequence[Edge],
    raw_route_options: Mapping[Edge, Sequence[Any]],
    final_route_options: Mapping[Edge, Sequence[Any]],
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox] | Mapping[Any, Any],
    config: CandidateRouteConfig,
    node_degrees: Mapping[int, int] | None = None,
    available_ports_by_node: Mapping[int, Sequence[str]] | None = None,
    selected_skeleton_edge_keys: Set[str] | None = None,
) -> Dict[str, Any]:
    def route_family(option: Any) -> str:
        return str(getattr(option, "route_family", ""))

    def has_terminal_pattern(option: Any) -> bool:
        return bool(getattr(option, "terminal_pattern_id", "")) or _is_terminal_pattern_family(route_family(option))

    def has_body_entry_pattern(option: Any) -> bool:
        return bool(getattr(option, "body_entry_pattern_id", "")) or _is_body_entry_family(route_family(option))

    def has_body_channel_pattern(option: Any) -> bool:
        return bool(getattr(option, "body_channel_id", "")) or _is_body_channel_family(route_family(option))

    available = available_ports_by_node or _available_ports_by_node(terminal_boxes)
    degrees = node_degrees or {}
    edge_reports = []
    diversity_loss_edges = []
    for edge in normalized_edges:
        raw = list(raw_route_options.get(edge, []))
        final = list(final_route_options.get(edge, []))
        selected_skeleton_provided = _edge_key(edge) in (selected_skeleton_edge_keys or set())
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
            "raw_route_family_counts": dict(Counter(route_family(option) for option in raw)),
            "final_route_family_counts": dict(Counter(route_family(option) for option in final)),
            "raw_terminal_pattern_family_counts": dict(Counter(getattr(option, "terminal_pattern_type", "") or route_family(option) for option in raw if has_terminal_pattern(option))),
            "final_terminal_pattern_family_counts": dict(Counter(getattr(option, "terminal_pattern_type", "") or route_family(option) for option in final if has_terminal_pattern(option))),
            "raw_terminal_pattern_count": sum(1 for option in raw if has_terminal_pattern(option)),
            "final_terminal_pattern_count": sum(1 for option in final if has_terminal_pattern(option)),
            "raw_body_entry_family_counts": dict(Counter(route_family(option) for option in raw if has_body_entry_pattern(option))),
            "final_body_entry_family_counts": dict(Counter(route_family(option) for option in final if has_body_entry_pattern(option))),
            "raw_body_entry_pattern_count": sum(1 for option in raw if has_body_entry_pattern(option)),
            "final_body_entry_pattern_count": sum(1 for option in final if has_body_entry_pattern(option)),
            "raw_body_channel_family_counts": dict(Counter(getattr(option, "body_channel_family", "") or route_family(option) for option in raw if has_body_channel_pattern(option))),
            "final_body_channel_family_counts": dict(Counter(getattr(option, "body_channel_family", "") or route_family(option) for option in final if has_body_channel_pattern(option))),
            "raw_body_channel_pattern_count": sum(1 for option in raw if has_body_channel_pattern(option)),
            "final_body_channel_pattern_count": sum(1 for option in final if has_body_channel_pattern(option)),
            "final_body_channel_signatures": _body_channel_signatures_for_options(final),
            "raw_coordinated_body_channel_count": sum(1 for option in raw if getattr(option, "lane_assignment_id", "")),
            "final_coordinated_body_channel_count": sum(1 for option in final if getattr(option, "lane_assignment_id", "")),
            "final_coordinated_body_channel_signatures": _coordinated_body_channel_signatures_for_options(final),
            "raw_body_skeleton_count": sum(1 for option in raw if getattr(option, "body_skeleton_id", "")),
            "final_body_skeleton_count": sum(1 for option in final if getattr(option, "body_skeleton_id", "")),
            "raw_selected_skeleton_candidate_count": sum(1 for option in raw if getattr(option, "follows_selected_skeleton", False)),
            "final_selected_skeleton_candidate_count": sum(1 for option in final if getattr(option, "follows_selected_skeleton", False)),
            "raw_actual_replay_candidate_count": sum(1 for option in raw if _is_actual_replay_option(option)),
            "final_actual_replay_candidate_count": sum(1 for option in final if _is_actual_replay_option(option)),
            "actual_replay_candidate_failure_reason": _actual_replay_candidate_failure_reason(raw, final, selected_skeleton_provided=selected_skeleton_provided),
            "selected_skeleton_provided": selected_skeleton_provided,
            "selected_skeleton_candidate_failure_reason": _selected_skeleton_candidate_failure_reason(
                raw,
                final,
                selected_skeleton_provided=selected_skeleton_provided,
            ),
            "final_body_skeleton_signatures": _body_skeleton_signatures_for_options(final),
            "average_raw_body_pressure_score": _average_route_attr(raw, "total_body_pressure_score"),
            "average_final_body_pressure_score": _average_route_attr(final, "total_body_pressure_score"),
            "average_raw_pairwise_conflict": _average_pairwise_conflict(raw),
            "average_final_pairwise_conflict": _average_pairwise_conflict(final),
            "average_raw_funnel_pressure": _average_route_attr(raw, "pairwise_funnel_conflict_degree"),
            "average_final_funnel_pressure": _average_route_attr(final, "pairwise_funnel_conflict_degree"),
            "top_body_hotspot_vertices_in_final_pool": _top_body_hotspot_vertices_for_options(final),
            "final_pool_pairwise_conflict_count": sum(
                int(getattr(option, "pairwise_body_conflict_degree", 0) or 0) for option in final
            ),
            "final_pool_funnel_conflict_count": sum(
                int(getattr(option, "pairwise_funnel_conflict_degree", 0) or 0) for option in final
            ),
            "low_conflict_candidate_count": sum(
                1
                for option in final
                if float(getattr(option, "total_body_pressure_score", 0.0) or 0.0)
                <= _low_conflict_threshold(raw)
            ),
            "final_terminal_escape_signatures": _terminal_escape_signatures_for_options(final),
            "final_body_entry_signatures": _body_entry_signatures_for_options(final),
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
        "average_raw_body_pressure_score": _average_report_attr(edge_reports, "average_raw_body_pressure_score"),
        "average_final_body_pressure_score": _average_report_attr(edge_reports, "average_final_body_pressure_score"),
        "average_raw_pairwise_conflict": _average_report_attr(edge_reports, "average_raw_pairwise_conflict"),
        "average_final_pairwise_conflict": _average_report_attr(edge_reports, "average_final_pairwise_conflict"),
        "average_raw_funnel_pressure": _average_report_attr(edge_reports, "average_raw_funnel_pressure"),
        "average_final_funnel_pressure": _average_report_attr(edge_reports, "average_final_funnel_pressure"),
        "top_body_hotspot_vertices_in_final_pool": _top_report_hotspots(edge_reports),
        "final_pool_pairwise_conflict_count": sum(int(report.get("final_pool_pairwise_conflict_count", 0) or 0) for report in edge_reports),
        "final_pool_funnel_conflict_count": sum(int(report.get("final_pool_funnel_conflict_count", 0) or 0) for report in edge_reports),
    }


def _average_route_attr(options: Sequence[Any], attr: str) -> float:
    values = [float(getattr(option, attr, 0.0) or 0.0) for option in options]
    return sum(values) / len(values) if values else 0.0


def _average_pairwise_conflict(options: Sequence[Any]) -> float:
    values = [
        int(getattr(option, "pairwise_body_conflict_degree", 0) or 0)
        + int(getattr(option, "pairwise_funnel_conflict_degree", 0) or 0)
        + int(getattr(option, "pairwise_channel_conflict_degree", 0) or 0)
        for option in options
    ]
    return sum(values) / len(values) if values else 0.0


def _low_conflict_threshold(options: Sequence[Any]) -> float:
    values = sorted(float(getattr(option, "total_body_pressure_score", 0.0) or 0.0) for option in options)
    if not values:
        return 0.0
    return values[min(len(values) - 1, max(0, len(values) // 4))]


def _top_body_hotspot_vertices_for_options(options: Sequence[Any], limit: int = 10) -> List[Dict[str, Any]]:
    counts: Counter[Coordinate] = Counter()
    for option in options:
        for vertex in getattr(option, "body_vertices", set()):
            counts[tuple(vertex)] += 1
    return [
        {"body_vertex": _point_to_json(vertex), "usage_count": count}
        for vertex, count in counts.most_common(limit)
    ]


def _average_report_attr(reports: Sequence[Mapping[str, Any]], key: str) -> float:
    values = [float(report.get(key, 0.0) or 0.0) for report in reports if key in report]
    return sum(values) / len(values) if values else 0.0


def _top_report_hotspots(reports: Sequence[Mapping[str, Any]], limit: int = 20) -> List[Dict[str, Any]]:
    counts: Counter[Coordinate] = Counter()
    for report in reports:
        for item in report.get("top_body_hotspot_vertices_in_final_pool", []):
            vertex = item.get("body_vertex", [])
            if len(vertex) == 2:
                counts[(int(vertex[0]), int(vertex[1]))] += int(item.get("usage_count", 0) or 0)
    return [{"body_vertex": _point_to_json(vertex), "usage_count": count} for vertex, count in counts.most_common(limit)]


def _terminal_escape_signatures_for_options(options: Sequence[RouteOption], limit: int = 20) -> List[Dict[str, Any]]:
    signatures: List[Dict[str, Any]] = []
    for option in options[:limit]:
        start_signature = getattr(option, "start_terminal_escape_signature", None)
        end_signature = getattr(option, "end_terminal_escape_signature", None)
        if start_signature:
            signatures.append(start_signature)
        if end_signature:
            signatures.append(end_signature)
    return signatures


def _body_entry_signatures_for_options(options: Sequence[RouteOption], limit: int = 20) -> List[Dict[str, Any]]:
    signatures: List[Dict[str, Any]] = []
    for option in options[:limit]:
        start_signature = getattr(option, "start_body_entry_signature", None)
        end_signature = getattr(option, "end_body_entry_signature", None)
        if start_signature:
            signatures.append(start_signature)
        if end_signature:
            signatures.append(end_signature)
    return signatures


def _body_channel_signatures_for_options(options: Sequence[RouteOption], limit: int = 20) -> List[Dict[str, Any]]:
    signatures: List[Dict[str, Any]] = []
    for option in options[:limit]:
        route_family = str(getattr(option, "route_family", ""))
        body_channel_id = getattr(option, "body_channel_id", "")
        if not body_channel_id and not _is_body_channel_family(route_family):
            continue
        body_entry_vertex = getattr(option, "body_entry_vertex", None)
        body_exit_vertex = getattr(option, "body_exit_vertex", None)
        signatures.append(
            {
                "body_channel_id": body_channel_id,
                "body_channel_family": getattr(option, "body_channel_family", "") or route_family,
                "body_lane_axis": getattr(option, "body_lane_axis", ""),
                "body_lane_coordinate": getattr(option, "body_lane_coordinate", None),
                "body_lane_offset": getattr(option, "body_lane_offset", 0),
                "body_channel_depth": getattr(option, "body_channel_depth", 0),
                "body_corridor_id": getattr(option, "body_corridor_id", ""),
                "body_entry_vertex": _point_to_json(body_entry_vertex) if body_entry_vertex else None,
                "body_exit_vertex": _point_to_json(body_exit_vertex) if body_exit_vertex else None,
                "outer_lane_used": bool(getattr(option, "outer_lane_used", False)),
                "long_edge_body_route": bool(getattr(option, "long_edge_body_route", False)),
                "route_family": route_family,
            }
        )
    return signatures


def _coordinated_body_channel_signatures_for_options(options: Sequence[RouteOption], limit: int = 20) -> List[Dict[str, Any]]:
    signatures: List[Dict[str, Any]] = []
    for option in options[:limit]:
        lane_assignment_id = getattr(option, "lane_assignment_id", "")
        body_channel_lane_id = getattr(option, "body_channel_lane_id", "")
        if not lane_assignment_id and not body_channel_lane_id:
            continue
        body_entry_vertex = getattr(option, "body_entry_vertex", None)
        body_exit_vertex = getattr(option, "body_exit_vertex", None)
        signatures.append(
            {
                "lane_assignment_id": lane_assignment_id,
                "body_channel_lane_id": body_channel_lane_id,
                "body_channel_id": getattr(option, "body_channel_id", ""),
                "body_lane_axis": getattr(option, "body_lane_axis", ""),
                "body_lane_coordinate": getattr(option, "body_lane_coordinate", None),
                "body_lane_offset": getattr(option, "body_lane_offset", 0),
                "body_entry_vertex": _point_to_json(body_entry_vertex) if body_entry_vertex else None,
                "body_exit_vertex": _point_to_json(body_exit_vertex) if body_exit_vertex else None,
                "route_family": str(getattr(option, "route_family", "")),
            }
        )
    return signatures


def _body_skeleton_signatures_for_options(options: Sequence[RouteOption], limit: int = 20) -> List[Dict[str, Any]]:
    signatures: List[Dict[str, Any]] = []
    for option in options[:limit]:
        body_skeleton_id = getattr(option, "body_skeleton_id", "")
        if not body_skeleton_id:
            continue
        body_entry_vertex = getattr(option, "body_entry_vertex", None)
        body_exit_vertex = getattr(option, "body_exit_vertex", None)
        signatures.append(
            {
                "body_skeleton_id": body_skeleton_id,
                "body_skeleton_family": getattr(option, "body_skeleton_family", ""),
                "skeleton_template_id": getattr(option, "skeleton_template_id", ""),
                "skeleton_realization_family": getattr(option, "skeleton_realization_family", ""),
                "skeleton_match_score": getattr(option, "skeleton_match_score", 0.0),
                "skeleton_realization_waypoint_count": getattr(option, "skeleton_realization_waypoint_count", 0),
                "follows_selected_skeleton": bool(getattr(option, "follows_selected_skeleton", False)),
                "body_skeleton_retention": getattr(option, "body_skeleton_retention", ""),
                "body_channel_id": getattr(option, "body_channel_id", ""),
                "body_channel_lane_id": getattr(option, "body_channel_lane_id", ""),
                "body_lane_axis": getattr(option, "body_lane_axis", ""),
                "body_lane_coordinate": getattr(option, "body_lane_coordinate", None),
                "body_entry_vertex": _point_to_json(body_entry_vertex) if body_entry_vertex else None,
                "body_exit_vertex": _point_to_json(body_exit_vertex) if body_exit_vertex else None,
                "route_family": str(getattr(option, "route_family", "")),
            }
        )
    return signatures


def _selected_skeleton_candidate_failure_reason(
    raw: Sequence[RouteOption],
    final: Sequence[RouteOption],
    *,
    selected_skeleton_provided: bool = False,
) -> str:
    raw_selected = [option for option in raw if getattr(option, "follows_selected_skeleton", False)]
    final_selected = [option for option in final if getattr(option, "follows_selected_skeleton", False)]
    if final_selected:
        return "OK"
    if raw_selected:
        return "REALIZATION_PRUNED"
    if any(getattr(option, "body_skeleton_id", "") for option in raw):
        return "REALIZATION_FAILED_LEGALITY"
    if selected_skeleton_provided:
        return "SELECTED_SKELETON_REALIZATION_FAILED_LEGALITY"
    return "NO_SELECTED_SKELETON"


def _actual_replay_candidate_failure_reason(
    raw: Sequence[RouteOption],
    final: Sequence[RouteOption],
    *,
    selected_skeleton_provided: bool = False,
) -> str:
    raw_replay = [option for option in raw if _is_actual_replay_option(option)]
    final_replay = [option for option in final if _is_actual_replay_option(option)]
    if final_replay:
        return "OK"
    if raw_replay:
        return "REPLAY_PRUNED"
    if selected_skeleton_provided:
        return "REPLAY_LEGALITY_FILTER_FAILED"
    return "NO_SELECTED_SKELETON"


def _is_actual_replay_option(option: Any) -> bool:
    return bool(
        getattr(option, "actual_replay_exact", False)
        or getattr(option, "replay_from_source_route", False)
        or str(getattr(option, "skeleton_realization_family", "")).startswith("SKELETON_REALIZATION_ACTUAL_REPLAY")
        or str(getattr(option, "route_family", "")).startswith("SKELETON_REALIZATION_ACTUAL_REPLAY")
    )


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


def _dedupe_consecutive_points(polyline: Sequence[Coordinate]) -> Tuple[Coordinate, ...]:
    points: List[Coordinate] = []
    for point in polyline:
        coordinate = (int(point[0]), int(point[1]))
        if not points or points[-1] != coordinate:
            points.append(coordinate)
    return tuple(points)


def _canonical_grid_edge(edge: Sequence[Sequence[int]]) -> Tuple[Coordinate, Coordinate]:
    a = (int(edge[0][0]), int(edge[0][1]))
    b = (int(edge[1][0]), int(edge[1][1]))
    return (a, b) if a <= b else (b, a)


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


def _selected_skeleton_override_edge_key(raw_edge: Any) -> str:
    if isinstance(raw_edge, str):
        digits = raw_edge.strip().strip("()[]").split(",")
        if len(digits) == 2:
            try:
                u, v = int(digits[0]), int(digits[1])
                return _edge_key((min(u, v), max(u, v)))
            except ValueError:
                return ""
        return raw_edge
    if isinstance(raw_edge, Sequence) and len(raw_edge) == 2:
        try:
            u, v = int(raw_edge[0]), int(raw_edge[1])
            return _edge_key((min(u, v), max(u, v)))
        except (TypeError, ValueError):
            return ""
    return ""


def _edge_to_json(edge: Edge) -> List[int]:
    return [int(edge[0]), int(edge[1])]


def _point_to_json(point: Coordinate) -> List[int]:
    return [int(point[0]), int(point[1])]


def _points_to_json(points: Sequence[Coordinate]) -> List[List[int]]:
    return [_point_to_json((int(point[0]), int(point[1]))) for point in points if _point_like(point)]


def _point_like(value: Any) -> bool:
    return isinstance(value, (list, tuple)) and len(value) == 2


def _grid_edge_to_json(edge: Tuple[Coordinate, Coordinate]) -> List[List[int]]:
    return [_point_to_json(edge[0]), _point_to_json(edge[1])]
