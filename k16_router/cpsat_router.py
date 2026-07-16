from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
from itertools import combinations
import re
from time import perf_counter
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ortools.sat.python import cp_model

from .problem import GRID_COORDS, RouterConfig
from .route_generation import (
    CandidateRouteConfig,
    RouteOption,
    build_candidate_diversity_report,
    generate_route_options_for_layer,
)
from .terminal import TerminalBox, build_terminal_boxes
from .verifier import route_intersects_forbidden_terminal_box

Coordinate = Tuple[int, int]
Edge = Tuple[int, int]
GridEdge = Tuple[Coordinate, Coordinate]
VariableMap = Dict[Tuple[Edge, int], cp_model.IntVar]


def build_layer_routing_model(
    layer_edges: Sequence[Edge],
    route_options_by_edge: Mapping[Edge, Sequence[RouteOption]],
    config: CandidateRouteConfig,
) -> Dict[str, Any]:
    """Build a CP-SAT model selecting one route option per layer edge."""
    normalized_edges = [_normalize_edge(edge) for edge in layer_edges]
    normalized_options = _normalize_route_options(route_options_by_edge)
    model = cp_model.CpModel()
    variables: VariableMap = {}

    for edge in normalized_edges:
        options = normalized_options.get(edge, [])
        edge_variables = []
        for route_index, _option in enumerate(options):
            variable = model.NewBoolVar(f"x_{edge[0]}_{edge[1]}_{route_index:03d}")
            variables[(edge, route_index)] = variable
            edge_variables.append(variable)
        if edge_variables:
            model.Add(sum(edge_variables) == 1)

    if getattr(config, "enforce_port_capacity", True):
        _add_capacity_constraints(model, variables, normalized_options, _port_resources_for_option)
    if getattr(config, "enforce_grid_edge_capacity", True):
        _add_capacity_constraints(model, variables, normalized_options, lambda option: option.grid_edges)
    if getattr(config, "enforce_terminal_stub_edge_capacity", False):
        _add_capacity_constraints(model, variables, normalized_options, lambda option: option.terminal_stub_edges)
    if getattr(config, "enforce_terminal_adjacent_edge_capacity", False):
        _add_capacity_constraints(model, variables, normalized_options, lambda option: option.terminal_adjacent_edges)
    if getattr(config, "enforce_body_grid_edge_capacity", False):
        _add_capacity_constraints(model, variables, normalized_options, lambda option: option.body_grid_edges)
    if getattr(config, "enforce_grid_vertex_capacity", True):
        _add_capacity_constraints(model, variables, normalized_options, lambda option: option.grid_vertices)

    if not getattr(config, "feasibility_only", True):
        model.Minimize(
            sum(
                variable * _objective_cost(option, config)
                for (edge, route_index), variable in variables.items()
                for option in [normalized_options[edge][route_index]]
            )
        )

    return {
        "model": model,
        "variables": variables,
        "route_options_by_edge": normalized_options,
        "layer_edges": normalized_edges,
    }


def solve_layer_routing(
    layer_edges: Sequence[Edge],
    coords: Sequence[Coordinate] = GRID_COORDS,
    config: Optional[CandidateRouteConfig] = None,
) -> Dict[str, Any]:
    """Generate candidates for a layer and solve the single-layer route selection model."""
    cfg = config or CandidateRouteConfig()
    terminal_boxes = build_terminal_boxes(coords, layer_edges, cfg)
    route_options_by_edge = generate_route_options_for_layer(layer_edges, coords, terminal_boxes, cfg)
    return solve_route_options(layer_edges, route_options_by_edge, cfg, terminal_boxes=terminal_boxes, coords=coords)


def solve_layer_with_escalation(
    layer_edges: Sequence[Edge],
    coords: Sequence[Coordinate] = GRID_COORDS,
    attempt_configs: Optional[Sequence[CandidateRouteConfig]] = None,
) -> Dict[str, Any]:
    """Try increasingly broad candidate/solver configs until feasible or exhausted."""
    configs = list(attempt_configs or _default_escalation_configs())
    attempts: List[Dict[str, Any]] = []
    last_result: Dict[str, Any] | None = None
    last_route_options_by_edge: Dict[Edge, List[RouteOption]] | None = None
    last_terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox] | None = None
    last_config: CandidateRouteConfig | None = None
    last_candidate_diversity_report: Dict[str, Any] | None = None

    for attempt_index, config in enumerate(configs):
        started_at = perf_counter()
        terminal_boxes = build_terminal_boxes(coords, layer_edges, config)
        candidate_diversity_report: Dict[str, Any] = {}
        route_options_by_edge = generate_route_options_for_layer(
            layer_edges,
            coords,
            terminal_boxes,
            config,
            candidate_diagnostics=candidate_diversity_report,
        )
        result = solve_route_options(
            layer_edges,
            route_options_by_edge,
            config,
            terminal_boxes=terminal_boxes,
            coords=coords,
            include_failure_diagnostics=False,
        )
        solve_time = perf_counter() - started_at
        attempt_summary = _attempt_summary(
            attempt_index,
            config,
            route_options_by_edge,
            terminal_boxes,
            result,
            solve_time,
        )
        attempts.append(attempt_summary)
        result["attempts"] = attempts
        result["attempt_index"] = attempt_index
        last_result = result
        last_route_options_by_edge = route_options_by_edge
        last_terminal_boxes = terminal_boxes
        last_config = config
        last_candidate_diversity_report = candidate_diversity_report

        if result["status"] in {"OPTIMAL", "FEASIBLE"}:
            return result

    assert last_result is not None
    assert last_route_options_by_edge is not None
    assert last_config is not None
    last_result["failure_report"] = explain_failure_basic(
        layer_edges,
        last_route_options_by_edge,
        last_terminal_boxes,
        last_config,
        candidate_diversity_report=last_candidate_diversity_report,
    )
    if attempts:
        attempts[-1]["failure_type"] = last_result["failure_report"].get("failure_type")
        attempts[-1]["relaxation_status"] = last_result["failure_report"].get("relaxation_status", {})
        attempts[-1]["port_relaxation_status"] = last_result["failure_report"].get("port_relaxation_status", {})
        attempts[-1]["resource_relaxation_status"] = last_result["failure_report"].get("resource_relaxation_status", {})
    last_result["attempts"] = attempts
    last_result["_route_options_by_edge"] = last_route_options_by_edge
    last_result["_terminal_boxes"] = last_terminal_boxes
    return last_result


def solve_route_options(
    layer_edges: Sequence[Edge],
    route_options_by_edge: Mapping[Edge, Sequence[RouteOption]],
    config: CandidateRouteConfig,
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox] | None = None,
    coords: Sequence[Coordinate] = GRID_COORDS,
    include_failure_diagnostics: bool = True,
) -> Dict[str, Any]:
    """Solve an already-generated route option set."""
    normalized_edges = [_normalize_edge(edge) for edge in layer_edges]
    normalized_options = _normalize_route_options(route_options_by_edge)
    zero_route_edges = [
        edge
        for edge in normalized_edges
        if len(normalized_options.get(edge, [])) == 0
    ]
    if zero_route_edges:
        return {
            "status": "NO_CANDIDATES",
            "selected_route_count": 0,
            "selected_routes": [],
            "selected_route_scores": {},
            "selected_resource_summary": {},
            "verify_report": {"is_legal": False, "violations": [{"type": "zero_route_edges"}]},
            "is_legal": False,
            "failure_report": (
                explain_failure_basic(layer_edges, normalized_options, terminal_boxes, config)
                if include_failure_diagnostics
                else {"failure_type": "TYPE A: zero_route_edges"}
            ),
        }

    model_info = build_layer_routing_model(normalized_edges, normalized_options, config)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(getattr(config, "time_limit_seconds", 10.0))
    solver.parameters.num_search_workers = int(getattr(config, "num_workers", 8))
    status_code = solver.Solve(model_info["model"])
    status = solver.StatusName(status_code)

    if status_code not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return {
            "status": status,
            "selected_route_count": 0,
            "selected_routes": [],
            "selected_route_scores": {},
            "selected_resource_summary": {},
            "verify_report": {"is_legal": False, "violations": [{"type": "solver_status", "status": status}]},
            "is_legal": False,
            "failure_report": (
                explain_failure_basic(layer_edges, normalized_options, terminal_boxes, config)
                if include_failure_diagnostics
                else {"failure_type": "PENDING_FINAL_DIAGNOSTICS"}
            ),
        }

    selected_route_options = extract_selected_routes(solver, model_info["variables"], normalized_options)
    verify_report = verify_selected_route_options(
        selected_route_options,
        terminal_boxes,
        coords,
        config,
        layer_edges=normalized_edges,
    )
    selected_routes = [_selected_route_to_json(selected) for selected in selected_route_options]
    selected_route_scores = {
        _edge_key(tuple(route["edge"])): route["score"]
        for route in selected_routes
    }
    return {
        "status": status,
        "objective_value": solver.ObjectiveValue() if not getattr(config, "feasibility_only", True) else None,
        "selected_route_count": len(selected_route_options),
        "selected_routes": selected_routes,
        "selected_route_options": selected_route_options,
        "selected_route_scores": selected_route_scores,
        "selected_resource_summary": _selected_resource_summary(selected_route_options),
        "verify_report": verify_report,
        "is_legal": verify_report["is_legal"],
    }


def extract_selected_routes(
    solver: cp_model.CpSolver,
    variables: VariableMap,
    route_options_by_edge: Mapping[Edge, Sequence[RouteOption]],
) -> List[Dict[str, Any]]:
    """Extract selected RouteOption objects with edge and option index metadata."""
    selected: List[Dict[str, Any]] = []
    for (edge, route_index), variable in sorted(variables.items()):
        if solver.BooleanValue(variable):
            selected.append(
                {
                    "edge": edge,
                    "route_index": route_index,
                    "route_option": route_options_by_edge[edge][route_index],
                }
            )
    return selected


def verify_selected_route_options(
    selected_routes: Sequence[Dict[str, Any]],
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox] | None,
    coords: Sequence[Coordinate],
    config: CandidateRouteConfig,
    layer_edges: Optional[Sequence[Edge]] = None,
) -> Dict[str, Any]:
    """Verify selected port/stub based route options and return JSON diagnostics."""
    violations: List[Dict[str, Any]] = []
    edge_counts: Counter[Edge] = Counter(_normalize_edge(selected["edge"]) for selected in selected_routes)
    expected_edges = [_normalize_edge(edge) for edge in layer_edges] if layer_edges is not None else sorted(edge_counts)

    for edge in expected_edges:
        if edge_counts.get(edge, 0) != 1:
            violations.append({"type": "exactly_one_violation", "edge": _edge_to_json(edge), "count": edge_counts.get(edge, 0)})

    grid_edge_usage: Dict[GridEdge, List[Edge]] = defaultdict(list)
    grid_vertex_usage: Dict[Coordinate, List[Edge]] = defaultdict(list)
    port_usage: Dict[str, List[Edge]] = defaultdict(list)

    for selected in selected_routes:
        edge = _normalize_edge(selected["edge"])
        option: RouteOption = selected["route_option"]
        port_nodes = {option.start_port.node, option.end_port.node}
        if port_nodes != set(edge):
            violations.append(
                {
                    "type": "route_port_endpoint_mismatch",
                    "edge": _edge_to_json(edge),
                    "start_port": option.start_port.port_id,
                    "end_port": option.end_port.port_id,
                }
            )

        illegal_node = _first_non_endpoint_node_on_route(edge, option.resource_polyline, coords)
        if illegal_node is not None:
            violations.append({"type": "fixed_node_pass_through", "edge": _edge_to_json(edge), "illegal_node": illegal_node})

        if terminal_boxes is not None and route_intersects_forbidden_terminal_box(option.resource_polyline, edge, terminal_boxes):
            violations.append({"type": "terminal_box_intersection", "edge": _edge_to_json(edge)})

        for grid_edge in option.grid_edges:
            grid_edge_usage[grid_edge].append(edge)
        for grid_vertex in option.grid_vertices:
            grid_vertex_usage[grid_vertex].append(edge)
        for port in option.used_ports:
            port_usage[port].append(edge)

    for grid_edge, edges in grid_edge_usage.items():
        if len(edges) > 1:
            violations.append({"type": "grid_edge_overlap", "grid_edge": _grid_edge_to_json(grid_edge), "edges": [_edge_to_json(edge) for edge in edges]})
    for grid_vertex, edges in grid_vertex_usage.items():
        if len(edges) > 1:
            violations.append({"type": "grid_vertex_conflict", "grid_vertex": _point_to_json(grid_vertex), "edges": [_edge_to_json(edge) for edge in edges]})
    for port, edges in port_usage.items():
        if len(edges) > 1:
            violations.append({"type": "port_reuse", "port": port, "edges": [_edge_to_json(edge) for edge in edges]})

    return {
        "is_legal": len(violations) == 0,
        "violation_count": len(violations),
        "violations": violations,
        "selected_route_count": len(selected_routes),
    }


def explain_failure_basic(
    layer_edges: Sequence[Edge],
    route_options_by_edge: Mapping[Edge, Sequence[RouteOption]],
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox] | None,
    config: CandidateRouteConfig,
    candidate_diversity_report: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Return progressive infeasibility and candidate pressure diagnostics."""
    normalized_edges = [_normalize_edge(edge) for edge in layer_edges]
    normalized_options = _normalize_route_options(route_options_by_edge)
    zero_route_edges = [
        edge
        for edge in normalized_edges
        if len(normalized_options.get(edge, [])) == 0
    ]
    pressure = candidate_resource_pressure(normalized_options)
    min_route_option_edges = _min_route_option_edges(normalized_edges, normalized_options)
    port_saturation = _port_saturation(terminal_boxes, normalized_edges)
    port_feasibility = (
        analyze_port_feasibility(normalized_edges, normalized_options, terminal_boxes)
        if terminal_boxes is not None
        else {"by_node": {}, "bottleneck_nodes": []}
    )
    port_key_audit = audit_port_capacity_resource_keys(normalized_options)
    mandatory_resource_report = analyze_mandatory_resources(normalized_options)
    resource_relaxation_status = _resource_relaxation_status(normalized_edges, normalized_options, config)
    port_relaxation_status = _port_relaxation_status(resource_relaxation_status)
    relaxation_status = _legacy_relaxation_status(port_relaxation_status)
    diversity_report = dict(candidate_diversity_report or {"edges": [], "diversity_loss_edges": []})
    classification = _classify_failure(
        zero_route_edges,
        resource_relaxation_status,
        port_feasibility,
        port_key_audit,
        mandatory_resource_report,
        diversity_report,
    )
    failure_type = classification["failure_type"]
    return {
        "status": "INFEASIBLE" if not zero_route_edges else "NO_CANDIDATES",
        "failure_type": failure_type,
        "zero_route_edges": [_edge_to_json(edge) for edge in zero_route_edges],
        "min_route_option_edges": [_edge_to_json(edge) for edge in min_route_option_edges],
        "port_saturation_hot_nodes": _port_saturation_hot_nodes(port_saturation),
        "max_port_saturation_ratio": max(port_saturation.values(), default=0.0),
        "high_degree_nodes": _high_degree_nodes(terminal_boxes, normalized_edges),
        "relaxation_status": relaxation_status,
        "port_relaxation_status": port_relaxation_status,
        "resource_relaxation_status": resource_relaxation_status,
        "port_feasibility_by_node": port_feasibility["by_node"],
        "port_bottleneck_nodes": port_feasibility["bottleneck_nodes"],
        "port_resource_key_audit": port_key_audit,
        "mandatory_resource_report": mandatory_resource_report,
        "candidate_diversity_report": diversity_report,
        "primary_failure_type": classification["primary_failure_type"],
        "secondary_failure_types": classification["secondary_failure_types"],
        "bottleneck_resources": classification["bottleneck_resources"],
        "bottleneck_nodes": classification["bottleneck_nodes"],
        "diversity_loss_edges": classification["diversity_loss_edges"],
        "candidate_resource_pressure": pressure,
        "top_grid_edges": pressure["top_grid_edges"],
        "top_grid_vertices": pressure["top_grid_vertices"],
        "top_ports": pressure["top_ports"],
        "top_candidate_resource_edges": pressure["top_grid_edges"],
        "top_candidate_resource_vertices": pressure["top_grid_vertices"],
        "top_candidate_ports": pressure["top_ports"],
        "suggested_next_actions": _suggested_next_actions_for_failure_type(classification["primary_failure_type"]),
    }


def candidate_resource_pressure(route_options_by_edge: Mapping[Edge, Sequence[RouteOption]]) -> Dict[str, Any]:
    """Count how many candidate routes use each resource."""
    edge_usage: Counter[GridEdge] = Counter()
    vertex_usage: Counter[Coordinate] = Counter()
    port_usage: Counter[Any] = Counter()
    for options in route_options_by_edge.values():
        for option in options:
            edge_usage.update(option.grid_edges)
            vertex_usage.update(option.grid_vertices)
            port_usage.update(_port_resources_for_option(option))

    return {
        "top_grid_edges": [
            {"grid_edge": _grid_edge_to_json(edge), "usage_count": count}
            for edge, count in edge_usage.most_common(10)
        ],
        "top_grid_vertices": [
            {"grid_vertex": _point_to_json(vertex), "usage_count": count}
            for vertex, count in vertex_usage.most_common(10)
        ],
        "top_ports": [
            {"port": port if isinstance(port, str) else repr(port), "usage_count": count}
            for port, count in port_usage.most_common(10)
        ],
    }


def collect_port_capacity_resource_keys(route_options_by_edge: Mapping[Edge, Sequence[RouteOption]]) -> List[Any]:
    """Return the exact resource keys used by the CP-SAT port capacity constraints."""
    keys: set[Any] = set()
    for options in route_options_by_edge.values():
        for option in options:
            keys.update(_port_resources_for_option(option))
    return sorted(keys, key=repr)


def audit_port_capacity_resource_keys(route_options_by_edge: Mapping[Edge, Sequence[RouteOption]]) -> Dict[str, Any]:
    """Detect non-port resources that accidentally entered the port capacity resource set."""
    keys = collect_port_capacity_resource_keys(route_options_by_edge)
    non_string_keys = [key for key in keys if not isinstance(key, str)]
    coordinate_like_keys = [
        key
        for key in keys
        if isinstance(key, tuple)
        and len(key) == 2
        and all(isinstance(value, int) for value in key)
    ]
    unexpected_format_keys = [
        key
        for key in keys
        if isinstance(key, str) and not _is_port_id_like(key)
    ]
    return {
        "valid": not non_string_keys and not coordinate_like_keys,
        "port_key_count": len(keys),
        "non_string_keys": [repr(key) for key in non_string_keys],
        "coordinate_like_keys": [repr(key) for key in coordinate_like_keys],
        "unexpected_format_keys": unexpected_format_keys,
    }


def analyze_port_feasibility(
    layer_edges: Sequence[Edge],
    route_options_by_edge: Mapping[Edge, Sequence[RouteOption]],
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox],
) -> Dict[str, Any]:
    """Analyze per-node port assignment feasibility using candidate route endpoint ports."""
    normalized_edges = [_normalize_edge(edge) for edge in layer_edges]
    normalized_options = _normalize_route_options(route_options_by_edge)
    boxes = _terminal_boxes_by_node(terminal_boxes)
    degrees: Counter[int] = Counter()
    incident_edges_by_node: Dict[int, List[Edge]] = defaultdict(list)
    for edge in normalized_edges:
        degrees[edge[0]] += 1
        degrees[edge[1]] += 1
        incident_edges_by_node[edge[0]].append(edge)
        incident_edges_by_node[edge[1]].append(edge)

    by_node: Dict[str, Any] = {}
    bottleneck_nodes: List[Dict[str, Any]] = []
    for node in sorted(boxes):
        incident_edges = incident_edges_by_node.get(node, [])
        edge_ports: Dict[Edge, set[str]] = {edge: set() for edge in incident_edges}
        usage_counts: Counter[str] = Counter()
        for edge in incident_edges:
            for option in normalized_options.get(edge, []):
                port_id = _port_id_for_node(option, node)
                if port_id is None:
                    continue
                edge_ports[edge].add(port_id)
                usage_counts[port_id] += 1

        candidate_ports = sorted({port for ports in edge_ports.values() for port in ports})
        matching_size = _max_bipartite_matching_size(edge_ports)
        degree = degrees.get(node, 0)
        port_count = len(boxes[node].ports)
        edges_with_single = [edge for edge, ports in edge_ports.items() if len(ports) == 1]
        edges_with_zero = [edge for edge, ports in edge_ports.items() if len(ports) == 0]
        hall_summary = _hall_deficit_like_summary(edge_ports)
        node_report = {
            "node": node,
            "degree": degree,
            "port_count": port_count,
            "candidate_ports_used": candidate_ports,
            "candidate_port_count": len(candidate_ports),
            "max_matching_size": matching_size,
            "port_feasible": matching_size >= degree,
            "edges_with_single_available_port": [_edge_to_json(edge) for edge in edges_with_single],
            "edges_with_zero_available_port": [_edge_to_json(edge) for edge in edges_with_zero],
            "port_candidate_usage_counts": dict(sorted(usage_counts.items())),
            "hall_deficit_like_summary": hall_summary,
            "constrained_incident_edges": hall_summary.get("edge_subset", []),
        }
        by_node[str(node)] = node_report
        if degree > 0 and not node_report["port_feasible"]:
            bottleneck_nodes.append(node_report)

    return {
        "by_node": by_node,
        "bottleneck_nodes": bottleneck_nodes,
    }


def analyze_mandatory_resources(route_options_by_edge: Mapping[Edge, Sequence[RouteOption]]) -> Dict[str, Any]:
    """Find resources that every candidate for an edge is forced to use."""
    normalized_options = _normalize_route_options(route_options_by_edge)
    mandatory_by_edge: Dict[str, Any] = {}
    mandatory_resource_edges: Dict[Tuple[str, Any], List[Edge]] = defaultdict(list)

    resource_specs = (
        ("mandatory_grid_edges", "grid_edge", "grid_edge", lambda option: option.grid_edges),
        ("mandatory_body_grid_edges", "grid_edge", "body_grid_edge", lambda option: option.body_grid_edges or (option.grid_edges - option.terminal_stub_edges - option.terminal_adjacent_edges)),
        ("mandatory_terminal_stub_edges", "grid_edge", "terminal_stub_edge", lambda option: option.terminal_stub_edges),
        ("mandatory_terminal_adjacent_edges", "grid_edge", "terminal_adjacent_edge", lambda option: option.terminal_adjacent_edges),
        ("mandatory_ports", "port", "port", lambda option: set(option.used_ports)),
        ("mandatory_grid_vertices", "grid_vertex", "grid_vertex", lambda option: option.grid_vertices),
    )

    for edge, options in sorted(normalized_options.items()):
        edge_report: Dict[str, Any] = {}
        if not options:
            mandatory_by_edge[_edge_key(edge)] = edge_report
            continue
        for field_name, resource_type, resource_class, getter in resource_specs:
            mandatory = set(getter(options[0]))
            for option in options[1:]:
                mandatory &= set(getter(option))
            edge_report[field_name] = [_resource_to_json(resource_type, resource) for resource in sorted(mandatory, key=repr)]
            for resource in mandatory:
                mandatory_resource_edges[(resource_class, resource)].append(edge)
        mandatory_by_edge[_edge_key(edge)] = edge_report

    shared = []
    for (resource_class, resource), edges in sorted(mandatory_resource_edges.items(), key=lambda item: (item[0][0], repr(item[0][1]))):
        unique_edges = sorted(set(edges))
        if len(unique_edges) <= 1:
            continue
        resource_type = "grid_edge" if resource_class.endswith("edge") else resource_class
        if resource_class == "port":
            resource_type = "port"
        if resource_class == "grid_vertex":
            resource_type = "grid_vertex"
        shared.append(
            {
                "resource": [resource_type, _resource_to_json(resource_type, resource)],
                "mandatory_for_edges": [_edge_to_json(edge) for edge in unique_edges],
                "count": len(unique_edges),
                "resource_class": resource_class,
            }
        )

    return {
        "mandatory_by_edge": mandatory_by_edge,
        "shared_mandatory_resources": shared,
    }


def solve_single_layer(edges: Sequence[Edge], config: Optional[RouterConfig] = None) -> Dict[str, Any]:
    """Backward-compatible single-layer entry point."""
    if not edges:
        return {
            "config": config or RouterConfig(),
            "edges": [],
            "status": "EMPTY",
        }

    return solve_layer_routing(edges, coords=(config or RouterConfig()).terminals)


def _default_escalation_configs() -> List[CandidateRouteConfig]:
    return [
        CandidateRouteConfig(
            config_name="Config A",
            max_routes_per_edge=100,
            grid_margin=15,
            outer_margin_levels=3,
            time_limit_seconds=5,
            port_slack=0,
            force_port_pair_enumeration=True,
        ),
        CandidateRouteConfig(
            config_name="Config B",
            max_routes_per_edge=50,
            grid_margin=20,
            outer_margin_levels=4,
            time_limit_seconds=5,
            port_slack=2,
            force_port_pair_enumeration=True,
        ),
        CandidateRouteConfig(
            config_name="Config C",
            max_routes_per_edge=50,
            grid_margin=25,
            outer_margin_levels=5,
            time_limit_seconds=5,
            port_slack=4,
            force_port_pair_enumeration=True,
        ),
        CandidateRouteConfig(
            config_name="Config D",
            max_routes_per_edge=50,
            grid_margin=30,
            outer_margin_levels=6,
            time_limit_seconds=5,
            port_slack=6,
            force_port_pair_enumeration=True,
        ),
    ]


def _attempt_summary(
    attempt_index: int,
    config: CandidateRouteConfig,
    route_options_by_edge: Mapping[Edge, Sequence[RouteOption]],
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox],
    result: Mapping[str, Any],
    solve_time: float,
) -> Dict[str, Any]:
    option_counts = {edge: len(options) for edge, options in route_options_by_edge.items()}
    saturation = _port_saturation(terminal_boxes, list(route_options_by_edge))
    summary: Dict[str, Any] = {
        "attempt_index": attempt_index,
        "config_name": config.config_name or f"Config {chr(ord('A') + attempt_index)}",
        "config": _config_to_json(config),
        "route_option_counts_summary": _route_option_counts_summary(option_counts),
        "zero_route_edges": [_edge_to_json(edge) for edge, count in option_counts.items() if count == 0],
        "port_saturation_ratio_max": max(saturation.values(), default=0.0),
        "status": result["status"],
        "solve_time": solve_time,
    }
    if result.get("selected_route_count"):
        summary["selected_route_count"] = result["selected_route_count"]
    if result.get("verify_report"):
        summary["verify_report"] = result["verify_report"]
    failure_report = result.get("failure_report")
    if failure_report:
        summary["failure_type"] = failure_report.get("failure_type")
        summary["relaxation_status"] = failure_report.get("relaxation_status", {})
        summary["port_relaxation_status"] = failure_report.get("port_relaxation_status", {})
    return summary


def _config_to_json(config: CandidateRouteConfig) -> Dict[str, Any]:
    return {
        "config_name": config.config_name,
        "track_step": config.track_step,
        "box_radius": config.box_radius,
        "grid_margin": config.grid_margin,
        "outer_margin_levels": config.outer_margin_levels,
        "outer_ring_levels": list(getattr(config, "outer_ring_levels", ())),
        "port_slack": config.port_slack,
        "max_routes_per_edge": config.max_routes_per_edge,
        "time_limit_seconds": config.time_limit_seconds,
        "num_workers": config.num_workers,
        "feasibility_only": config.feasibility_only,
        "enforce_grid_edge_capacity": config.enforce_grid_edge_capacity,
        "enforce_grid_vertex_capacity": config.enforce_grid_vertex_capacity,
        "enforce_port_capacity": config.enforce_port_capacity,
        "run_optimization_after_feasible": config.run_optimization_after_feasible,
        "required_endpoint_port_coverage": config.required_endpoint_port_coverage,
        "force_port_pair_enumeration": config.force_port_pair_enumeration,
        "enforce_terminal_stub_edge_capacity": config.enforce_terminal_stub_edge_capacity,
        "enforce_terminal_adjacent_edge_capacity": config.enforce_terminal_adjacent_edge_capacity,
        "enforce_body_grid_edge_capacity": config.enforce_body_grid_edge_capacity,
    }


def _route_option_counts_summary(option_counts: Mapping[Edge, int]) -> Dict[str, float]:
    counts = sorted(option_counts.values())
    if not counts:
        return {"min": 0, "median": 0, "max": 0}
    middle = len(counts) // 2
    if len(counts) % 2 == 1:
        median = float(counts[middle])
    else:
        median = (counts[middle - 1] + counts[middle]) / 2
    return {"min": counts[0], "median": median, "max": counts[-1]}


def _min_route_option_edges(
    layer_edges: Sequence[Edge],
    route_options_by_edge: Mapping[Edge, Sequence[RouteOption]],
) -> List[Edge]:
    if not layer_edges:
        return []
    counts = {edge: len(route_options_by_edge.get(edge, [])) for edge in layer_edges}
    minimum = min(counts.values(), default=0)
    return [edge for edge, count in counts.items() if count == minimum]


def _port_saturation(
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox] | None,
    layer_edges: Sequence[Edge],
) -> Dict[str, float]:
    if terminal_boxes is None:
        return {}
    boxes = list(terminal_boxes.values()) if isinstance(terminal_boxes, Mapping) else list(terminal_boxes)
    degrees: Counter[int] = Counter()
    for left, right in layer_edges:
        degrees[int(left)] += 1
        degrees[int(right)] += 1
    return {
        str(box.node): (degrees[box.node] / len(box.ports) if box.ports else 0.0)
        for box in boxes
    }


def _port_saturation_hot_nodes(port_saturation: Mapping[str, float]) -> List[Dict[str, Any]]:
    return [
        {"node": int(node), "port_saturation_ratio": ratio}
        for node, ratio in sorted(port_saturation.items(), key=lambda item: item[1], reverse=True)
        if ratio >= 1.0
    ]


def _high_degree_nodes(
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox] | None,
    layer_edges: Sequence[Edge],
) -> List[Dict[str, Any]]:
    if terminal_boxes is None:
        return []
    boxes = list(terminal_boxes.values()) if isinstance(terminal_boxes, Mapping) else list(terminal_boxes)
    box_by_node = {box.node: box for box in boxes}
    degrees: Counter[int] = Counter()
    for left, right in layer_edges:
        degrees[int(left)] += 1
        degrees[int(right)] += 1
    return [
        {
            "node": node,
            "degree": degree,
            "port_count": len(box_by_node[node].ports),
            "port_saturation_ratio": degree / len(box_by_node[node].ports) if box_by_node[node].ports else 0.0,
        }
        for node, degree in sorted(degrees.items())
        if degree > 3
    ]


def _classify_failure(
    zero_route_edges: Sequence[Edge],
    resource_relaxation_status: Mapping[str, str],
    port_feasibility: Mapping[str, Any],
    port_key_audit: Mapping[str, Any],
    mandatory_resource_report: Mapping[str, Any],
    candidate_diversity_report: Mapping[str, Any],
) -> Dict[str, Any]:
    types: List[str] = []
    bottleneck_resources = list(mandatory_resource_report.get("shared_mandatory_resources", []))
    diversity_loss_edges = list(candidate_diversity_report.get("diversity_loss_edges", []))

    if zero_route_edges:
        types.append("TYPE A: zero_route_edges")
    if not port_key_audit.get("valid", True):
        types.append("TYPE B4: port_resource_key_bug_suspected")
    body_status = resource_relaxation_status.get("body_grid_edges_only")
    if resource_relaxation_status.get("terminal_stub_edges_only") == "INFEASIBLE" and body_status in {"OPTIMAL", "FEASIBLE"}:
        types.append("TYPE C1: terminal_stub_edge_bottleneck")
    if resource_relaxation_status.get("terminal_adjacent_edges_only") == "INFEASIBLE" and body_status in {"OPTIMAL", "FEASIBLE"}:
        types.append("TYPE C2: terminal_adjacent_escape_bottleneck")
    if body_status == "INFEASIBLE":
        types.append("TYPE C3: body_grid_edge_bottleneck")
    if resource_relaxation_status.get("all_grid_edges_without_ports") == "INFEASIBLE":
        if resource_relaxation_status.get("all_grid_edges_without_terminal_stub_edges") in {"OPTIMAL", "FEASIBLE"}:
            types.append("TYPE C1: terminal_stub_edge_bottleneck")
        if resource_relaxation_status.get("all_grid_edges_without_terminal_adjacent_edges") in {"OPTIMAL", "FEASIBLE"}:
            types.append("TYPE C2: terminal_adjacent_escape_bottleneck")
    if mandatory_resource_report.get("shared_mandatory_resources"):
        types.append("TYPE C4: shared_mandatory_grid_resource")
    if any(edge.get("loss_type") == "RAW_GENERATOR_NARROW" for edge in diversity_loss_edges):
        types.append("TYPE C5: candidate_generation_too_narrow")
    if any(edge.get("loss_type") == "PRUNING_COLLAPSE" for edge in diversity_loss_edges):
        types.append("TYPE C6: pruning_collapse")

    bottleneck_nodes = port_feasibility.get("bottleneck_nodes", [])
    if any(node["degree"] > node["port_count"] for node in bottleneck_nodes):
        types.append("TYPE B1: insufficient_port_count")
    if any(
        node["port_count"] >= node["degree"] and node["candidate_port_count"] < node["degree"]
        for node in bottleneck_nodes
    ):
        types.append("TYPE B2: insufficient_candidate_port_coverage")
    if any(
        node["candidate_port_count"] >= node["degree"] and node["max_matching_size"] < node["degree"]
        for node in bottleneck_nodes
    ):
        types.append("TYPE B3: port_matching_bottleneck")
    if resource_relaxation_status.get("ports_only") == "INFEASIBLE":
        types.append("TYPE B3: port_matching_bottleneck")
    if resource_relaxation_status.get("grid_vertices_only") == "INFEASIBLE":
        types.append("TYPE D: grid_vertex_bottleneck")
    if not types and resource_relaxation_status.get("full_model") == "INFEASIBLE":
        types.append("TYPE E: candidate_diversity_insufficient")
    if not types:
        types.append("TYPE F: solver_timeout_unknown")

    deduped = list(dict.fromkeys(types))
    primary = deduped[0]
    failure_type = "TYPE MIXED" if len(deduped) > 1 else primary
    return {
        "failure_type": failure_type,
        "primary_failure_type": primary,
        "secondary_failure_types": deduped[1:],
        "bottleneck_resources": bottleneck_resources[:20],
        "bottleneck_nodes": bottleneck_nodes,
        "diversity_loss_edges": diversity_loss_edges,
    }


def _suggested_next_actions_for_failure_type(failure_type: str) -> List[str]:
    if failure_type.startswith("TYPE A"):
        return ["Increase max_routes_per_edge or add route templates."]
    if failure_type.startswith("TYPE B1"):
        return ["Increase ports_per_side or port_slack."]
    if failure_type.startswith("TYPE B2"):
        return ["Preserve more port-pair diversity during pruning."]
    if failure_type.startswith("TYPE B3"):
        return ["Rebalance candidate generation across incident edges and ports."]
    if failure_type.startswith("TYPE B4"):
        return ["Audit used_ports and CP-SAT port resource keys."]
    if failure_type.startswith("TYPE C1"):
        return ["Diversify terminal stub exits and inspect mandatory terminal-stub resources."]
    if failure_type.startswith("TYPE C2"):
        return ["Diversify terminal-adjacent escape tracks around saturated terminals."]
    if failure_type.startswith("TYPE C3"):
        return ["Add body-grid route diversity or increase routing-grid margins."]
    if failure_type.startswith("TYPE C4"):
        return ["Inspect shared mandatory resources; raw candidates may already be locked to the same resource."]
    if failure_type.startswith("TYPE C5"):
        return ["Broaden raw candidate generation and enable port-pair enumeration."]
    if failure_type.startswith("TYPE C6"):
        return ["Relax balanced pruning quotas to preserve raw port diversity."]
    if failure_type.startswith("TYPE C"):
        return ["Increase grid_margin, outer_margin_levels, or candidate diversity."]
    if failure_type.startswith("TYPE D"):
        return ["Relax vertex capacity for compatible stubs or increase offset tracks."]
    if failure_type.startswith("TYPE E"):
        return ["Increase candidate diversity and inspect top candidate resource pressure."]
    return ["Increase solver time limit or inspect timeout diagnostics."]


def _add_capacity_constraints(
    model: cp_model.CpModel,
    variables: VariableMap,
    route_options_by_edge: Mapping[Edge, Sequence[RouteOption]],
    resource_getter: Any,
) -> None:
    usage: Dict[Any, List[cp_model.IntVar]] = defaultdict(list)
    for (edge, route_index), variable in variables.items():
        option = route_options_by_edge[edge][route_index]
        for resource in resource_getter(option):
            usage[resource].append(variable)

    for resource_variables in usage.values():
        if len(resource_variables) > 1:
            model.Add(sum(resource_variables) <= 1)


def _port_resources_for_option(option: RouteOption) -> Tuple[Any, ...]:
    return tuple(option.used_ports)


def _is_port_id_like(value: str) -> bool:
    return re.fullmatch(r"n\d+_[NESW]\d+", value) is not None


def _terminal_boxes_by_node(
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox],
) -> Dict[int, TerminalBox]:
    if isinstance(terminal_boxes, Mapping):
        return {int(node): box for node, box in terminal_boxes.items()}
    return {int(box.node): box for box in terminal_boxes}


def _port_id_for_node(option: RouteOption, node: int) -> str | None:
    if option.start_port.node == node:
        return option.start_port.port_id
    if option.end_port.node == node:
        return option.end_port.port_id
    return None


def _max_bipartite_matching_size(edge_ports: Mapping[Edge, set[str]]) -> int:
    matched_edge_by_port: Dict[str, Edge] = {}

    def augment(edge: Edge, seen_ports: set[str]) -> bool:
        for port in sorted(edge_ports.get(edge, set())):
            if port in seen_ports:
                continue
            seen_ports.add(port)
            matched_edge = matched_edge_by_port.get(port)
            if matched_edge is None or augment(matched_edge, seen_ports):
                matched_edge_by_port[port] = edge
                return True
        return False

    matching_size = 0
    for edge in sorted(edge_ports):
        if augment(edge, set()):
            matching_size += 1
    return matching_size


def _hall_deficit_like_summary(edge_ports: Mapping[Edge, set[str]]) -> Dict[str, Any]:
    edges = list(edge_ports)
    if not edges:
        return {
            "max_deficit": 0,
            "edge_subset": [],
            "port_union": [],
            "checked_subset_count": 0,
        }

    best_deficit = 0
    best_subset: Tuple[Edge, ...] = ()
    best_ports: set[str] = set()
    checked = 0
    max_subset_size = len(edges) if len(edges) <= 12 else 12
    for size in range(1, max_subset_size + 1):
        for subset in combinations(edges, size):
            checked += 1
            ports = set().union(*(edge_ports[edge] for edge in subset))
            deficit = len(subset) - len(ports)
            if deficit > best_deficit:
                best_deficit = deficit
                best_subset = subset
                best_ports = ports

    return {
        "max_deficit": best_deficit,
        "edge_subset": [_edge_to_json(edge) for edge in best_subset],
        "port_union": sorted(best_ports),
        "checked_subset_count": checked,
        "truncated": len(edges) > max_subset_size,
    }


def _port_relaxation_status(resource_relaxation_status: Mapping[str, str]) -> Dict[str, str]:
    return {
        "exactly_one_only": resource_relaxation_status.get("exactly_one_only", "UNKNOWN"),
        "ports_only": resource_relaxation_status.get("ports_only", "UNKNOWN"),
        "with_ports_only": resource_relaxation_status.get("ports_only", "UNKNOWN"),
        "without_ports_with_grid_edges": resource_relaxation_status.get("all_grid_edges_without_ports", "UNKNOWN"),
        "without_ports_with_grid_vertices": resource_relaxation_status.get("grid_vertices_only", "UNKNOWN"),
        "full_model": resource_relaxation_status.get("full_model", "UNKNOWN"),
    }


def _resource_relaxation_status(
    layer_edges: Sequence[Edge],
    route_options_by_edge: Mapping[Edge, Sequence[RouteOption]],
    config: CandidateRouteConfig,
) -> Dict[str, str]:
    if any(len(route_options_by_edge.get(edge, [])) == 0 for edge in layer_edges):
        return {
            "exactly_one_only": "NO_CANDIDATES",
            "ports_only": "NO_CANDIDATES",
            "terminal_stub_edges_only": "NO_CANDIDATES",
            "terminal_adjacent_edges_only": "NO_CANDIDATES",
            "body_grid_edges_only": "NO_CANDIDATES",
            "all_grid_edges_without_ports": "NO_CANDIDATES",
            "all_grid_edges_without_terminal_stub_edges": "NO_CANDIDATES",
            "all_grid_edges_without_terminal_adjacent_edges": "NO_CANDIDATES",
            "grid_vertices_only": "NO_CANDIDATES",
            "full_model": "NO_CANDIDATES",
        }

    stages = {
        "exactly_one_only": replace(
            config,
            feasibility_only=True,
            enforce_port_capacity=False,
            enforce_grid_edge_capacity=False,
            enforce_grid_vertex_capacity=False,
        ),
        "ports_only": replace(
            config,
            feasibility_only=True,
            enforce_port_capacity=True,
            enforce_grid_edge_capacity=False,
            enforce_terminal_stub_edge_capacity=False,
            enforce_terminal_adjacent_edge_capacity=False,
            enforce_body_grid_edge_capacity=False,
            enforce_grid_vertex_capacity=False,
        ),
        "terminal_stub_edges_only": replace(
            config,
            feasibility_only=True,
            enforce_port_capacity=False,
            enforce_grid_edge_capacity=False,
            enforce_terminal_stub_edge_capacity=True,
            enforce_terminal_adjacent_edge_capacity=False,
            enforce_body_grid_edge_capacity=False,
            enforce_grid_vertex_capacity=False,
        ),
        "terminal_adjacent_edges_only": replace(
            config,
            feasibility_only=True,
            enforce_port_capacity=False,
            enforce_grid_edge_capacity=False,
            enforce_terminal_stub_edge_capacity=False,
            enforce_terminal_adjacent_edge_capacity=True,
            enforce_body_grid_edge_capacity=False,
            enforce_grid_vertex_capacity=False,
        ),
        "body_grid_edges_only": replace(
            config,
            feasibility_only=True,
            enforce_port_capacity=False,
            enforce_grid_edge_capacity=False,
            enforce_terminal_stub_edge_capacity=False,
            enforce_terminal_adjacent_edge_capacity=False,
            enforce_body_grid_edge_capacity=True,
            enforce_grid_vertex_capacity=False,
        ),
        "all_grid_edges_without_ports": replace(
            config,
            feasibility_only=True,
            enforce_port_capacity=False,
            enforce_grid_edge_capacity=True,
            enforce_terminal_stub_edge_capacity=False,
            enforce_terminal_adjacent_edge_capacity=False,
            enforce_body_grid_edge_capacity=False,
            enforce_grid_vertex_capacity=False,
        ),
        "all_grid_edges_without_terminal_stub_edges": replace(
            config,
            feasibility_only=True,
            enforce_port_capacity=False,
            enforce_grid_edge_capacity=False,
            enforce_terminal_stub_edge_capacity=False,
            enforce_terminal_adjacent_edge_capacity=True,
            enforce_body_grid_edge_capacity=True,
            enforce_grid_vertex_capacity=False,
        ),
        "all_grid_edges_without_terminal_adjacent_edges": replace(
            config,
            feasibility_only=True,
            enforce_port_capacity=False,
            enforce_grid_edge_capacity=False,
            enforce_terminal_stub_edge_capacity=True,
            enforce_terminal_adjacent_edge_capacity=False,
            enforce_body_grid_edge_capacity=True,
            enforce_grid_vertex_capacity=False,
        ),
        "grid_vertices_only": replace(
            config,
            feasibility_only=True,
            enforce_port_capacity=False,
            enforce_grid_edge_capacity=False,
            enforce_terminal_stub_edge_capacity=False,
            enforce_terminal_adjacent_edge_capacity=False,
            enforce_body_grid_edge_capacity=False,
            enforce_grid_vertex_capacity=True,
        ),
        "full_model": replace(
            config,
            feasibility_only=True,
            enforce_port_capacity=True,
            enforce_grid_edge_capacity=True,
            enforce_terminal_stub_edge_capacity=False,
            enforce_terminal_adjacent_edge_capacity=False,
            enforce_body_grid_edge_capacity=False,
            enforce_grid_vertex_capacity=True,
        ),
    }
    statuses: Dict[str, str] = {}
    for name, stage_config in stages.items():
        model_info = build_layer_routing_model(layer_edges, route_options_by_edge, stage_config)
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = min(float(getattr(config, "time_limit_seconds", 10.0)), 2.0)
        solver.parameters.num_search_workers = int(getattr(config, "num_workers", 8))
        statuses[name] = solver.StatusName(solver.Solve(model_info["model"]))
    return statuses


def _progressive_relaxation_status(
    layer_edges: Sequence[Edge],
    route_options_by_edge: Mapping[Edge, Sequence[RouteOption]],
    config: CandidateRouteConfig,
) -> Dict[str, str]:
    return _legacy_relaxation_status(_port_relaxation_status(_resource_relaxation_status(layer_edges, route_options_by_edge, config)))


def _legacy_relaxation_status(port_relaxation_status: Mapping[str, str]) -> Dict[str, str]:
    return {
        "exactly_one_only": port_relaxation_status.get("exactly_one_only", "UNKNOWN"),
        "with_ports": port_relaxation_status.get("with_ports_only", "UNKNOWN"),
        "with_grid_edges": port_relaxation_status.get("without_ports_with_grid_edges", "UNKNOWN"),
        "with_grid_vertices": port_relaxation_status.get("full_model", "UNKNOWN"),
    }


def _suggested_next_actions(
    layer_edges: Sequence[Edge],
    route_options_by_edge: Mapping[Edge, Sequence[RouteOption]],
    config: CandidateRouteConfig,
) -> List[str]:
    statuses = _progressive_relaxation_status(layer_edges, route_options_by_edge, config)
    if "NO_CANDIDATES" in statuses.values():
        return ["Generate at least one legal candidate for every edge."]
    if statuses["with_ports"] == "INFEASIBLE":
        return ["Increase port count or diversify port-pair candidates."]
    if statuses["with_grid_edges"] == "INFEASIBLE":
        return ["Diversify candidate tracks to reduce grid-edge bottlenecks."]
    if statuses["with_grid_vertices"] == "INFEASIBLE":
        return ["Inspect vertex capacity strictness or add more detour candidates."]
    return ["Inspect candidate resource pressure and solver time limit."]


def _objective_cost(option: RouteOption, config: CandidateRouteConfig) -> int:
    return (
        int(getattr(config, "length_weight", 1)) * option.length
        + int(getattr(config, "bend_weight", 1)) * option.bend_count
        + int(getattr(config, "outside_weight", 1)) * option.outside_penalty
        + int(getattr(config, "score_weight", 1)) * option.score
    )


def _selected_resource_summary(selected_routes: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    grid_edges = set()
    grid_vertices = set()
    ports = set()
    total_length = 0
    total_bend_count = 0
    total_outside_penalty = 0
    total_score = 0
    for selected in selected_routes:
        option: RouteOption = selected["route_option"]
        grid_edges.update(option.grid_edges)
        grid_vertices.update(option.grid_vertices)
        ports.update(option.used_ports)
        total_length += option.length
        total_bend_count += option.bend_count
        total_outside_penalty += option.outside_penalty
        total_score += option.score
    return {
        "grid_edge_count": len(grid_edges),
        "grid_vertex_count": len(grid_vertices),
        "port_count": len(ports),
        "total_length": total_length,
        "total_bend_count": total_bend_count,
        "total_outside_penalty": total_outside_penalty,
        "total_score": total_score,
    }


def _selected_route_to_json(selected: Dict[str, Any]) -> Dict[str, Any]:
    option: RouteOption = selected["route_option"]
    return {
        "edge": _edge_to_json(selected["edge"]),
        "route_index": selected["route_index"],
        "start_port": option.start_port.port_id,
        "end_port": option.end_port.port_id,
        "polyline": [_point_to_json(point) for point in option.resource_polyline],
        "length": option.length,
        "bend_count": option.bend_count,
        "outside_penalty": option.outside_penalty,
        "score": option.score,
        "joint_option_id": option.joint_option_id,
        "skeleton_id": option.body_skeleton_id,
        "connector_option_id": option.connector_option_id,
        "follows_joint_assignment": option.follows_joint_assignment,
    }


def _normalize_route_options(route_options_by_edge: Mapping[Edge, Sequence[RouteOption]]) -> Dict[Edge, List[RouteOption]]:
    return {
        _normalize_edge(edge): list(options)
        for edge, options in route_options_by_edge.items()
    }


def _normalize_edge(edge: Edge) -> Edge:
    return (int(edge[0]), int(edge[1]))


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
        for start, end in zip(polyline, polyline[1:]):
            if _point_on_segment(point, start, end):
                return node
    return None


def _point_on_segment(point: Coordinate, start: Coordinate, end: Coordinate) -> bool:
    if start[0] == end[0]:
        return point[0] == start[0] and min(start[1], end[1]) <= point[1] <= max(start[1], end[1])
    if start[1] == end[1]:
        return point[1] == start[1] and min(start[0], end[0]) <= point[0] <= max(start[0], end[0])
    return False


def _edge_key(edge: Edge) -> str:
    return f"({edge[0]},{edge[1]})"


def _edge_to_json(edge: Edge) -> List[int]:
    return [int(edge[0]), int(edge[1])]


def _point_to_json(point: Coordinate) -> List[int]:
    return [int(point[0]), int(point[1])]


def _grid_edge_to_json(grid_edge: GridEdge) -> List[List[int]]:
    return [_point_to_json(grid_edge[0]), _point_to_json(grid_edge[1])]


def _resource_to_json(resource_type: str, resource: Any) -> Any:
    if resource_type == "grid_edge":
        return _grid_edge_to_json(resource)
    if resource_type == "grid_vertex":
        return _point_to_json(resource)
    if resource_type == "port":
        return str(resource)
    return resource
