from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
from itertools import combinations
from time import perf_counter
from typing import Any, Iterable, Mapping, Sequence, Tuple

from ortools.sat.python import cp_model

from .geometry import polyline_to_grid_edges, polyline_to_grid_vertices
from .problem import GRID_COORDS
from .route_generation import (
    CandidateRouteConfig,
    RouteOption,
    balanced_prune_route_options,
    build_routing_tracks,
    generate_raw_route_options_for_edge,
    generate_route_options_for_layer,
)
from .terminal import TerminalBox, get_ports_for_node, segment_intersects_terminal_box, terminal_boxes_forbidden_regions

Coordinate = Tuple[int, int]
Edge = Tuple[int, int]
GridEdge = Tuple[Coordinate, Coordinate]


def classify_vertex_conflicts(
    route_a: Any,
    route_b: Any,
    coords: Sequence[Coordinate] = GRID_COORDS,
    track_step: int = 1,
) -> list[dict[str, Any]]:
    """Classify every shared grid vertex between two routes."""
    edge_a, polyline_a, option_a = _route_to_parts(route_a)
    edge_b, polyline_b, option_b = _route_to_parts(route_b)
    vertices_a = polyline_to_grid_vertices(polyline_a, track_step=track_step)
    vertices_b = polyline_to_grid_vertices(polyline_b, track_step=track_step)
    conflicts: list[dict[str, Any]] = []
    for vertex in sorted(vertices_a & vertices_b):
        conflict_type = _classify_shared_vertex(
            vertex,
            edge_a,
            polyline_a,
            option_a,
            edge_b,
            polyline_b,
            option_b,
            coords,
            track_step,
        )
        conflicts.append({"vertex": _point_to_json(vertex), "conflict_type": conflict_type})
    return conflicts


def solve_max_routable_subset(
    layer_edges: Sequence[Edge],
    route_options_by_edge: Mapping[Edge, Sequence[RouteOption]],
    config: CandidateRouteConfig | None = None,
    time_limit_seconds: float | None = None,
) -> dict[str, Any]:
    """Select the largest legal subset of edges using the current candidate set."""
    cfg = config or CandidateRouteConfig()
    normalized_edges = [_normalize_edge(edge) for edge in layer_edges]
    normalized_options = _normalize_route_options(route_options_by_edge)
    model = cp_model.CpModel()
    variables: dict[tuple[Edge, int], cp_model.IntVar] = {}
    for edge in normalized_edges:
        edge_vars = []
        for index, _option in enumerate(normalized_options.get(edge, [])):
            variable = model.NewBoolVar(f"subset_{edge[0]}_{edge[1]}_{index:03d}")
            variables[(edge, index)] = variable
            edge_vars.append(variable)
        if edge_vars:
            model.Add(sum(edge_vars) <= 1)

    if getattr(cfg, "enforce_port_capacity", True):
        _add_capacity_constraints(model, variables, normalized_options, lambda option: option.used_ports)
    if getattr(cfg, "enforce_grid_edge_capacity", True):
        _add_capacity_constraints(model, variables, normalized_options, lambda option: option.grid_edges)
    if getattr(cfg, "enforce_grid_vertex_capacity", True):
        _add_capacity_constraints(model, variables, normalized_options, lambda option: option.grid_vertices)

    model.Maximize(sum(variables.values()))
    solver = cp_model.CpSolver()
    limit = float(time_limit_seconds if time_limit_seconds is not None else getattr(cfg, "time_limit_seconds", 10.0))
    solver.parameters.max_time_in_seconds = min(limit, 10.0)
    solver.parameters.num_search_workers = int(getattr(cfg, "num_workers", 8))
    status_code = solver.Solve(model)
    status = solver.StatusName(status_code)

    selected_edges: list[Edge] = []
    selected_candidates: list[dict[str, Any]] = []
    if status_code in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        for (edge, route_index), variable in sorted(variables.items()):
            if solver.BooleanValue(variable):
                selected_edges.append(edge)
                selected_candidates.append({"edge": _edge_to_json(edge), "route_index": route_index})

    selected_edge_set = set(selected_edges)
    unrouted_edges = [edge for edge in normalized_edges if edge not in selected_edge_set]
    return {
        "status": status,
        "max_selected_edges": len(selected_edges),
        "selected_edges": [_edge_to_json(edge) for edge in selected_edges],
        "selected_candidates": selected_candidates,
        "unrouted_edges": [_edge_to_json(edge) for edge in unrouted_edges],
        "blocking_resources": _blocking_resources(normalized_options, limit=20),
    }


def solve_vertex_relaxation_models(
    layer_edges: Sequence[Edge],
    route_options_by_edge: Mapping[Edge, Sequence[RouteOption]],
    config: CandidateRouteConfig,
    coords: Sequence[Coordinate] = GRID_COORDS,
) -> dict[str, str]:
    """Run diagnostic route-selection models with progressively relaxed vertex rules."""
    return {
        "strict_vertex_capacity": _solve_custom_vertex_model(layer_edges, route_options_by_edge, config, "strict", coords),
        "crossing_only_vertex_rule": _solve_custom_vertex_model(layer_edges, route_options_by_edge, config, "crossing_only", coords),
        "no_vertex_capacity": _solve_custom_vertex_model(layer_edges, route_options_by_edge, config, "none", coords),
        "terminal_relaxed_vertex_rule": _solve_custom_vertex_model(layer_edges, route_options_by_edge, config, "terminal_relaxed", coords),
    }


def solve_relaxed_selected_solution(
    layer_edges: Sequence[Edge],
    route_options_by_edge: Mapping[Edge, Sequence[RouteOption]],
    config: CandidateRouteConfig,
    coords: Sequence[Coordinate] = GRID_COORDS,
    vertex_rule: str = "crossing_only",
) -> dict[str, Any]:
    """Select routes under a diagnostic relaxed vertex rule and return JSON plus internal records."""
    normalized_edges = [_normalize_edge(edge) for edge in layer_edges]
    normalized_options = _normalize_route_options(route_options_by_edge)
    if any(not normalized_options.get(edge) for edge in normalized_edges):
        return {
            "status": "NO_CANDIDATES",
            "selected_route_count": 0,
            "selected_routes": [],
            "_selected_route_options": [],
        }

    model = cp_model.CpModel()
    variables: dict[tuple[Edge, int], cp_model.IntVar] = {}
    for edge in normalized_edges:
        edge_vars = []
        for index, _option in enumerate(normalized_options[edge]):
            variable = model.NewBoolVar(f"relaxed_{vertex_rule}_{edge[0]}_{edge[1]}_{index:03d}")
            variables[(edge, index)] = variable
            edge_vars.append(variable)
        model.Add(sum(edge_vars) == 1)

    _add_capacity_constraints(model, variables, normalized_options, lambda option: option.used_ports)
    _add_capacity_constraints(model, variables, normalized_options, lambda option: option.grid_edges)
    if vertex_rule == "crossing_only":
        _add_crossing_only_constraints(model, variables, normalized_options, coords)
    elif vertex_rule == "terminal_relaxed":
        _add_capacity_constraints(model, variables, normalized_options, _body_vertices_for_option)
    elif vertex_rule == "strict":
        _add_capacity_constraints(model, variables, normalized_options, lambda option: option.grid_vertices)

    model.Minimize(
        sum(
            variable * normalized_options[edge][route_index].score
            for (edge, route_index), variable in variables.items()
        )
    )
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = min(float(getattr(config, "time_limit_seconds", 10.0)), 10.0)
    solver.parameters.num_search_workers = int(getattr(config, "num_workers", 8))
    status_code = solver.Solve(model)
    status = solver.StatusName(status_code)

    selected_records: list[dict[str, Any]] = []
    selected_routes: list[dict[str, Any]] = []
    if status_code in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        for (edge, route_index), variable in sorted(variables.items()):
            if not solver.BooleanValue(variable):
                continue
            option = normalized_options[edge][route_index]
            selected_records.append({"edge": edge, "route_index": route_index, "route_option": option})
            selected_routes.append(_route_option_selection_to_json(edge, route_index, option))

    return {
        "status": status,
        "vertex_rule": vertex_rule,
        "selected_route_count": len(selected_routes),
        "selected_routes": selected_routes,
        "_selected_route_options": selected_records,
    }


def strict_violations_from_relaxed_solution(
    selected_route_options: Sequence[Mapping[str, Any]],
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox],
    coords: Sequence[Coordinate],
    config: CandidateRouteConfig,
    layer_edges: Sequence[Edge],
) -> dict[str, Any]:
    """Run strict verifier on a relaxed diagnostic selection and classify shared vertices."""
    from .cpsat_router import verify_selected_route_options

    verify_report = verify_selected_route_options(
        selected_route_options,
        terminal_boxes,
        coords,
        config,
        layer_edges=layer_edges,
    )
    vertex_counts: dict[Coordinate, Counter[str]] = defaultdict(Counter)
    vertex_pairs: dict[Coordinate, list[dict[str, Any]]] = defaultdict(list)
    records = list(selected_route_options)
    for left, right in combinations(records, 2):
        left_edge = _normalize_edge(left["edge"])
        right_edge = _normalize_edge(right["edge"])
        for conflict in classify_vertex_conflicts(left["route_option"], right["route_option"], coords=coords):
            conflict_type = conflict["conflict_type"]
            if conflict_type == "ALLOWED_REAL_ENDPOINT":
                continue
            vertex = tuple(conflict["vertex"])
            vertex_counts[vertex][conflict_type] += 1
            if len(vertex_pairs[vertex]) < 12:
                left_ports = _ports_touching_vertex(left["route_option"], vertex)
                right_ports = _ports_touching_vertex(right["route_option"], vertex)
                vertex_pairs[vertex].append(
                    {
                        "edges": [_edge_to_json(left_edge), _edge_to_json(right_edge)],
                        "route_indices": [left["route_index"], right["route_index"]],
                        "conflict_type": conflict_type,
                        "ports": left_ports + right_ports,
                    }
                )

    shared_vertices = [
        {
            "vertex": _point_to_json(vertex),
            "conflict_type_counts": dict(counts),
            "candidate_pairs": vertex_pairs[vertex],
            "involved_edges": _unique_edges_from_pairs(vertex_pairs[vertex]),
            "involved_ports": _unique_ports_from_pairs(vertex_pairs[vertex]),
            "involved_nodes": _unique_nodes_from_pairs(vertex_pairs[vertex]),
        }
        for vertex, counts in sorted(vertex_counts.items(), key=lambda item: (sum(item[1].values()), item[0]), reverse=True)
    ]
    return {
        "strict_verify_report": verify_report,
        "strict_shared_vertices": shared_vertices,
        "strict_shared_vertex_count": len(shared_vertices),
    }


def analyze_vertex_conflicts(
    route_options_by_edge: Mapping[Edge, Sequence[RouteOption]],
    coords: Sequence[Coordinate] = GRID_COORDS,
    limit: int = 20,
    max_pair_checks: int | None = None,
) -> list[dict[str, Any]]:
    """Return the hottest candidate-pair vertex conflicts with split conflict types."""
    normalized_options = _normalize_route_options(route_options_by_edge)
    vertex_counts: dict[Coordinate, Counter[str]] = defaultdict(Counter)
    vertex_pairs: dict[Coordinate, list[dict[str, Any]]] = defaultdict(list)
    candidates = _candidate_records(normalized_options)
    pair_checks = 0
    for left, right in combinations(candidates, 2):
        if left["edge"] == right["edge"]:
            continue
        pair_checks += 1
        if max_pair_checks is not None and pair_checks > max_pair_checks:
            break
        for conflict in classify_vertex_conflicts(left["option"], right["option"], coords=coords):
            vertex = tuple(conflict["vertex"])
            conflict_type = str(conflict["conflict_type"])
            if conflict_type == "ALLOWED_REAL_ENDPOINT":
                continue
            vertex_counts[vertex][conflict_type] += 1
            if len(vertex_pairs[vertex]) < 12:
                vertex_pairs[vertex].append(
                    {
                        "edges": [_edge_to_json(left["edge"]), _edge_to_json(right["edge"])],
                        "route_indices": [left["route_index"], right["route_index"]],
                        "conflict_type": conflict_type,
                    }
                )

    ranked = sorted(vertex_counts.items(), key=lambda item: (sum(item[1].values()), item[0]), reverse=True)
    return [
        {
            "vertex": _point_to_json(vertex),
            "conflict_type_counts": dict(counts),
            "candidate_pairs": vertex_pairs[vertex],
        }
        for vertex, counts in ranked[:limit]
    ]


def analyze_candidate_conflict_graph(
    route_options_by_edge: Mapping[Edge, Sequence[RouteOption]],
    coords: Sequence[Coordinate] = GRID_COORDS,
    limit: int = 20,
    max_pair_checks: int | None = None,
) -> dict[str, Any]:
    """Build route-candidate conflict ratios and hotspot summaries."""
    normalized_options = _normalize_route_options(route_options_by_edge)
    candidates = _candidate_records(normalized_options)
    conflict_degree: Counter[str] = Counter()
    edge_pair_totals: Counter[tuple[Edge, Edge]] = Counter()
    edge_pair_conflicts: Counter[tuple[Edge, Edge]] = Counter()
    vertex_usage: Counter[Coordinate] = Counter()
    original_edge_pressure: Counter[Edge] = Counter()

    pair_checks = 0
    truncated = False
    for left, right in combinations(candidates, 2):
        if left["edge"] == right["edge"]:
            continue
        pair_checks += 1
        if max_pair_checks is not None and pair_checks > max_pair_checks:
            truncated = True
            break
        edge_pair = tuple(sorted((left["edge"], right["edge"])))
        edge_pair_totals[edge_pair] += 1
        conflict_types = _candidate_conflict_types(left["option"], right["option"], coords)
        if not conflict_types:
            continue
        edge_pair_conflicts[edge_pair] += 1
        left_key = _candidate_key(left["edge"], left["route_index"])
        right_key = _candidate_key(right["edge"], right["route_index"])
        conflict_degree[left_key] += 1
        conflict_degree[right_key] += 1
        original_edge_pressure[left["edge"]] += 1
        original_edge_pressure[right["edge"]] += 1
        if "grid_vertex_conflict" in conflict_types:
            vertex_usage.update(left["option"].grid_vertices & right["option"].grid_vertices)

    ratios = []
    for edge_pair, total in edge_pair_totals.items():
        conflicting = edge_pair_conflicts.get(edge_pair, 0)
        ratios.append(
            {
                "edges": [_edge_to_json(edge_pair[0]), _edge_to_json(edge_pair[1])],
                "conflicting_candidate_pairs": conflicting,
                "all_candidate_pairs": total,
                "conflict_ratio": conflicting / total if total else 0.0,
            }
        )
    ratios.sort(key=lambda item: (item["conflict_ratio"], item["conflicting_candidate_pairs"], item["edges"]), reverse=True)

    return {
        "route_option_counts": {_edge_key(edge): len(options) for edge, options in normalized_options.items()},
        "pair_checks": pair_checks,
        "pair_check_limit": max_pair_checks,
        "pair_checks_truncated": truncated,
        "top_candidate_conflict_degree": [
            {"candidate": key, "conflict_degree": degree}
            for key, degree in conflict_degree.most_common(limit)
        ],
        "top_conflict_vertices": [
            {"vertex": _point_to_json(vertex), "conflict_count": count}
            for vertex, count in vertex_usage.most_common(limit)
        ],
        "top_conflict_original_edges": [
            {"edge": _edge_to_json(edge), "conflict_count": count}
            for edge, count in original_edge_pressure.most_common(limit)
        ],
        "top_edge_pair_conflict_ratio": ratios[:limit],
    }


def generate_hotspot_avoiding_candidates(
    layer_edges: Sequence[Edge],
    coords: Sequence[Coordinate],
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox],
    config: CandidateRouteConfig,
    base_route_options: Mapping[Edge, Sequence[RouteOption]] | None = None,
    hot_vertex_limit: int = 20,
) -> dict[Edge, list[RouteOption]]:
    """Generate a second candidate pass that preserves routes avoiding hot vertices."""
    base_options = (
        _normalize_route_options(base_route_options)
        if base_route_options is not None
        else generate_route_options_for_layer(layer_edges, coords, terminal_boxes, config)
    )
    hot_vertices = {
        vertex
        for vertex, _count in Counter(
            vertex
            for options in base_options.values()
            for option in options
            for vertex in option.grid_vertices
        ).most_common(hot_vertex_limit)
    }
    wider_config = replace(
        config,
        max_routes_per_edge=config.max_routes_per_edge,
        outer_margin_levels=max(config.outer_margin_levels, 4),
        outer_ring_levels=(1, 2, 3, 4),
        force_port_pair_enumeration=True,
    )
    tracks = build_routing_tracks(coords, wider_config)
    result: dict[Edge, list[RouteOption]] = {}
    for edge in [_normalize_edge(edge) for edge in layer_edges]:
        raw = generate_raw_route_options_for_edge(edge, coords, terminal_boxes, wider_config, tracks=tracks)
        rescored = [_with_hotspot_score(option, hot_vertices) for option in raw]
        combined = list(base_options.get(edge, [])) + rescored
        deduped = _dedupe_options(combined)
        result[edge] = balanced_prune_route_options(
            deduped,
            config.max_routes_per_edge,
            edge,
            terminal_boxes,
            config,
        )
    return result


def solve_grid_flow_oracle(
    layer_edges: Sequence[Edge],
    coords: Sequence[Coordinate],
    terminal_boxes: Mapping[int, TerminalBox],
    config: CandidateRouteConfig,
) -> dict[str, Any]:
    """Run a direct grid-flow diagnostic oracle on the current routing grid."""
    started_at = perf_counter()
    normalized_edges = [_normalize_edge(edge) for edge in layer_edges]
    graph = _build_grid_oracle_graph(coords, terminal_boxes, config)
    model = cp_model.CpModel()
    directed_arcs = graph["directed_arcs"]
    undirected_by_arc = graph["undirected_by_arc"]
    flow: dict[tuple[int, tuple[Coordinate, Coordinate]], cp_model.IntVar] = {}
    start_vars: dict[tuple[int, str], cp_model.IntVar] = {}
    end_vars: dict[tuple[int, str], cp_model.IntVar] = {}
    use_vertex: dict[tuple[int, Coordinate], cp_model.IntVar] = {}

    for commodity, edge in enumerate(normalized_edges):
        allowed_arcs = _allowed_arcs_for_edge(directed_arcs, edge, terminal_boxes)
        for arc in allowed_arcs:
            flow[(commodity, arc)] = model.NewBoolVar(f"f_{commodity}_{arc[0]}_{arc[1]}")
        for port in get_ports_for_node(terminal_boxes, edge[0]):
            start_vars[(commodity, port.port_id)] = model.NewBoolVar(f"s_{commodity}_{port.port_id}")
        for port in get_ports_for_node(terminal_boxes, edge[1]):
            end_vars[(commodity, port.port_id)] = model.NewBoolVar(f"t_{commodity}_{port.port_id}")
        model.Add(sum(start_vars[(commodity, port.port_id)] for port in get_ports_for_node(terminal_boxes, edge[0])) == 1)
        model.Add(sum(end_vars[(commodity, port.port_id)] for port in get_ports_for_node(terminal_boxes, edge[1])) == 1)

        outgoing_by_node: dict[Coordinate, list[cp_model.IntVar]] = defaultdict(list)
        incoming_by_node: dict[Coordinate, list[cp_model.IntVar]] = defaultdict(list)
        for arc in allowed_arcs:
            variable = flow[(commodity, arc)]
            outgoing_by_node[arc[0]].append(variable)
            incoming_by_node[arc[1]].append(variable)

        for node in graph["nodes"]:
            supply = [
                start_vars[(commodity, port.port_id)]
                for port in get_ports_for_node(terminal_boxes, edge[0])
                if port.coord == node
            ]
            demand = [
                end_vars[(commodity, port.port_id)]
                for port in get_ports_for_node(terminal_boxes, edge[1])
                if port.coord == node
            ]
            model.Add(sum(outgoing_by_node[node]) - sum(incoming_by_node[node]) == sum(supply) - sum(demand))
            incident = outgoing_by_node[node] + incoming_by_node[node] + supply + demand
            if incident:
                vertex_var = model.NewBoolVar(f"v_{commodity}_{node}")
                use_vertex[(commodity, node)] = vertex_var
                for variable in incident:
                    model.Add(variable <= vertex_var)
                model.Add(vertex_var <= sum(incident))

    for port_id in {port.port_id for box in terminal_boxes.values() for port in box.ports}:
        vars_for_port = [var for (commodity, pid), var in start_vars.items() if pid == port_id]
        vars_for_port.extend(var for (commodity, pid), var in end_vars.items() if pid == port_id)
        if len(vars_for_port) > 1:
            model.Add(sum(vars_for_port) <= 1)

    for undirected in graph["undirected_edges"]:
        vars_for_edge = [
            variable
            for (commodity, arc), variable in flow.items()
            if undirected_by_arc[arc] == undirected
        ]
        if len(vars_for_edge) > 1:
            model.Add(sum(vars_for_edge) <= 1)

    exempt_vertices = {port.coord for box in terminal_boxes.values() for port in box.ports}
    exempt_vertices.update(port.stub_end for box in terminal_boxes.values() for port in box.ports)
    for node in graph["nodes"]:
        if node in exempt_vertices:
            continue
        vars_for_node = [var for (commodity, vertex), var in use_vertex.items() if vertex == node]
        if len(vars_for_node) > 1:
            model.Add(sum(vars_for_node) <= 1)

    model.Minimize(sum(flow.values()))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(getattr(config, "time_limit_seconds", 60.0))
    solver.parameters.num_search_workers = int(getattr(config, "num_workers", 8))
    status_code = solver.Solve(model)
    return {
        "status": solver.StatusName(status_code),
        "solve_time": perf_counter() - started_at,
        "grid_node_count": len(graph["nodes"]),
        "grid_edge_count": len(graph["undirected_edges"]),
        "commodity_count": len(normalized_edges),
        "flow_variable_count": len(flow),
    }


def build_row_k4_diagnostics(
    layer_edges: Sequence[Edge],
    coords: Sequence[Coordinate],
    terminal_boxes: Mapping[int, TerminalBox],
    route_options_by_edge: Mapping[Edge, Sequence[RouteOption]],
    config: CandidateRouteConfig,
    planarity_status: Mapping[str, Any],
    include_grid_flow_oracle: bool = True,
    include_hotspot_candidates: bool = True,
    max_conflict_pair_checks: int | None = None,
    max_subset_time_limit_seconds: float | None = None,
    strict_violation_count_before: int | None = None,
) -> dict[str, Any]:
    """Assemble the focused ROW_K4 diagnostic report."""
    from .cpsat_router import analyze_port_feasibility, explain_failure_basic, solve_route_options

    normalized_edges = [_normalize_edge(edge) for edge in layer_edges]
    route_options = _normalize_route_options(route_options_by_edge)
    family_counts = Counter(
        option.route_family
        for options in route_options.values()
        for option in options
    )
    family_counts_by_edge = {
        _edge_key(edge): dict(Counter(option.route_family for option in options))
        for edge, options in sorted(route_options.items())
    }
    pairwise_limit = min(20, max(len(options) for options in route_options.values())) if route_options else 0
    pairwise_options = _limit_options_per_edge(route_options, pairwise_limit)
    relaxation_options = _limit_options_per_edge(route_options, min(25, pairwise_limit or 25))
    failure_report = explain_failure_basic(normalized_edges, route_options, terminal_boxes, config)
    max_subset_sample = min(30, max(len(options) for options in route_options.values())) if route_options else 0
    max_subset_options = _limit_options_per_edge(route_options, max_subset_sample)
    max_subset = solve_max_routable_subset(
        normalized_edges,
        max_subset_options,
        config,
        time_limit_seconds=max_subset_time_limit_seconds,
    )
    vertex_relaxation = solve_vertex_relaxation_models(normalized_edges, relaxation_options, config, coords)
    relaxed_selection_internal = solve_relaxed_selected_solution(
        normalized_edges,
        relaxation_options,
        config,
        coords,
        vertex_rule="crossing_only",
    )
    relaxed_selected_records = list(relaxed_selection_internal.get("_selected_route_options", []))
    relaxed_selection = {
        key: value
        for key, value in relaxed_selection_internal.items()
        if not key.startswith("_")
    }
    strict_relaxed_violations = strict_violations_from_relaxed_solution(
        relaxed_selected_records,
        terminal_boxes,
        coords,
        config,
        normalized_edges,
    )
    shared_stub_vertices = [
        item
        for item in strict_relaxed_violations["strict_shared_vertices"]
        if item.get("conflict_type_counts", {}).get("SHARED_STUB_VERTEX", 0) > 0
    ]
    conflict_graph = analyze_candidate_conflict_graph(
        pairwise_options,
        coords,
        max_pair_checks=max_conflict_pair_checks,
    )
    vertex_conflicts = analyze_vertex_conflicts(
        pairwise_options,
        coords,
        max_pair_checks=max_conflict_pair_checks,
    )
    if include_hotspot_candidates:
        hotspot_options = generate_hotspot_avoiding_candidates(normalized_edges, coords, terminal_boxes, config, route_options)
        hotspot_result = solve_route_options(
            normalized_edges,
            hotspot_options,
            config,
            terminal_boxes=terminal_boxes,
            coords=coords,
            include_failure_diagnostics=False,
        )
        hotspot_summary = {
            "status": hotspot_result["status"],
            "selected_route_count": hotspot_result.get("selected_route_count", 0),
            "verify_is_legal": hotspot_result.get("verify_report", {}).get("is_legal", False),
            "route_candidate_count": {_edge_key(edge): len(hotspot_options.get(edge, [])) for edge in normalized_edges},
        }
    else:
        hotspot_summary = {
            "status": "SKIPPED",
            "reason": "disabled for this diagnostics run",
            "selected_route_count": 0,
            "verify_is_legal": False,
            "route_candidate_count": {},
        }
    oracle = (
        solve_grid_flow_oracle(normalized_edges, coords, terminal_boxes, replace(config, time_limit_seconds=min(max(config.time_limit_seconds, 1.0), 2.0)))
        if include_grid_flow_oracle
        else {"status": "SKIPPED", "reason": "disabled for this diagnostics run"}
    )
    classification = classify_planar_unroutable_failure(
        candidate_status=vertex_relaxation["strict_vertex_capacity"],
        vertex_relaxation_status=vertex_relaxation,
        grid_flow_oracle_status=oracle["status"],
        max_selected_edges=max_subset["max_selected_edges"],
        edge_count=len(normalized_edges),
    )
    failure_report.update(classification)
    family_counts_dict = dict(sorted(family_counts.items()))
    stub_separation_family_counts = {
        family: count
        for family, count in family_counts_dict.items()
        if family.startswith("STUB_SEPARATION")
        or family.startswith("TERMINAL_ESCAPE")
        or family.startswith("PORT_STUB")
    }
    strict_after_count = int(strict_relaxed_violations["strict_shared_vertex_count"])
    return {
        "benchmark_name": "ROW_K4_STRESS",
        "planarity_status": dict(planarity_status),
        "route_candidate_count": {_edge_key(edge): len(route_options.get(edge, [])) for edge in normalized_edges},
        "route_family_counts": family_counts_dict,
        "route_family_counts_by_edge": family_counts_by_edge,
        "shared_stub_vertex_count": len(shared_stub_vertices),
        "shared_stub_vertices": shared_stub_vertices,
        "stub_separation_family_counts": stub_separation_family_counts,
        "strict_violation_count_before": (
            strict_violation_count_before
            if strict_violation_count_before is not None
            else strict_after_count
        ),
        "strict_violation_count_after_if_relaxed_solution_reselected": strict_after_count,
        "port_feasibility": analyze_port_feasibility(normalized_edges, route_options, terminal_boxes),
        "resource_relaxation": failure_report.get("resource_relaxation_status", {}),
        "vertex_relaxation_status": vertex_relaxation,
        "selected_relaxed_solution": relaxed_selection,
        "strict_violations_from_relaxed_solution": strict_relaxed_violations,
        "max_routable_subset": max_subset,
        "max_routable_subset_sample_per_edge": max_subset_sample,
        "max_subset_time_limit_seconds": max_subset_time_limit_seconds,
        "max_routable_subset_count": max_subset["max_selected_edges"],
        "unrouted_edges": max_subset["unrouted_edges"],
        "vertex_conflict_analysis": vertex_conflicts,
        "vertex_conflict_analysis_sample_per_edge": pairwise_limit,
        "top_vertex_conflicts": vertex_conflicts[:20],
        "conflict_graph": conflict_graph,
        "conflict_graph_sample_per_edge": pairwise_limit,
        "max_conflict_pair_checks": max_conflict_pair_checks,
        "top_edge_pair_conflict_ratio": conflict_graph["top_edge_pair_conflict_ratio"],
        "relaxed_vertex_solution": {
            "status": vertex_relaxation["crossing_only_vertex_rule"],
            "legal_solution": False,
            "note": "Diagnostic only; relaxed vertex solutions are not treated as legal output.",
        },
        "hotspot_avoiding_candidate_result": hotspot_summary,
        "grid_flow_oracle_result": oracle,
        "failure_report": failure_report,
    }


def classify_planar_unroutable_failure(
    candidate_status: str,
    vertex_relaxation_status: Mapping[str, str],
    grid_flow_oracle_status: str,
    max_selected_edges: int,
    edge_count: int,
) -> dict[str, Any]:
    """Map ROW_K4 diagnostic statuses into R-class failure types."""
    strict = vertex_relaxation_status.get("strict_vertex_capacity", "UNKNOWN")
    crossing_only = vertex_relaxation_status.get("crossing_only_vertex_rule", "UNKNOWN")
    no_vertex = vertex_relaxation_status.get("no_vertex_capacity", "UNKNOWN")
    feasible_statuses = {"OPTIMAL", "FEASIBLE"}
    if strict == "INFEASIBLE" and crossing_only in feasible_statuses:
        failure_type = "TYPE R4: vertex_rule_too_strict_for_current_candidate_set"
        actions = ["Inspect TRUE_CROSSING vs TOUCH_AT_BEND counts before changing legal verifier rules."]
    elif candidate_status == "INFEASIBLE" and grid_flow_oracle_status in feasible_statuses:
        failure_type = "TYPE R1: planar_but_candidate_insufficient"
        actions = ["Broaden ROW_K4 candidate generation with hotspot-avoiding and multi-ring route families."]
    elif grid_flow_oracle_status == "INFEASIBLE":
        failure_type = "TYPE R2: planar_but_current_grid_insufficient"
        actions = ["Try larger margins/finer grid before treating ROW_K4 as fixed-position orthogonal infeasible."]
    elif no_vertex in feasible_statuses and strict == "INFEASIBLE":
        failure_type = "TYPE R4: vertex_rule_too_strict_for_current_candidate_set"
        actions = ["Classify vertex contacts; distinguish crossings from compatible terminal/bend touches."]
    elif max_selected_edges >= max(0, edge_count - 1):
        failure_type = "TYPE R3: planar_but_fixed_position_orthogonal_infeasible_suspected"
        actions = ["The candidate set routes nearly all edges; inspect the small unrouted set and fixed-position topology."]
    else:
        failure_type = "TYPE R2: planar_but_current_grid_insufficient"
        actions = ["Increase grid/ring diversity and compare against the grid-flow oracle."]
    return {
        "failure_type": failure_type,
        "primary_failure_type": failure_type,
        "secondary_failure_types": [],
        "suggested_next_actions": actions,
    }


def _solve_custom_vertex_model(
    layer_edges: Sequence[Edge],
    route_options_by_edge: Mapping[Edge, Sequence[RouteOption]],
    config: CandidateRouteConfig,
    vertex_rule: str,
    coords: Sequence[Coordinate],
) -> str:
    normalized_edges = [_normalize_edge(edge) for edge in layer_edges]
    normalized_options = _normalize_route_options(route_options_by_edge)
    if any(not normalized_options.get(edge) for edge in normalized_edges):
        return "NO_CANDIDATES"
    model = cp_model.CpModel()
    variables: dict[tuple[Edge, int], cp_model.IntVar] = {}
    for edge in normalized_edges:
        edge_vars = []
        for index, _option in enumerate(normalized_options[edge]):
            variable = model.NewBoolVar(f"{vertex_rule}_{edge[0]}_{edge[1]}_{index:03d}")
            variables[(edge, index)] = variable
            edge_vars.append(variable)
        model.Add(sum(edge_vars) == 1)

    _add_capacity_constraints(model, variables, normalized_options, lambda option: option.used_ports)
    _add_capacity_constraints(model, variables, normalized_options, lambda option: option.grid_edges)
    if vertex_rule == "strict":
        _add_capacity_constraints(model, variables, normalized_options, lambda option: option.grid_vertices)
    elif vertex_rule == "terminal_relaxed":
        _add_capacity_constraints(model, variables, normalized_options, _body_vertices_for_option)
    elif vertex_rule == "crossing_only":
        _add_crossing_only_constraints(model, variables, normalized_options, coords)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = min(float(getattr(config, "time_limit_seconds", 10.0)), 5.0)
    solver.parameters.num_search_workers = int(getattr(config, "num_workers", 8))
    return solver.StatusName(solver.Solve(model))


def _add_capacity_constraints(
    model: cp_model.CpModel,
    variables: Mapping[tuple[Edge, int], cp_model.IntVar],
    route_options_by_edge: Mapping[Edge, Sequence[RouteOption]],
    resource_getter: Any,
) -> None:
    usage: dict[Any, list[cp_model.IntVar]] = defaultdict(list)
    for (edge, route_index), variable in variables.items():
        for resource in resource_getter(route_options_by_edge[edge][route_index]):
            usage[resource].append(variable)
    for resource_variables in usage.values():
        if len(resource_variables) > 1:
            model.Add(sum(resource_variables) <= 1)


def _add_crossing_only_constraints(
    model: cp_model.CpModel,
    variables: Mapping[tuple[Edge, int], cp_model.IntVar],
    route_options_by_edge: Mapping[Edge, Sequence[RouteOption]],
    coords: Sequence[Coordinate],
) -> None:
    candidates = _candidate_records(route_options_by_edge)
    for left, right in combinations(candidates, 2):
        if left["edge"] == right["edge"]:
            continue
        conflicts = classify_vertex_conflicts(left["option"], right["option"], coords=coords)
        if any(conflict["conflict_type"] == "TRUE_CROSSING" for conflict in conflicts):
            model.Add(variables[(left["edge"], left["route_index"])] + variables[(right["edge"], right["route_index"])] <= 1)


def _candidate_conflict_types(left: RouteOption, right: RouteOption, coords: Sequence[Coordinate]) -> set[str]:
    conflict_types = set()
    if set(left.used_ports) & set(right.used_ports):
        conflict_types.add("port_conflict")
    if left.grid_edges & right.grid_edges:
        conflict_types.add("grid_edge_conflict")
    vertex_conflicts = [
        conflict
        for conflict in classify_vertex_conflicts(left, right, coords=coords)
        if conflict["conflict_type"] != "ALLOWED_REAL_ENDPOINT"
    ]
    if vertex_conflicts:
        conflict_types.add("grid_vertex_conflict")
    if (left.terminal_stub_edges | left.terminal_adjacent_edges) & (right.terminal_stub_edges | right.terminal_adjacent_edges):
        conflict_types.add("terminal_box_conflict")
    return conflict_types


def _classify_shared_vertex(
    vertex: Coordinate,
    edge_a: Edge,
    polyline_a: tuple[Coordinate, ...],
    option_a: RouteOption | None,
    edge_b: Edge,
    polyline_b: tuple[Coordinate, ...],
    option_b: RouteOption | None,
    coords: Sequence[Coordinate],
    track_step: int,
) -> str:
    if _is_allowed_real_endpoint(vertex, edge_a, polyline_a, edge_b, polyline_b, coords):
        return "ALLOWED_REAL_ENDPOINT"
    if _reuses_vertex(polyline_a, vertex, track_step) or _reuses_vertex(polyline_b, vertex, track_step):
        return "SELF_VERTEX_REUSE"
    if _is_terminal_resource_vertex(option_a, vertex) or _is_terminal_resource_vertex(option_b, vertex):
        return "SHARED_STUB_VERTEX"
    orientation_a = _vertex_orientations(polyline_a, vertex)
    orientation_b = _vertex_orientations(polyline_b, vertex)
    if orientation_a["passes_through"] and orientation_b["passes_through"]:
        if orientation_a["orientations"] == {"H"} and orientation_b["orientations"] == {"V"}:
            return "TRUE_CROSSING"
        if orientation_a["orientations"] == {"V"} and orientation_b["orientations"] == {"H"}:
            return "TRUE_CROSSING"
    if orientation_a["is_bend"] or orientation_b["is_bend"]:
        return "TOUCH_AT_BEND"
    return "SHARED_NON_ENDPOINT_TOUCH"


def _vertex_orientations(polyline: tuple[Coordinate, ...], vertex: Coordinate) -> dict[str, Any]:
    orientations: set[str] = set()
    interior_hits = 0
    for start, end in zip(polyline, polyline[1:]):
        if not _point_on_segment(vertex, start, end):
            continue
        orientations.add("H" if start[1] == end[1] else "V")
        if vertex != start and vertex != end:
            interior_hits += 1
    is_polyline_vertex = vertex in polyline[1:-1]
    return {
        "orientations": orientations,
        "passes_through": interior_hits > 0,
        "is_bend": is_polyline_vertex and len(orientations) > 1,
    }


def _body_vertices_for_option(option: RouteOption) -> set[Coordinate]:
    terminal_edges = set(option.terminal_stub_edges) | set(option.terminal_adjacent_edges)
    terminal_vertices = {point for edge in terminal_edges for point in edge}
    return set(option.grid_vertices) - terminal_vertices


def _is_terminal_resource_vertex(option: RouteOption | None, vertex: Coordinate) -> bool:
    if option is None:
        return False
    terminal_edges = set(option.terminal_stub_edges) | set(option.terminal_adjacent_edges)
    return any(vertex in edge for edge in terminal_edges)


def _reuses_vertex(polyline: tuple[Coordinate, ...], vertex: Coordinate, track_step: int) -> bool:
    visit_indices = []
    sequence_index = 0
    for start, end in zip(polyline, polyline[1:]):
        points = _points_on_segment(start, end, track_step)
        if sequence_index > 0:
            points = points[1:]
        for point in points:
            if point == vertex:
                visit_indices.append(sequence_index)
            sequence_index += 1
    return len(visit_indices) > 1


def _is_allowed_real_endpoint(
    point: Coordinate,
    left_edge: Edge,
    left_polyline: tuple[Coordinate, ...],
    right_edge: Edge,
    right_polyline: tuple[Coordinate, ...],
    coords: Sequence[Coordinate],
) -> bool:
    if point not in {left_polyline[0], left_polyline[-1]}:
        return False
    if point not in {right_polyline[0], right_polyline[-1]}:
        return False
    common_nodes = set(left_edge) & set(right_edge)
    return any(node < len(coords) and (int(coords[node][0]), int(coords[node][1])) == point for node in common_nodes)


def _route_to_parts(route: Any) -> tuple[Edge, tuple[Coordinate, ...], RouteOption | None]:
    if isinstance(route, RouteOption):
        return _normalize_edge(route.edge), tuple(route.resource_polyline), route
    if isinstance(route, Mapping):
        edge = route.get("edge")
        polyline = route.get("resource_polyline", route.get("polyline"))
        option = route.get("route_option")
        if isinstance(option, RouteOption):
            return _normalize_edge(edge), tuple(option.resource_polyline), option
        return _normalize_edge(edge), _normalize_polyline(polyline), None
    edge, polyline = route
    return _normalize_edge(edge), _normalize_polyline(polyline), None


def _route_option_selection_to_json(edge: Edge, route_index: int, option: RouteOption) -> dict[str, Any]:
    return {
        "edge": _edge_to_json(edge),
        "route_index": int(route_index),
        "route_family": option.route_family,
        "start_port": option.start_port.port_id,
        "end_port": option.end_port.port_id,
        "polyline": [_point_to_json(point) for point in option.resource_polyline],
        "score": option.score,
        "length": option.length,
        "bend_count": option.bend_count,
    }


def _ports_touching_vertex(option: RouteOption, vertex: Coordinate) -> list[dict[str, Any]]:
    ports = []
    for port in (option.start_port, option.end_port):
        stub_edge = _canonical_grid_edge(port.coord, port.stub_end)
        terminal_edges = set(option.terminal_stub_edges) | set(option.terminal_adjacent_edges)
        if vertex in stub_edge or any(vertex in edge for edge in terminal_edges):
            ports.append(
                {
                    "port_id": port.port_id,
                    "node": int(port.node),
                    "side": port.side,
                    "coord": _point_to_json(port.coord),
                    "stub_end": _point_to_json(port.stub_end),
                }
            )
    return ports


def _unique_edges_from_pairs(pairs: Sequence[Mapping[str, Any]]) -> list[list[int]]:
    seen = set()
    edges = []
    for pair in pairs:
        for edge in pair.get("edges", []):
            key = tuple(edge)
            if key in seen:
                continue
            seen.add(key)
            edges.append([int(edge[0]), int(edge[1])])
    return edges


def _unique_ports_from_pairs(pairs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    seen = set()
    ports = []
    for pair in pairs:
        for port in pair.get("ports", []):
            key = port.get("port_id")
            if key in seen:
                continue
            seen.add(key)
            ports.append(dict(port))
    return ports


def _unique_nodes_from_pairs(pairs: Sequence[Mapping[str, Any]]) -> list[int]:
    nodes = {
        int(port["node"])
        for pair in pairs
        for port in pair.get("ports", [])
        if "node" in port
    }
    return sorted(nodes)


def _blocking_resources(route_options_by_edge: Mapping[Edge, Sequence[RouteOption]], limit: int) -> list[dict[str, Any]]:
    usage: dict[tuple[str, Any], set[Edge]] = defaultdict(set)
    for edge, options in route_options_by_edge.items():
        for option in options:
            for resource in option.grid_edges:
                usage[("grid_edge", resource)].add(edge)
            for resource in option.grid_vertices:
                usage[("grid_vertex", resource)].add(edge)
            for resource in option.used_ports:
                usage[("port", resource)].add(edge)
    shared = [
        (kind, resource, edges)
        for (kind, resource), edges in usage.items()
        if len(edges) > 1
    ]
    shared.sort(key=lambda item: (len(item[2]), repr(item[1])), reverse=True)
    return [
        {
            "resource": [kind, _resource_to_json(kind, resource)],
            "candidate_edge_count": len(edges),
            "edges": [_edge_to_json(edge) for edge in sorted(edges)],
        }
        for kind, resource, edges in shared[:limit]
    ]


def _candidate_records(route_options_by_edge: Mapping[Edge, Sequence[RouteOption]]) -> list[dict[str, Any]]:
    return [
        {"edge": edge, "route_index": route_index, "option": option}
        for edge, options in sorted(route_options_by_edge.items())
        for route_index, option in enumerate(options)
    ]


def _with_hotspot_score(option: RouteOption, hot_vertices: set[Coordinate]) -> RouteOption:
    hot_hits = len(set(option.grid_vertices) & hot_vertices)
    family = option.route_family
    if hot_hits == 0 and family in {"Z_X", "Z_Y"}:
        family = "AVOID_HOT_VERTEX_Z"
    elif hot_hits == 0 and family == "PERIMETER":
        family = "AVOID_HOT_VERTEX_U"
    elif family.startswith("OUTER_RING_2"):
        family = "SECOND_RING_PERIMETER"
    elif family.startswith("OUTER_RING_3"):
        family = "THIRD_RING_PERIMETER"
    elif hot_hits <= 1 and family.startswith("OUTER_RING"):
        family = "OFFSET_CHANNEL_ROUTE"
    return replace(option, score=option.score + hot_hits * 25, route_family=family)


def _dedupe_options(options: Iterable[RouteOption]) -> list[RouteOption]:
    deduped: dict[tuple[str, str, tuple[Coordinate, ...]], RouteOption] = {}
    for option in options:
        key = (option.start_port.port_id, option.end_port.port_id, option.resource_polyline)
        previous = deduped.get(key)
        if previous is None or option.score < previous.score:
            deduped[key] = option
    return sorted(deduped.values(), key=lambda option: (option.score, option.length, option.bend_count, option.polyline))


def _limit_options_per_edge(
    route_options_by_edge: Mapping[Edge, Sequence[RouteOption]],
    limit: int,
) -> dict[Edge, list[RouteOption]]:
    return {
        edge: list(options)[:limit]
        for edge, options in route_options_by_edge.items()
    }


def _build_grid_oracle_graph(
    coords: Sequence[Coordinate],
    terminal_boxes: Mapping[int, TerminalBox],
    config: CandidateRouteConfig,
) -> dict[str, Any]:
    tracks = build_routing_tracks(coords, config)
    xs = {int(point[0]) for point in coords}
    ys = {int(point[1]) for point in coords}
    xs.update(tracks["x_tracks"])
    ys.update(tracks["y_tracks"])
    for box in terminal_boxes.values():
        for port in box.ports:
            xs.update([port.coord[0], port.stub_end[0]])
            ys.update([port.coord[1], port.stub_end[1]])
    x_values = sorted(xs)
    y_values = sorted(ys)
    nodes = {(x, y) for x in x_values for y in y_values}
    undirected_edges: set[GridEdge] = set()
    for y in y_values:
        for left, right in zip(x_values, x_values[1:]):
            undirected_edges.add(_canonical_grid_edge((left, y), (right, y)))
    for x in x_values:
        for bottom, top in zip(y_values, y_values[1:]):
            undirected_edges.add(_canonical_grid_edge((x, bottom), (x, top)))
    directed_arcs: list[tuple[Coordinate, Coordinate]] = []
    undirected_by_arc: dict[tuple[Coordinate, Coordinate], GridEdge] = {}
    for edge in sorted(undirected_edges):
        a, b = edge
        directed_arcs.extend([(a, b), (b, a)])
        undirected_by_arc[(a, b)] = edge
        undirected_by_arc[(b, a)] = edge
    return {
        "nodes": sorted(nodes),
        "undirected_edges": sorted(undirected_edges),
        "directed_arcs": directed_arcs,
        "undirected_by_arc": undirected_by_arc,
    }


def _allowed_arcs_for_edge(
    directed_arcs: Sequence[tuple[Coordinate, Coordinate]],
    edge: Edge,
    terminal_boxes: Mapping[int, TerminalBox],
) -> list[tuple[Coordinate, Coordinate]]:
    forbidden = terminal_boxes_forbidden_regions(terminal_boxes, allowed_nodes=set(edge))
    allowed = []
    for arc in directed_arcs:
        if any(segment_intersects_terminal_box(arc, box) for box in forbidden):
            continue
        allowed.append(arc)
    return allowed


def _points_on_segment(start: Coordinate, end: Coordinate, track_step: int) -> list[Coordinate]:
    if start == end:
        return [start]
    distance = abs(end[0] - start[0]) + abs(end[1] - start[1])
    step = max(track_step, 1)
    if distance % step != 0:
        step = 1
    count = distance // step
    if start[0] == end[0]:
        delta = step if end[1] > start[1] else -step
        return [(start[0], start[1] + index * delta) for index in range(count + 1)]
    delta = step if end[0] > start[0] else -step
    return [(start[0] + index * delta, start[1]) for index in range(count + 1)]


def _point_on_segment(point: Coordinate, start: Coordinate, end: Coordinate) -> bool:
    if start[0] == end[0]:
        return point[0] == start[0] and min(start[1], end[1]) <= point[1] <= max(start[1], end[1])
    if start[1] == end[1]:
        return point[1] == start[1] and min(start[0], end[0]) <= point[0] <= max(start[0], end[0])
    return False


def _normalize_edge(edge: Sequence[int]) -> Edge:
    left, right = int(edge[0]), int(edge[1])
    return (left, right) if left <= right else (right, left)


def _normalize_polyline(polyline: Sequence[Sequence[int]]) -> tuple[Coordinate, ...]:
    return tuple((int(point[0]), int(point[1])) for point in polyline)


def _normalize_route_options(route_options_by_edge: Mapping[Edge, Sequence[RouteOption]] | None) -> dict[Edge, list[RouteOption]]:
    return {
        _normalize_edge(edge): list(options)
        for edge, options in (route_options_by_edge or {}).items()
    }


def _canonical_grid_edge(a: Coordinate, b: Coordinate) -> GridEdge:
    return (a, b) if a <= b else (b, a)


def _candidate_key(edge: Edge, route_index: int) -> str:
    return f"{_edge_key(edge)}#{route_index}"


def _edge_key(edge: Edge) -> str:
    return f"({int(edge[0])},{int(edge[1])})"


def _edge_to_json(edge: Edge) -> list[int]:
    return [int(edge[0]), int(edge[1])]


def _point_to_json(point: Coordinate) -> list[int]:
    return [int(point[0]), int(point[1])]


def _grid_edge_to_json(edge: GridEdge) -> list[list[int]]:
    return [_point_to_json(edge[0]), _point_to_json(edge[1])]


def _resource_to_json(kind: str, resource: Any) -> Any:
    if kind == "grid_edge":
        return _grid_edge_to_json(resource)
    if kind == "grid_vertex":
        return _point_to_json(resource)
    return resource
