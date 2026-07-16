"""Strict resource-fidelity and connector-extension diagnostics for Stage 6D.5."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
from typing import Any, Mapping, Sequence

from ortools.sat.python import cp_model

Coordinate = tuple[int, int]
Edge = tuple[int, int]
GridEdge = tuple[Coordinate, Coordinate]

ZONE_NAMES = (
    "REAL_ENDPOINT",
    "TERMINAL_STUB",
    "TERMINAL_ADJACENT",
    "BODY_ENTRY_CONNECTOR",
    "BODY_SKELETON_CORE",
    "BODY_EXIT_CONNECTOR",
    "FIXED_NODE_DETOUR",
    "OUTER_BODY",
    "UNCLASSIFIED_BODY",
)


def normalize_edge(edge: Sequence[int]) -> Edge:
    u, v = int(edge[0]), int(edge[1])
    return (u, v) if u <= v else (v, u)


def normalize_point(point: Sequence[int]) -> Coordinate:
    return (int(point[0]), int(point[1]))


def normalize_grid_edge(edge: Sequence[Sequence[int]]) -> GridEdge:
    a, b = normalize_point(edge[0]), normalize_point(edge[1])
    return (a, b) if a <= b else (b, a)


def skeleton_resources(skeleton: Mapping[str, Any] | Any) -> tuple[set[Coordinate], set[GridEdge]]:
    if isinstance(skeleton, Mapping):
        vertices = skeleton.get("body_vertices", []) or []
        edges = skeleton.get("body_grid_edges", []) or []
    else:
        vertices = getattr(skeleton, "body_vertices", set())
        edges = getattr(skeleton, "body_grid_edges", set())
    return (
        {normalize_point(point) for point in vertices},
        {normalize_grid_edge(edge) for edge in edges},
    )


def resource_fidelity(skeleton: Mapping[str, Any] | Any, option: Any) -> dict[str, Any]:
    macro_vertices, macro_edges = skeleton_resources(skeleton)
    detailed_vertices = {normalize_point(point) for point in getattr(option, "body_vertices", set())}
    detailed_edges = {normalize_grid_edge(edge) for edge in getattr(option, "body_grid_edges", set())}
    vertex_union = macro_vertices | detailed_vertices
    edge_union = macro_edges | detailed_edges
    return {
        "selected_macro_body_vertices": _points_json(macro_vertices),
        "selected_macro_body_grid_edges": _edges_json(macro_edges),
        "detailed_route_body_vertices": _points_json(detailed_vertices),
        "detailed_route_body_grid_edges": _edges_json(detailed_edges),
        "extra_body_vertices_outside_macro": _points_json(detailed_vertices - macro_vertices),
        "extra_body_edges_outside_macro": _edges_json(detailed_edges - macro_edges),
        "missing_macro_body_vertices": _points_json(macro_vertices - detailed_vertices),
        "missing_macro_body_edges": _edges_json(macro_edges - detailed_edges),
        "body_vertex_jaccard": len(macro_vertices & detailed_vertices) / len(vertex_union) if vertex_union else 1.0,
        "body_edge_jaccard": len(macro_edges & detailed_edges) / len(edge_union) if edge_union else 1.0,
    }


def partition_route_vertices(
    edge: Edge,
    option: Any,
    skeleton: Mapping[str, Any] | Any,
    coords: Sequence[Coordinate],
) -> dict[str, set[Coordinate]]:
    edge = normalize_edge(edge)
    macro_core, _ = skeleton_resources(skeleton)
    all_vertices = {normalize_point(point) for point in getattr(option, "grid_vertices", set())}
    stub = {normalize_point(point) for point in getattr(option, "terminal_stub_vertices", set())}
    adjacent = {normalize_point(point) for point in getattr(option, "terminal_adjacent_vertices", set())}
    endpoints = {normalize_point(coords[edge[0]]), normalize_point(coords[edge[1]])}
    zones = {name: set() for name in ZONE_NAMES}
    zones["REAL_ENDPOINT"] = all_vertices & endpoints
    zones["TERMINAL_STUB"] = (all_vertices & stub) - endpoints
    zones["TERMINAL_ADJACENT"] = (all_vertices & adjacent) - endpoints - zones["TERMINAL_STUB"]
    zones["BODY_SKELETON_CORE"] = all_vertices & macro_core
    assigned = set().union(*zones.values())
    remaining = all_vertices - assigned
    fixed_nodes = {normalize_point(point) for point in coords} - endpoints
    bounds = _bounds(coords)
    entry, exit_vertex = _skeleton_entry_exit(skeleton, macro_core)
    for vertex in remaining:
        if _outside_bounds(vertex, bounds):
            zones["OUTER_BODY"].add(vertex)
        elif _is_fixed_node_detour_vertex(vertex, fixed_nodes, option):
            zones["FIXED_NODE_DETOUR"].add(vertex)
        elif entry is not None and (exit_vertex is None or _distance(vertex, entry) <= _distance(vertex, exit_vertex)):
            zones["BODY_ENTRY_CONNECTOR"].add(vertex)
        elif exit_vertex is not None:
            zones["BODY_EXIT_CONNECTOR"].add(vertex)
        else:
            zones["UNCLASSIFIED_BODY"].add(vertex)
    return zones


def route_zone_record(
    edge: Edge,
    option: Any,
    skeleton: Mapping[str, Any] | Any,
    coords: Sequence[Coordinate],
    *,
    other_selected_skeleton_vertices: set[Coordinate] | None = None,
) -> dict[str, Any]:
    zones = partition_route_vertices(edge, option, skeleton, coords)
    fidelity = resource_fidelity(skeleton, option)
    connector_zones = (
        zones["BODY_ENTRY_CONNECTOR"]
        | zones["BODY_EXIT_CONNECTOR"]
        | zones["FIXED_NODE_DETOUR"]
    )
    return {
        **fidelity,
        "terminal_prefix_vertices": _points_json(zones["TERMINAL_STUB"] | zones["TERMINAL_ADJACENT"]),
        "terminal_suffix_vertices": _points_json(zones["TERMINAL_STUB"] | zones["TERMINAL_ADJACENT"]),
        "body_entry_connector_vertices": _points_json(zones["BODY_ENTRY_CONNECTOR"]),
        "body_exit_connector_vertices": _points_json(zones["BODY_EXIT_CONNECTOR"]),
        "fixed_node_detour_vertices": _points_json(zones["FIXED_NODE_DETOUR"]),
        "connector_vertices_overlapping_other_selected_skeletons": _points_json(
            connector_zones & (other_selected_skeleton_vertices or set())
        ),
        "zones": {name: _points_json(vertices) for name, vertices in zones.items()},
    }


def build_skeleton_envelope(
    skeleton: Mapping[str, Any] | Any,
    edge: Edge,
    coords: Sequence[Coordinate],
    *,
    policy: str = "EXACT_CORE",
    radius: int | None = None,
) -> dict[str, Any]:
    """Build the body/connector regions permitted for one selected macro skeleton."""
    normalized_policy = str(policy or "EXACT_CORE").upper()
    exact_vertices, exact_edges = skeleton_resources(skeleton)
    inferred_radius = 0 if normalized_policy == "EXACT_CORE" else 1 if normalized_policy == "RADIUS_1_ENVELOPE" else 2
    effective_radius = inferred_radius if radius is None else max(0, int(radius))
    expanded = {
        (vertex[0] + dx, vertex[1] + dy)
        for vertex in exact_vertices
        for dx in range(-effective_radius, effective_radius + 1)
        for dy in range(-effective_radius, effective_radius + 1)
        if abs(dx) + abs(dy) <= effective_radius
    }
    entry, exit_vertex = _skeleton_entry_exit(skeleton, exact_vertices)
    connector_radius = max(2, effective_radius + 2)
    entry_region = _manhattan_region(entry, connector_radius)
    exit_region = _manhattan_region(exit_vertex, connector_radius)
    normalized_edge = normalize_edge(edge)
    terminal_region = _manhattan_region(normalize_point(coords[normalized_edge[0]]), 2) | _manhattan_region(
        normalize_point(coords[normalized_edge[1]]), 2
    )
    allowed_body = expanded | entry_region | exit_region
    return {
        "selected_skeleton_id": _skeleton_id(skeleton),
        "skeleton_envelope_policy": normalized_policy,
        "skeleton_envelope_radius": effective_radius,
        "exact_core_vertices": exact_vertices,
        "exact_core_edges": exact_edges,
        "envelope_radius_1_vertices": _expand_vertices(exact_vertices, 1),
        "envelope_radius_2_vertices": _expand_vertices(exact_vertices, 2),
        "allowed_entry_connector_region": entry_region,
        "allowed_exit_connector_region": exit_region,
        "allowed_terminal_region": terminal_region,
        "allowed_body_vertices": allowed_body,
        "forbidden_outside_envelope_vertices": set(),
    }


def evaluate_route_against_envelope(
    edge: Edge,
    option: Any,
    skeleton: Mapping[str, Any] | Any,
    coords: Sequence[Coordinate],
    envelope: Mapping[str, Any],
) -> dict[str, Any]:
    zones = partition_route_vertices(edge, option, skeleton, coords)
    body_vertices = set().union(
        zones["BODY_SKELETON_CORE"],
        zones["BODY_ENTRY_CONNECTOR"],
        zones["BODY_EXIT_CONNECTOR"],
        zones["FIXED_NODE_DETOUR"],
        zones["OUTER_BODY"],
        zones["UNCLASSIFIED_BODY"],
    )
    allowed_body = {normalize_point(point) for point in envelope.get("allowed_body_vertices", set())}
    outside_body = body_vertices - allowed_body
    route_edges = {normalize_grid_edge(grid_edge) for grid_edge in getattr(option, "body_grid_edges", set())}
    # Edge and vertex classifiers intentionally overlap at the terminal/body
    # boundary.  Stub/adjacent resources remain governed by their strict
    # capacities and are not body-envelope leakage.
    allowed_edge_vertices = allowed_body | zones["TERMINAL_STUB"] | zones["TERMINAL_ADJACENT"]
    outside_edges = {
        grid_edge
        for grid_edge in route_edges
        if grid_edge[0] not in allowed_edge_vertices or grid_edge[1] not in allowed_edge_vertices
    }
    entry_outside = zones["BODY_ENTRY_CONNECTOR"] - {normalize_point(point) for point in envelope.get("allowed_entry_connector_region", set())}
    exit_outside = zones["BODY_EXIT_CONNECTOR"] - {normalize_point(point) for point in envelope.get("allowed_exit_connector_region", set())}
    detour_outside = zones["FIXED_NODE_DETOUR"] - allowed_body
    leakage_reason = ""
    if outside_body:
        leakage_reason = "BODY_VERTEX_OUTSIDE_SKELETON_ENVELOPE"
    elif outside_edges:
        leakage_reason = "BODY_EDGE_OUTSIDE_SKELETON_ENVELOPE"
    elif entry_outside:
        leakage_reason = "ENTRY_CONNECTOR_OUTSIDE_ALLOWED_REGION"
    elif exit_outside:
        leakage_reason = "EXIT_CONNECTOR_OUTSIDE_ALLOWED_REGION"
    elif detour_outside:
        leakage_reason = "FIXED_NODE_DETOUR_OUTSIDE_ENVELOPE"
    return {
        "selected_skeleton_id": _skeleton_id(skeleton),
        "skeleton_envelope_policy": str(envelope.get("skeleton_envelope_policy", "OFF")),
        "body_vertices_inside_envelope": _points_json(body_vertices & allowed_body),
        "body_vertices_outside_envelope": _points_json(outside_body),
        "body_edges_outside_envelope": _edges_json(outside_edges),
        "entry_connector_vertices_outside_allowed_region": _points_json(entry_outside),
        "exit_connector_vertices_outside_allowed_region": _points_json(exit_outside),
        "fixed_node_detour_vertices_outside_envelope": _points_json(detour_outside),
        "envelope_compliant": not leakage_reason,
        "leakage_reason": leakage_reason,
    }


def connector_option_signature(
    edge: Edge,
    option: Any,
    skeleton: Mapping[str, Any] | Any,
    coords: Sequence[Coordinate],
    option_index: int,
    envelope: Mapping[str, Any],
) -> dict[str, Any]:
    zones = partition_route_vertices(edge, option, skeleton, coords)
    envelope_report = evaluate_route_against_envelope(edge, option, skeleton, coords, envelope)
    connector_vertices = set().union(
        zones["TERMINAL_STUB"], zones["TERMINAL_ADJACENT"], zones["BODY_ENTRY_CONNECTOR"], zones["BODY_EXIT_CONNECTOR"], zones["FIXED_NODE_DETOUR"]
    )
    return {
        "connector_option_id": f"{normalize_edge(edge)[0]}_{normalize_edge(edge)[1]}_{_skeleton_id(skeleton)}_{option_index}",
        "start_terminal_vertices": _points_json(zones["TERMINAL_STUB"] | zones["TERMINAL_ADJACENT"]),
        "end_terminal_vertices": _points_json(zones["TERMINAL_STUB"] | zones["TERMINAL_ADJACENT"]),
        "entry_connector_vertices": _points_json(zones["BODY_ENTRY_CONNECTOR"]),
        "exit_connector_vertices": _points_json(zones["BODY_EXIT_CONNECTOR"]),
        "fixed_node_detour_vertices": _points_json(zones["FIXED_NODE_DETOUR"]),
        "connector_grid_edges": _edges_json(getattr(option, "terminal_stub_edges", set()) | getattr(option, "terminal_adjacent_edges", set())),
        "cross_zone_vertices": _points_json(connector_vertices & skeleton_resources(skeleton)[0]),
        "envelope_compliant": envelope_report["envelope_compliant"],
        "connector_length": int(getattr(option, "length", 0) or 0),
        "connector_bend_count": int(getattr(option, "bend_count", 0) or 0),
        **envelope_report,
    }


def solve_skeleton_core_only(selected_skeletons: Mapping[Edge, Mapping[str, Any] | Any], *, time_limit_seconds: float = 2.0) -> dict[str, Any]:
    """Check fixed selected skeleton cores under strict body vertex/edge capacities."""
    model = cp_model.CpModel()
    variables: dict[Edge, Any] = {}
    vertex_usage: dict[Coordinate, list[Any]] = defaultdict(list)
    edge_usage: dict[GridEdge, list[Any]] = defaultdict(list)
    for edge, skeleton in selected_skeletons.items():
        normalized = normalize_edge(edge)
        variable = model.NewBoolVar(f"core_{normalized[0]}_{normalized[1]}")
        model.Add(variable == 1)
        variables[normalized] = variable
        vertices, grid_edges = skeleton_resources(skeleton)
        for vertex in vertices:
            vertex_usage[vertex].append(variable)
        for grid_edge in grid_edges:
            edge_usage[grid_edge].append(variable)
    for items in vertex_usage.values():
        if len(items) > 1:
            model.Add(sum(items) <= 1)
    for items in edge_usage.values():
        if len(items) > 1:
            model.Add(sum(items) <= 1)
    return _solve_status(model, time_limit_seconds=time_limit_seconds)


def solve_connector_extension(
    selected_skeletons: Mapping[Edge, Mapping[str, Any] | Any],
    route_options_by_edge: Mapping[Edge, Sequence[Any]],
    coords: Sequence[Coordinate],
    *,
    time_limit_seconds: float = 5.0,
    enforce_cross_zone_core_conflicts: bool = True,
) -> dict[str, Any]:
    """Choose one connector realization per fixed core while preserving strict vertex capacity."""
    edges = [normalize_edge(edge) for edge in selected_skeletons]
    cores = {normalize_edge(edge): skeleton_resources(skeleton)[0] for edge, skeleton in selected_skeletons.items()}
    candidate_resources: dict[tuple[Edge, int], set[Coordinate]] = {}
    forbidden_candidates: set[tuple[Edge, int]] = set()
    for edge in edges:
        for index, option in enumerate(route_options_by_edge.get(edge, [])):
            zones = partition_route_vertices(edge, option, selected_skeletons[edge], coords)
            connector = set().union(
                zones["TERMINAL_STUB"],
                zones["TERMINAL_ADJACENT"],
                zones["BODY_ENTRY_CONNECTOR"],
                zones["BODY_EXIT_CONNECTOR"],
                zones["FIXED_NODE_DETOUR"],
                zones["OUTER_BODY"],
                zones["UNCLASSIFIED_BODY"],
            )
            other_cores = set().union(*(core for other, core in cores.items() if other != edge)) if len(cores) > 1 else set()
            if enforce_cross_zone_core_conflicts and connector & other_cores:
                forbidden_candidates.add((edge, index))
            candidate_resources[(edge, index)] = connector
    exact = _solve_connector_model(edges, route_options_by_edge, candidate_resources, forbidden_candidates, time_limit_seconds=time_limit_seconds)
    if exact["status"] in {"OPTIMAL", "FEASIBLE"}:
        exact.update(
            {
                "connector_extension_status": exact["status"],
                "connector_extension_max_assignable_edge_count": len(edges),
                "connector_unassigned_edges": [],
                "top_connector_blocking_vertices": [],
                "top_cross_zone_blocking_vertices": [],
                "selected_connector_options": exact.get("selected_connector_options", []),
            }
        )
        return exact
    subset = _solve_connector_subset(edges, route_options_by_edge, candidate_resources, forbidden_candidates, time_limit_seconds=time_limit_seconds)
    return {
        "status": exact["status"],
        "connector_extension_status": exact["status"],
        "connector_extension_max_assignable_edge_count": subset["selected_count"],
        "connector_unassigned_edges": [list(edge) for edge in subset["unassigned_edges"]],
        "top_connector_blocking_vertices": _top_connector_vertices(candidate_resources),
        "top_cross_zone_blocking_vertices": _top_connector_vertices(
            {key: vertices for key, vertices in candidate_resources.items() if key in forbidden_candidates}
        ),
        "selected_connector_options": [],
    }


def zone_conflicts(
    selected_skeletons: Mapping[Edge, Mapping[str, Any] | Any],
    route_options_by_edge: Mapping[Edge, Sequence[Any]],
    coords: Sequence[Coordinate],
    *,
    max_pair_checks: int = 100_000,
) -> list[dict[str, Any]]:
    """Return bounded pairwise strict vertex conflicts labelled by their resource zones."""
    records: list[tuple[Edge, Any, dict[str, set[Coordinate]]]] = []
    for edge, options in route_options_by_edge.items():
        skeleton = selected_skeletons.get(normalize_edge(edge)) or selected_skeletons.get(edge)
        if skeleton is None:
            continue
        records.extend((normalize_edge(edge), option, partition_route_vertices(edge, option, skeleton, coords)) for option in options)
    pair_counts: Counter[tuple[str, str]] = Counter()
    vertices: Counter[Coordinate] = Counter()
    edge_pairs: dict[tuple[str, str], set[tuple[Edge, Edge]]] = defaultdict(set)
    checks = 0
    for left, right in combinations(records, 2):
        if left[0] == right[0] or checks >= max_pair_checks:
            continue
        checks += 1
        for left_zone, left_vertices in left[2].items():
            for right_zone, right_vertices in right[2].items():
                shared = left_vertices & right_vertices
                if not shared or (left_zone == right_zone == "REAL_ENDPOINT"):
                    continue
                pair = tuple(sorted((left_zone, right_zone)))
                pair_counts[pair] += len(shared)
                vertices.update(shared)
                edge_pairs[pair].add(tuple(sorted((left[0], right[0]))))
    return [
        {
            "zone_pair": list(pair),
            "shared_vertex_count": count,
            "edge_pairs": [[list(a), list(b)] for a, b in sorted(edge_pairs[pair])[:20]],
            "top_conflict_vertices": [
                {"vertex": list(vertex), "count": vertex_count}
                for vertex, vertex_count in vertices.most_common(10)
            ],
        }
        for pair, count in pair_counts.most_common()
    ]


def _solve_connector_model(edges, route_options, candidate_resources, forbidden, *, time_limit_seconds: float):
    model = cp_model.CpModel()
    variables, usage = _connector_variables(model, edges, route_options, candidate_resources, forbidden, exactly_one=True)
    if variables is None:
        return {"status": "INFEASIBLE"}
    _add_capacity_constraints(model, usage)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_seconds
    solver.parameters.num_search_workers = 8
    status = solver.Solve(model)
    return {
        "status": solver.StatusName(status),
        "selected_connector_options": [
            {"edge": list(edge), "route_option_index": index}
            for (edge, index), variable in variables.items()
            if status in (cp_model.OPTIMAL, cp_model.FEASIBLE) and solver.BooleanValue(variable)
        ],
    }


def _solve_connector_subset(edges, route_options, candidate_resources, forbidden, *, time_limit_seconds: float):
    model = cp_model.CpModel()
    variables, usage = _connector_variables(model, edges, route_options, candidate_resources, forbidden, exactly_one=False)
    _add_capacity_constraints(model, usage)
    model.Maximize(sum(variables.values()))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_seconds
    solver.parameters.num_search_workers = 8
    status = solver.Solve(model)
    selected_edges = {
        edge
        for (edge, _index), variable in variables.items()
        if solver.BooleanValue(variable)
    }
    return {
        "status": solver.StatusName(status),
        "selected_count": len(selected_edges),
        "unassigned_edges": [edge for edge in edges if edge not in selected_edges],
    }


def _connector_variables(model, edges, route_options, candidate_resources, forbidden, *, exactly_one: bool):
    variables: dict[tuple[Edge, int], Any] = {}
    usage: dict[Coordinate, list[Any]] = defaultdict(list)
    for edge in edges:
        edge_vars = []
        for index, _option in enumerate(route_options.get(edge, [])):
            if (edge, index) in forbidden:
                continue
            variable = model.NewBoolVar(f"connector_{edge[0]}_{edge[1]}_{index}")
            variables[(edge, index)] = variable
            edge_vars.append(variable)
            for vertex in candidate_resources.get((edge, index), set()):
                usage[vertex].append(variable)
        if exactly_one:
            if not edge_vars:
                return None, usage
            model.Add(sum(edge_vars) == 1)
        elif edge_vars:
            model.Add(sum(edge_vars) <= 1)
    return variables, usage


def _add_capacity_constraints(model, usage: Mapping[Coordinate, Sequence[Any]]) -> None:
    for variables in usage.values():
        if len(variables) > 1:
            model.Add(sum(variables) <= 1)


def _solve_status(model: cp_model.CpModel, *, time_limit_seconds: float) -> dict[str, Any]:
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_seconds
    solver.parameters.num_search_workers = 8
    status = solver.Solve(model)
    return {"status": solver.StatusName(status)}


def _top_connector_vertices(resources: Mapping[tuple[Edge, int], set[Coordinate]], limit: int = 20) -> list[dict[str, Any]]:
    counts: Counter[Coordinate] = Counter(vertex for vertices in resources.values() for vertex in vertices)
    return [{"vertex": list(vertex), "candidate_usage": count} for vertex, count in counts.most_common(limit)]


def _skeleton_entry_exit(skeleton: Mapping[str, Any] | Any, core: set[Coordinate]) -> tuple[Coordinate | None, Coordinate | None]:
    if isinstance(skeleton, Mapping):
        entry, exit_vertex = skeleton.get("body_entry_vertex"), skeleton.get("body_exit_vertex")
    else:
        entry, exit_vertex = getattr(skeleton, "body_entry_vertex", None), getattr(skeleton, "body_exit_vertex", None)
    normalized_entry = normalize_point(entry) if entry is not None else (min(core) if core else None)
    normalized_exit = normalize_point(exit_vertex) if exit_vertex is not None else (max(core) if core else None)
    return normalized_entry, normalized_exit


def _skeleton_id(skeleton: Mapping[str, Any] | Any) -> str:
    return str(skeleton.get("skeleton_id", "")) if isinstance(skeleton, Mapping) else str(getattr(skeleton, "skeleton_id", ""))


def _expand_vertices(vertices: set[Coordinate], radius: int) -> set[Coordinate]:
    return {
        (vertex[0] + dx, vertex[1] + dy)
        for vertex in vertices
        for dx in range(-radius, radius + 1)
        for dy in range(-radius, radius + 1)
        if abs(dx) + abs(dy) <= radius
    }


def _manhattan_region(center: Coordinate | None, radius: int) -> set[Coordinate]:
    if center is None:
        return set()
    return {
        (center[0] + dx, center[1] + dy)
        for dx in range(-radius, radius + 1)
        for dy in range(-radius, radius + 1)
        if abs(dx) + abs(dy) <= radius
    }


def _is_fixed_node_detour_vertex(vertex: Coordinate, fixed_nodes: set[Coordinate], option: Any) -> bool:
    family = str(getattr(option, "skeleton_realization_family", ""))
    if "REPAIRED" not in family and "DETOUR" not in family:
        return False
    return any(_distance(vertex, fixed) <= 3 for fixed in fixed_nodes)


def _bounds(coords: Sequence[Coordinate]) -> tuple[int, int, int, int]:
    xs, ys = [int(point[0]) for point in coords], [int(point[1]) for point in coords]
    return min(xs), min(ys), max(xs), max(ys)


def _outside_bounds(point: Coordinate, bounds: tuple[int, int, int, int]) -> bool:
    return point[0] < bounds[0] or point[0] > bounds[2] or point[1] < bounds[1] or point[1] > bounds[3]


def _distance(a: Coordinate, b: Coordinate) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _points_json(points: Sequence[Coordinate] | set[Coordinate]) -> list[list[int]]:
    return [[int(point[0]), int(point[1])] for point in sorted(points)]


def _edges_json(edges: Sequence[GridEdge] | set[GridEdge]) -> list[list[list[int]]]:
    return [[[a[0], a[1]], [b[0], b[1]]] for a, b in sorted(edges)]
