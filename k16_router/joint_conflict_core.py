"""Bounded conflict-core diagnostics for Stage 6D.8 joint assignments."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Callable, Iterable, Mapping, Sequence

from ortools.sat.python import cp_model

from .joint_skeleton_connector_assignment import (
    Coordinate,
    Edge,
    GridEdge,
    JointAssignmentConfig,
    JointRouteMacroOption,
    _joint_cost,
    joint_option_resource_keys,
)


@dataclass(frozen=True)
class ConflictCoreConfig:
    time_limit_seconds: float = 20.0
    num_workers: int = 8
    max_witnesses: int = 10
    max_core_options_per_edge: int = 40
    max_hall_checks: int = 64
    random_seed: int = 0


def enumerate_max_assignable_witnesses(
    layer_edges: Sequence[Edge],
    options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
    config: ConflictCoreConfig | JointAssignmentConfig | None = None,
    *,
    max_witnesses: int | None = None,
) -> dict[str, Any]:
    cfg = _coerce_config(config)
    edges = [_normalize_edge(edge) for edge in layer_edges]
    limit = max(1, int(max_witnesses or cfg.max_witnesses))
    model, variables = _build_model(edges, options_by_edge, at_most_one=True, maximize_count=True)
    status, solver = _solve(model, cfg)
    if status not in {"OPTIMAL", "FEASIBLE"}:
        return {
            "status": status,
            "initial_max_status": status,
            "objective_value": 0.0,
            "best_objective_bound": 0.0,
            "maximum_assignable_edge_count": 0,
            "maximum_proven": False,
            "solve_timed_out": status == "UNKNOWN",
            "solve_infeasible": status == "INFEASIBLE",
            "witness_enumeration_status": "NOT_STARTED",
            "witness_enumeration_timed_out": status == "UNKNOWN",
            "witnesses": [],
            **summarize_unassigned_witnesses([], edges),
        }

    first_selection = _selected_map(solver, variables, options_by_edge)
    maximum = len(first_selection)
    objective_value = float(solver.ObjectiveValue())
    best_objective_bound = float(solver.BestObjectiveBound())
    maximum_proven = bool(
        status == "OPTIMAL"
        or maximum >= len(edges)
        or best_objective_bound <= objective_value
    )
    selections = [first_selection]
    enumeration_status = (
        "EXHAUSTED_ALL_EDGE_SETS"
        if maximum == 0
        else "LIMIT_REACHED"
        if limit <= 1
        else "NOT_STARTED"
    )
    while len(selections) < limit and maximum > 0:
        enum_model, enum_variables = _build_model(
            edges,
            options_by_edge,
            at_most_one=True,
            selected_count=maximum,
            no_good_assigned_edge_sets=[set(selection) for selection in selections],
            minimize_cost=True,
        )
        enum_status, enum_solver = _solve(enum_model, cfg)
        if enum_status not in {"OPTIMAL", "FEASIBLE"}:
            enumeration_status = (
                "EXHAUSTED_ALL_EDGE_SETS"
                if enum_status == "INFEASIBLE"
                else "TIMEOUT"
                if enum_status == "UNKNOWN"
                else enum_status
            )
            break
        selection = _selected_map(enum_solver, enum_variables, options_by_edge)
        if set(selection) in [set(item) for item in selections]:
            enumeration_status = "DUPLICATE_EDGE_SET"
            break
        selections.append(selection)
        enumeration_status = "LIMIT_REACHED" if len(selections) >= limit else enum_status

    witnesses = [
        _witness_record(index, edges, selection, options_by_edge)
        for index, selection in enumerate(selections)
    ]
    return {
        "status": status,
        "initial_max_status": status,
        "objective_value": objective_value,
        "best_objective_bound": best_objective_bound,
        "maximum_assignable_edge_count": maximum,
        "maximum_proven": maximum_proven,
        "solve_timed_out": status == "FEASIBLE" and not maximum_proven,
        "solve_infeasible": False,
        "witness_enumeration_status": enumeration_status,
        "witness_enumeration_timed_out": enumeration_status == "TIMEOUT",
        "witnesses": witnesses,
        **summarize_unassigned_witnesses(witnesses, edges),
    }


def summarize_unassigned_witnesses(
    witnesses: Sequence[Mapping[str, Any]],
    layer_edges: Sequence[Edge],
) -> dict[str, Any]:
    edges = {_normalize_edge(edge) for edge in layer_edges}
    counts: Counter[Edge] = Counter()
    distinct_sets: set[tuple[Edge, ...]] = set()
    for witness in witnesses:
        unassigned = tuple(sorted(_normalize_edge(edge) for edge in witness.get("unassigned_edges", [])))
        distinct_sets.add(unassigned)
        counts.update(unassigned)
    witness_count = len(witnesses)
    always = sorted(edge for edge in edges if witness_count and counts[edge] == witness_count)
    frequent = sorted(
        edge
        for edge in edges
        if witness_count and math.ceil(witness_count / 2) <= counts[edge] < witness_count
    )
    occasional = sorted(edge for edge in edges if 0 < counts[edge] < math.ceil(witness_count / 2))
    return {
        "assignment_witness_count": witness_count,
        "distinct_unassigned_edge_sets": [[list(edge) for edge in item] for item in sorted(distinct_sets)],
        "always_unassigned_edges": [list(edge) for edge in always],
        "frequently_unassigned_edges": [
            {"edge": list(edge), "count": counts[edge], "ratio": counts[edge] / witness_count}
            for edge in frequent
        ] if witness_count else [],
        "occasionally_unassigned_edges": [
            {"edge": list(edge), "count": counts[edge], "ratio": counts[edge] / witness_count}
            for edge in occasional
        ] if witness_count else [],
    }


def diagnose_joint_unsat_core(
    layer_edges: Sequence[Edge],
    options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
    config: ConflictCoreConfig | JointAssignmentConfig | None = None,
    *,
    subset_status_solver: Callable[[Sequence[Edge]], str] | None = None,
) -> dict[str, Any]:
    cfg = _coerce_config(config)
    edges = [_normalize_edge(edge) for edge in layer_edges]
    model, _variables, assumptions = _build_assumption_model(edges, options_by_edge)
    status, solver = _solve(model, cfg)
    if status == "UNKNOWN":
        return _core_result("TIMEOUT", [], [], edges, options_by_edge, timed_out=True)
    if status != "INFEASIBLE":
        return _core_result(status, [], [], edges, options_by_edge, timed_out=False)

    index_to_edge = {literal.Index(): edge for edge, literal in assumptions.items()}
    raw_literals = solver.SufficientAssumptionsForInfeasibility()
    raw_core = [index_to_edge[index] for index in raw_literals if index in index_to_edge]
    if not raw_core:
        raw_core = list(edges)
    solve_subset = subset_status_solver or (
        lambda subset: check_joint_subset_feasibility(subset, options_by_edge, cfg)
    )
    shrunk, shrink_timed_out = shrink_infeasible_edge_core(raw_core, solve_subset)
    result_status = "INFEASIBLE" if not shrink_timed_out else "INFEASIBLE_CORE_SHRINK_TIMEOUT"
    return _core_result(
        result_status,
        raw_core,
        shrunk,
        edges,
        options_by_edge,
        timed_out=shrink_timed_out,
    )


def shrink_infeasible_edge_core(
    raw_core_edges: Sequence[Edge],
    subset_status_solver: Callable[[Sequence[Edge]], str],
) -> tuple[list[Edge], bool]:
    core = [_normalize_edge(edge) for edge in raw_core_edges]
    timed_out = False
    for edge in list(core):
        candidate = [item for item in core if item != edge]
        if not candidate:
            continue
        status = subset_status_solver(candidate)
        if status == "INFEASIBLE":
            core = candidate
        elif status == "UNKNOWN":
            timed_out = True
    return core, timed_out


def check_joint_subset_feasibility(
    subset_edges: Sequence[Edge],
    options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
    config: ConflictCoreConfig | JointAssignmentConfig | None = None,
) -> str:
    cfg = _coerce_config(config)
    edges = [_normalize_edge(edge) for edge in subset_edges]
    if any(not options_by_edge.get(edge) for edge in edges):
        return "INFEASIBLE"
    model, _variables = _build_model(edges, options_by_edge, exactly_one=True)
    status, _solver = _solve(model, cfg)
    return status


def _core_result(
    status: str,
    raw_core: Sequence[Edge],
    shrunk_core: Sequence[Edge],
    all_edges: Sequence[Edge],
    options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
    *,
    timed_out: bool,
) -> dict[str, Any]:
    core = [_normalize_edge(edge) for edge in shrunk_core]
    option_counts = {_edge_key(edge): len(options_by_edge.get(edge, [])) for edge in core}
    zone_pressure: Counter[str] = Counter()
    resource_histogram: Counter[str] = Counter()
    for edge in core:
        for option in options_by_edge.get(edge, []):
            for zone, vertices in option_zones(option).items():
                zone_pressure[zone] += len(vertices)
            resource_histogram["BODY_VERTEX"] += len(option.full_macro_vertices)
            resource_histogram["BODY_GRID_EDGE"] += len(option.full_macro_edges)
            resource_histogram["PORT"] += len(option.used_ports)
    return {
        "status": status,
        "raw_unsat_core_edges": [list(edge) for edge in raw_core],
        "shrunk_unsat_core_edges": [list(edge) for edge in core],
        "unsat_core_size": len(core),
        "core_edge_features": [
            {"edge": list(edge), "joint_option_count": len(options_by_edge.get(edge, []))}
            for edge in core
        ],
        "core_joint_option_counts": option_counts,
        "core_zone_pressure": dict(zone_pressure),
        "core_resource_histogram": dict(resource_histogram),
        "diagnosis_timed_out": bool(timed_out),
        "full_edge_count": len(all_edges),
    }


def _build_model(
    edges: Sequence[Edge],
    options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
    *,
    exactly_one: bool = False,
    at_most_one: bool = False,
    maximize_count: bool = False,
    selected_count: int | None = None,
    no_good_assigned_edge_sets: Sequence[Iterable[Edge]] = (),
    minimize_cost: bool = False,
) -> tuple[cp_model.CpModel, dict[tuple[Edge, int], Any]]:
    model = cp_model.CpModel()
    variables: dict[tuple[Edge, int], Any] = {}
    for edge in edges:
        edge_vars = []
        for index, _option in enumerate(options_by_edge.get(edge, [])):
            variable = model.NewBoolVar(f"core_{edge[0]}_{edge[1]}_{index}")
            variables[(edge, index)] = variable
            edge_vars.append(variable)
        if exactly_one:
            if edge_vars:
                model.Add(sum(edge_vars) == 1)
            else:
                model.AddBoolOr([])
        elif at_most_one and edge_vars:
            model.Add(sum(edge_vars) <= 1)
    _add_resource_capacities(model, variables, options_by_edge)
    if selected_count is not None:
        model.Add(sum(variables.values()) == int(selected_count))
    for selected_edges in no_good_assigned_edge_sets:
        normalized = {_normalize_edge(edge) for edge in selected_edges}
        selected_variables = [
            variable
            for (edge, _index), variable in variables.items()
            if edge in normalized
        ]
        if selected_variables:
            model.Add(sum(selected_variables) <= len(normalized) - 1)
    if maximize_count:
        model.Maximize(sum(variables.values()))
    elif minimize_cost:
        model.Minimize(
            sum(
                variable * _joint_cost(options_by_edge[edge][index])
                for (edge, index), variable in variables.items()
            )
        )
    return model, variables


def _build_assumption_model(
    edges: Sequence[Edge],
    options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
) -> tuple[
    cp_model.CpModel,
    dict[tuple[Edge, int], Any],
    dict[Edge, Any],
]:
    model = cp_model.CpModel()
    variables: dict[tuple[Edge, int], Any] = {}
    assumptions: dict[Edge, Any] = {}
    for edge in edges:
        edge_vars = []
        for index, _option in enumerate(options_by_edge.get(edge, [])):
            variable = model.NewBoolVar(f"assume_{edge[0]}_{edge[1]}_{index}")
            variables[(edge, index)] = variable
            edge_vars.append(variable)
        active = model.NewBoolVar(f"active_edge_{edge[0]}_{edge[1]}")
        assumptions[edge] = active
        model.Add(sum(edge_vars) == active)
        model.AddAssumption(active)
    _add_resource_capacities(model, variables, options_by_edge)
    return model, variables, assumptions


def _add_resource_capacities(
    model: cp_model.CpModel,
    variables: Mapping[tuple[Edge, int], Any],
    options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
) -> None:
    usage: dict[tuple[str, Any], list[Any]] = defaultdict(list)
    for (edge, index), variable in variables.items():
        option = options_by_edge[edge][index]
        for resource in joint_option_resource_keys(option):
            usage[resource].append(variable)
    for resource_vars in usage.values():
        if len(resource_vars) > 1:
            model.Add(sum(resource_vars) <= 1)


def _solve(
    model: cp_model.CpModel,
    config: ConflictCoreConfig,
) -> tuple[str, cp_model.CpSolver]:
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(config.time_limit_seconds)
    solver.parameters.num_search_workers = int(config.num_workers)
    solver.parameters.random_seed = int(config.random_seed)
    status_code = solver.Solve(model)
    return solver.StatusName(status_code), solver


def _selected_map(
    solver: cp_model.CpSolver,
    variables: Mapping[tuple[Edge, int], Any],
    options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
) -> dict[Edge, JointRouteMacroOption]:
    return {
        edge: options_by_edge[edge][index]
        for (edge, index), variable in variables.items()
        if solver.BooleanValue(variable)
    }


def _witness_record(
    witness_index: int,
    edges: Sequence[Edge],
    selection: Mapping[Edge, JointRouteMacroOption],
    options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
) -> dict[str, Any]:
    assigned = sorted(selection)
    unassigned = [edge for edge in edges if edge not in selection]
    return {
        "witness_id": f"witness_{witness_index}",
        "selected_edge_count": len(assigned),
        "assigned_edges": [list(edge) for edge in assigned],
        "unassigned_edges": [list(edge) for edge in unassigned],
        "selected_joint_option_ids": {
            _edge_key(edge): selection[edge].joint_option_id for edge in assigned
        },
        "selected_skeleton_ids": {
            _edge_key(edge): selection[edge].skeleton_id for edge in assigned
        },
        "selected_connector_ids": {
            _edge_key(edge): selection[edge].connector_option_id for edge in assigned
        },
        "objective_score": sum(_joint_cost(option) for option in selection.values()),
        "blocking_resources_for_each_unassigned_edge": {
            _edge_key(edge): _blocking_resources_for_edge(edge, options_by_edge.get(edge, []), selection)
            for edge in unassigned
        },
    }


def _blocking_resources_for_edge(
    edge: Edge,
    options: Sequence[JointRouteMacroOption],
    selection: Mapping[Edge, JointRouteMacroOption],
) -> dict[str, Any]:
    resource_counts: Counter[str] = Counter()
    best_conflict_count: int | None = None
    for option in options:
        conflicts = 0
        local_resources: set[str] = set()
        for selected_edge, selected in selection.items():
            if selected_edge == edge:
                continue
            details = joint_option_conflict_details(option, selected)
            if details["conflicts"]:
                conflicts += 1
                local_resources.update(details["resource_keys"])
        best_conflict_count = conflicts if best_conflict_count is None else min(best_conflict_count, conflicts)
        resource_counts.update(local_resources)
    return {
        "minimum_conflicting_selected_edges": int(best_conflict_count or 0),
        "top_blocking_resources": [
            {"resource": resource, "count": count}
            for resource, count in resource_counts.most_common(20)
        ],
    }


def _selection_signature(selection: Mapping[Edge, JointRouteMacroOption]) -> tuple[tuple[Edge, str], ...]:
    return tuple(sorted((edge, option.joint_option_id) for edge, option in selection.items()))


def _option_index(
    options: Sequence[JointRouteMacroOption],
    target: JointRouteMacroOption,
) -> int | None:
    for index, option in enumerate(options):
        if option is target or option.joint_option_id == target.joint_option_id:
            return index
    return None


def build_core_conflict_graph(
    core_edges: Sequence[Edge],
    options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
) -> dict[str, Any]:
    edges = [_normalize_edge(edge) for edge in core_edges]
    pair_rows: list[dict[str, Any]] = []
    option_degrees: Counter[tuple[Edge, str]] = Counter()
    option_resource_counts: dict[tuple[Edge, str], Counter[str]] = defaultdict(Counter)
    vertex_counts: Counter[Coordinate] = Counter()
    grid_edge_counts: Counter[GridEdge] = Counter()
    port_counts: Counter[str] = Counter()
    zone_pair_counts: Counter[tuple[str, str]] = Counter()
    type_counts: Counter[str] = Counter()
    for left_edge, right_edge in combinations(edges, 2):
        left_options = list(options_by_edge.get(left_edge, []))
        right_options = list(options_by_edge.get(right_edge, []))
        total = len(left_options) * len(right_options)
        conflicts = 0
        pair_types: Counter[str] = Counter()
        pair_zone_pairs: Counter[tuple[str, str]] = Counter()
        for left in left_options:
            for right in right_options:
                details = joint_option_conflict_details(left, right)
                if not details["conflicts"]:
                    continue
                conflicts += 1
                option_degrees[(left_edge, left.joint_option_id)] += 1
                option_degrees[(right_edge, right.joint_option_id)] += 1
                option_resource_counts[(left_edge, left.joint_option_id)].update(
                    details["resource_keys"]
                )
                option_resource_counts[(right_edge, right.joint_option_id)].update(
                    details["resource_keys"]
                )
                pair_types.update(details["conflict_types"])
                type_counts.update(details["conflict_types"])
                vertex_counts.update(details["shared_vertices"])
                grid_edge_counts.update(details["shared_grid_edges"])
                port_counts.update(details["shared_ports"])
                zone_pair_counts.update(tuple(pair) for pair in details["zone_pairs"])
                pair_zone_pairs.update(tuple(pair) for pair in details["zone_pairs"])
        pair_rows.append(
            {
                "edges": [list(left_edge), list(right_edge)],
                "all_joint_option_pairs": total,
                "conflicting_joint_option_pairs": conflicts,
                "compatible_joint_option_pairs": total - conflicts,
                "conflict_ratio": conflicts / total if total else 0.0,
                "conflict_type_histogram": dict(pair_types),
                "zone_pair_histogram": {
                    " x ".join(pair): count for pair, count in pair_zone_pairs.items()
                },
            }
        )
    pair_rows.sort(key=lambda row: (-row["conflict_ratio"], -row["conflicting_joint_option_pairs"]))
    degree_rows = [
        {
            "edge": list(edge),
            "joint_option_id": option_id,
            "conflict_degree": degree,
            "top_blocking_resources": [
                {"resource": resource, "count": count}
                for resource, count in option_resource_counts[(edge, option_id)].most_common(5)
            ],
            "dominant_resource_ratio": (
                option_resource_counts[(edge, option_id)].most_common(1)[0][1] / degree
                if degree and option_resource_counts[(edge, option_id)]
                else 0.0
            ),
        }
        for (edge, option_id), degree in option_degrees.most_common()
    ]
    low_compatible = _low_compatible_option_edges(edges, options_by_edge, pair_rows)
    blocking_resources = [
        *(
            {"resource_type": "GRID_VERTEX", "resource": list(vertex), "count": count}
            for vertex, count in vertex_counts.most_common(50)
        ),
        *(
            {
                "resource_type": "GRID_EDGE",
                "resource": [list(grid_edge[0]), list(grid_edge[1])],
                "count": count,
            }
            for grid_edge, count in grid_edge_counts.most_common(50)
        ),
        *(
            {"resource_type": "PORT", "resource": port, "count": count}
            for port, count in port_counts.most_common(50)
        ),
    ]
    blocking_resources.sort(key=lambda row: -row["count"])
    return {
        "core_edge_pair_conflicts": pair_rows,
        "option_conflict_degree": degree_rows,
        "top_blocking_vertices": [
            {"vertex": list(vertex), "count": count}
            for vertex, count in vertex_counts.most_common(20)
        ],
        "top_blocking_zone_pairs": [
            {"zone_pair": list(pair), "count": count}
            for pair, count in zone_pair_counts.most_common(20)
        ],
        "conflict_type_histogram": dict(type_counts),
        "options_dominated_by_same_resource": sorted(
            degree_rows,
            key=lambda row: (-row["dominant_resource_ratio"], -row["conflict_degree"]),
        )[:20],
        "edges_with_low_compatible_option_count": low_compatible,
        "core_blocking_resources": blocking_resources[:100],
    }


def joint_option_conflict_details(
    left: JointRouteMacroOption,
    right: JointRouteMacroOption,
) -> dict[str, Any]:
    shared_resources = joint_option_resource_keys(left) & joint_option_resource_keys(right)
    shared_vertices = {resource for kind, resource in shared_resources if kind == "VERTEX"}
    shared_grid_edges = {
        resource for kind, resource in shared_resources if kind == "GRID_EDGE"
    }
    shared_ports = {resource for kind, resource in shared_resources if kind == "PORT"}
    conflict_types: set[str] = set()
    zone_pairs: set[tuple[str, str]] = set()
    left_zones, right_zones = option_zones(left), option_zones(right)
    shared_zone_names: set[str] = set()
    for left_name, left_vertices in left_zones.items():
        for right_name, right_vertices in right_zones.items():
            if left_vertices & right_vertices:
                zone_pairs.add(tuple(sorted((left_name, right_name))))
                shared_zone_names.update((left_name, right_name))
    if shared_grid_edges:
        conflict_types.add("BODY_GRID_EDGE_CONFLICT")
    if shared_ports:
        conflict_types.add("TERMINAL_STUB_CONFLICT")
        zone_pairs.add(("TERMINAL_STUB", "TERMINAL_STUB"))
    if "TERMINAL_STUB" in shared_zone_names:
        conflict_types.add("TERMINAL_STUB_CONFLICT")
    if "TERMINAL_ADJACENT" in shared_zone_names:
        conflict_types.add("TERMINAL_ADJACENT_CONFLICT")
    if "ENTRY_CONNECTOR" in shared_zone_names:
        conflict_types.add("ENTRY_CONNECTOR_CONFLICT")
    if "EXIT_CONNECTOR" in shared_zone_names:
        conflict_types.add("EXIT_CONNECTOR_CONFLICT")
    left_connector = _connector_vertices(left)
    right_connector = _connector_vertices(right)
    if (left.skeleton_core_vertices & right_connector) or (right.skeleton_core_vertices & left_connector):
        conflict_types.add("CONNECTOR_CORE_CROSS_ZONE_CONFLICT")
    if left.skeleton_core_vertices & right.skeleton_core_vertices:
        conflict_types.add("SKELETON_CORE_VERTEX_CONFLICT")
    if "FUNNEL" in shared_zone_names:
        conflict_types.add("FUNNEL_VERTEX_CONFLICT")
    if "FIXED_NODE_DETOUR" in shared_zone_names:
        conflict_types.add("FIXED_NODE_DETOUR_CONFLICT")
    if shared_vertices and not conflict_types:
        conflict_types.add("OTHER_VERTEX_CONFLICT")
    resource_keys = {
        *(f"VERTEX:{point[0]},{point[1]}" for point in shared_vertices),
        *(
            f"GRID_EDGE:{edge[0][0]},{edge[0][1]}-{edge[1][0]},{edge[1][1]}"
            for edge in shared_grid_edges
        ),
        *(f"PORT:{port}" for port in shared_ports),
    }
    return {
        "conflicts": bool(shared_vertices or shared_grid_edges or shared_ports),
        "conflict_types": sorted(conflict_types),
        "shared_vertices": sorted(shared_vertices),
        "shared_grid_edges": sorted(shared_grid_edges),
        "shared_ports": sorted(shared_ports),
        "zone_pairs": [list(pair) for pair in sorted(zone_pairs)],
        "resource_keys": sorted(resource_keys),
    }


def option_zones(option: JointRouteMacroOption) -> dict[str, frozenset[Coordinate]]:
    return {
        "TERMINAL_STUB": option.terminal_stub_vertices,
        "TERMINAL_ADJACENT": option.terminal_adjacent_vertices,
        "ENTRY_CONNECTOR": option.entry_connector_vertices,
        "EXIT_CONNECTOR": option.exit_connector_vertices,
        "FIXED_NODE_DETOUR": option.fixed_node_detour_vertices,
        "SKELETON_CORE": option.skeleton_core_vertices,
        "FUNNEL": option.funnel_vertices,
    }


def diagnose_hall_like_deficiencies(
    core_edges: Sequence[Edge],
    options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
    conflict_graph: Mapping[str, Any],
    config: ConflictCoreConfig | JointAssignmentConfig | None = None,
) -> list[dict[str, Any]]:
    cfg = _coerce_config(config)
    edges = [_normalize_edge(edge) for edge in core_edges]
    subsets: list[tuple[Edge, ...]] = []
    pair_rows = conflict_graph.get("core_edge_pair_conflicts", [])
    for row in pair_rows:
        if float(row.get("conflict_ratio", 0.0)) >= 0.75:
            subsets.append(tuple(_normalize_edge(edge) for edge in row.get("edges", [])))
    if edges:
        subsets.append(tuple(edges))
    for size in range(3, min(6, len(edges)) + 1):
        subsets.extend(combinations(edges, size))
        if len(subsets) >= cfg.max_hall_checks:
            break
    unique_subsets = list(dict.fromkeys(tuple(sorted(item)) for item in subsets))[: cfg.max_hall_checks]
    deficiencies: list[dict[str, Any]] = []
    for subset in unique_subsets:
        max_result = enumerate_max_assignable_witnesses(
            subset,
            options_by_edge,
            cfg,
            max_witnesses=1,
        )
        if max_result["status"] == "UNKNOWN" or not max_result.get("maximum_proven", False):
            deficiencies.append(
                {
                    "deficient_edge_subset": [list(edge) for edge in subset],
                    "subset_size": len(subset),
                    "status": (
                        "TIMEOUT"
                        if max_result["status"] == "UNKNOWN"
                        else "UNPROVEN_MAXIMUM"
                    ),
                    "maximum_assignable_lower_bound": max_result.get(
                        "maximum_assignable_edge_count", 0
                    ),
                    "deficit_score": None,
                }
            )
            continue
        deficit = len(subset) - int(max_result["maximum_assignable_edge_count"])
        if deficit <= 0:
            continue
        resources = _subset_blocking_resource_union(subset, options_by_edge)
        dominant_pair = _dominant_zone_pair_for_subset(subset, pair_rows)
        deficiencies.append(
            {
                "deficient_edge_subset": [list(edge) for edge in subset],
                "subset_size": len(subset),
                "status": "INFEASIBLE",
                "maximum_assignable_edge_count": max_result["maximum_assignable_edge_count"],
                "compatible_option_union_size": len(
                    {
                        joint_resource_hash(option)
                        for edge in subset
                        for option in options_by_edge.get(edge, [])
                    }
                ),
                "blocking_resource_union": resources[:30],
                "deficit_score": deficit,
                "dominant_zone_pair": dominant_pair,
                "suggested_missing_option_type": suggested_missing_option_type(dominant_pair),
            }
        )
    return sorted(
        deficiencies,
        key=lambda row: (
            -(row.get("deficit_score") or 0),
            row.get("subset_size", 0),
        ),
    )


def select_targeted_joint_options(
    layer_edges: Sequence[Edge],
    core_edges: Sequence[Edge],
    baseline_options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
    expanded_options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
    *,
    blocking_vertices: Sequence[Coordinate] = (),
    blocking_zone_pairs: Sequence[Sequence[str]] = (),
    high_conflict_edge_pairs: Sequence[Sequence[Sequence[int]]] = (),
    coords: Sequence[Coordinate] | None = None,
    max_new_options_per_edge: int = 40,
) -> dict[str, Any]:
    edges = [_normalize_edge(edge) for edge in layer_edges]
    core = {_normalize_edge(edge) for edge in core_edges}
    blocked = {_point(point) for point in blocking_vertices}
    pair_targets = _pair_target_map(high_conflict_edge_pairs)
    guided: dict[Edge, list[JointRouteMacroOption]] = {
        edge: list(baseline_options_by_edge.get(edge, [])) for edge in edges
    }
    records: list[dict[str, Any]] = []
    generated = legal = novel = duplicate = 0
    core_edges_with_new: list[Edge] = []
    for edge in edges:
        if edge not in core:
            continue
        baseline = list(baseline_options_by_edge.get(edge, []))
        baseline_hashes = {joint_resource_hash(option) for option in baseline}
        baseline_skeletons = {option.skeleton_id for option in baseline}
        baseline_connector_signatures = {_connector_signature(option) for option in baseline}
        baseline_body_patterns = {
            (tuple(sorted(option.skeleton_core_vertices)), tuple(sorted(option.skeleton_core_edges)))
            for option in baseline
        }
        baseline_connector_patterns = {
            tuple(sorted(_connector_vertices(option))) for option in baseline
        }
        baseline_funnels = {tuple(sorted(option.funnel_vertices)) for option in baseline}
        baseline_skeleton_connector_pairs = {
            (option.skeleton_id, option.connector_option_id) for option in baseline
        }
        evaluated: list[tuple[tuple[Any, ...], JointRouteMacroOption, dict[str, Any]]] = []
        seen_novelty: set[str] = set()
        for option in expanded_options_by_edge.get(edge, []):
            generated += 1
            legal += 1
            resource_hash = joint_resource_hash(option)
            novelty_hash = joint_option_novelty_hash(option)
            novelty_fields = {
                "new_body_vertex_pattern": (
                    tuple(sorted(option.skeleton_core_vertices)),
                    tuple(sorted(option.skeleton_core_edges)),
                ) not in baseline_body_patterns,
                "new_connector_vertex_pattern": (
                    tuple(sorted(_connector_vertices(option)))
                    not in baseline_connector_patterns
                ),
                "new_funnel_region": (
                    tuple(sorted(option.funnel_vertices)) not in baseline_funnels
                ),
                "new_skeleton_connector_pair": (
                    (option.skeleton_id, option.connector_option_id)
                    not in baseline_skeleton_connector_pairs
                ),
            }
            is_duplicate = resource_hash in baseline_hashes or novelty_hash in seen_novelty
            if is_duplicate:
                duplicate += 1
                records.append(
                    _targeted_option_record(
                        edge,
                        option,
                        [],
                        blocked,
                        blocking_zone_pairs,
                        pair_targets.get(edge, set()),
                        resource_hash,
                        novelty_hash,
                        novelty_fields,
                        duplicate=True,
                        selected=False,
                    )
                )
                continue
            seen_novelty.add(novelty_hash)
            reasons: list[str] = []
            if blocked and not (set(option.full_macro_vertices) & blocked):
                reasons.append("BLOCKING_VERTEX_AVOIDANCE")
            if _connector_signature(option) not in baseline_connector_signatures:
                reasons.append("ALTERNATE_CONNECTOR_SIDE")
            if tuple(sorted(option.funnel_vertices)) not in baseline_funnels:
                reasons.append("ALTERNATE_FUNNEL_REGION")
            if option.fixed_node_detour_vertices and all(
                option.fixed_node_detour_vertices != item.fixed_node_detour_vertices for item in baseline
            ):
                reasons.append("ALTERNATE_FIXED_NODE_DETOUR")
            if coords is not None and _edge_length(edge, coords) in {20, 30} and _is_outer_connector(option):
                reasons.append("CORE_EDGE_OUTER_CONNECTOR")
            if option.skeleton_id not in baseline_skeletons:
                reasons.append("CORE_EDGE_SKELETON_SWAP")
            compatible_targets = _compatible_target_edges(
                option,
                pair_targets.get(edge, set()),
                baseline_options_by_edge,
            )
            if compatible_targets:
                reasons.append("PAIRWISE_DECONFLICTED_OPTION")
            if not reasons:
                continue
            conflict_degree = _conflict_degree_against_core(
                option,
                core - {edge},
                baseline_options_by_edge,
            )
            blocked_hits = len(set(option.full_macro_vertices) & blocked)
            sort_key = (
                blocked_hits,
                conflict_degree,
                _joint_cost(option),
                novelty_hash,
            )
            record = _targeted_option_record(
                edge,
                option,
                reasons,
                blocked,
                blocking_zone_pairs,
                compatible_targets or pair_targets.get(edge, set()),
                resource_hash,
                novelty_hash,
                novelty_fields,
                duplicate=False,
                selected=False,
            )
            evaluated.append((sort_key, option, record))
        selected_items = sorted(evaluated, key=lambda item: item[0])[: max(0, int(max_new_options_per_edge))]
        selected_hashes = {item[2]["option_novelty_hash"] for item in selected_items}
        if selected_items:
            core_edges_with_new.append(edge)
        guided[edge].extend(item[1] for item in selected_items)
        novel += len(selected_items)
        for _sort_key, _option, record in evaluated:
            record["selected_for_guided_pool"] = record["option_novelty_hash"] in selected_hashes
            records.append(record)
    return {
        "guided_options_by_edge": guided,
        "targeted_option_records": records,
        "targeted_options_generated": generated,
        "targeted_options_legal": legal,
        "targeted_options_novel": novel,
        "targeted_options_duplicate": duplicate,
        "core_edges_with_new_options": [list(edge) for edge in sorted(core_edges_with_new)],
        "core_edges_without_new_options": [
            list(edge) for edge in sorted(core - set(core_edges_with_new))
        ],
    }


def joint_resource_hash(option: JointRouteMacroOption) -> str:
    payload = {
        "vertices": sorted(option.full_macro_vertices),
        "edges": sorted(option.full_macro_edges),
        "ports": sorted(option.used_ports),
    }
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


def joint_option_novelty_hash(option: JointRouteMacroOption) -> str:
    payload = {
        "resource_hash": joint_resource_hash(option),
        "skeleton_id": option.skeleton_id,
        "connector_id": option.connector_option_id,
        "funnel": sorted(option.funnel_vertices),
    }
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


def suggested_missing_option_type(zone_pair: Sequence[str] | None) -> str:
    zones = set(zone_pair or [])
    if "SKELETON_CORE" in zones and zones & {"ENTRY_CONNECTOR", "EXIT_CONNECTOR", "TERMINAL_STUB", "TERMINAL_ADJACENT"}:
        return "ALTERNATE_CONNECTOR_SIDE"
    if "FUNNEL" in zones:
        return "ALTERNATE_FUNNEL_REGION"
    if "FIXED_NODE_DETOUR" in zones:
        return "ALTERNATE_FIXED_NODE_DETOUR"
    if "SKELETON_CORE" in zones:
        return "CORE_EDGE_SKELETON_SWAP"
    return "BLOCKING_VERTEX_AVOIDANCE"


def _targeted_option_record(
    edge: Edge,
    option: JointRouteMacroOption,
    reasons: Sequence[str],
    blocking_vertices: set[Coordinate],
    blocking_zone_pairs: Sequence[Sequence[str]],
    target_edges: Iterable[Edge],
    resource_hash: str,
    novelty_hash: str,
    novelty_fields: Mapping[str, bool],
    *,
    duplicate: bool,
    selected: bool,
) -> dict[str, Any]:
    return {
        "edge": list(edge),
        "joint_option_id": option.joint_option_id,
        "skeleton_id": option.skeleton_id,
        "connector_id": option.connector_option_id,
        "generated_for_core_reason": list(reasons),
        "avoided_blocking_vertices": [
            list(vertex) for vertex in sorted(blocking_vertices - set(option.full_macro_vertices))
        ],
        "avoided_zone_pairs": [list(pair) for pair in blocking_zone_pairs],
        "target_conflicting_edges": [list(item) for item in sorted(target_edges)],
        "option_novelty_hash": novelty_hash,
        **dict(novelty_fields),
        "duplicate_joint_resource_hash": resource_hash if duplicate else None,
        "envelope_compliant": bool(getattr(option.route_option, "envelope_compliant", True)),
        "selected_for_guided_pool": selected,
    }


def _low_compatible_option_edges(
    edges: Sequence[Edge],
    options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
    pair_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    compatibility: dict[Edge, int] = defaultdict(int)
    for row in pair_rows:
        left, right = (_normalize_edge(edge) for edge in row.get("edges", []))
        compatible = int(row.get("compatible_joint_option_pairs", 0) or 0)
        compatibility[left] += compatible
        compatibility[right] += compatible
    return sorted(
        (
            {
                "edge": list(edge),
                "joint_option_count": len(options_by_edge.get(edge, [])),
                "compatible_option_pair_count": compatibility.get(edge, 0),
            }
            for edge in edges
        ),
        key=lambda row: (row["compatible_option_pair_count"], row["edge"]),
    )


def _subset_blocking_resource_union(
    subset: Sequence[Edge],
    options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
) -> list[dict[str, Any]]:
    resource_edges: dict[str, set[Edge]] = defaultdict(set)
    occurrences: Counter[str] = Counter()
    for edge in subset:
        for option in options_by_edge.get(edge, []):
            resources = {
                *(f"VERTEX:{item[0]},{item[1]}" for item in option.full_macro_vertices),
                *(
                    f"GRID_EDGE:{item[0][0]},{item[0][1]}-{item[1][0]},{item[1][1]}"
                    for item in option.full_macro_edges
                ),
                *(f"PORT:{item}" for item in option.used_ports),
            }
            occurrences.update(resources)
            for resource in resources:
                resource_edges[resource].add(edge)
    rows = [
        {
            "resource": resource,
            "incident_core_edge_count": len(resource_edges[resource]),
            "option_occurrence_count": occurrences[resource],
        }
        for resource in resource_edges
        if len(resource_edges[resource]) >= 2
    ]
    return sorted(
        rows,
        key=lambda row: (-row["incident_core_edge_count"], -row["option_occurrence_count"]),
    )


def _dominant_zone_pair_for_subset(
    subset: Sequence[Edge],
    pair_rows: Sequence[Mapping[str, Any]],
) -> list[str]:
    subset_set = set(subset)
    counts: Counter[tuple[str, str]] = Counter()
    for row in pair_rows:
        row_edges = {_normalize_edge(edge) for edge in row.get("edges", [])}
        if not row_edges <= subset_set:
            continue
        for pair, count in row.get("zone_pair_histogram", {}).items():
            parts = tuple(str(pair).split(" x ", 1))
            if len(parts) == 2:
                counts[(parts[0], parts[1])] += int(count)
    if not counts:
        return []
    return list(counts.most_common(1)[0][0])


def _connector_vertices(option: JointRouteMacroOption) -> set[Coordinate]:
    return set().union(
        option.terminal_stub_vertices,
        option.terminal_adjacent_vertices,
        option.entry_connector_vertices,
        option.exit_connector_vertices,
        option.fixed_node_detour_vertices,
    )


def _connector_signature(option: JointRouteMacroOption) -> tuple[Any, ...]:
    return (
        tuple(sorted(option.used_ports)),
        tuple(sorted(option.entry_connector_vertices)),
        tuple(sorted(option.exit_connector_vertices)),
    )


def _is_outer_connector(option: JointRouteMacroOption) -> bool:
    route = option.route_option
    family = str(getattr(route, "route_family", "")).upper()
    return any(token in family for token in ("OUTER", "PERIMETER", "RING"))


def _edge_length(edge: Edge, coords: Sequence[Coordinate]) -> int:
    left, right = coords[edge[0]], coords[edge[1]]
    return abs(int(left[0]) - int(right[0])) + abs(int(left[1]) - int(right[1]))


def _pair_target_map(
    edge_pairs: Sequence[Sequence[Sequence[int]]],
) -> dict[Edge, set[Edge]]:
    result: dict[Edge, set[Edge]] = defaultdict(set)
    for pair in edge_pairs:
        if len(pair) != 2:
            continue
        left, right = _normalize_edge(pair[0]), _normalize_edge(pair[1])
        result[left].add(right)
        result[right].add(left)
    return result


def _compatible_target_edges(
    option: JointRouteMacroOption,
    target_edges: Iterable[Edge],
    options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
) -> set[Edge]:
    result = set()
    for edge in target_edges:
        if any(
            not joint_option_conflict_details(option, other)["conflicts"]
            for other in options_by_edge.get(edge, [])
        ):
            result.add(edge)
    return result


def _conflict_degree_against_core(
    option: JointRouteMacroOption,
    other_edges: Iterable[Edge],
    options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
) -> int:
    return sum(
        1
        for edge in other_edges
        for other in options_by_edge.get(edge, [])
        if joint_option_conflict_details(option, other)["conflicts"]
    )


def _coerce_config(
    config: ConflictCoreConfig | JointAssignmentConfig | None,
) -> ConflictCoreConfig:
    if config is None:
        return ConflictCoreConfig()
    if isinstance(config, ConflictCoreConfig):
        return config
    return ConflictCoreConfig(
        time_limit_seconds=float(config.time_limit_seconds),
        num_workers=int(config.num_workers),
        random_seed=int(getattr(config, "random_seed", 0)),
    )


def _normalize_edge(edge: Sequence[int]) -> Edge:
    left, right = int(edge[0]), int(edge[1])
    return (left, right) if left <= right else (right, left)


def _edge_key(edge: Edge) -> str:
    return f"({edge[0]},{edge[1]})"


def _point(point: Sequence[int]) -> Coordinate:
    return (int(point[0]), int(point[1]))
