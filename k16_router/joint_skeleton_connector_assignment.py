"""Joint macro-skeleton and connector assignment for Stage 6D.7.

The model selects a complete, already legal route realization per graph edge.  A
joint option therefore keeps the macro skeleton and its connector geometry in
one CP-SAT variable instead of assigning the core before connector feasibility
is known.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from itertools import combinations
from time import perf_counter
from typing import Any, Callable, Mapping, Sequence

from ortools.sat.python import cp_model

from . import body_skeleton_assignment as skeleton_assignment
from . import macro_to_detailed
from .geometry import validate_polyline
from .route_generation import make_template_generated_skeleton_route_options

Coordinate = tuple[int, int]
Edge = tuple[int, int]
GridEdge = tuple[Coordinate, Coordinate]


@dataclass(frozen=True)
class JointAssignmentConfig:
    time_limit_seconds: float = 10.0
    num_workers: int = 8
    max_skeletons_per_edge: int = 20
    max_connectors_per_skeleton: int = 8
    max_joint_options_per_edge: int = 80
    envelope_policy: str = "RADIUS_1_ENVELOPE"
    envelope_radius: int = 1
    random_seed: int = 0


@dataclass(frozen=True)
class JointRouteMacroOption:
    edge: Edge
    joint_option_id: str
    skeleton_id: str
    skeleton_template_id: str
    connector_option_id: str
    skeleton_core_vertices: frozenset[Coordinate]
    skeleton_core_edges: frozenset[GridEdge]
    terminal_stub_vertices: frozenset[Coordinate]
    terminal_adjacent_vertices: frozenset[Coordinate]
    entry_connector_vertices: frozenset[Coordinate]
    exit_connector_vertices: frozenset[Coordinate]
    fixed_node_detour_vertices: frozenset[Coordinate]
    funnel_vertices: frozenset[Coordinate]
    full_macro_vertices: frozenset[Coordinate]
    full_macro_edges: frozenset[GridEdge]
    envelope_policy: str
    estimated_length: int
    estimated_bends: int
    estimated_pressure_score: int
    connector_length: int
    connector_bend_count: int
    used_ports: tuple[str, ...] = ()
    skeleton_record: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)
    route_option: Any = field(default=None, repr=False, compare=False)

    def to_json(self) -> dict[str, Any]:
        data = {
            item.name: getattr(self, item.name)
            for item in fields(self)
            if item.name != "route_option"
        }
        data["edge"] = list(self.edge)
        for key in (
            "skeleton_core_vertices",
            "terminal_stub_vertices",
            "terminal_adjacent_vertices",
            "entry_connector_vertices",
            "exit_connector_vertices",
            "fixed_node_detour_vertices",
            "funnel_vertices",
            "full_macro_vertices",
        ):
            data[key] = _points_json(getattr(self, key))
        for key in ("skeleton_core_edges", "full_macro_edges"):
            data[key] = _edges_json(getattr(self, key))
        data["skeleton_record"] = _json_safe(dict(self.skeleton_record))
        data["used_ports"] = list(self.used_ports)
        return data


def build_joint_route_macro_option(
    edge: Edge,
    skeleton: Mapping[str, Any] | Any,
    route_option: Any,
    coords: Sequence[Coordinate],
    *,
    option_index: int,
    envelope_policy: str,
) -> JointRouteMacroOption:
    """Combine one skeleton and one legal envelope-compliant connector route."""
    normalized = _normalize_edge(edge)
    skeleton_record = _skeleton_record(skeleton)
    core_vertices, core_edges = macro_to_detailed.skeleton_resources(skeleton)
    zones = macro_to_detailed.partition_route_vertices(normalized, route_option, skeleton, coords)
    envelope = macro_to_detailed.build_skeleton_envelope(
        skeleton,
        normalized,
        coords,
        policy=envelope_policy,
    )
    signature = macro_to_detailed.connector_option_signature(
        normalized,
        route_option,
        skeleton,
        coords,
        option_index,
        envelope,
    )
    if not signature["envelope_compliant"]:
        raise ValueError(signature.get("leakage_reason") or "NO_ENVELOPE_COMPLIANT_REALIZATION")

    endpoints = {_point(coords[normalized[0]]), _point(coords[normalized[1]])}
    full_vertices = {_point(point) for point in getattr(route_option, "grid_vertices", set())} - endpoints
    full_edges = {_grid_edge(item) for item in getattr(route_option, "grid_edges", set())}
    skeleton_id = str(skeleton_record.get("skeleton_id") or "unknown_skeleton")
    connector_id = str(signature["connector_option_id"])
    return JointRouteMacroOption(
        edge=normalized,
        joint_option_id=f"joint_{normalized[0]}_{normalized[1]}_{skeleton_id}_{option_index}",
        skeleton_id=skeleton_id,
        skeleton_template_id=str(skeleton_record.get("skeleton_template_id") or skeleton_record.get("template_id") or ""),
        connector_option_id=connector_id,
        skeleton_core_vertices=frozenset(core_vertices),
        skeleton_core_edges=frozenset(core_edges),
        terminal_stub_vertices=frozenset(zones["TERMINAL_STUB"]),
        terminal_adjacent_vertices=frozenset(zones["TERMINAL_ADJACENT"]),
        entry_connector_vertices=frozenset(zones["BODY_ENTRY_CONNECTOR"]),
        exit_connector_vertices=frozenset(zones["BODY_EXIT_CONNECTOR"]),
        fixed_node_detour_vertices=frozenset(zones["FIXED_NODE_DETOUR"]),
        funnel_vertices=frozenset(_points(skeleton_record.get("funnel_vertices", []))),
        full_macro_vertices=frozenset(full_vertices),
        full_macro_edges=frozenset(full_edges),
        envelope_policy=str(envelope_policy),
        estimated_length=int(getattr(route_option, "length", skeleton_record.get("estimated_length", 0)) or 0),
        estimated_bends=int(getattr(route_option, "bend_count", skeleton_record.get("estimated_bend_count", 0)) or 0),
        estimated_pressure_score=int(skeleton_record.get("estimated_pressure_score", 0) or 0),
        connector_length=int(signature.get("connector_length", 0) or 0),
        connector_bend_count=int(signature.get("connector_bend_count", 0) or 0),
        used_ports=tuple(str(port) for port in getattr(route_option, "used_ports", ())),
        skeleton_record=skeleton_record,
        route_option=route_option,
    )


def generate_joint_options_for_layer(
    layer_edges: Sequence[Edge],
    coords: Sequence[Coordinate],
    terminal_boxes: Mapping[int, Any] | Sequence[Any],
    route_config: Any,
    *,
    skeletons_by_edge: Mapping[Edge, Sequence[Any]] | None = None,
    skeleton_hotspots: Mapping[str, Any] | None = None,
    config: JointAssignmentConfig | None = None,
) -> tuple[dict[Edge, list[JointRouteMacroOption]], list[dict[str, Any]]]:
    """Generate bounded actual-derived skeleton + connector choices per edge."""
    cfg = config or JointAssignmentConfig()
    edges = [_normalize_edge(edge) for edge in layer_edges]
    if skeletons_by_edge is None:
        generated = skeleton_assignment.generate_body_skeletons_for_layer(
            edges,
            coords,
            hotspots=skeleton_hotspots,
            max_skeletons_per_edge=cfg.max_skeletons_per_edge,
            config=route_config,
        )
        hotspot_vertices = {
            _point(point)
            for key in ("body_vertices", "hotspot_vertices", "forbidden_hotspot_vertices")
            for point in (skeleton_hotspots or {}).get(key, [])
            if isinstance(point, (list, tuple)) and len(point) == 2
        }
        skeletons_by_edge = {}
        for edge in edges:
            actual_derived = [
                item
                for item in generated.get(edge, [])
                if getattr(item, "skeleton_source", "") == "actual_derived"
            ]
            if skeleton_hotspots:
                actual_derived.sort(
                    key=lambda item: (
                        len(set(getattr(item, "body_vertices", ())) & hotspot_vertices),
                        int(getattr(item, "estimated_pressure_score", 0) or 0),
                        int(getattr(item, "estimated_length", 0) or 0),
                        str(getattr(item, "skeleton_id", "")),
                    )
                )
            skeletons_by_edge[edge] = actual_derived
    envelope_route_config = _route_config_for_envelope(route_config, cfg)
    result: dict[Edge, list[JointRouteMacroOption]] = {}
    stats: list[dict[str, Any]] = []
    for edge in edges:
        skeletons = list(skeletons_by_edge.get(edge, []))[: cfg.max_skeletons_per_edge]
        joint_options: list[JointRouteMacroOption] = []
        connector_count = 0
        failure_counts: Counter[str] = Counter()
        seen: set[tuple[str, frozenset[Coordinate], frozenset[GridEdge]]] = set()
        for skeleton in skeletons:
            skeleton_record = _skeleton_record(skeleton)
            routes = make_template_generated_skeleton_route_options(
                edge,
                skeleton_record,
                coords,
                terminal_boxes,
                envelope_route_config,
            )
            accepted_for_skeleton = 0
            for route in routes:
                if accepted_for_skeleton >= cfg.max_connectors_per_skeleton:
                    break
                failure = _route_rejection_reason(route)
                if failure:
                    failure_counts[failure] += 1
                    continue
                try:
                    joint = build_joint_route_macro_option(
                        edge,
                        skeleton,
                        route,
                        coords,
                        option_index=connector_count,
                        envelope_policy=cfg.envelope_policy,
                    )
                except ValueError as exc:
                    failure_counts[str(exc)] += 1
                    continue
                identity = (joint.skeleton_id, joint.full_macro_vertices, joint.full_macro_edges)
                if identity in seen:
                    continue
                seen.add(identity)
                joint_options.append(joint)
                connector_count += 1
                accepted_for_skeleton += 1
                if len(joint_options) >= cfg.max_joint_options_per_edge:
                    break
            if len(joint_options) >= cfg.max_joint_options_per_edge:
                break
        result[edge] = sorted(joint_options, key=_joint_sort_key)
        zero_reason = ""
        if not skeletons:
            zero_reason = "NO_ACTUAL_DERIVED_SKELETONS"
        elif not joint_options:
            zero_reason = "NO_ENVELOPE_COMPLIANT_CONNECTOR_OPTIONS"
        stats.append(
            {
                "edge": list(edge),
                "skeleton_candidate_count": len(skeletons),
                "connector_option_count": connector_count,
                "joint_option_count": len(joint_options),
                "zero_joint_option_reason": zero_reason,
                "joint_option_failure_reason_histogram": dict(failure_counts),
            }
        )
    return result, stats


def build_joint_options_from_selected_skeleton_routes(
    layer_edges: Sequence[Edge],
    selected_skeletons_by_edge: Mapping[Edge, Mapping[str, Any] | Any],
    route_options_by_edge: Mapping[Edge, Sequence[Any]],
    coords: Sequence[Coordinate],
    *,
    config: JointAssignmentConfig | None = None,
    require_actual_replay: bool = False,
) -> tuple[dict[Edge, list[JointRouteMacroOption]], list[dict[str, Any]]]:
    """Build joint options from an already-wired selected-skeleton route pool.

    This is the calibration path: known-good layers retain their actual skeleton
    and saved strict route instead of being replaced by a generated palette.
    """
    cfg = config or JointAssignmentConfig()
    result: dict[Edge, list[JointRouteMacroOption]] = {}
    stats: list[dict[str, Any]] = []
    for raw_edge in layer_edges:
        edge = _normalize_edge(raw_edge)
        skeleton = selected_skeletons_by_edge.get(edge)
        candidates = [
            option
            for option in route_options_by_edge.get(edge, [])
            if bool(getattr(option, "follows_selected_skeleton", False))
            and (
                not require_actual_replay
                or is_actual_replay_route_option(option)
            )
        ]
        joint_options: list[JointRouteMacroOption] = []
        failures: Counter[str] = Counter()
        seen: set[tuple[frozenset[Coordinate], frozenset[GridEdge], tuple[str, ...]]] = set()
        if skeleton is not None:
            for index, route in enumerate(candidates):
                if len(joint_options) >= cfg.max_joint_options_per_edge:
                    break
                failure = _route_rejection_reason(route)
                if failure:
                    failures[failure] += 1
                    continue
                try:
                    joint = build_joint_route_macro_option(
                        edge,
                        skeleton,
                        route,
                        coords,
                        option_index=index,
                        envelope_policy=cfg.envelope_policy,
                    )
                except ValueError as exc:
                    failures[str(exc)] += 1
                    continue
                identity = (joint.full_macro_vertices, joint.full_macro_edges, joint.used_ports)
                if identity in seen:
                    continue
                seen.add(identity)
                joint_options.append(joint)
        result[edge] = sorted(joint_options, key=_joint_sort_key)
        if skeleton is None:
            zero_reason = "MISSING_ACTUAL_SKELETON_FOR_EDGE"
        elif not candidates:
            zero_reason = "NO_ACTUAL_REPLAY_ROUTE_OPTIONS" if require_actual_replay else "NO_SELECTED_SKELETON_ROUTE_OPTIONS"
        elif not joint_options:
            zero_reason = "NO_ENVELOPE_COMPLIANT_CONNECTOR_OPTIONS"
        else:
            zero_reason = ""
        stats.append(
            {
                "edge": list(edge),
                "skeleton_candidate_count": int(skeleton is not None),
                "connector_option_count": len(candidates),
                "joint_option_count": len(joint_options),
                "zero_joint_option_reason": zero_reason,
                "joint_option_failure_reason_histogram": dict(failures),
            }
        )
    return result, stats


def is_actual_replay_route_option(option: Any) -> bool:
    """Recognize replay routes even when older builders omitted boolean flags."""
    return bool(
        getattr(option, "actual_replay_exact", False)
        or getattr(option, "replay_from_source_route", False)
        or str(getattr(option, "skeleton_realization_family", "")).startswith(
            "SKELETON_REALIZATION_ACTUAL_REPLAY"
        )
        or str(getattr(option, "route_family", "")).startswith(
            "SKELETON_REALIZATION_ACTUAL_REPLAY"
        )
    )


def summarize_joint_option_counts(
    layer_edges: Sequence[Edge],
    joint_options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
    *,
    skeleton_counts: Mapping[Edge, int] | None = None,
) -> list[dict[str, Any]]:
    rows = []
    for raw_edge in layer_edges:
        edge = _normalize_edge(raw_edge)
        skeleton_count = int((skeleton_counts or {}).get(edge, 0))
        option_count = len(joint_options_by_edge.get(edge, []))
        if option_count:
            reason = ""
        elif skeleton_count:
            reason = "NO_ENVELOPE_COMPLIANT_CONNECTOR_OPTIONS"
        else:
            reason = "NO_ACTUAL_DERIVED_SKELETONS"
        rows.append(
            {
                "edge": list(edge),
                "skeleton_candidate_count": skeleton_count,
                "connector_option_count": option_count,
                "joint_option_count": option_count,
                "zero_joint_option_reason": reason,
            }
        )
    return rows


def assign_joint_skeleton_connectors_for_layer(
    layer_edges: Sequence[Edge],
    joint_options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
    config: JointAssignmentConfig | Any | None = None,
) -> dict[str, Any]:
    cfg = _coerce_config(config)
    edges = [_normalize_edge(edge) for edge in layer_edges]
    zero_edges = [edge for edge in edges if not joint_options_by_edge.get(edge)]
    if zero_edges:
        return _empty_assignment_result(
            "NO_CANDIDATES",
            joint_failure_type("NO_CANDIDATES", joint_options_by_edge, edges),
            zero_edges,
        )
    model, variables = _build_joint_model(edges, joint_options_by_edge, exactly_one=True, maximize_count=False)
    solver = _solver(cfg)
    started = perf_counter()
    status_code = solver.Solve(model)
    solve_time = perf_counter() - started
    status = solver.StatusName(status_code)
    if status_code not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return {
            **_empty_assignment_result(status, joint_failure_type(status, joint_options_by_edge, edges), []),
            "solve_time": solve_time,
        }
    selected = _selected_options(solver, variables, joint_options_by_edge)
    selected_vertices = set().union(*(item.full_macro_vertices for item in selected)) if selected else set()
    selected_edges = set().union(*(item.full_macro_edges for item in selected)) if selected else set()
    return {
        "joint_status": status,
        "selected_joint_options": [item.to_json() for item in selected],
        "selected_skeletons": [dict(item.skeleton_record) for item in selected],
        "selected_connectors": [
            {
                "edge": list(item.edge),
                "joint_option_id": item.joint_option_id,
                "connector_option_id": item.connector_option_id,
            }
            for item in selected
        ],
        "joint_objective_score": solver.ObjectiveValue(),
        "selected_vertex_count": len(selected_vertices),
        "selected_edge_count": len(selected_edges),
        "conflict_count": 0,
        "solve_time": solve_time,
        "failure_type": None,
        "edges_with_zero_joint_options": [],
        "_selected_joint_option_objects": selected,
    }


def diagnose_joint_max_assignable(
    layer_edges: Sequence[Edge],
    joint_options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
    config: JointAssignmentConfig | Any | None = None,
) -> dict[str, Any]:
    cfg = _coerce_config(config)
    edges = [_normalize_edge(edge) for edge in layer_edges]
    model, variables = _build_joint_model(edges, joint_options_by_edge, exactly_one=False, maximize_count=True)
    solver = _solver(cfg)
    started = perf_counter()
    status_code = solver.Solve(model)
    solve_time = perf_counter() - started
    status = solver.StatusName(status_code)
    selected = _selected_options(solver, variables, joint_options_by_edge) if status_code in (cp_model.OPTIMAL, cp_model.FEASIBLE) else []
    selected_edges = {item.edge for item in selected}
    objective_value = float(solver.ObjectiveValue()) if selected else 0.0
    best_objective_bound = (
        float(solver.BestObjectiveBound())
        if status_code in (cp_model.OPTIMAL, cp_model.FEASIBLE, cp_model.UNKNOWN)
        else 0.0
    )
    maximum_proven = bool(
        status_code == cp_model.OPTIMAL
        or len(selected_edges) >= len(edges)
        or (selected and best_objective_bound <= objective_value)
    )
    conflict = _conflict_diagnostics(edges, joint_options_by_edge)
    return {
        "joint_max_assignable_status": status,
        "joint_max_assignable_solve_time": solve_time,
        "joint_max_assignable_objective_value": objective_value,
        "joint_max_assignable_best_objective_bound": best_objective_bound,
        "joint_maximum_proven": maximum_proven,
        "max_assignable_timeout_status": status == "UNKNOWN" or (
            status == "FEASIBLE" and not maximum_proven
        ),
        "max_assignable_infeasible": status == "INFEASIBLE",
        "joint_max_assignable_edge_count": len(selected_edges),
        "unassigned_edges": [list(edge) for edge in edges if edge not in selected_edges],
        "edges_with_zero_joint_options": [list(edge) for edge in edges if not joint_options_by_edge.get(edge)],
        "top_blocking_vertices": conflict["top_blocking_vertices"],
        "top_blocking_zone_pairs": conflict["top_blocking_zone_pairs"],
        "top_edge_pairs_by_joint_conflict_ratio": conflict["top_edge_pairs_by_joint_conflict_ratio"],
        "joint_option_count_by_edge": {_edge_key(edge): len(joint_options_by_edge.get(edge, [])) for edge in edges},
        "failure_type": joint_failure_type(status, joint_options_by_edge, edges),
    }


def detailed_route_options_from_joint_assignment(
    selected_joint_options: Sequence[JointRouteMacroOption],
) -> dict[Edge, list[Any]]:
    result: dict[Edge, list[Any]] = {}
    for joint in selected_joint_options:
        option = joint.route_option
        if option is None:
            continue
        metadata = {
            "joint_option_id": joint.joint_option_id,
            "connector_option_id": joint.connector_option_id,
            "follows_joint_assignment": True,
            "body_skeleton_id": joint.skeleton_id,
            "skeleton_template_id": joint.skeleton_template_id,
        }
        if is_dataclass(option):
            option = replace(option, **metadata)
        else:
            option = SimpleRouteOptionProxy(option, metadata)
        result[joint.edge] = [option]
    return result


class SimpleRouteOptionProxy:
    """Attach joint metadata to non-dataclass test/dynamic route objects."""

    def __init__(self, wrapped: Any, metadata: Mapping[str, Any]):
        self.__dict__.update(getattr(wrapped, "__dict__", {}))
        self.__dict__.update(metadata)


def run_joint_then_detailed(
    layer_edges: Sequence[Edge],
    joint_options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
    *,
    config: JointAssignmentConfig | Any | None = None,
    detailed_solver: Callable[[Mapping[Edge, Sequence[Any]]], Mapping[str, Any]],
) -> dict[str, Any]:
    joint = assign_joint_skeleton_connectors_for_layer(layer_edges, joint_options_by_edge, config)
    if joint["joint_status"] not in {"OPTIMAL", "FEASIBLE"}:
        skipped_status = (
            "SKIPPED_JOINT_TIMEOUT"
            if joint["joint_status"] == "UNKNOWN"
            else "SKIPPED_JOINT_INFEASIBLE"
        )
        return {
            **_public_result(joint),
            "full_detailed_tested": False,
            "full_detailed_status": skipped_status,
            "strict_verify_is_legal": False,
        }
    selected = joint.get("_selected_joint_option_objects", [])
    detailed = dict(detailed_solver(detailed_route_options_from_joint_assignment(selected)))
    detailed_status = str(detailed.get("status", "UNKNOWN"))
    verify_report = detailed.get("verify_report")
    detailed_feasible = detailed_status in {"OPTIMAL", "FEASIBLE"}
    strict_verifier_invoked = bool(detailed_feasible and isinstance(verify_report, Mapping))
    strict_legal = bool(
        strict_verifier_invoked
        and verify_report.get("is_legal") is True
    )
    return {
        **_public_result(joint),
        "full_detailed_tested": True,
        "full_detailed_status": detailed_status,
        "strict_verifier_invoked": strict_verifier_invoked,
        "strict_verify_is_legal": strict_legal,
        "detailed_result": detailed,
    }


def joint_failure_type(
    status: str,
    joint_options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
    layer_edges: Sequence[Edge],
) -> str:
    if status == "UNKNOWN":
        return "JSC_TIMEOUT: joint_solver_timeout"
    edges = [_normalize_edge(edge) for edge in layer_edges]
    if any(not joint_options_by_edge.get(edge) for edge in edges):
        return "JSC1: zero_joint_option_edges"
    conflict = _conflict_diagnostics(edges, joint_options_by_edge)
    zone_pairs = {tuple(item["zone_pair"]) for item in conflict["top_blocking_zone_pairs"]}
    if any("SKELETON_CORE" in pair and any("CONNECTOR" in zone for zone in pair) for pair in zone_pairs):
        return "JSC3: connector_core_cross_zone_conflict"
    if any(any(zone in {"TERMINAL_STUB", "TERMINAL_ADJACENT"} for zone in pair) for pair in zone_pairs):
        return "JSC2: terminal_connector_capacity_conflict"
    if conflict["top_blocking_vertices"]:
        return "JSC4: global_body_vertex_conflict"
    if any(len(joint_options_by_edge.get(edge, [])) < 2 for edge in edges):
        return "JSC5: joint_option_palette_insufficient"
    return "JSC6: structural_candidate_joint_infeasible"


def _build_joint_model(
    edges: Sequence[Edge],
    options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
    *,
    exactly_one: bool,
    maximize_count: bool,
) -> tuple[cp_model.CpModel, dict[tuple[Edge, int], Any]]:
    model = cp_model.CpModel()
    variables: dict[tuple[Edge, int], Any] = {}
    for edge in edges:
        edge_vars = []
        for index, _option in enumerate(options_by_edge.get(edge, [])):
            variable = model.NewBoolVar(f"joint_{edge[0]}_{edge[1]}_{index}")
            variables[(edge, index)] = variable
            edge_vars.append(variable)
        if edge_vars:
            model.Add(sum(edge_vars) == 1 if exactly_one else sum(edge_vars) <= 1)
    usage: dict[tuple[str, Any], list[Any]] = defaultdict(list)
    for (edge, index), variable in variables.items():
        for resource in joint_option_resource_keys(options_by_edge[edge][index]):
            usage[resource].append(variable)
    for resource_vars in usage.values():
        if len(resource_vars) > 1:
            model.Add(sum(resource_vars) <= 1)
    if maximize_count:
        model.Maximize(sum(variables.values()))
    else:
        model.Minimize(
            sum(variable * _joint_cost(options_by_edge[edge][index]) for (edge, index), variable in variables.items())
        )
    return model, variables


def _add_capacity(
    model: cp_model.CpModel,
    variables: Mapping[tuple[Edge, int], Any],
    options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
    getter: Callable[[JointRouteMacroOption], Sequence[Any]],
) -> None:
    usage: dict[Any, list[Any]] = defaultdict(list)
    for (edge, index), variable in variables.items():
        for resource in set(getter(options_by_edge[edge][index])):
            usage[resource].append(variable)
    for resource_vars in usage.values():
        if len(resource_vars) > 1:
            model.Add(sum(resource_vars) <= 1)


def _conflict_diagnostics(
    edges: Sequence[Edge],
    options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
) -> dict[str, Any]:
    vertex_counts: Counter[Coordinate] = Counter()
    port_counts: Counter[str] = Counter()
    zone_counts: Counter[tuple[str, str]] = Counter()
    edge_pair_rows: list[dict[str, Any]] = []
    for left_edge, right_edge in combinations(edges, 2):
        left_options = list(options_by_edge.get(left_edge, []))
        right_options = list(options_by_edge.get(right_edge, []))
        total = len(left_options) * len(right_options)
        if not total:
            continue
        conflicts = 0
        for left in left_options:
            for right in right_options:
                shared_resources = joint_option_resource_keys(left) & joint_option_resource_keys(right)
                shared_vertices = {
                    resource for kind, resource in shared_resources if kind == "VERTEX"
                }
                shared_edges = {
                    resource for kind, resource in shared_resources if kind == "GRID_EDGE"
                }
                shared_ports = {
                    resource for kind, resource in shared_resources if kind == "PORT"
                }
                if shared_resources:
                    conflicts += 1
                    vertex_counts.update(shared_vertices)
                    port_counts.update(shared_ports)
                    if shared_ports:
                        zone_counts[("TERMINAL_STUB", "TERMINAL_STUB")] += 1
                    for left_name, left_vertices in _zones(left).items():
                        for right_name, right_vertices in _zones(right).items():
                            if left_vertices & right_vertices:
                                zone_counts[tuple(sorted((left_name, right_name)))] += 1
        if conflicts:
            edge_pair_rows.append(
                {
                    "edges": [list(left_edge), list(right_edge)],
                    "conflicting_joint_option_pairs": conflicts,
                    "all_joint_option_pairs": total,
                    "conflict_ratio": conflicts / total,
                }
            )
    return {
        "top_blocking_vertices": [
            {"vertex": list(vertex), "count": count} for vertex, count in vertex_counts.most_common(20)
        ],
        "top_blocking_zone_pairs": [
            {"zone_pair": list(pair), "count": count} for pair, count in zone_counts.most_common(20)
        ],
        "top_blocking_ports": [
            {"port_id": port, "count": count} for port, count in port_counts.most_common(20)
        ],
        "top_edge_pairs_by_joint_conflict_ratio": sorted(
            edge_pair_rows, key=lambda row: (-row["conflict_ratio"], -row["conflicting_joint_option_pairs"])
        )[:20],
    }


def _zones(option: JointRouteMacroOption) -> dict[str, frozenset[Coordinate]]:
    return {
        "TERMINAL_STUB": option.terminal_stub_vertices,
        "TERMINAL_ADJACENT": option.terminal_adjacent_vertices,
        "ENTRY_CONNECTOR": option.entry_connector_vertices,
        "EXIT_CONNECTOR": option.exit_connector_vertices,
        "FIXED_NODE_DETOUR": option.fixed_node_detour_vertices,
        "SKELETON_CORE": option.skeleton_core_vertices,
        "FUNNEL": option.funnel_vertices,
    }


def _selected_options(solver: cp_model.CpSolver, variables: Mapping[tuple[Edge, int], Any], options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]]) -> list[JointRouteMacroOption]:
    return [options_by_edge[edge][index] for (edge, index), variable in variables.items() if solver.BooleanValue(variable)]


def _solver(config: JointAssignmentConfig) -> cp_model.CpSolver:
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(config.time_limit_seconds)
    solver.parameters.num_search_workers = int(config.num_workers)
    solver.parameters.random_seed = int(config.random_seed)
    return solver


def _coerce_config(config: JointAssignmentConfig | Any | None) -> JointAssignmentConfig:
    if config is None:
        return JointAssignmentConfig()
    if isinstance(config, JointAssignmentConfig):
        return config
    return JointAssignmentConfig(
        time_limit_seconds=float(getattr(config, "time_limit_seconds", 10.0)),
        num_workers=int(getattr(config, "num_workers", 8)),
        random_seed=int(getattr(config, "random_seed", 0)),
    )


def joint_option_resource_keys(
    option: JointRouteMacroOption,
) -> frozenset[tuple[str, Any]]:
    """Return the exact capacity resources used by every joint CP-SAT path."""
    return frozenset(
        {
            *(("VERTEX", point) for point in option.full_macro_vertices),
            *(("GRID_EDGE", edge) for edge in option.full_macro_edges),
            *(("PORT", port) for port in set(option.used_ports)),
        }
    )


def _route_config_for_envelope(route_config: Any, config: JointAssignmentConfig) -> Any:
    values = {
        "enable_skeleton_constrained_routing": True,
        "preserve_selected_skeleton_candidates_in_pruning": True,
        "preserve_template_generated_skeleton_candidates_in_pruning": True,
        "skeleton_envelope_policy": config.envelope_policy,
        "skeleton_envelope_radius": config.envelope_radius,
        "reject_body_resource_leakage": True,
        "preserve_envelope_compliant_candidates_in_pruning": True,
        "max_skeleton_realizations_per_edge": config.max_connectors_per_skeleton,
    }
    try:
        return replace(route_config, **values)
    except TypeError:
        return route_config


def _route_rejection_reason(route: Any) -> str:
    legality = getattr(route, "legality_report", {}) or {}
    if not legality.get("valid", False):
        return str(legality.get("reason") or "ILLEGAL_CONNECTOR")
    if not getattr(route, "envelope_compliant", True):
        return str(getattr(route, "leakage_reason", "NO_ENVELOPE_COMPLIANT_REALIZATION"))
    polyline = getattr(route, "resource_polyline", ())
    if not polyline or not validate_polyline(polyline):
        return "NON_MANHATTAN_OR_UNRESOURCEABLE_CONNECTOR"
    return ""


def _joint_cost(option: JointRouteMacroOption) -> int:
    envelope_penalty = 0 if option.envelope_policy == "EXACT_CORE" else 10 if option.envelope_policy == "RADIUS_1_ENVELOPE" else 25
    return max(
        0,
        option.estimated_pressure_score * 10
        + option.estimated_length
        + option.estimated_bends * 5
        + option.connector_length
        + option.connector_bend_count * 5
        + len(option.funnel_vertices) * 4
        + len(option.fixed_node_detour_vertices) * 8
        + envelope_penalty,
    )


def _joint_sort_key(option: JointRouteMacroOption) -> tuple[Any, ...]:
    return (_joint_cost(option), option.skeleton_id, option.connector_option_id)


def _empty_assignment_result(status: str, failure_type: str, zero_edges: Sequence[Edge]) -> dict[str, Any]:
    return {
        "joint_status": status,
        "selected_joint_options": [],
        "selected_skeletons": [],
        "selected_connectors": [],
        "joint_objective_score": None,
        "selected_vertex_count": 0,
        "selected_edge_count": 0,
        "conflict_count": 0,
        "solve_time": 0.0,
        "failure_type": failure_type,
        "edges_with_zero_joint_options": [list(edge) for edge in zero_edges],
        "_selected_joint_option_objects": [],
    }


def _public_result(result: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in result.items() if not key.startswith("_")}


def _skeleton_record(skeleton: Mapping[str, Any] | Any) -> dict[str, Any]:
    if isinstance(skeleton, Mapping):
        return dict(skeleton)
    if hasattr(skeleton, "to_json"):
        return dict(skeleton.to_json())
    return asdict(skeleton) if is_dataclass(skeleton) else dict(vars(skeleton))


def _normalize_edge(edge: Sequence[int]) -> Edge:
    left, right = int(edge[0]), int(edge[1])
    return (left, right) if left <= right else (right, left)


def _edge_key(edge: Edge) -> str:
    return f"({edge[0]},{edge[1]})"


def _point(point: Sequence[int]) -> Coordinate:
    return (int(point[0]), int(point[1]))


def _points(points: Sequence[Sequence[int]]) -> set[Coordinate]:
    return {_point(point) for point in points}


def _grid_edge(edge: Sequence[Sequence[int]]) -> GridEdge:
    left, right = _point(edge[0]), _point(edge[1])
    return (left, right) if left <= right else (right, left)


def _points_json(points: Sequence[Coordinate]) -> list[list[int]]:
    return [list(point) for point in sorted(points)]


def _edges_json(edges: Sequence[GridEdge]) -> list[list[list[int]]]:
    return [[list(left), list(right)] for left, right in sorted(edges)]


def _json_safe(value: Any) -> Any:
    if isinstance(value, (set, frozenset, tuple)):
        return [_json_safe(item) for item in sorted(value)]
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    return value
