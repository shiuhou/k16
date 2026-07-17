"""Exact pair-core diagnostics and bounded closure helpers for Stage 6D.9.

The module deliberately separates exact resource reasoning from route generation.
Experiment runners may provide fresh, background-conditioned options, while unit
tests can exercise every correctness gate with tiny synthetic pools.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, fields, is_dataclass, replace
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from ortools.sat.python import cp_model

from .joint_conflict_core import (
    ConflictCoreConfig,
    check_joint_subset_feasibility,
    diagnose_joint_unsat_core,
    enumerate_max_assignable_witnesses,
    joint_option_conflict_details,
    joint_option_novelty_hash,
    joint_resource_hash,
)
from .joint_skeleton_connector_assignment import (
    Coordinate,
    Edge,
    GridEdge,
    JointRouteMacroOption,
    _joint_cost,
    joint_option_resource_keys,
)

OptionProvider = Callable[
    [Edge, Sequence[JointRouteMacroOption], Mapping[str, Any]],
    Sequence[JointRouteMacroOption],
]
MAX_SHARED_GUIDED_ADDITIONS_PER_EDGE = 40


@dataclass(frozen=True)
class PairCoreClosureConfig:
    time_limit_seconds: float = 30.0
    num_workers: int = 8
    random_seed: int = 0
    max_edge_set_witnesses: int = 20
    max_option_witnesses_per_edge_set: int = 2
    max_anchor_witnesses_per_pair: int = 6
    max_pair_bundles_per_pair: int = 80
    max_guided_options_per_edge: int = 40
    max_first_options_per_direction: int = 8


def normalize_edge(edge: Sequence[int]) -> Edge:
    left, right = int(edge[0]), int(edge[1])
    return (left, right) if left <= right else (right, left)


def edge_key(edge: Sequence[int]) -> str:
    normalized = normalize_edge(edge)
    return f"({normalized[0]},{normalized[1]})"


def canonical_option_fingerprint(option: JointRouteMacroOption) -> str:
    """Fingerprint the option identity and every resource used by CP-SAT."""
    payload = {
        "edge": list(normalize_edge(option.edge)),
        "skeleton_id": option.skeleton_id,
        "skeleton_template_id": option.skeleton_template_id,
        "connector_option_id": option.connector_option_id,
        "envelope_policy": option.envelope_policy,
        "resources": [_resource_json(item) for item in sorted(
            joint_option_resource_keys(option), key=_resource_sort_key
        )],
        "skeleton_core_vertices": _points_json(option.skeleton_core_vertices),
        "skeleton_core_edges": _grid_edges_json(option.skeleton_core_edges),
        "terminal_stub_vertices": _points_json(option.terminal_stub_vertices),
        "terminal_adjacent_vertices": _points_json(option.terminal_adjacent_vertices),
        "entry_connector_vertices": _points_json(option.entry_connector_vertices),
        "exit_connector_vertices": _points_json(option.exit_connector_vertices),
        "fixed_node_detour_vertices": _points_json(option.fixed_node_detour_vertices),
        "funnel_vertices": _points_json(option.funnel_vertices),
        "full_macro_vertices": _points_json(option.full_macro_vertices),
        "full_macro_edges": _grid_edges_json(option.full_macro_edges),
        "used_ports": sorted(set(option.used_ports)),
        "estimated_length": option.estimated_length,
        "estimated_bends": option.estimated_bends,
        "estimated_pressure_score": option.estimated_pressure_score,
        "connector_length": option.connector_length,
        "connector_bend_count": option.connector_bend_count,
        "route_polyline": _route_polyline(option.route_option),
    }
    return _sha256_json(payload)


def serialize_joint_option(
    option: JointRouteMacroOption,
    *,
    include_route_option: bool = True,
) -> dict[str, Any]:
    data = option.to_json()
    data["canonical_option_fingerprint"] = canonical_option_fingerprint(option)
    data["joint_resource_hash"] = joint_resource_hash(option)
    data["joint_option_novelty_hash"] = joint_option_novelty_hash(option)
    if include_route_option:
        data["route_option"] = _serialize_route_option(option.route_option)
    return data


def deserialize_joint_option(data: Mapping[str, Any]) -> JointRouteMacroOption:
    """Hydrate a checkpoint option without regenerating its geometry."""
    route_option = _deserialize_route_option(data.get("route_option"))
    return JointRouteMacroOption(
        edge=normalize_edge(data["edge"]),
        joint_option_id=str(data["joint_option_id"]),
        skeleton_id=str(data.get("skeleton_id", "")),
        skeleton_template_id=str(data.get("skeleton_template_id", "")),
        connector_option_id=str(data.get("connector_option_id", "")),
        skeleton_core_vertices=frozenset(_points(data.get("skeleton_core_vertices", []))),
        skeleton_core_edges=frozenset(_grid_edges(data.get("skeleton_core_edges", []))),
        terminal_stub_vertices=frozenset(_points(data.get("terminal_stub_vertices", []))),
        terminal_adjacent_vertices=frozenset(_points(data.get("terminal_adjacent_vertices", []))),
        entry_connector_vertices=frozenset(_points(data.get("entry_connector_vertices", []))),
        exit_connector_vertices=frozenset(_points(data.get("exit_connector_vertices", []))),
        fixed_node_detour_vertices=frozenset(_points(data.get("fixed_node_detour_vertices", []))),
        funnel_vertices=frozenset(_points(data.get("funnel_vertices", []))),
        full_macro_vertices=frozenset(_points(data.get("full_macro_vertices", []))),
        full_macro_edges=frozenset(_grid_edges(data.get("full_macro_edges", []))),
        envelope_policy=str(data.get("envelope_policy", "RADIUS_1_ENVELOPE")),
        estimated_length=int(data.get("estimated_length", 0) or 0),
        estimated_bends=int(data.get("estimated_bends", 0) or 0),
        estimated_pressure_score=int(data.get("estimated_pressure_score", 0) or 0),
        connector_length=int(data.get("connector_length", 0) or 0),
        connector_bend_count=int(data.get("connector_bend_count", 0) or 0),
        used_ports=tuple(str(item) for item in data.get("used_ports", [])),
        skeleton_record=dict(data.get("skeleton_record", {})),
        route_option=route_option,
    )


def write_guided_pool_checkpoint(
    path: str | Path,
    *,
    candidate_id: Any,
    edge_set_hash: str,
    options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
    base_options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
    protected_fingerprints: Iterable[str] = (),
    option_origins: Mapping[str, str] | None = None,
    checkpoint_binding: Mapping[str, Any] | None = None,
    append: bool = False,
) -> int:
    protected = set(protected_fingerprints)
    origins = dict(option_origins or {})
    base = {
        canonical_option_fingerprint(option)
        for options in base_options_by_edge.values()
        for option in options
    }
    rows = []
    for edge in sorted(normalize_edge(item) for item in options_by_edge):
        for option in options_by_edge.get(edge, []):
            fingerprint = canonical_option_fingerprint(option)
            rows.append(
                {
                    "record_type": "GUIDED_POOL_OPTION",
                    "candidate_id": candidate_id,
                    "edge_set_hash": edge_set_hash,
                    "edge": list(edge),
                    "origin": origins.get(
                        fingerprint, "BASE" if fingerprint in base else "STAGE6D8"
                    ),
                    "protected_by_witness": fingerprint in protected,
                    "checkpoint_binding": dict(checkpoint_binding or {}),
                    "option": serialize_joint_option(option),
                }
            )
    _write_jsonl(path, rows, append=append)
    return len(rows)


def load_guided_pool_checkpoint(
    path: str | Path,
    *,
    candidate_id: Any | None = None,
    expected_checkpoint_binding: Mapping[str, Any] | None = None,
) -> dict[Edge, list[JointRouteMacroOption]]:
    result: dict[Edge, list[JointRouteMacroOption]] = defaultdict(list)
    for row in _read_jsonl(path):
        if candidate_id is not None and str(row.get("candidate_id")) != str(candidate_id):
            continue
        if expected_checkpoint_binding is not None:
            actual_binding = row.get("checkpoint_binding", {})
            if any(
                actual_binding.get(key) != value
                for key, value in expected_checkpoint_binding.items()
            ):
                raise ValueError("GUIDED_CHECKPOINT_BINDING_MISMATCH")
        option = deserialize_joint_option(row["option"])
        expected = str(row["option"].get("canonical_option_fingerprint", ""))
        actual = canonical_option_fingerprint(option)
        if expected and expected != actual:
            raise ValueError("GUIDED_CHECKPOINT_FINGERPRINT_MISMATCH")
        result[normalize_edge(option.edge)].append(option)
    return dict(result)


def exact_edge_pair_compatibility(
    left_edge: Edge,
    right_edge: Edge,
    options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
) -> dict[str, Any]:
    left, right = normalize_edge(left_edge), normalize_edge(right_edge)
    left_options = list(options_by_edge.get(left, []))
    right_options = list(options_by_edge.get(right, []))
    total = len(left_options) * len(right_options)
    conflicts = 0
    type_counts: Counter[str] = Counter()
    zone_counts: Counter[tuple[str, str]] = Counter()
    vertex_counts: Counter[Coordinate] = Counter()
    edge_counts: Counter[GridEdge] = Counter()
    port_counts: Counter[str] = Counter()
    compatible_witnesses: list[dict[str, str]] = []
    for left_option in left_options:
        for right_option in right_options:
            details = joint_option_conflict_details(left_option, right_option)
            if not details["conflicts"]:
                if len(compatible_witnesses) < 10:
                    compatible_witnesses.append(
                        {
                            "left_option_fingerprint": canonical_option_fingerprint(left_option),
                            "right_option_fingerprint": canonical_option_fingerprint(right_option),
                        }
                    )
                continue
            conflicts += 1
            type_counts.update(details["conflict_types"])
            zone_counts.update(tuple(item) for item in details["zone_pairs"])
            vertex_counts.update(tuple(item) for item in details["shared_vertices"])
            edge_counts.update(
                _grid_edge(item) for item in details["shared_grid_edges"]
            )
            port_counts.update(str(item) for item in details["shared_ports"])
    compatible = total - conflicts
    return {
        "edges": [list(left), list(right)],
        "total_option_pairs": total,
        "compatible_option_pairs": compatible,
        "conflicting_option_pairs": conflicts,
        "conflict_ratio": conflicts / total if total else 0.0,
        "zero_compatible": compatible == 0,
        "empty_option_pool": total == 0,
        "conflict_type_counts": dict(type_counts),
        "blocking_zone_pair_counts": {
            " x ".join(pair): count for pair, count in sorted(zone_counts.items())
        },
        "blocking_vertex_counts": [
            {"vertex": list(vertex), "count": count}
            for vertex, count in vertex_counts.most_common(100)
        ],
        "blocking_grid_edge_counts": [
            {"grid_edge": [list(item[0]), list(item[1])], "count": count}
            for item, count in edge_counts.most_common(100)
        ],
        "blocking_port_counts": [
            {"port_id": port, "count": count}
            for port, count in port_counts.most_common(100)
        ],
        "compatible_option_witnesses": compatible_witnesses,
    }


def scan_all_edge_pairs(
    layer_edges: Sequence[Edge],
    options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
) -> list[dict[str, Any]]:
    edges = sorted({normalize_edge(edge) for edge in layer_edges})
    return [
        exact_edge_pair_compatibility(left, right, options_by_edge)
        for left, right in combinations(edges, 2)
    ]


def confirm_pair_with_cp_sat(
    pair_row: Mapping[str, Any],
    options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
    config: ConflictCoreConfig | None = None,
) -> dict[str, Any]:
    edges = [normalize_edge(edge) for edge in pair_row.get("edges", [])]
    if len(edges) != 2:
        raise ValueError("PAIR_CONFIRMATION_REQUIRES_TWO_EDGES")
    status = check_joint_subset_feasibility(edges, options_by_edge, config)
    direct_zero = bool(pair_row.get("zero_compatible", False))
    helper_solver_mismatch = bool(
        (direct_zero and status in {"OPTIMAL", "FEASIBLE"})
        or (not direct_zero and int(pair_row.get("compatible_option_pairs", 0)) > 0 and status == "INFEASIBLE")
    )
    core: dict[str, Any] = {}
    if direct_zero and status == "INFEASIBLE":
        core = diagnose_joint_unsat_core(edges, options_by_edge, config)
    shrunk = {normalize_edge(edge) for edge in core.get("shrunk_unsat_core_edges", [])}
    exact_core = bool(
        status == "INFEASIBLE"
        and core.get("status") == "INFEASIBLE"
        and not core.get("diagnosis_timed_out", False)
        and shrunk == set(edges)
    )
    return {
        **dict(pair_row),
        "cp_sat_status": status,
        "cp_sat_infeasible_confirmed": status == "INFEASIBLE",
        "assumption_core_status": core.get("status", "NOT_RUN"),
        "raw_assumption_core_edges": core.get("raw_unsat_core_edges", []),
        "shrunk_assumption_core_edges": core.get("shrunk_unsat_core_edges", []),
        "exact_two_edge_core_confirmed": exact_core,
        "helper_solver_mismatch": helper_solver_mismatch,
        "confirmation_complete": bool(
            not helper_solver_mismatch
            and (not direct_zero or exact_core)
        ),
    }


def derive_disjoint_k4_groups(
    layer_edges: Sequence[Edge],
    coords: Sequence[Coordinate],
) -> list[tuple[int, int, int, int]]:
    edge_set = {normalize_edge(edge) for edge in layer_edges}
    nodes = sorted({node for edge in edge_set for node in edge})
    cliques = [
        tuple(group)
        for group in combinations(nodes, 4)
        if all(normalize_edge(pair) in edge_set for pair in combinations(group, 2))
    ]
    covers: list[tuple[tuple[int, int, int, int], ...]] = []

    def search(remaining: set[int], chosen: list[tuple[int, int, int, int]]) -> None:
        if not remaining:
            covers.append(tuple(sorted(chosen)))
            return
        first = min(remaining)
        for clique in cliques:
            if first in clique and set(clique) <= remaining:
                search(remaining - set(clique), [*chosen, clique])

    search(set(nodes), [])
    if not covers:
        return []

    def score(cover: Sequence[Sequence[int]]) -> tuple[int, Any]:
        area = sum(_bbox_area([coords[node] for node in group]) for group in cover)
        return area, tuple(tuple(group) for group in cover)

    return list(min(set(covers), key=score))


def derive_geometric_diagonal_pairs(
    layer_edges: Sequence[Edge],
    coords: Sequence[Coordinate],
    *,
    groups: Sequence[Sequence[int]] | None = None,
) -> list[tuple[Edge, Edge]]:
    edge_set = {normalize_edge(edge) for edge in layer_edges}
    k4_groups = list(groups or derive_disjoint_k4_groups(layer_edges, coords))
    result: list[tuple[Edge, Edge]] = []
    for group in k4_groups:
        internal = [
            normalize_edge(pair)
            for pair in combinations(sorted(int(node) for node in group), 2)
            if normalize_edge(pair) in edge_set
        ]
        crossing = []
        for left, right in combinations(internal, 2):
            if set(left) & set(right):
                continue
            if _segments_properly_cross(
                coords[left[0]], coords[left[1]], coords[right[0]], coords[right[1]]
            ):
                crossing.append(tuple(sorted((left, right))))
        result.extend(crossing)
    return sorted(set(result))


def analyze_diagonal_hypothesis(
    diagonal_pairs: Sequence[tuple[Edge, Edge]],
    base_pair_rows: Sequence[Mapping[str, Any]],
    guided_pair_rows: Sequence[Mapping[str, Any]],
    guided_witnesses: Sequence[Mapping[str, Any]],
    guided_minimal_core_edges: Sequence[Edge] = (),
) -> list[dict[str, Any]]:
    base = {_pair_signature(row["edges"]): row for row in base_pair_rows}
    guided = {_pair_signature(row["edges"]): row for row in guided_pair_rows}
    core = {normalize_edge(edge) for edge in guided_minimal_core_edges}
    rows = []
    for left, right in diagonal_pairs:
        signature = tuple(sorted((normalize_edge(left), normalize_edge(right))))
        base_row, guided_row = base.get(signature, {}), guided.get(signature, {})
        both = exactly_one = neither = 0
        for witness in guided_witnesses:
            assigned = {normalize_edge(edge) for edge in witness.get("assigned_edges", [])}
            count = int(left in assigned) + int(right in assigned)
            if count == 2:
                both += 1
            elif count == 1:
                exactly_one += 1
            else:
                neither += 1
        base_compatible = int(base_row.get("compatible_option_pairs", 0) or 0)
        guided_compatible = int(guided_row.get("compatible_option_pairs", 0) or 0)
        rows.append(
            {
                "diagonal_edge_pair": [list(left), list(right)],
                "base_compatible_option_pairs": base_compatible,
                "guided_compatible_option_pairs": guided_compatible,
                "appears_in_guided_minimal_core": left in core and right in core,
                "both_edges_assigned_witness_count": both,
                "exactly_one_edge_omitted_witness_count": exactly_one,
                "both_edges_omitted_witness_count": neither,
                "resolved_by_stage6d8": base_compatible == 0 and guided_compatible > 0,
                "residual_after_stage6d8": bool(guided_row.get("zero_compatible", False)),
            }
        )
    return rows


def enumerate_guided_witnesses(
    layer_edges: Sequence[Edge],
    options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
    config: PairCoreClosureConfig,
) -> dict[str, Any]:
    core_config = ConflictCoreConfig(
        time_limit_seconds=config.time_limit_seconds,
        num_workers=config.num_workers,
        max_witnesses=config.max_edge_set_witnesses,
        random_seed=config.random_seed,
    )
    maximum = enumerate_max_assignable_witnesses(
        layer_edges,
        options_by_edge,
        core_config,
        max_witnesses=config.max_edge_set_witnesses,
    )
    option_witnesses: list[dict[str, Any]] = []
    for edge_set_index, witness in enumerate(maximum.get("witnesses", [])):
        assigned = [normalize_edge(edge) for edge in witness.get("assigned_edges", [])]
        variants = _enumerate_option_selections(
            assigned,
            options_by_edge,
            config,
            max_count=config.max_option_witnesses_per_edge_set,
        )
        if not variants:
            original = materialize_witness_selection(witness, options_by_edge)
            if len(original) == len(assigned):
                variants = [original]
        for variant_index, selection in enumerate(variants):
            option_witnesses.append(
                _option_witness_record(
                    layer_edges,
                    selection,
                    witness_id=f"edge_set_{edge_set_index}_option_{variant_index}",
                )
            )
    return {**maximum, "witnesses": option_witnesses}


def generate_witness_conditioned_pair_bundles(
    pair: tuple[Edge, Edge],
    witnesses: Sequence[Mapping[str, Any]],
    guided_options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
    config: PairCoreClosureConfig,
    *,
    option_provider: OptionProvider | None = None,
) -> dict[str, Any]:
    left, right = normalize_edge(pair[0]), normalize_edge(pair[1])
    provider = option_provider or (
        lambda edge, _avoid, _context: guided_options_by_edge.get(edge, [])
    )
    bundles: list[dict[str, Any]] = []
    generated: dict[Edge, dict[str, JointRouteMacroOption]] = {
        left: {},
        right: {},
    }
    anchors = []
    for witness in witnesses:
        assigned = {normalize_edge(edge) for edge in witness.get("assigned_edges", [])}
        if (left in assigned) ^ (right in assigned):
            anchors.append(witness)
    anchors = anchors[: config.max_anchor_witnesses_per_pair]
    for anchor in anchors:
        selection = materialize_witness_selection(anchor, guided_options_by_edge)
        if not selection:
            continue
        background = {
            edge: option
            for edge, option in selection.items()
            if edge not in {left, right}
        }
        selected_partner_edge = right if right in selection else left
        omitted_edge = left if selected_partner_edge == right else right
        partner = selection[selected_partner_edge]
        direct_context = {
            "mode": "DIRECT_REPAIR",
            "pair": [list(left), list(right)],
            "anchor_witness_id": anchor.get("witness_id"),
            "omitted_edge": list(omitted_edge),
        }
        direct_options = _unique_options(
            provider(omitted_edge, [*background.values(), partner], direct_context)
        )
        for option in direct_options:
            if not _compatible_with_selection(option, {**background, selected_partner_edge: partner}):
                continue
            _append_bundle(
                bundles,
                generated,
                left,
                right,
                option if omitted_edge == left else partner,
                partner if omitted_edge == left else option,
                background,
                anchor,
                "DIRECT_REPAIR",
                config.max_pair_bundles_per_pair,
            )
            if len(bundles) >= config.max_pair_bundles_per_pair:
                break
        if len(bundles) >= config.max_pair_bundles_per_pair:
            break
        for first_edge, second_edge, direction in (
            (left, right, "A_TO_B"),
            (right, left, "B_TO_A"),
        ):
            first_context = {
                "mode": "PAIR_BUNDLE_FIRST",
                "direction": direction,
                "pair": [list(left), list(right)],
                "anchor_witness_id": anchor.get("witness_id"),
            }
            first_options = [
                option
                for option in _unique_options(
                    provider(first_edge, list(background.values()), first_context)
                )
                if _compatible_with_selection(option, background)
            ][: config.max_first_options_per_direction]
            for first_option in first_options:
                second_context = {
                    "mode": "PAIR_BUNDLE_SECOND",
                    "direction": direction,
                    "pair": [list(left), list(right)],
                    "anchor_witness_id": anchor.get("witness_id"),
                    "fixed_first_option_fingerprint": canonical_option_fingerprint(first_option),
                }
                second_options = _unique_options(
                    provider(
                        second_edge,
                        [*background.values(), first_option],
                        second_context,
                    )
                )
                for second_option in second_options:
                    if not _compatible_with_selection(second_option, background):
                        continue
                    if joint_option_conflict_details(first_option, second_option)["conflicts"]:
                        continue
                    left_option = first_option if first_edge == left else second_option
                    right_option = second_option if second_edge == right else first_option
                    _append_bundle(
                        bundles,
                        generated,
                        left,
                        right,
                        left_option,
                        right_option,
                        background,
                        anchor,
                        direction,
                        config.max_pair_bundles_per_pair,
                    )
                    if len(bundles) >= config.max_pair_bundles_per_pair:
                        break
                if len(bundles) >= config.max_pair_bundles_per_pair:
                    break
            if len(bundles) >= config.max_pair_bundles_per_pair:
                break
        if len(bundles) >= config.max_pair_bundles_per_pair:
            break
    return {
        "pair": [list(left), list(right)],
        "anchor_witness_count": len(anchors),
        "pair_bundle_count": len(bundles),
        "bundles": bundles,
        "generated_options_by_edge": {
            edge: list(items.values()) for edge, items in generated.items()
        },
    }


def curate_shared_guided_cap(
    layer_edges: Sequence[Edge],
    base_options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
    stage6d8_options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
    stage6d9_options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
    *,
    max_guided_options_per_edge: int,
    protected_fingerprints: Iterable[str] = (),
    stage6d9_priority: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    if not 0 <= int(max_guided_options_per_edge) <= MAX_SHARED_GUIDED_ADDITIONS_PER_EDGE:
        raise ValueError(
            f"SHARED_GUIDED_CAP_MUST_BE_0_TO_{MAX_SHARED_GUIDED_ADDITIONS_PER_EDGE}"
        )
    protected = set(protected_fingerprints)
    priority = dict(stage6d9_priority or {})
    curated: dict[Edge, list[JointRouteMacroOption]] = {}
    rows: list[dict[str, Any]] = []
    origins: dict[str, str] = {}
    for edge in sorted({normalize_edge(item) for item in layer_edges}):
        base = _unique_options(base_options_by_edge.get(edge, []))
        base_fingerprints = {canonical_option_fingerprint(item) for item in base}
        additions: dict[str, tuple[JointRouteMacroOption, set[str]]] = {}
        for origin, pool in (
            ("STAGE6D8", stage6d8_options_by_edge.get(edge, [])),
            ("STAGE6D9", stage6d9_options_by_edge.get(edge, [])),
        ):
            for option in pool:
                fingerprint = canonical_option_fingerprint(option)
                if fingerprint in base_fingerprints:
                    continue
                if fingerprint not in additions:
                    additions[fingerprint] = (option, set())
                additions[fingerprint][1].add(origin)
        protected_here = [
            (fingerprint, item)
            for fingerprint, item in additions.items()
            if fingerprint in protected
        ]
        if len(protected_here) > max_guided_options_per_edge:
            raise ValueError("PROTECTED_OPTIONS_EXCEED_SHARED_GUIDED_CAP")

        def rank(item: tuple[str, tuple[JointRouteMacroOption, set[str]]]) -> tuple[Any, ...]:
            fingerprint, (option, option_origins) = item
            return (
                0 if fingerprint in protected else 1,
                -int(priority.get(fingerprint, 0)),
                0 if "STAGE6D9" in option_origins else 1,
                _joint_cost(option),
                fingerprint,
            )

        selected = sorted(additions.items(), key=rank)[: max(0, max_guided_options_per_edge)]
        selected_fingerprints = {fingerprint for fingerprint, _item in selected}
        if not {fingerprint for fingerprint, _item in protected_here} <= selected_fingerprints:
            raise ValueError("PROTECTED_WITNESS_OPTION_DROPPED")
        selected_options = [item[0] for _fingerprint, item in selected]
        curated[edge] = _ensure_unique_option_ids(edge, [*base, *selected_options])
        for fingerprint, (_option, option_origins) in selected:
            origins[fingerprint] = "+".join(sorted(option_origins))
        novel_before = len(additions)
        retained = len(selected)
        dropped = novel_before - retained
        if novel_before != retained + dropped:
            raise AssertionError("GUIDED_OPTION_CAP_ACCOUNTING_MISMATCH")
        rows.append(
            {
                "edge": list(edge),
                "immutable_base_option_count": len(base),
                "novel_before_cap": novel_before,
                "protected_before_cap": len(protected_here),
                "retained_after_cap": retained,
                "dropped_by_cap": dropped,
                "shared_guided_cap": int(max_guided_options_per_edge),
                "retained_stage6d8_count": sum(
                    "STAGE6D8" in origins_set for _fp, (_opt, origins_set) in selected
                ),
                "retained_stage6d9_count": sum(
                    "STAGE6D9" in origins_set for _fp, (_opt, origins_set) in selected
                ),
            }
        )
    return {
        "curated_options_by_edge": curated,
        "option_retention": rows,
        "option_origins": origins,
    }


def materialize_witness_selection(
    witness: Mapping[str, Any],
    options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
) -> dict[Edge, JointRouteMacroOption]:
    by_fingerprint = witness.get("selected_option_fingerprints", {})
    by_id = witness.get("selected_joint_option_ids", {})
    result: dict[Edge, JointRouteMacroOption] = {}
    for raw_edge in witness.get("assigned_edges", []):
        edge = normalize_edge(raw_edge)
        fingerprint = str(by_fingerprint.get(edge_key(edge), ""))
        option_id = str(by_id.get(edge_key(edge), ""))
        match = next(
            (
                option
                for option in options_by_edge.get(edge, [])
                if (fingerprint and canonical_option_fingerprint(option) == fingerprint)
                or (not fingerprint and option_id and option.joint_option_id == option_id)
            ),
            None,
        )
        if match is None:
            return {}
        result[edge] = match
    return result


def replay_witness(
    witness: Mapping[str, Any],
    options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
) -> dict[str, Any]:
    selection = materialize_witness_selection(witness, options_by_edge)
    expected = int(witness.get("selected_edge_count", len(witness.get("assigned_edges", []))) or 0)
    conflicts = []
    for (left_edge, left), (right_edge, right) in combinations(selection.items(), 2):
        details = joint_option_conflict_details(left, right)
        if details["conflicts"]:
            conflicts.append(
                {"edges": [list(left_edge), list(right_edge)], **details}
            )
    return {
        "expected_selected_edge_count": expected,
        "materialized_selected_edge_count": len(selection),
        "missing_selected_option_count": expected - len(selection),
        "conflict_count": len(conflicts),
        "conflicts": conflicts,
        "replay_ok": len(selection) == expected and not conflicts,
    }


def solve_result_fields(result: Mapping[str, Any], *, edge_count: int) -> dict[str, Any]:
    status = str(result.get("status", result.get("initial_max_status", "UNKNOWN")))
    objective = float(
        result.get("objective_value", result.get("maximum_assignable_edge_count", 0)) or 0
    )
    raw_bound = result.get("best_objective_bound")
    bound = float(raw_bound) if raw_bound is not None else None
    selected = int(result.get("maximum_assignable_edge_count", objective) or 0)
    proven = bool(
        result.get("maximum_proven", False)
        or selected >= edge_count
        or (
            bound is not None
            and status in {"OPTIMAL", "FEASIBLE"}
            and bound <= objective
        )
    )
    return {
        "guided_solve_status": status,
        "guided_objective_value": objective,
        "guided_best_objective_bound": bound,
        "guided_max_assignable_edge_count": selected,
        "guided_maximum_proven": proven,
        "guided_timeout": status == "UNKNOWN" or (status == "FEASIBLE" and not proven),
        "guided_infeasible": status == "INFEASIBLE",
    }


def classify_pair_closure_conclusion(
    *,
    diagonal_hypothesis_rejected: bool,
    novel_pair_bundle_count: int,
    before_max: int,
    after_max: int,
    joint_30: bool,
    detailed_status: str | None,
    strict_legal: bool,
) -> tuple[str, str]:
    if strict_legal:
        return "JPAIR7: NEW_STRICT_LEGAL_LAYER_FOUND", "Add the strict-verified layer to the legal pool."
    if joint_30 and detailed_status in {"OPTIMAL", "FEASIBLE"}:
        return "JPAIR6: DETAILED_FEASIBLE_STRICT_VERIFIER_REJECTED", "Inspect the saved strict verifier report; do not accept the layer."
    if joint_30:
        return "JPAIR5: JOINT_30_FEASIBLE_DETAILED_INFEASIBLE", "Diagnose only the gated detailed realization conflict."
    if diagonal_hypothesis_rejected:
        return "JPAIR1: DIAGONAL_PAIR_HYPOTHESIS_REJECTED", "Preserve and target the non-diagonal residual pair cores."
    if novel_pair_bundle_count <= 0:
        return "JPAIR2: NO_NOVEL_JOINTLY_COMPATIBLE_PAIR_BUNDLES", "Stop independent option growth and inspect the exact pair witnesses."
    if after_max > before_max:
        return "JPAIR4: RESIDUAL_PAIR_CORES_PARTIALLY_RELIEVED", "Continue only with the remaining exact pair cores."
    return "JPAIR3: PAIR_BUNDLES_NO_GLOBAL_ASSIGNMENT_GAIN", "Do not expand the palette globally; inspect bundle/background incompatibility."


def file_identity(path: str | Path) -> dict[str, Any]:
    item = Path(path)
    is_file = item.is_file()
    return {
        "path": str(item),
        "exists": item.exists(),
        "is_file": is_file,
        "size_bytes": item.stat().st_size if is_file else 0,
        "sha256": sha256_file(item) if is_file else "",
    }


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_fingerprint(paths: Sequence[str | Path]) -> dict[str, Any]:
    identities = [file_identity(path) for path in paths]
    return {"files": identities, "sha256": _sha256_json(identities)}


def _enumerate_option_selections(
    assigned_edges: Sequence[Edge],
    options_by_edge: Mapping[Edge, Sequence[JointRouteMacroOption]],
    config: PairCoreClosureConfig,
    *,
    max_count: int,
) -> list[dict[Edge, JointRouteMacroOption]]:
    edges = [normalize_edge(edge) for edge in assigned_edges]
    no_goods: list[set[tuple[Edge, int]]] = []
    selections: list[dict[Edge, JointRouteMacroOption]] = []
    for _ in range(max(0, int(max_count))):
        model = cp_model.CpModel()
        variables: dict[tuple[Edge, int], Any] = {}
        usage: dict[tuple[str, Any], list[Any]] = defaultdict(list)
        for edge in edges:
            edge_vars = []
            for index, option in enumerate(options_by_edge.get(edge, [])):
                variable = model.NewBoolVar(f"w_{edge[0]}_{edge[1]}_{index}")
                variables[(edge, index)] = variable
                edge_vars.append(variable)
                for resource in joint_option_resource_keys(option):
                    usage[resource].append(variable)
            if edge_vars:
                model.Add(sum(edge_vars) == 1)
            else:
                model.AddBoolOr([])
        for resource_vars in usage.values():
            if len(resource_vars) > 1:
                model.Add(sum(resource_vars) <= 1)
        for no_good in no_goods:
            literals = [variables[key] for key in no_good if key in variables]
            if literals:
                model.Add(sum(literals) <= len(literals) - 1)
        model.Minimize(
            sum(
                variable * _joint_cost(options_by_edge[edge][index])
                for (edge, index), variable in variables.items()
            )
        )
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = float(config.time_limit_seconds)
        solver.parameters.num_search_workers = int(config.num_workers)
        solver.parameters.random_seed = int(config.random_seed)
        status = solver.Solve(model)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            break
        selected_keys = {
            key for key, variable in variables.items() if solver.BooleanValue(variable)
        }
        selection = {
            edge: options_by_edge[edge][index] for edge, index in selected_keys
        }
        selections.append(selection)
        no_goods.append(selected_keys)
    return selections


def _option_witness_record(
    layer_edges: Sequence[Edge],
    selection: Mapping[Edge, JointRouteMacroOption],
    *,
    witness_id: str,
) -> dict[str, Any]:
    all_edges = sorted({normalize_edge(edge) for edge in layer_edges})
    assigned = sorted(selection)
    return {
        "witness_id": witness_id,
        "selected_edge_count": len(assigned),
        "assigned_edges": [list(edge) for edge in assigned],
        "unassigned_edges": [list(edge) for edge in all_edges if edge not in selection],
        "selected_joint_option_ids": {
            edge_key(edge): selection[edge].joint_option_id for edge in assigned
        },
        "selected_option_fingerprints": {
            edge_key(edge): canonical_option_fingerprint(selection[edge]) for edge in assigned
        },
        "selected_skeleton_ids": {
            edge_key(edge): selection[edge].skeleton_id for edge in assigned
        },
        "selected_connector_ids": {
            edge_key(edge): selection[edge].connector_option_id for edge in assigned
        },
        "objective_score": sum(_joint_cost(option) for option in selection.values()),
    }


def _append_bundle(
    bundles: list[dict[str, Any]],
    generated: dict[Edge, dict[str, JointRouteMacroOption]],
    left_edge: Edge,
    right_edge: Edge,
    left_option: JointRouteMacroOption,
    right_option: JointRouteMacroOption,
    background: Mapping[Edge, JointRouteMacroOption],
    anchor: Mapping[str, Any],
    mode: str,
    limit: int,
) -> None:
    if len(bundles) >= limit:
        return
    if not _compatible_with_selection(left_option, background):
        return
    if not _compatible_with_selection(right_option, background):
        return
    if joint_option_conflict_details(left_option, right_option)["conflicts"]:
        return
    left_fp = canonical_option_fingerprint(left_option)
    right_fp = canonical_option_fingerprint(right_option)
    signature = (left_fp, right_fp, str(anchor.get("witness_id")), mode)
    if any(tuple(row.get("bundle_signature", [])) == signature for row in bundles):
        return
    generated[left_edge][left_fp] = left_option
    generated[right_edge][right_fp] = right_option
    bundles.append(
        {
            "bundle_id": f"bundle_{len(bundles)}",
            "bundle_signature": list(signature),
            "pair": [list(left_edge), list(right_edge)],
            "generation_mode": mode,
            "anchor_witness_id": anchor.get("witness_id"),
            "anchor_selected_edge_count": int(anchor.get("selected_edge_count", 0) or 0),
            "background_selected_edge_count": len(background),
            "left_option_fingerprint": left_fp,
            "right_option_fingerprint": right_fp,
            "left_joint_option_id": left_option.joint_option_id,
            "right_joint_option_id": right_option.joint_option_id,
            "pair_compatible": True,
            "background_compatible": True,
            "forms_28_edge_witness": len(background) + 2 >= 28,
        }
    )


def _compatible_with_selection(
    option: JointRouteMacroOption,
    selection: Mapping[Edge, JointRouteMacroOption],
) -> bool:
    return all(
        selected.edge == option.edge
        or not joint_option_conflict_details(option, selected)["conflicts"]
        for selected in selection.values()
    )


def _unique_options(options: Sequence[JointRouteMacroOption]) -> list[JointRouteMacroOption]:
    result: dict[str, JointRouteMacroOption] = {}
    for option in options:
        result.setdefault(canonical_option_fingerprint(option), option)
    return sorted(result.values(), key=lambda item: (_joint_cost(item), canonical_option_fingerprint(item)))


def _ensure_unique_option_ids(
    edge: Edge,
    options: Sequence[JointRouteMacroOption],
) -> list[JointRouteMacroOption]:
    seen: set[str] = set()
    result = []
    for option in options:
        option_id = option.joint_option_id
        if option_id in seen:
            option = replace(
                option,
                joint_option_id=(
                    f"{option_id}_{canonical_option_fingerprint(option)[:12]}"
                ),
            )
        if option.joint_option_id in seen:
            raise ValueError(f"DUPLICATE_JOINT_OPTION_ID:{edge_key(edge)}")
        seen.add(option.joint_option_id)
        result.append(option)
    return result


def _serialize_route_option(route: Any) -> dict[str, Any] | None:
    if route is None:
        return None
    if not is_dataclass(route):
        return {"class": type(route).__name__, "fields": _json_safe(vars(route))}
    return {
        "class": type(route).__name__,
        "fields": {
            item.name: _json_safe(getattr(route, item.name)) for item in fields(route)
        },
    }


def _deserialize_route_option(payload: Any) -> Any:
    if not isinstance(payload, Mapping) or payload.get("class") != "RouteOption":
        return None
    from .route_generation import RouteOption
    from .terminal import Port

    values = dict(payload.get("fields", {}))
    for name in ("start_port", "end_port"):
        if isinstance(values.get(name), Mapping):
            port = dict(values[name])
            for key in ("coord", "stub_start", "stub_end", "position"):
                if key in port:
                    port[key] = _point(port[key])
            values[name] = Port(**port)
    values["edge"] = normalize_edge(values["edge"])
    for name in ("polyline", "resource_polyline"):
        values[name] = tuple(_point(item) for item in values.get(name, []))
    values["used_ports"] = tuple(str(item) for item in values.get("used_ports", []))
    point_sets = {
        "grid_vertices",
        "terminal_stub_vertices",
        "terminal_adjacent_vertices",
        "body_vertices_inside_envelope",
        "body_vertices_outside_envelope",
        "body_vertices",
        "body_hotspot_vertices_touched",
    }
    grid_edge_sets = {
        "grid_edges",
        "terminal_stub_edges",
        "terminal_adjacent_edges",
        "body_grid_edges",
        "body_edges_outside_envelope",
    }
    for name in point_sets:
        if name in values:
            values[name] = set(_points(values[name]))
    for name in grid_edge_sets:
        if name in values:
            values[name] = set(_grid_edges(values[name]))
    for name in ("body_entry_vertex", "body_exit_vertex"):
        if values.get(name) is not None:
            values[name] = _point(values[name])
    allowed = {item.name for item in fields(RouteOption)}
    return RouteOption(**{key: value for key, value in values.items() if key in allowed})


def _pair_signature(edges: Sequence[Sequence[int]]) -> tuple[Edge, Edge]:
    left, right = (normalize_edge(edge) for edge in edges)
    return tuple(sorted((left, right)))


def _segments_properly_cross(
    a: Coordinate,
    b: Coordinate,
    c: Coordinate,
    d: Coordinate,
) -> bool:
    def orient(p: Coordinate, q: Coordinate, r: Coordinate) -> int:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    return orient(a, b, c) * orient(a, b, d) < 0 and orient(c, d, a) * orient(c, d, b) < 0


def _bbox_area(points: Sequence[Coordinate]) -> int:
    xs, ys = [point[0] for point in points], [point[1] for point in points]
    return (max(xs) - min(xs)) * (max(ys) - min(ys))


def _route_polyline(route: Any) -> list[list[int]]:
    points = getattr(route, "resource_polyline", ()) or getattr(route, "polyline", ())
    return [list(_point(point)) for point in points]


def _resource_sort_key(resource: tuple[str, Any]) -> tuple[str, str]:
    return resource[0], repr(resource[1])


def _resource_json(resource: tuple[str, Any]) -> list[Any]:
    kind, value = resource
    if kind == "VERTEX":
        return [kind, list(value)]
    if kind == "GRID_EDGE":
        return [kind, [list(value[0]), list(value[1])]]
    return [kind, str(value)]


def _point(point: Sequence[int]) -> Coordinate:
    return int(point[0]), int(point[1])


def _points(points: Iterable[Sequence[int]]) -> set[Coordinate]:
    return {_point(point) for point in points}


def _grid_edge(edge: Sequence[Sequence[int]]) -> GridEdge:
    left, right = _point(edge[0]), _point(edge[1])
    return (left, right) if left <= right else (right, left)


def _grid_edges(edges: Iterable[Sequence[Sequence[int]]]) -> set[GridEdge]:
    return {_grid_edge(edge) for edge in edges}


def _points_json(points: Iterable[Coordinate]) -> list[list[int]]:
    return [list(point) for point in sorted(points)]


def _grid_edges_json(edges: Iterable[GridEdge]) -> list[list[list[int]]]:
    return [[list(edge[0]), list(edge[1])] for edge in sorted(edges)]


def _json_safe(value: Any) -> Any:
    if is_dataclass(value):
        return _json_safe(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (set, frozenset)):
        return [_json_safe(item) for item in sorted(value)]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _sha256_json(value: Any) -> str:
    encoded = json.dumps(_json_safe(value), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    item = Path(path)
    if not item.exists():
        return []
    return [json.loads(line) for line in item.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(
    path: str | Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    append: bool = False,
) -> None:
    item = Path(path)
    item.parent.mkdir(parents=True, exist_ok=True)
    with item.open("a" if append else "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(_json_safe(row), sort_keys=True) + "\n")
