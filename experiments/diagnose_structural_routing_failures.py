from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import route_planar_structural_candidates as structural_routing  # noqa: E402
from k16_router.cpsat_router import analyze_port_feasibility, _resource_relaxation_status  # noqa: E402
from k16_router.problem import GRID_COORDS, K16_EDGE_LIST  # noqa: E402
from k16_router.route_generation import CandidateRouteConfig, RouteOption, generate_route_options_for_layer  # noqa: E402
from k16_router.row_k4_diagnostics import (  # noqa: E402
    solve_max_routable_subset,
    solve_relaxed_selected_solution,
    solve_vertex_relaxation_models,
    strict_violations_from_relaxed_solution,
)
from k16_router.terminal import build_terminal_boxes  # noqa: E402

Edge = tuple[int, int]

DEFAULT_ROUTING_TRIALS = ROOT / "outputs" / "legal_layer_pool" / "structural_routing" / "routing_trials.jsonl"
DEFAULT_FAILED_LAYERS = ROOT / "outputs" / "legal_layer_pool" / "structural_routing" / "failed_layers.jsonl"
DEFAULT_PLANAR_CANDIDATES = ROOT / "outputs" / "legal_layer_pool" / "structural_coverage" / "planar_structural_candidates.jsonl"
DEFAULT_LEGAL_LAYER_FILES = [
    ROOT / "outputs" / "legal_layer_pool" / "profile_saturation" / "legal_layers.jsonl",
    ROOT / "outputs" / "overnight" / "gated_c64_smoke" / "legal_layers.jsonl",
    ROOT / "outputs" / "overnight" / "gated_degree_preserving_smoke_20260706_140119" / "legal_layers.jsonl",
    ROOT / "outputs" / "overnight" / "gated_degree_preserving_smoke_20260706_140119" / "gate3_long_pool" / "legal_layers.jsonl",
]


def run_failure_diagnostics(
    *,
    routing_trials_file: str | Path = DEFAULT_ROUTING_TRIALS,
    failed_layers_file: str | Path = DEFAULT_FAILED_LAYERS,
    legal_layer_files: Sequence[str | Path] | None = None,
    planar_candidates_file: str | Path = DEFAULT_PLANAR_CANDIDATES,
    output_dir: str | Path = ROOT / "outputs" / "legal_layer_pool" / "structural_routing_diagnostics",
    max_diagnosed_candidates: int = 20,
    config_name: str = "quick",
    quick: bool = False,
    seed: int = 0,
    time_limit_per_layer: float | None = None,
    max_routes_per_edge: int | None = None,
    grid_margin: int | None = None,
) -> dict[str, Any]:
    output_path = Path(output_dir)
    relaxed_dir = output_path / "relaxed_solutions"
    violations_dir = output_path / "strict_violations"
    output_path.mkdir(parents=True, exist_ok=True)
    relaxed_dir.mkdir(parents=True, exist_ok=True)
    violations_dir.mkdir(parents=True, exist_ok=True)
    candidate_diagnostics_path = output_path / "candidate_diagnostics.jsonl"
    candidate_diagnostics_path.write_text("", encoding="utf-8")

    failed_candidates = enrich_failed_candidates(
        read_failed_candidates(failed_layers_file) or read_failed_candidates(routing_trials_file),
        structural_routing.read_jsonl(planar_candidates_file),
    )
    legal_pool = structural_routing.load_legal_pool(DEFAULT_LEGAL_LAYER_FILES if legal_layer_files is None else legal_layer_files)
    gap = coverage_gap_audit(legal_pool, failed_candidates)
    (output_path / "coverage_gap_summary.json").write_text(json.dumps(gap, indent=2), encoding="utf-8")

    selected = select_representative_failures(failed_candidates, max_diagnosed=max_diagnosed_candidates)
    config = build_diagnostic_config(
        config_name,
        quick=quick,
        time_limit_per_layer=time_limit_per_layer,
        max_routes_per_edge=max_routes_per_edge,
        grid_margin=grid_margin,
    )
    records: list[dict[str, Any]] = []
    for candidate in selected:
        record = diagnose_candidate(
            candidate,
            config,
            relaxed_dir=relaxed_dir,
            violations_dir=violations_dir,
            quick=quick,
            seed=seed,
        )
        records.append(record)
        with candidate_diagnostics_path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(record, sort_keys=True) + "\n")

    summary = build_summary(records, gap, output_path=output_path)
    (output_path / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def read_failed_candidates(path: str | Path) -> list[dict[str, Any]]:
    return [
        record
        for record in structural_routing.read_jsonl(path)
        if not record.get("verify_is_legal", False)
    ]


def enrich_failed_candidates(
    failed_candidates: Sequence[Mapping[str, Any]],
    planar_candidates: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    by_hash = {
        structural_routing.edge_set_hash(record.get("edge_list", [])): record
        for record in planar_candidates
    }
    enriched: list[dict[str, Any]] = []
    for failed in failed_candidates:
        edge_hash = str(failed.get("edge_set_hash") or structural_routing.edge_set_hash(failed.get("edge_list", [])))
        merged = {**dict(by_hash.get(edge_hash, {})), **dict(failed)}
        merged["edge_set_hash"] = edge_hash
        enriched.append(merged)
    return enriched


def select_representative_failures(
    failed_candidates: Sequence[Mapping[str, Any]],
    *,
    max_diagnosed: int = 20,
) -> list[dict[str, Any]]:
    selected_by_hash: dict[str, dict[str, Any]] = {}

    def add(rule: str, ordered: Sequence[Mapping[str, Any]], limit: int = 5) -> None:
        for candidate in ordered[:limit]:
            edge_hash = str(candidate.get("edge_set_hash") or structural_routing.edge_set_hash(candidate.get("edge_list", [])))
            if edge_hash not in selected_by_hash:
                selected_by_hash[edge_hash] = dict(candidate, diagnostic_selection_rules=[])
            rules = selected_by_hash[edge_hash]["diagnostic_selection_rules"]
            if rule not in rules:
                rules.append(rule)
            if len(selected_by_hash) >= max_diagnosed:
                return

    candidates = [dict(candidate) for candidate in failed_candidates]
    add("top_newly_covered", sorted(candidates, key=lambda item: (-int(item.get("newly_covered_edge_count", 0)), str(item.get("edge_set_hash", "")))))
    add("top_uncovered_edges_hit", sorted(candidates, key=lambda item: (-int(item.get("uncovered_edges_hit_count", 0)), str(item.get("edge_set_hash", "")))))
    add("lowest_estimated_vertex_pressure", sorted(candidates, key=lambda item: (int(item.get("estimated_vertex_pressure", item.get("feature_summary", {}).get("estimated_vertex_pressure", 0))), str(item.get("edge_set_hash", "")))))
    add("lowest_total_manhattan_length", sorted(candidates, key=lambda item: (int(item.get("total_manhattan_length", item.get("feature_summary", {}).get("total_manhattan_length", 0))), str(item.get("edge_set_hash", "")))))
    add("rare_uncovered_edge_hit", sorted(candidates, key=lambda item: (-float(item.get("priority_metrics", {}).get("rare_uncovered_score", 0.0)), str(item.get("edge_set_hash", "")))))
    return list(selected_by_hash.values())[:max_diagnosed]


def coverage_gap_audit(
    legal_records: Sequence[Mapping[str, Any]],
    failed_candidates: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    current_counts = structural_routing.edge_counts(legal_records)
    all_edge_hist = edge_length_histogram(K16_EDGE_LIST)
    covered_edges = [edge_from_key(edge) for edge in current_counts]
    uncovered_edges = [edge for edge in K16_EDGE_LIST if structural_routing.edge_key(edge) not in current_counts]
    attempted_new_edges = [
        edge_from_key(edge_key)
        for candidate in failed_candidates
        for edge_key in candidate.get("newly_covered_edges", [])
    ]
    return {
        "k16_all_edge_length_histogram": edge_length_histogram(covered_edges + uncovered_edges),
        "current_legal_pool_edge_length_histogram": edge_length_histogram(covered_edges),
        "uncovered_edge_length_histogram": edge_length_histogram(uncovered_edges),
        "failed_candidate_new_edge_length_histogram": edge_length_histogram(attempted_new_edges),
        "coverage_gap_by_edge_length": {
            str(length): {
                "total": all_edge_hist.get(str(length), 0),
                "covered": edge_length_histogram(covered_edges).get(str(length), 0),
                "uncovered": edge_length_histogram(uncovered_edges).get(str(length), 0),
                "attempted_new": edge_length_histogram(attempted_new_edges).get(str(length), 0),
            }
            for length in sorted({int(key) for histogram in [all_edge_hist, edge_length_histogram(covered_edges), edge_length_histogram(uncovered_edges), edge_length_histogram(attempted_new_edges)] for key in histogram})
        },
    }


def diagnose_candidate(
    candidate: Mapping[str, Any],
    config: CandidateRouteConfig,
    *,
    relaxed_dir: Path,
    violations_dir: Path,
    quick: bool,
    seed: int = 0,
) -> dict[str, Any]:
    edge_list = [structural_routing.normalize_edge(edge) for edge in candidate.get("edge_list", [])]
    terminal_boxes = build_terminal_boxes(GRID_COORDS, edge_list, config)
    candidate_diagnostics: dict[str, Any] = {}
    route_options = generate_route_options_for_layer(
        edge_list,
        GRID_COORDS,
        terminal_boxes,
        config,
        candidate_diagnostics=candidate_diagnostics,
    )
    limited_options = limit_options_per_edge(route_options, 12 if quick else 25)
    route_candidate_count = {edge_key(edge): len(route_options.get(edge, [])) for edge in edge_list}
    port_feasibility = analyze_port_feasibility(edge_list, route_options, terminal_boxes)
    resource_relaxation = _resource_relaxation_status(edge_list, limited_options, config)
    vertex_relaxation = solve_vertex_relaxation_models(edge_list, limited_options, config, GRID_COORDS)
    max_subset = solve_max_routable_subset(
        edge_list,
        limited_options,
        config,
        time_limit_seconds=min(float(config.time_limit_seconds), 1.0 if quick else 5.0),
    )
    relaxed_solution = {"status": "SKIPPED", "selected_route_count": 0, "reason": "relaxed model not attempted"}
    strict_violations = {"strict_shared_vertex_count": 0, "strict_shared_vertices": []}
    selected_records: list[Mapping[str, Any]] = []
    if vertex_relaxation.get("crossing_only_vertex_rule") in {"OPTIMAL", "FEASIBLE"}:
        relaxed_internal = solve_relaxed_selected_solution(
            edge_list,
            limited_options,
            config,
            GRID_COORDS,
            vertex_rule="crossing_only",
        )
        selected_records = list(relaxed_internal.get("_selected_route_options", []))
        relaxed_solution = {key: value for key, value in relaxed_internal.items() if not key.startswith("_")}
        if int(relaxed_solution.get("selected_route_count", 0)) == len(edge_list):
            strict_violations = strict_violations_from_relaxed_solution(
                selected_records,
                terminal_boxes,
                GRID_COORDS,
                config,
                edge_list,
            )

    strict_counts = strict_violation_type_counts(strict_violations)
    diagnosis_type = classify_failure(
        candidate,
        resource_relaxation,
        vertex_relaxation,
        max_subset,
        strict_counts,
        route_candidate_count,
    )
    candidate_id = str(candidate.get("candidate_id", candidate.get("edge_set_hash", "unknown")))
    relaxed_solution_file = None
    strict_violations_file = None
    if int(relaxed_solution.get("selected_route_count", 0)) == len(edge_list):
        relaxed_solution_file = relaxed_dir / f"candidate_{candidate_id}.json"
        strict_violations_file = violations_dir / f"candidate_{candidate_id}.json"
        relaxed_solution_file.write_text(json.dumps(relaxed_solution, indent=2), encoding="utf-8")
        strict_violations_file.write_text(json.dumps(strict_violations, indent=2), encoding="utf-8")

    feature = dict(candidate.get("feature_summary", {}))
    new_edges = [edge_from_key(edge) for edge in candidate.get("newly_covered_edges", [])]
    return {
        "candidate_id": candidate.get("candidate_id"),
        "edge_set_hash": candidate.get("edge_set_hash"),
        "diagnostic_selection_rules": list(candidate.get("diagnostic_selection_rules", [])),
        "diagnosis_type": diagnosis_type,
        "edge_length_histogram": feature.get("edge_length_histogram", {}),
        "newly_covered_edges": list(candidate.get("newly_covered_edges", [])),
        "newly_covered_edge_length_histogram": edge_length_histogram(new_edges),
        "total_manhattan_length": int(candidate.get("total_manhattan_length", feature.get("total_manhattan_length", 0))),
        "inter_edge_total_length": int(candidate.get("inter_edge_total_length", feature.get("inter_edge_total_length", 0))),
        "same_row_edge_count": int(feature.get("same_row_edge_count", candidate.get("same_row_edge_count", 0))),
        "same_col_edge_count": int(feature.get("same_col_edge_count", candidate.get("same_col_edge_count", 0))),
        "long_same_row_edge_count": int(candidate.get("long_same_row_edge_count", feature.get("long_same_row_edge_count", 0))),
        "long_same_col_edge_count": int(candidate.get("long_same_col_edge_count", feature.get("long_same_col_edge_count", 0))),
        "estimated_vertex_pressure": int(candidate.get("estimated_vertex_pressure", feature.get("estimated_vertex_pressure", 0))),
        "quotient_profile": candidate.get("structural_checks", {}).get("quotient_pair_count_profile") or candidate.get("sorted_quotient_profile"),
        "group_partition_id": candidate.get("group_partition_id"),
        "inter_edge_matching_id": candidate.get("inter_edge_matching_id"),
        "route_candidate_count": route_candidate_count,
        "candidate_generation_diagnostics": candidate_diagnostics,
        "port_feasibility": port_feasibility,
        "resource_relaxation_status": resource_relaxation,
        "vertex_relaxation_status": vertex_relaxation,
        "max_routable_subset_count": int(max_subset.get("max_selected_edges", 0)),
        "max_routable_subset": max_subset,
        "unrouted_edges": max_subset.get("unrouted_edges", []),
        "selected_relaxed_solution": relaxed_solution,
        "selected_relaxed_solution_file": str(relaxed_solution_file) if relaxed_solution_file else None,
        "strict_violations_file": str(strict_violations_file) if strict_violations_file else None,
        "strict_shared_vertex_count": int(strict_violations.get("strict_shared_vertex_count", 0)),
        "strict_violation_type_counts": strict_counts,
    }


def classify_failure(
    candidate: Mapping[str, Any],
    resource_relaxation: Mapping[str, str],
    vertex_relaxation: Mapping[str, str],
    max_subset: Mapping[str, Any],
    strict_violation_counts: Mapping[str, int],
    route_candidate_count: Mapping[str, int],
) -> str:
    feasible = {"OPTIMAL", "FEASIBLE"}
    if vertex_relaxation.get("strict_vertex_capacity") == "INFEASIBLE" and (
        vertex_relaxation.get("crossing_only_vertex_rule") in feasible
        or vertex_relaxation.get("no_vertex_capacity") in feasible
    ):
        return "SR1: strict_vertex_rule_bottleneck_relaxed_feasible"
    if (
        resource_relaxation.get("terminal_stub_edges_only") == "INFEASIBLE"
        or resource_relaxation.get("terminal_adjacent_edges_only") == "INFEASIBLE"
        or int(strict_violation_counts.get("SHARED_STUB_VERTEX", 0)) > 0
    ):
        return "SR2: terminal_stub_or_pin_access_bottleneck"
    if int(strict_violation_counts.get("TRUE_CROSSING", 0)) > 0 or resource_relaxation.get("grid_vertices_only") == "INFEASIBLE":
        return "SR3: body_grid_vertex_crossing_bottleneck"
    if any(count == 0 for count in route_candidate_count.values()):
        return "SR4: candidate_generation_insufficient"
    new_edge_lengths = edge_length_histogram(edge_from_key(edge) for edge in candidate.get("newly_covered_edges", []))
    has_long_new_edge = any(int(length) >= 30 and count > 0 for length, count in new_edge_lengths.items())
    if has_long_new_edge or int(candidate.get("long_same_row_edge_count", 0)) + int(candidate.get("long_same_col_edge_count", 0)) > 0:
        return "SR5: long_edge_outer_lane_insufficient"
    if int(max_subset.get("max_selected_edges", 0)) >= 29:
        return "SR6: fixed_position_orthogonal_infeasible_suspected"
    return "SR4: candidate_generation_insufficient"


def build_summary(
    records: Sequence[Mapping[str, Any]],
    coverage_gap: Mapping[str, Any],
    *,
    output_path: Path,
) -> dict[str, Any]:
    diagnosis_histogram = Counter(str(record.get("diagnosis_type")) for record in records)
    shared_vertex_types: Counter[str] = Counter()
    for record in records:
        shared_vertex_types.update(record.get("strict_violation_type_counts", {}))
    max_subset_counts = [int(record.get("max_routable_subset_count", 0)) for record in records]
    main_type = diagnosis_histogram.most_common(1)[0][0] if diagnosis_histogram else "NO_DIAGNOSED_CANDIDATES"
    return {
        "output_dir": str(output_path),
        "diagnosed_candidate_count": len(records),
        "diagnosis_type_histogram": dict(sorted(diagnosis_histogram.items())),
        "coverage_gap_by_edge_length": coverage_gap.get("coverage_gap_by_edge_length", {}),
        "current_legal_pool_edge_length_histogram": coverage_gap.get("current_legal_pool_edge_length_histogram", {}),
        "failed_candidate_new_edge_length_histogram": coverage_gap.get("failed_candidate_new_edge_length_histogram", {}),
        "average_max_routable_subset_count": mean(max_subset_counts) if max_subset_counts else 0,
        "candidates_with_relaxed_30_count": sum(1 for record in records if int(record.get("selected_relaxed_solution", {}).get("selected_route_count", 0)) == 30),
        "top_shared_vertex_types": dict(shared_vertex_types.most_common(10)),
        "main_bottleneck_conclusion": main_type,
        "recommended_next_action": recommended_action(main_type),
    }


def recommended_action(diagnosis_type: str) -> str:
    if diagnosis_type.startswith("SR1"):
        return "Inspect strict shared vertex classes before changing legal rules; generate candidates that separate shared bend/touch vertices."
    if diagnosis_type.startswith("SR2"):
        return "Focus on terminal escape and pin-access separation, not global random decomposition."
    if diagnosis_type.startswith("SR3"):
        return "Add body-grid lane separation or crossing-avoidance candidates for the specific failed edge pairs."
    if diagnosis_type.startswith("SR4"):
        return "Broaden candidate generation for the affected edges before expanding search."
    if diagnosis_type.startswith("SR5"):
        return "Add or preserve outer-lane candidates for long newly covered edges."
    if diagnosis_type.startswith("SR6"):
        return "Treat this structural family as fixed-position difficult and compare against a stronger oracle before long search."
    return "No representative diagnostics were produced."


def strict_violation_type_counts(strict_violations: Mapping[str, Any]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for vertex in strict_violations.get("strict_shared_vertices", []):
        counts.update({str(key): int(value) for key, value in vertex.get("conflict_type_counts", {}).items()})
    return dict(counts)


def limit_options_per_edge(
    route_options: Mapping[Edge, Sequence[RouteOption]],
    limit: int,
) -> dict[Edge, list[RouteOption]]:
    return {
        structural_routing.normalize_edge(edge): list(options)[:limit]
        for edge, options in route_options.items()
    }


def build_diagnostic_config(
    config_name: str,
    *,
    quick: bool,
    time_limit_per_layer: float | None = None,
    max_routes_per_edge: int | None = None,
    grid_margin: int | None = None,
) -> CandidateRouteConfig:
    if config_name == "quick":
        routes = 20 if quick else 50
        margin = 30
        limit = 1.0 if quick else 5.0
    elif config_name == "medium":
        routes = 50
        margin = 45
        limit = 5.0
    elif config_name == "strong":
        routes = 80
        margin = 60
        limit = 10.0
    else:
        raise ValueError(f"unknown config: {config_name}")
    return CandidateRouteConfig(
        config_name=f"Stage 6C.9 structural routing diagnostics {config_name}",
        max_routes_per_edge=int(max_routes_per_edge if max_routes_per_edge is not None else routes),
        grid_margin=int(grid_margin if grid_margin is not None else margin),
        outer_margin_levels=3,
        port_slack=0,
        force_port_pair_enumeration=True,
        time_limit_seconds=float(time_limit_per_layer if time_limit_per_layer is not None else limit),
        num_workers=8,
        run_optimization_after_feasible=False,
    )


def edge_length_histogram(edges: Sequence[Sequence[int]]) -> dict[str, int]:
    counts: Counter[int] = Counter(edge_length(edge) for edge in edges)
    return {str(length): count for length, count in sorted(counts.items())}


def edge_length(edge: Sequence[int]) -> int:
    left, right = structural_routing.normalize_edge(edge)
    left_coord = GRID_COORDS[left]
    right_coord = GRID_COORDS[right]
    return abs(left_coord[0] - right_coord[0]) + abs(left_coord[1] - right_coord[1])


def edge_from_key(value: str | Sequence[int]) -> Edge:
    if not isinstance(value, str):
        return structural_routing.normalize_edge(value)
    match = re.fullmatch(r"\((\d+),(\d+)\)", value.strip())
    if not match:
        raise ValueError(f"invalid edge key: {value}")
    return structural_routing.normalize_edge((int(match.group(1)), int(match.group(2))))


def edge_key(edge: Sequence[int]) -> str:
    return structural_routing.edge_key(structural_routing.normalize_edge(edge))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose failed planar structural routing candidates.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--routing-trials-file", type=Path, default=DEFAULT_ROUTING_TRIALS)
    parser.add_argument("--failed-layers-file", type=Path, default=DEFAULT_FAILED_LAYERS)
    parser.add_argument("--planar-candidates-file", type=Path, default=DEFAULT_PLANAR_CANDIDATES)
    parser.add_argument("--legal-layer-file", action="append", dest="legal_layer_files", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "legal_layer_pool" / "structural_routing_diagnostics")
    parser.add_argument("--config", choices=("quick", "medium", "strong"), default=None)
    parser.add_argument("--max-diagnosed-candidates", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--time-limit-per-layer", type=float, default=None)
    parser.add_argument("--max-routes-per-edge", type=int, default=None)
    parser.add_argument("--grid-margin", type=int, default=None)
    return parser.parse_args(argv)


def main(args: argparse.Namespace | None = None) -> dict[str, Any]:
    parsed = args or parse_args()
    quick = bool(parsed.quick)
    return run_failure_diagnostics(
        routing_trials_file=parsed.routing_trials_file,
        failed_layers_file=parsed.failed_layers_file,
        legal_layer_files=parsed.legal_layer_files if parsed.legal_layer_files is not None else DEFAULT_LEGAL_LAYER_FILES,
        planar_candidates_file=parsed.planar_candidates_file,
        output_dir=parsed.output_dir,
        max_diagnosed_candidates=parsed.max_diagnosed_candidates if parsed.max_diagnosed_candidates is not None else (3 if quick else 20),
        config_name=parsed.config or "quick",
        quick=quick,
        seed=parsed.seed,
        time_limit_per_layer=parsed.time_limit_per_layer,
        max_routes_per_edge=parsed.max_routes_per_edge,
        grid_margin=parsed.grid_margin,
    )


if __name__ == "__main__":
    main()
