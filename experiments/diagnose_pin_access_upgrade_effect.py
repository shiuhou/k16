from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import route_planar_structural_candidates as structural_routing  # noqa: E402
from k16_router.cpsat_router import _resource_relaxation_status  # noqa: E402
from k16_router.problem import GRID_COORDS  # noqa: E402
from k16_router.route_generation import CandidateRouteConfig, RouteOption, generate_route_options_for_layer  # noqa: E402
from k16_router.row_k4_diagnostics import (  # noqa: E402
    solve_max_routable_subset,
    solve_relaxed_selected_solution,
    solve_vertex_relaxation_models,
    strict_violations_from_relaxed_solution,
)
from k16_router.terminal import build_terminal_boxes  # noqa: E402

Edge = tuple[int, int]

DEFAULT_BEFORE_TRIALS = ROOT / "outputs" / "legal_layer_pool" / "structural_routing" / "routing_trials.jsonl"
DEFAULT_BEFORE_FAILED = ROOT / "outputs" / "legal_layer_pool" / "structural_routing" / "failed_layers.jsonl"
DEFAULT_AFTER_TRIALS = ROOT / "outputs" / "legal_layer_pool" / "structural_routing_pin_access" / "routing_trials.jsonl"
DEFAULT_AFTER_FAILED = ROOT / "outputs" / "legal_layer_pool" / "structural_routing_pin_access" / "failed_layers.jsonl"
DEFAULT_PLANAR_CANDIDATES = ROOT / "outputs" / "legal_layer_pool" / "structural_coverage" / "planar_structural_candidates.jsonl"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "legal_layer_pool" / "pin_access_diagnostics"


def run_pin_access_upgrade_diagnosis(
    *,
    before_trials_file: str | Path = DEFAULT_BEFORE_TRIALS,
    before_failed_layers_file: str | Path = DEFAULT_BEFORE_FAILED,
    after_trials_file: str | Path = DEFAULT_AFTER_TRIALS,
    after_failed_layers_file: str | Path = DEFAULT_AFTER_FAILED,
    planar_candidates_file: str | Path = DEFAULT_PLANAR_CANDIDATES,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    quick: bool = False,
    max_diagnosed_candidates: int | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    del seed  # selection is deterministic; keep the CLI stable for future sampling.
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    candidate_diff_path = output_path / "candidate_diff.jsonl"
    resource_path = output_path / "resource_relaxation.jsonl"
    vertex_path = output_path / "vertex_bottleneck_details.jsonl"
    for path in [candidate_diff_path, resource_path, vertex_path]:
        path.write_text("", encoding="utf-8")

    before_trials, after_trials = load_compared_trials(before_trials_file, after_trials_file)
    before_failed = load_records_by_hash(before_failed_layers_file)
    after_failed = load_records_by_hash(after_failed_layers_file)
    planar_by_hash = load_records_by_hash(planar_candidates_file)
    compared_hashes = sorted(set(before_trials) & set(after_trials))

    before_config = build_candidate_diff_config(pin_access_upgrade=False, quick=quick)
    after_config = build_candidate_diff_config(pin_access_upgrade=True, quick=quick)
    diff_records: list[dict[str, Any]] = []
    for edge_hash in compared_hashes:
        before = enrich_record(before_trials[edge_hash], before_failed.get(edge_hash), planar_by_hash.get(edge_hash))
        after = enrich_record(after_trials[edge_hash], after_failed.get(edge_hash), planar_by_hash.get(edge_hash))
        before_report = ensure_candidate_report(before, before_config, allow_regenerate=not quick)
        after_report = ensure_candidate_report(after, after_config, allow_regenerate=not quick)
        record = diff_candidate(before, after, before_report=before_report, after_report=after_report)
        diff_records.append(record)
        append_jsonl(candidate_diff_path, record)

    diagnosed_candidates = select_after_failures_for_diagnosis(
        [enrich_record(after_trials[edge_hash], after_failed.get(edge_hash), planar_by_hash.get(edge_hash)) for edge_hash in compared_hashes],
        diff_records,
        limit=max_diagnosed_candidates if max_diagnosed_candidates is not None else (3 if quick else 10),
    )
    diagnostic_records: list[dict[str, Any]] = []
    vertex_records: list[dict[str, Any]] = []
    for candidate in diagnosed_candidates:
        record = diagnose_after_candidate(candidate, quick=quick)
        diagnostic_records.append(record)
        append_jsonl(resource_path, record)
        for vertex in record.get("top_bottleneck_vertices", []):
            vertex_record = {
                "candidate_id": record.get("candidate_id"),
                "edge_set_hash": record.get("edge_set_hash"),
                **vertex,
            }
            vertex_records.append(vertex_record)
            append_jsonl(vertex_path, vertex_record)

    summary = build_summary(diff_records, diagnostic_records, output_path)
    (output_path / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        return []
    return [json.loads(line) for line in file_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(record, sort_keys=True) + "\n")


def load_records_by_hash(path: str | Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for record in read_jsonl(path):
        edge_hash = str(record.get("edge_set_hash") or structural_routing.edge_set_hash(record.get("edge_list", [])))
        records[edge_hash] = dict(record, edge_set_hash=edge_hash)
    return records


def load_compared_trials(before_trials_file: str | Path, after_trials_file: str | Path) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    return load_records_by_hash(before_trials_file), load_records_by_hash(after_trials_file)


def enrich_record(
    record: Mapping[str, Any],
    failed_record: Mapping[str, Any] | None = None,
    structural_record: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    if structural_record:
        merged.update(structural_record)
    if failed_record:
        merged.update(failed_record)
    merged.update(record)
    merged["edge_set_hash"] = str(merged.get("edge_set_hash") or structural_routing.edge_set_hash(merged.get("edge_list", [])))
    return merged


def build_candidate_diff_config(*, pin_access_upgrade: bool, quick: bool) -> CandidateRouteConfig:
    return CandidateRouteConfig(
        config_name="Stage 6C.11 pin-access differential diagnosis",
        max_routes_per_edge=50 if quick else 80,
        grid_margin=30 if quick else 45,
        outer_margin_levels=3,
        port_slack=0,
        force_port_pair_enumeration=True,
        time_limit_seconds=1.0 if quick else 5.0,
        num_workers=8,
        run_optimization_after_feasible=False,
        enable_pin_access_upgrade=pin_access_upgrade,
        preserve_pin_access_families_in_pruning=pin_access_upgrade,
    )


def ensure_candidate_report(
    record: Mapping[str, Any],
    config: CandidateRouteConfig,
    *,
    allow_regenerate: bool = True,
) -> dict[str, Any]:
    report = extract_candidate_report(record)
    if report.get("edges"):
        return report
    if not allow_regenerate:
        return {"edges": []}
    edge_list = [structural_routing.normalize_edge(edge) for edge in record.get("edge_list", [])]
    if not edge_list:
        return {"edges": []}
    terminal_boxes = build_terminal_boxes(GRID_COORDS, edge_list, config)
    diagnostics: dict[str, Any] = {}
    generate_route_options_for_layer(edge_list, GRID_COORDS, terminal_boxes, config, candidate_diagnostics=diagnostics)
    return diagnostics


def extract_candidate_report(record: Mapping[str, Any]) -> dict[str, Any]:
    direct = record.get("candidate_diversity_report")
    if isinstance(direct, Mapping) and direct.get("edges"):
        return dict(direct)
    failure_report = record.get("failure_report")
    if isinstance(failure_report, Mapping):
        nested = failure_report.get("candidate_diversity_report")
        if isinstance(nested, Mapping) and nested.get("edges"):
            return dict(nested)
    return {"edges": []}


def diff_candidate(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    *,
    before_report: Mapping[str, Any] | None = None,
    after_report: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    before_report = dict(before_report or extract_candidate_report(before))
    after_report = dict(after_report or extract_candidate_report(after))
    before_report_available = bool(before_report.get("edges"))
    after_report_available = bool(after_report.get("edges"))
    before_counts = final_candidate_counts_by_edge(before_report)
    after_counts = final_candidate_counts_by_edge(after_report)
    all_edges = sorted(set(before_counts) | set(after_counts))
    before_max_subset = optional_int(before.get("max_routable_subset_count"))
    after_max_subset = optional_int(after.get("max_routable_subset_count"))
    pin_stats = pin_family_retention(after_report)
    return {
        "candidate_id": after.get("candidate_id", before.get("candidate_id")),
        "edge_set_hash": after.get("edge_set_hash", before.get("edge_set_hash")),
        "before_candidate_diagnostics_available": before_report_available,
        "after_candidate_diagnostics_available": after_report_available,
        "route_candidate_count_before": numeric_summary(before_counts.values()),
        "route_candidate_count_after": numeric_summary(after_counts.values()),
        "final_candidate_family_counts_before": aggregate_family_counts(before_report, phase="final"),
        "final_candidate_family_counts_after": aggregate_family_counts(after_report, phase="final"),
        "raw_pin_family_counts_after": aggregate_pin_family_counts(after_report, phase="raw"),
        "final_pin_family_counts_after": aggregate_pin_family_counts(after_report, phase="final"),
        "pin_family_retention": pin_stats,
        "per_edge_candidate_count_change": {edge: int(after_counts.get(edge, 0)) - int(before_counts.get(edge, 0)) for edge in all_edges},
        "per_edge_port_coverage_change": per_edge_port_coverage_change(before_report, after_report),
        "failure_type_before": before.get("failure_type"),
        "failure_type_after": after.get("failure_type"),
        "max_routable_subset_count_before": before_max_subset,
        "max_routable_subset_count_after": after_max_subset,
        "max_routable_subset_count_change": (
            after_max_subset - before_max_subset
            if before_max_subset is not None and after_max_subset is not None
            else None
        ),
        "unrouted_edges_before": before.get("unrouted_edges", []),
        "unrouted_edges_after": after.get("unrouted_edges", []),
    }


def final_candidate_counts_by_edge(report: Mapping[str, Any]) -> dict[str, int]:
    return {
        edge_key(item.get("edge", [])): int(item.get("final_candidate_count", 0))
        for item in report.get("edges", [])
    }


def aggregate_family_counts(report: Mapping[str, Any], *, phase: str) -> dict[str, int]:
    key = f"{phase}_route_family_counts"
    counts: Counter[str] = Counter()
    for edge_report in report.get("edges", []):
        counts.update({str(family): int(count) for family, count in edge_report.get(key, {}).items()})
    return dict(sorted(counts.items()))


def aggregate_pin_family_counts(report: Mapping[str, Any], *, phase: str) -> dict[str, int]:
    return {
        family: count
        for family, count in aggregate_family_counts(report, phase=phase).items()
        if is_pin_family(family)
    }


def pin_family_retention(report: Mapping[str, Any]) -> dict[str, Any]:
    raw_count = 0
    final_count = 0
    edges_without_final_pin_family: list[str] = []
    for edge_report in report.get("edges", []):
        edge_raw = sum(int(count) for family, count in edge_report.get("raw_route_family_counts", {}).items() if is_pin_family(str(family)))
        edge_final = sum(int(count) for family, count in edge_report.get("final_route_family_counts", {}).items() if is_pin_family(str(family)))
        raw_count += edge_raw
        final_count += edge_final
        if edge_raw > 0 and edge_final == 0:
            edges_without_final_pin_family.append(edge_key(edge_report.get("edge", [])))
    return {
        "raw_pin_family_count": raw_count,
        "final_pin_family_count": final_count,
        "pin_family_pruned_count": max(0, raw_count - final_count),
        "pin_family_retention_ratio": final_count / raw_count if raw_count else 0.0,
        "edges_without_final_pin_family": sorted(edges_without_final_pin_family),
    }


def per_edge_port_coverage_change(before_report: Mapping[str, Any], after_report: Mapping[str, Any]) -> dict[str, dict[str, int]]:
    before = {edge_key(item.get("edge", [])): item for item in before_report.get("edges", [])}
    after = {edge_key(item.get("edge", [])): item for item in after_report.get("edges", [])}
    changes: dict[str, dict[str, int]] = {}
    for edge in sorted(set(before) | set(after)):
        left = before.get(edge, {})
        right = after.get(edge, {})
        changes[edge] = {
            "final_start_port_count_delta": int(right.get("final_start_port_count", 0)) - int(left.get("final_start_port_count", 0)),
            "final_end_port_count_delta": int(right.get("final_end_port_count", 0)) - int(left.get("final_end_port_count", 0)),
            "final_port_pair_count_delta": int(right.get("final_port_pair_count", 0)) - int(left.get("final_port_pair_count", 0)),
        }
    return changes


def is_pin_family(family: str) -> bool:
    return (
        family.startswith("PIN_")
        or family.startswith("LENGTH20_TERMINAL_ESCAPE")
        or family.startswith("LENGTH30_TERMINAL_ESCAPE")
        or family == "LONG_EDGE_PIN_FANOUT"
    )


def select_after_failures_for_diagnosis(
    after_records: Sequence[Mapping[str, Any]],
    diff_records: Sequence[Mapping[str, Any]],
    *,
    limit: int,
) -> list[dict[str, Any]]:
    diff_by_hash = {str(record.get("edge_set_hash")): record for record in diff_records}
    candidates = []
    for record in after_records:
        if bool(record.get("verify_is_legal")):
            continue
        diff = diff_by_hash.get(str(record.get("edge_set_hash")), {})
        pin_stats = diff.get("pin_family_retention", {})
        candidates.append(
            dict(
                record,
                _selection_score=(
                    -int(pin_stats.get("final_pin_family_count", 0)),
                    -int(diff.get("route_candidate_count_after", {}).get("median", 0)),
                    str(record.get("edge_set_hash", "")),
                ),
            )
        )
    return [dict(item) for item in sorted(candidates, key=lambda item: item["_selection_score"])[:limit]]


def diagnose_after_candidate(candidate: Mapping[str, Any], *, quick: bool = False) -> dict[str, Any]:
    edge_list = [structural_routing.normalize_edge(edge) for edge in candidate.get("edge_list", [])]
    config = build_candidate_diff_config(pin_access_upgrade=True, quick=quick)
    terminal_boxes = build_terminal_boxes(GRID_COORDS, edge_list, config)
    diagnostics: dict[str, Any] = {}
    route_options = generate_route_options_for_layer(edge_list, GRID_COORDS, terminal_boxes, config, candidate_diagnostics=diagnostics)
    limited_options = limit_options_per_edge(route_options, 12 if quick else 25)
    resource_relaxation = _resource_relaxation_status(edge_list, limited_options, config)
    vertex_relaxation = solve_vertex_relaxation_models(edge_list, limited_options, config, GRID_COORDS)
    max_subset = solve_max_routable_subset(
        edge_list,
        limited_options,
        config,
        time_limit_seconds=1.0 if quick else min(float(config.time_limit_seconds), 5.0),
    )
    bottleneck_vertices = classify_top_bottleneck_vertices(candidate, limited_options)
    bottleneck_counts = Counter(str(item.get("vertex_type", "UNKNOWN")) for item in bottleneck_vertices)
    strict_violation_counts: dict[str, int] = {}
    if vertex_relaxation.get("crossing_only_vertex_rule") in {"OPTIMAL", "FEASIBLE"}:
        relaxed = solve_relaxed_selected_solution(edge_list, limited_options, config, GRID_COORDS, vertex_rule="crossing_only")
        selected = list(relaxed.get("_selected_route_options", []))
        if int(relaxed.get("selected_route_count", 0)) == len(edge_list):
            violations = strict_violations_from_relaxed_solution(selected, terminal_boxes, GRID_COORDS, config, edge_list)
            strict_violation_counts = strict_violation_type_counts(violations)
            bottleneck_counts.update(map_strict_violation_counts_to_bottlenecks(strict_violation_counts))
    pin_stats = pin_family_retention(diagnostics)
    failure_subtype = classify_failure_subtype(
        resource_relaxation,
        vertex_relaxation,
        pin_stats,
        bottleneck_counts,
        candidate,
    )
    return {
        "candidate_id": candidate.get("candidate_id"),
        "edge_set_hash": candidate.get("edge_set_hash"),
        "failure_subtype": failure_subtype,
        "resource_relaxation_status": resource_relaxation,
        "vertex_relaxation_status": vertex_relaxation,
        "max_routable_subset_count": int(max_subset.get("max_selected_edges", 0)),
        "unrouted_edges": max_subset.get("unrouted_edges", []),
        "pin_family_retention": pin_stats,
        "bottleneck_vertex_type_counts": dict(sorted(bottleneck_counts.items())),
        "strict_violation_type_counts": strict_violation_counts,
        "top_bottleneck_vertices": bottleneck_vertices,
    }


def classify_failure_subtype(
    resource_relaxation: Mapping[str, str],
    vertex_relaxation: Mapping[str, str],
    pin_stats: Mapping[str, Any],
    bottleneck_vertex_counts: Mapping[str, int],
    candidate: Mapping[str, Any],
) -> str:
    raw_pin_count = int(pin_stats.get("raw_pin_family_count", 0))
    final_pin_count = int(pin_stats.get("final_pin_family_count", 0))
    retention = float(pin_stats.get("pin_family_retention_ratio", 0.0))
    if raw_pin_count > 0 and (final_pin_count == 0 or retention < 0.05):
        return "D1: pin_family_pruned_before_solver"
    if resource_relaxation.get("terminal_stub_edges_only") == "INFEASIBLE" or int(bottleneck_vertex_counts.get("TERMINAL_STUB_VERTEX", 0)) > 0:
        return "D2: terminal_stub_still_bottleneck"
    if resource_relaxation.get("terminal_adjacent_edges_only") == "INFEASIBLE" or int(bottleneck_vertex_counts.get("TERMINAL_ADJACENT_VERTEX", 0)) > 0:
        return "D3: terminal_adjacent_still_bottleneck"
    if resource_relaxation.get("body_grid_edges_only") == "INFEASIBLE" or resource_relaxation.get("all_grid_edges_without_ports") == "INFEASIBLE":
        return "D5: body_grid_edge_channel_bottleneck"
    if vertex_relaxation.get("strict_vertex_capacity") == "INFEASIBLE" or resource_relaxation.get("grid_vertices_only") == "INFEASIBLE" or int(bottleneck_vertex_counts.get("BODY_CHANNEL_HOTSPOT", 0)) > 0:
        return "D4: body_grid_vertex_bottleneck"
    if has_long_new_edges(candidate):
        return "D6: long_edge_outer_lane_bottleneck"
    if resource_relaxation.get("exactly_one_only") in {"INFEASIBLE", "NO_CANDIDATES"}:
        return "D7: candidate_generation_still_insufficient"
    return "D7: candidate_generation_still_insufficient"


def classify_top_bottleneck_vertices(
    candidate: Mapping[str, Any],
    route_options: Mapping[Edge, Sequence[RouteOption]],
    *,
    limit: int = 20,
) -> list[dict[str, Any]]:
    vertices = top_vertices_from_failure_report(candidate)
    if not vertices:
        usage: Counter[tuple[int, int]] = Counter()
        for options in route_options.values():
            for option in options:
                usage.update(tuple(vertex) for vertex in option.grid_vertices)
        vertices = [{"vertex": list(vertex), "usage_count": count} for vertex, count in usage.most_common(limit)]
    records: list[dict[str, Any]] = []
    for item in vertices[:limit]:
        vertex = tuple(int(value) for value in item.get("vertex", item.get("grid_vertex", [])))
        vertex_type = classify_vertex_type(vertex, route_options)
        records.append(
            {
                "vertex": list(vertex),
                "usage_count": int(item.get("usage_count", item.get("count", 0)) or 0),
                "vertex_type": vertex_type,
            }
        )
    return records


def top_vertices_from_failure_report(candidate: Mapping[str, Any]) -> list[dict[str, Any]]:
    failure_report = candidate.get("failure_report")
    if not isinstance(failure_report, Mapping):
        return []
    pressure = failure_report.get("candidate_resource_pressure")
    if isinstance(pressure, Mapping) and pressure.get("top_grid_vertices"):
        return [
            {"vertex": item.get("grid_vertex", item.get("vertex")), "usage_count": item.get("usage_count", 0)}
            for item in pressure.get("top_grid_vertices", [])
        ]
    if failure_report.get("top_candidate_resource_vertices"):
        return [
            {"vertex": item.get("grid_vertex", item.get("vertex")), "usage_count": item.get("usage_count", 0)}
            for item in failure_report.get("top_candidate_resource_vertices", [])
        ]
    return []


def classify_vertex_type(
    vertex: tuple[int, int],
    route_options: Mapping[Edge, Sequence[RouteOption]],
) -> str:
    stub = 0
    adjacent = 0
    body = 0
    for options in route_options.values():
        for option in options:
            if vertex in option.terminal_stub_vertices:
                stub += 1
            elif vertex in option.terminal_adjacent_vertices:
                adjacent += 1
            elif vertex in option.grid_vertices:
                body += 1
    if stub:
        return "TERMINAL_STUB_VERTEX"
    if adjacent:
        return "TERMINAL_ADJACENT_VERTEX"
    if body:
        return "BODY_CHANNEL_HOTSPOT"
    return "BODY_CHANNEL_HOTSPOT"


def build_summary(
    diff_records: Sequence[Mapping[str, Any]],
    diagnostic_records: Sequence[Mapping[str, Any]],
    output_path: Path,
) -> dict[str, Any]:
    retention = weighted_pin_retention(diff_records)
    before_subset_values = [value for value in (optional_int(record.get("max_routable_subset_count_before")) for record in diff_records) if value is not None]
    after_subset_values = [value for value in (optional_int(record.get("max_routable_subset_count_after")) for record in diff_records) if value is not None]
    if diagnostic_records:
        diagnosed_after_values = [
            value
            for value in (optional_int(record.get("max_routable_subset_count")) for record in diagnostic_records)
            if value is not None
        ]
        if diagnosed_after_values:
            after_subset_values = diagnosed_after_values
    subtype_counts = Counter(str(record.get("failure_subtype")) for record in diagnostic_records if record.get("failure_subtype"))
    vertex_type_counts: Counter[str] = Counter()
    for record in diagnostic_records:
        vertex_type_counts.update({str(key): int(value) for key, value in record.get("bottleneck_vertex_type_counts", {}).items()})
    dominant_subtype = subtype_counts.most_common(1)[0][0] if subtype_counts else "UNKNOWN"
    return {
        "output_dir": str(output_path),
        "compared_candidate_count": len(diff_records),
        "pin_family_retention_ratio": retention["pin_family_retention_ratio"],
        "raw_pin_family_count": retention["raw_pin_family_count"],
        "final_pin_family_count": retention["final_pin_family_count"],
        "pin_family_pruned_count": retention["pin_family_pruned_count"],
        "edges_without_final_pin_family": sorted({edge for record in diff_records for edge in record.get("pin_family_retention", {}).get("edges_without_final_pin_family", [])}),
        "average_candidate_count_before": mean_of_path(diff_records, "route_candidate_count_before", "median"),
        "average_candidate_count_after": mean_of_path(diff_records, "route_candidate_count_after", "median"),
        "average_max_subset_before": statistics.mean(before_subset_values) if before_subset_values else 0,
        "average_max_subset_after": statistics.mean(after_subset_values) if after_subset_values else 0,
        "improved_candidate_count": count_candidate_directions(diff_records, direction="improved"),
        "worsened_candidate_count": count_candidate_directions(diff_records, direction="worsened"),
        "unchanged_candidate_count": count_candidate_directions(diff_records, direction="unchanged"),
        "uncomparable_candidate_count": count_candidate_directions(diff_records, direction="uncomparable"),
        "before_candidate_diagnostics_available_count": sum(1 for record in diff_records if record.get("before_candidate_diagnostics_available")),
        "after_candidate_diagnostics_available_count": sum(1 for record in diff_records if record.get("after_candidate_diagnostics_available")),
        "dominant_failure_subtype": dominant_subtype,
        "failure_subtype_histogram": dict(sorted(subtype_counts.items())),
        "terminal_stub_bottleneck_count": count_subtypes(subtype_counts, "D2"),
        "terminal_adjacent_bottleneck_count": count_subtypes(subtype_counts, "D3"),
        "body_vertex_bottleneck_count": count_subtypes(subtype_counts, "D4"),
        "body_grid_edge_bottleneck_count": count_subtypes(subtype_counts, "D5"),
        "bottleneck_vertex_type_histogram": dict(sorted(vertex_type_counts.items())),
        "recommended_next_action": recommended_next_action(dominant_subtype, retention),
    }


def weighted_pin_retention(diff_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    raw = sum(int(record.get("pin_family_retention", {}).get("raw_pin_family_count", 0)) for record in diff_records)
    final = sum(int(record.get("pin_family_retention", {}).get("final_pin_family_count", 0)) for record in diff_records)
    return {
        "raw_pin_family_count": raw,
        "final_pin_family_count": final,
        "pin_family_pruned_count": max(0, raw - final),
        "pin_family_retention_ratio": final / raw if raw else 0.0,
    }


def count_candidate_directions(diff_records: Sequence[Mapping[str, Any]], *, direction: str) -> int:
    count = 0
    for record in diff_records:
        change = optional_int(record.get("max_routable_subset_count_change"))
        if change is None:
            if not record.get("before_candidate_diagnostics_available") or not record.get("after_candidate_diagnostics_available"):
                if direction == "uncomparable":
                    count += 1
                continue
            change = int(record.get("route_candidate_count_after", {}).get("median", 0)) - int(record.get("route_candidate_count_before", {}).get("median", 0))
        if direction == "improved" and change > 0:
            count += 1
        elif direction == "worsened" and change < 0:
            count += 1
        elif direction == "unchanged" and change == 0:
            count += 1
    return count


def count_subtypes(counts: Mapping[str, int], prefix: str) -> int:
    return sum(int(value) for key, value in counts.items() if str(key).startswith(prefix))


def recommended_next_action(dominant_subtype: str, retention: Mapping[str, Any]) -> str:
    if dominant_subtype.startswith("D1"):
        return "Pin-access families are generated but mostly pruned; preserve more pin-family diversity before solver."
    if dominant_subtype.startswith("D2") or dominant_subtype.startswith("D3"):
        return "Pin-access upgrade reached final candidates, but terminal escape/stub constraints still dominate; inspect specific terminal vertices before adding more global candidates."
    if dominant_subtype.startswith("D4"):
        return "Pin-access candidates are retained; current bottleneck has moved to body grid vertex pressure, so target body lane deconfliction rather than more pin fanout."
    if dominant_subtype.startswith("D5"):
        return "Focus on body grid edge channel capacity and alternate outer/body lanes."
    if dominant_subtype.startswith("D6"):
        return "Target long length-20/30 edges with outer-lane alternatives."
    return "Candidate generation remains insufficient; compare route option zero/low-count edges before expanding structural search."


def strict_violation_type_counts(strict_violations: Mapping[str, Any]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for vertex in strict_violations.get("strict_shared_vertices", []):
        counts.update({str(key): int(value) for key, value in vertex.get("conflict_type_counts", {}).items()})
    return dict(counts)


def map_strict_violation_counts_to_bottlenecks(counts: Mapping[str, int]) -> Counter[str]:
    mapped: Counter[str] = Counter()
    mapped["BODY_TRUE_CROSSING"] += int(counts.get("TRUE_CROSSING", 0))
    mapped["BODY_TOUCH_AT_BEND"] += int(counts.get("TOUCH_AT_BEND", 0))
    mapped["BODY_SHARED_NON_ENDPOINT_TOUCH"] += int(counts.get("SHARED_NON_ENDPOINT_TOUCH", 0))
    mapped["TERMINAL_STUB_VERTEX"] += int(counts.get("SHARED_STUB_VERTEX", 0))
    return mapped


def limit_options_per_edge(route_options: Mapping[Edge, Sequence[RouteOption]], limit: int) -> dict[Edge, list[RouteOption]]:
    return {structural_routing.normalize_edge(edge): list(options)[:limit] for edge, options in route_options.items()}


def has_long_new_edges(candidate: Mapping[str, Any]) -> bool:
    for edge in candidate.get("newly_covered_edges", []):
        try:
            left, right = edge_from_key(edge)
        except ValueError:
            continue
        left_coord = GRID_COORDS[left]
        right_coord = GRID_COORDS[right]
        if abs(left_coord[0] - right_coord[0]) + abs(left_coord[1] - right_coord[1]) >= 30:
            return True
    feature = candidate.get("feature_summary", {})
    return int(feature.get("long_same_row_edge_count", candidate.get("long_same_row_edge_count", 0)) or 0) + int(feature.get("long_same_col_edge_count", candidate.get("long_same_col_edge_count", 0)) or 0) > 0


def numeric_summary(values: Sequence[int] | Any) -> dict[str, int | float]:
    data = [int(value) for value in values]
    if not data:
        return {"min": 0, "median": 0, "max": 0, "mean": 0}
    return {
        "min": min(data),
        "median": statistics.median(data),
        "max": max(data),
        "mean": statistics.mean(data),
    }


def mean_of_path(records: Sequence[Mapping[str, Any]], object_key: str, value_key: str) -> float:
    values = [float(record.get(object_key, {}).get(value_key, 0)) for record in records if isinstance(record.get(object_key), Mapping)]
    return statistics.mean(values) if values else 0.0


def optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def edge_key(edge: Sequence[int]) -> str:
    if len(edge) != 2:
        return "UNKNOWN"
    left, right = structural_routing.normalize_edge(edge)
    return structural_routing.edge_key((left, right))


def edge_from_key(value: str | Sequence[int]) -> Edge:
    if not isinstance(value, str):
        return structural_routing.normalize_edge(value)
    stripped = value.strip()
    if not (stripped.startswith("(") and stripped.endswith(")") and "," in stripped):
        raise ValueError(f"invalid edge key: {value}")
    left, right = stripped[1:-1].split(",", 1)
    return structural_routing.normalize_edge((int(left), int(right)))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose before/after effect of Stage 6C.10 pin-access candidate upgrade.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--before-trials-file", type=Path, default=DEFAULT_BEFORE_TRIALS)
    parser.add_argument("--before-failed-layers-file", type=Path, default=DEFAULT_BEFORE_FAILED)
    parser.add_argument("--after-trials-file", type=Path, default=DEFAULT_AFTER_TRIALS)
    parser.add_argument("--after-failed-layers-file", type=Path, default=DEFAULT_AFTER_FAILED)
    parser.add_argument("--planar-candidates-file", type=Path, default=DEFAULT_PLANAR_CANDIDATES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-diagnosed-candidates", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def main(args: argparse.Namespace | None = None) -> dict[str, Any]:
    parsed = args or parse_args()
    return run_pin_access_upgrade_diagnosis(
        before_trials_file=parsed.before_trials_file,
        before_failed_layers_file=parsed.before_failed_layers_file,
        after_trials_file=parsed.after_trials_file,
        after_failed_layers_file=parsed.after_failed_layers_file,
        planar_candidates_file=parsed.planar_candidates_file,
        output_dir=parsed.output_dir,
        quick=bool(parsed.quick),
        max_diagnosed_candidates=parsed.max_diagnosed_candidates,
        seed=int(parsed.seed),
    )


if __name__ == "__main__":
    main()
