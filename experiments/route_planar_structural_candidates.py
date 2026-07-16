from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import generate_template_legal_layers as template  # noqa: E402
from experiments import saturate_successful_quotient_profiles as profile_sat  # noqa: E402
from k16_router.cpsat_router import solve_route_options  # noqa: E402
from k16_router.planarity import check_layer_planarity  # noqa: E402
from k16_router.problem import GRID_COORDS, K16_EDGE_LIST  # noqa: E402
from k16_router.route_generation import CandidateRouteConfig, generate_route_options_for_layer  # noqa: E402
from k16_router.terminal import build_terminal_boxes  # noqa: E402
from k16_router.terminal_stub_compatibility import analyze_terminal_stub_compatibility  # noqa: E402
from k16_router.body_entry_compatibility import analyze_body_entry_compatibility  # noqa: E402
from k16_router.body_channel_compatibility import analyze_body_channel_pressure  # noqa: E402

Edge = tuple[int, int]

DEFAULT_PLANAR_CANDIDATES = ROOT / "outputs" / "legal_layer_pool" / "structural_coverage" / "planar_structural_candidates.jsonl"
DEFAULT_LEGAL_LAYER_FILES = [
    ROOT / "outputs" / "legal_layer_pool" / "profile_saturation" / "legal_layers.jsonl",
    ROOT / "outputs" / "overnight" / "gated_c64_smoke" / "legal_layers.jsonl",
    ROOT / "outputs" / "overnight" / "gated_degree_preserving_smoke_20260706_140119" / "legal_layers.jsonl",
    ROOT / "outputs" / "overnight" / "gated_degree_preserving_smoke_20260706_140119" / "gate3_long_pool" / "legal_layers.jsonl",
]

CONFIG_PRESETS: dict[str, dict[str, float | int]] = {
    "quick": {"max_routes_per_edge": 50, "grid_margin": 30, "time_limit": 15},
    "medium": {"max_routes_per_edge": 80, "grid_margin": 45, "time_limit": 30},
    "strong": {"max_routes_per_edge": 120, "grid_margin": 60, "time_limit": 60},
}

BUCKETS = [
    "top_coverage",
    "low_pressure",
    "low_length",
    "mixed_diversity",
    "rare_uncovered_edges",
]


def run_targeted_structural_routing(
    *,
    planar_candidates_file: str | Path = DEFAULT_PLANAR_CANDIDATES,
    legal_layer_files: Sequence[str | Path] | None = None,
    output_dir: str | Path = ROOT / "outputs" / "legal_layer_pool" / "structural_routing",
    sample_size: int = 50,
    config_name: str = "quick",
    seed: int = 0,
    resume: bool = False,
    time_limit_per_layer: float | None = None,
    max_routes_per_edge: int | None = None,
    grid_margin: int | None = None,
    pin_access_upgrade: bool = False,
    terminal_stub_pattern_upgrade: bool = False,
    body_entry_dispersion: bool = False,
    body_channel_dispersion: bool = False,
    conflict_aware_pruning: bool = False,
    coordinated_body_channel: bool = False,
    body_skeleton_assignment: bool = False,
    body_pressure_weight: float | None = None,
    pairwise_conflict_weight: float | None = None,
    funnel_hotspot_weight: float | None = None,
    min_low_conflict_candidates_per_edge: int | None = None,
    max_conflict_aware_candidates_per_edge: int | None = None,
) -> dict[str, Any]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    trials_path = output_path / "routing_trials.jsonl"
    legal_path = output_path / "legal_layers.jsonl"
    failed_path = output_path / "failed_layers.jsonl"
    exact_cover_path = output_path / "exact_cover_attempts.jsonl"
    if not resume:
        for path in [trials_path, legal_path, failed_path, exact_cover_path, output_path / "summary.json", output_path / "full_solution.json"]:
            if path.exists():
                path.unlink()
        for path in [trials_path, legal_path, failed_path, exact_cover_path]:
            path.write_text("", encoding="utf-8")

    planar_candidates = read_jsonl(planar_candidates_file)
    current_legal_records = load_legal_pool(DEFAULT_LEGAL_LAYER_FILES if legal_layer_files is None else legal_layer_files)
    existing_new_legal_records = read_jsonl(legal_path) if resume else []
    existing_failed_records = read_jsonl(failed_path) if resume else []
    existing_trial_records = read_jsonl(trials_path) if resume else []
    legal_records_for_coverage = dedupe_records_by_edge_set([*current_legal_records, *existing_new_legal_records])
    legal_edge_hashes = {edge_set_hash(record.get("edge_list", [])) for record in legal_records_for_coverage}
    failed_edge_hashes = {edge_set_hash(record.get("edge_list", [])) for record in existing_failed_records if not record.get("verify_is_legal")}
    if resume:
        failed_edge_hashes.update(
            edge_set_hash(record.get("edge_list", []))
            for record in existing_trial_records
            if not record.get("verify_is_legal")
        )
    legal_counts_before = edge_counts(legal_records_for_coverage)
    filtered_candidates = filter_candidates(planar_candidates, legal_edge_hashes=legal_edge_hashes, failed_edge_hashes=failed_edge_hashes)
    selected_candidates = select_candidates_for_routing(filtered_candidates, legal_counts_before, sample_size=sample_size, seed=seed)
    config = build_routing_config(
        config_name,
        time_limit_per_layer=time_limit_per_layer,
        max_routes_per_edge=max_routes_per_edge,
        grid_margin=grid_margin,
        pin_access_upgrade=pin_access_upgrade,
        terminal_stub_pattern_upgrade=terminal_stub_pattern_upgrade,
        body_entry_dispersion=body_entry_dispersion,
        body_channel_dispersion=body_channel_dispersion,
        conflict_aware_pruning=conflict_aware_pruning,
        coordinated_body_channel=coordinated_body_channel,
        body_skeleton_assignment=body_skeleton_assignment,
        body_pressure_weight=body_pressure_weight,
        pairwise_conflict_weight=pairwise_conflict_weight,
        funnel_hotspot_weight=funnel_hotspot_weight,
        min_low_conflict_candidates_per_edge=min_low_conflict_candidates_per_edge,
        max_conflict_aware_candidates_per_edge=max_conflict_aware_candidates_per_edge,
    )

    new_legal_records: list[dict[str, Any]] = list(existing_new_legal_records)
    failed_records: list[dict[str, Any]] = list(existing_failed_records)
    trial_records: list[dict[str, Any]] = list(existing_trial_records)
    current_legal_hashes = set(legal_edge_hashes)
    coverage_counts = Counter(legal_counts_before)

    with trials_path.open("a", encoding="utf-8") as trials_file, legal_path.open("a", encoding="utf-8") as legal_file, failed_path.open("a", encoding="utf-8") as failed_file:
        for candidate in selected_candidates:
            if edge_set_hash(candidate.get("edge_list", [])) in current_legal_hashes:
                continue
            record = solve_single_candidate(candidate, config)
            trial_records.append(record)
            trials_file.write(json.dumps(record, sort_keys=True) + "\n")
            trials_file.flush()
            if record.get("verify_is_legal"):
                current_legal_hashes.add(edge_set_hash(record.get("edge_list", [])))
                record["newly_covered_edges_after_accept"] = add_record_to_coverage(record, coverage_counts)
                record["newly_covered_edge_count_after_accept"] = len(record["newly_covered_edges_after_accept"])
                new_legal_records.append(record)
                legal_file.write(json.dumps(record, sort_keys=True) + "\n")
                legal_file.flush()
            else:
                failed_records.append(record)
                failed_file.write(json.dumps(record, sort_keys=True) + "\n")
                failed_file.flush()

    all_legal_records = dedupe_records_by_edge_set([*current_legal_records, *new_legal_records])
    exact_cover_attempts = 0
    found_full_solution = False
    if len(set(edge_counts(all_legal_records))) == len(K16_EDGE_LIST) and len(all_legal_records) >= 4:
        exact_cover_attempts = 1
        exact_solution = find_exact_cover(all_legal_records)
        exact_cover_path.write_text(json.dumps({"status": "FOUND" if exact_solution else "NOT_FOUND", "selected_layer_ids": [item.get("layer_id") for item in exact_solution] if exact_solution else []}, sort_keys=True) + "\n", encoding="utf-8")
        if exact_solution:
            found_full_solution = True
            (output_path / "full_solution.json").write_text(json.dumps({"layers": exact_solution}, indent=2), encoding="utf-8")

    summary = build_summary(
        output_dir=output_path,
        input_planar_candidate_count=len(planar_candidates),
        selected_candidate_count=len(selected_candidates),
        current_legal_records=current_legal_records,
        new_legal_records=new_legal_records,
        failed_records=failed_records,
        trial_records=trial_records,
        exact_cover_attempt_count=exact_cover_attempts,
        found_full_solution=found_full_solution,
        config=config,
        pin_access_upgrade_enabled=pin_access_upgrade,
        terminal_stub_pattern_upgrade_enabled=terminal_stub_pattern_upgrade,
        body_entry_dispersion_enabled=body_entry_dispersion,
        body_channel_dispersion_enabled=body_channel_dispersion,
        conflict_aware_pruning_enabled=conflict_aware_pruning,
        coordinated_body_channel_enabled=coordinated_body_channel,
        body_skeleton_assignment_enabled=body_skeleton_assignment,
    )
    (output_path / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        return []
    return [json.loads(line) for line in file_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_legal_pool(paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for index, path_like in enumerate(paths):
        path = Path(path_like)
        if not path.exists():
            continue
        records.extend(profile_sat._load_legal_records(path, dataset=f"legal_pool_{index}"))
    return dedupe_records_by_edge_set(records)


def dedupe_records_by_edge_set(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for record in records:
        edge_hash = edge_set_hash(record.get("edge_list", []))
        if edge_hash in seen:
            continue
        seen.add(edge_hash)
        deduped.append(dict(record, candidate_edge_set_hash=edge_hash))
    return deduped


def filter_candidates(
    candidates: Sequence[Mapping[str, Any]],
    *,
    legal_edge_hashes: set[str],
    failed_edge_hashes: set[str],
) -> list[dict[str, Any]]:
    filtered: list[dict[str, Any]] = []
    seen: set[str] = set()
    for candidate in candidates:
        edge_hash = str(candidate.get("edge_set_hash") or edge_set_hash(candidate.get("edge_list", [])))
        if edge_hash in seen or edge_hash in legal_edge_hashes or edge_hash in failed_edge_hashes:
            continue
        seen.add(edge_hash)
        filtered.append(dict(candidate, edge_set_hash=edge_hash))
    return filtered


def select_candidates_for_routing(
    candidates: Sequence[Mapping[str, Any]],
    legal_edge_counts: Mapping[str, int],
    *,
    sample_size: int,
    seed: int,
) -> list[dict[str, Any]]:
    if sample_size <= 0:
        return []
    rare_edge_counts = uncovered_edge_candidate_counts(candidates, legal_edge_counts)
    annotated = []
    for candidate in candidates:
        metrics = candidate_priority_metrics(candidate, legal_edge_counts, rare_edge_counts)
        annotated.append(dict(candidate, priority_metrics=metrics, selection_buckets=[]))

    rng = random.Random(seed)
    bucket_limit = max(1, math.ceil(sample_size / len(BUCKETS)))
    selected_by_hash: dict[str, dict[str, Any]] = {}

    def add_from_bucket(bucket_name: str, ordered: Sequence[Mapping[str, Any]], limit: int = bucket_limit) -> None:
        added = 0
        for item in ordered:
            if added >= limit:
                break
            edge_hash = str(item.get("edge_set_hash") or edge_set_hash(item.get("edge_list", [])))
            if edge_hash in selected_by_hash:
                if bucket_name not in selected_by_hash[edge_hash]["selection_buckets"]:
                    selected_by_hash[edge_hash]["selection_buckets"].append(bucket_name)
                continue
            selected = dict(item)
            selected["selection_buckets"] = [bucket_name]
            selected_by_hash[edge_hash] = selected
            added += 1
            if len(selected_by_hash) >= sample_size:
                break

    add_from_bucket("top_coverage", sorted(annotated, key=lambda item: priority_sort_key(item["priority_metrics"])))
    add_from_bucket("low_pressure", sorted(annotated, key=lambda item: (item["priority_metrics"]["estimated_vertex_pressure"], priority_sort_key(item["priority_metrics"]))))
    add_from_bucket("low_length", sorted(annotated, key=lambda item: (item["priority_metrics"]["total_manhattan_length"], item["priority_metrics"]["inter_edge_total_length"], priority_sort_key(item["priority_metrics"]))))
    add_from_bucket("mixed_diversity", diversity_ordered_candidates(annotated, rng=rng))
    add_from_bucket("rare_uncovered_edges", sorted(annotated, key=lambda item: (-item["priority_metrics"]["rare_uncovered_score"], priority_sort_key(item["priority_metrics"]))))

    if len(selected_by_hash) < sample_size:
        add_from_bucket("priority_fill", sorted(annotated, key=lambda item: priority_sort_key(item["priority_metrics"])), limit=sample_size)

    selected = list(selected_by_hash.values())
    selected.sort(key=lambda item: priority_sort_key(item["priority_metrics"]))
    return selected[:sample_size]


def candidate_priority_metrics(
    candidate: Mapping[str, Any],
    legal_edge_counts: Mapping[str, int],
    rare_edge_counts: Mapping[str, int],
) -> dict[str, Any]:
    edge_keys = {edge_key(normalize_edge(edge)) for edge in candidate.get("edge_list", [])}
    newly_covered = sorted(edge for edge in edge_keys if int(legal_edge_counts.get(edge, 0)) == 0)
    feature = candidate.get("feature_summary", {})
    rare_score = sum(1.0 / max(1, int(rare_edge_counts.get(edge, 1))) for edge in newly_covered)
    return {
        "uncovered_edges_hit": newly_covered,
        "uncovered_edges_hit_count": len(newly_covered),
        "newly_covered_edges": newly_covered,
        "newly_covered_edge_count": len(newly_covered),
        "rare_uncovered_score": rare_score,
        "estimated_vertex_pressure": int(candidate.get("estimated_vertex_pressure", feature.get("estimated_vertex_pressure", template._estimated_vertex_pressure(feature)))),
        "total_manhattan_length": int(candidate.get("total_manhattan_length", feature.get("total_manhattan_length", 0))),
        "inter_edge_total_length": int(candidate.get("inter_edge_total_length", feature.get("inter_edge_total_length", 0))),
        "long_same_row_edge_count": int(candidate.get("long_same_row_edge_count", feature.get("long_same_row_edge_count", 0))),
        "long_same_col_edge_count": int(candidate.get("long_same_col_edge_count", feature.get("long_same_col_edge_count", 0))),
    }


def priority_sort_key(metrics: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        -int(metrics.get("uncovered_edges_hit_count", 0)),
        -int(metrics.get("newly_covered_edge_count", 0)),
        -float(metrics.get("rare_uncovered_score", 0.0)),
        int(metrics.get("estimated_vertex_pressure", 0)),
        int(metrics.get("total_manhattan_length", 0)),
        int(metrics.get("inter_edge_total_length", 0)),
        int(metrics.get("long_same_row_edge_count", 0)) + int(metrics.get("long_same_col_edge_count", 0)),
    )


def uncovered_edge_candidate_counts(candidates: Sequence[Mapping[str, Any]], legal_edge_counts: Mapping[str, int]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for candidate in candidates:
        for edge in {edge_key(normalize_edge(edge)) for edge in candidate.get("edge_list", [])}:
            if int(legal_edge_counts.get(edge, 0)) == 0:
                counts[edge] += 1
    return counts


def diversity_ordered_candidates(candidates: Sequence[Mapping[str, Any]], *, rng: random.Random) -> list[Mapping[str, Any]]:
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for candidate in candidates:
        key = (str(candidate.get("profile_assignment_id")), str(candidate.get("group_partition_id")))
        groups[key].append(candidate)
    for items in groups.values():
        items.sort(key=lambda item: priority_sort_key(item["priority_metrics"]))
    keys = list(groups)
    rng.shuffle(keys)
    ordered: list[Mapping[str, Any]] = []
    while keys:
        next_keys = []
        for key in keys:
            if groups[key]:
                ordered.append(groups[key].pop(0))
            if groups[key]:
                next_keys.append(key)
        keys = next_keys
    return ordered


def solve_single_candidate(candidate: Mapping[str, Any], config: CandidateRouteConfig) -> dict[str, Any]:
    metrics = dict(candidate.get("priority_metrics") or candidate_priority_metrics(candidate, {}, {}))
    base = routing_record_base(candidate, metrics)
    template_candidate = template._build_candidate(
        source_transform=str(candidate.get("source_transform", "structural_routing")),
        radius=int(candidate.get("radius", 1) or 1),
        mutation_steps=list(candidate.get("mutation_steps", ["route_planar_structural_candidate"])),
        groups=candidate.get("groups", []),
        inter_edges=candidate.get("inter_edges", []),
        candidate_source_type=str(candidate.get("candidate_source_type", "structural_successful_profile_matching")),
        mutation_type=str(candidate.get("mutation_type", "structural_successful_profile_matching")),
        group_partition_id=str(candidate.get("group_partition_id", "")),
        inter_edge_matching_id=str(candidate.get("inter_edge_matching_id", "")),
        require_quotient_k4=False,
    )
    template_candidate["candidate_id"] = int(candidate.get("candidate_id", -1) or -1)
    template_candidate["layer_id"] = template_candidate["candidate_id"]
    structural_checks = template._fast_structural_check(template_candidate)
    route_options = {}
    if not structural_checks["valid"]:
        record = {
            **template_candidate,
            "layer_id": template_candidate["candidate_id"],
            "structural_checks": structural_checks,
            "planarity": {"is_planar": None, "skipped": True, "reason": "fast_structural_reject"},
            "cpsat_status": "STRUCTURAL_REJECT",
            "verify_is_legal": False,
            "failure_type": f"STRUCTURAL_REJECT: {structural_checks['primary_reject_reason']}",
            "solve_time": 0.0,
            "selected_route_count": 0,
        }
    else:
        edge_list = [normalize_edge(edge) for edge in template_candidate["edge_list"]]
        planarity = check_layer_planarity(edge_list, nodes=range(len(GRID_COORDS)))
        if not planarity.get("is_planar"):
            record = {
                **template_candidate,
                "layer_id": template_candidate["candidate_id"],
                "structural_checks": structural_checks,
                "planarity": planarity,
                "cpsat_status": "SKIPPED_NON_PLANAR",
                "verify_is_legal": False,
                "failure_type": "TYPE P: abstract_nonplanar_layer",
                "solve_time": 0.0,
                "selected_route_count": 0,
            }
        else:
            terminal_boxes = build_terminal_boxes(GRID_COORDS, edge_list, config)
            candidate_diagnostics: dict[str, Any] = {}
            started_at = perf_counter()
            route_options = generate_route_options_for_layer(
                edge_list,
                GRID_COORDS,
                terminal_boxes,
                config,
                candidate_diagnostics=candidate_diagnostics,
            )
            terminal_stub_compatibility_report = analyze_terminal_stub_compatibility(
                edge_list,
                route_options,
                terminal_boxes,
            )
            body_entry_compatibility_report = analyze_body_entry_compatibility(
                edge_list,
                route_options,
                terminal_boxes,
            )
            body_channel_pressure_report = analyze_body_channel_pressure(
                edge_list,
                route_options,
            )
            result = solve_route_options(
                edge_list,
                route_options,
                config,
                terminal_boxes=terminal_boxes,
                coords=GRID_COORDS,
                include_failure_diagnostics=True,
            )
            solve_time = perf_counter() - started_at
            record = {
                **template_candidate,
                "layer_id": template_candidate["candidate_id"],
                "structural_checks": structural_checks,
                "planarity": planarity,
                "cpsat_status": result.get("status"),
                "verify_is_legal": bool(result.get("verify_report", {}).get("is_legal")),
                "failure_type": _failure_type_for_result(result),
                "solve_time": solve_time,
                "selected_route_count": int(result.get("selected_route_count", 0) or 0),
                "candidate_diversity_report": candidate_diagnostics,
                "failure_report": result.get("failure_report", {}),
                "terminal_stub_compatibility_report": terminal_stub_compatibility_report,
                "body_entry_compatibility_report": body_entry_compatibility_report,
                "body_channel_pressure_report": body_channel_pressure_report,
            }
    merged = {**record, **base}
    merged["cpsat_status"] = record.get("cpsat_status")
    merged["verify_is_legal"] = bool(record.get("verify_is_legal"))
    merged["strict_verifier_passed"] = bool(record.get("verify_is_legal"))
    merged["failure_type"] = record.get("failure_type")
    merged["solve_time"] = float(record.get("solve_time", 0.0) or 0.0)
    merged["selected_route_count"] = int(record.get("selected_route_count", 0) or 0)
    merged["structural_checks"] = record.get("structural_checks", base.get("structural_checks"))
    merged["planarity"] = record.get("planarity")
    merged["pin_escape_family_counts"] = pin_escape_family_counts(route_options)
    merged["terminal_escape_depth_histogram"] = terminal_escape_depth_histogram(route_options)
    merged["terminal_pattern_family_counts"] = terminal_pattern_family_counts(route_options)
    merged["terminal_pattern_retention_ratio"] = terminal_pattern_retention_ratio(merged.get("candidate_diversity_report", {}))
    merged["body_entry_family_counts"] = body_entry_family_counts(route_options)
    merged["body_entry_pattern_retention_ratio"] = body_entry_pattern_retention_ratio(merged.get("candidate_diversity_report", {}))
    merged["body_channel_family_counts"] = body_channel_family_counts(route_options)
    merged["body_channel_retention_ratio"] = body_channel_retention_ratio(merged.get("candidate_diversity_report", {}))
    if "terminal_stub_compatibility_report" not in merged and route_options:
        merged["terminal_stub_compatibility_report"] = analyze_terminal_stub_compatibility(
            [normalize_edge(edge) for edge in merged.get("edge_list", [])],
            route_options,
            build_terminal_boxes(GRID_COORDS, [normalize_edge(edge) for edge in merged.get("edge_list", [])], config),
        )
    if "body_entry_compatibility_report" not in merged and route_options:
        merged["body_entry_compatibility_report"] = analyze_body_entry_compatibility(
            [normalize_edge(edge) for edge in merged.get("edge_list", [])],
            route_options,
            build_terminal_boxes(GRID_COORDS, [normalize_edge(edge) for edge in merged.get("edge_list", [])], config),
        )
    return merged


def routing_record_base(candidate: Mapping[str, Any], metrics: Mapping[str, Any]) -> dict[str, Any]:
    edge_list = [edge_to_json(edge) for edge in candidate.get("edge_list", [])]
    return {
        "candidate_id": candidate.get("candidate_id"),
        "layer_id": candidate.get("layer_id", candidate.get("candidate_id")),
        "candidate_source_type": candidate.get("candidate_source_type"),
        "mutation_type": candidate.get("mutation_type"),
        "group_partition_id": candidate.get("group_partition_id"),
        "profile_assignment_id": candidate.get("profile_assignment_id"),
        "profile_assignment_index": candidate.get("profile_assignment_index"),
        "inter_edge_matching_id": candidate.get("inter_edge_matching_id"),
        "edge_set_hash": str(candidate.get("edge_set_hash") or edge_set_hash(edge_list)),
        "edge_list": edge_list,
        "groups": candidate.get("groups", []),
        "inter_edges": candidate.get("inter_edges", []),
        "feature_summary": candidate.get("feature_summary", {}),
        "estimated_vertex_pressure": metrics.get("estimated_vertex_pressure"),
        "total_manhattan_length": metrics.get("total_manhattan_length"),
        "inter_edge_total_length": metrics.get("inter_edge_total_length"),
        "long_same_row_edge_count": metrics.get("long_same_row_edge_count"),
        "long_same_col_edge_count": metrics.get("long_same_col_edge_count"),
        "priority_metrics": dict(metrics),
        "selection_buckets": list(candidate.get("selection_buckets", [])),
        "newly_covered_edges": list(metrics.get("newly_covered_edges", [])),
        "newly_covered_edge_count": int(metrics.get("newly_covered_edge_count", 0)),
        "uncovered_edges_hit_count": int(metrics.get("uncovered_edges_hit_count", 0)),
    }


def build_routing_config(
    config_name: str,
    *,
    time_limit_per_layer: float | None = None,
    max_routes_per_edge: int | None = None,
    grid_margin: int | None = None,
    pin_access_upgrade: bool = False,
    terminal_stub_pattern_upgrade: bool = False,
    body_entry_dispersion: bool = False,
    body_channel_dispersion: bool = False,
    conflict_aware_pruning: bool = False,
    coordinated_body_channel: bool = False,
    body_skeleton_assignment: bool = False,
    body_pressure_weight: float | None = None,
    pairwise_conflict_weight: float | None = None,
    funnel_hotspot_weight: float | None = None,
    min_low_conflict_candidates_per_edge: int | None = None,
    max_conflict_aware_candidates_per_edge: int | None = None,
) -> CandidateRouteConfig:
    if config_name not in CONFIG_PRESETS:
        raise ValueError(f"unknown config: {config_name}")
    preset = CONFIG_PRESETS[config_name]
    return CandidateRouteConfig(
        config_name=f"Stage 6C.8 structural routing {config_name}",
        max_routes_per_edge=int(
            max_routes_per_edge
            if max_routes_per_edge is not None
            else (16 if body_entry_dispersion and config_name == "quick" else 24 if terminal_stub_pattern_upgrade and config_name == "quick" else preset["max_routes_per_edge"])
        ),
        grid_margin=int(grid_margin if grid_margin is not None else preset["grid_margin"]),
        outer_margin_levels=3,
        port_slack=0,
        force_port_pair_enumeration=True,
        time_limit_seconds=float(
            time_limit_per_layer
            if time_limit_per_layer is not None
            else (2.0 if terminal_stub_pattern_upgrade and config_name == "quick" else preset["time_limit"])
        ),
        num_workers=8,
        run_optimization_after_feasible=False,
        enable_pin_access_upgrade=pin_access_upgrade,
        preserve_pin_access_families_in_pruning=pin_access_upgrade,
        enable_terminal_stub_pattern_generation=terminal_stub_pattern_upgrade,
        preserve_terminal_pattern_candidates_in_pruning=terminal_stub_pattern_upgrade,
        terminal_escape_pattern_count_per_node=2 if body_channel_dispersion and config_name == "quick" else 3 if body_entry_dispersion and config_name == "quick" else 4 if config_name == "quick" else 8,
        terminal_lane_depths=(1, 2, 3) if config_name == "quick" else (1, 2, 3, 4),
        enable_body_entry_dispersion=body_entry_dispersion,
        preserve_body_entry_patterns_in_pruning=body_entry_dispersion,
        body_entry_lane_depths=(2,) if body_channel_dispersion and config_name == "quick" else (2, 4) if config_name == "quick" else (2, 3, 4, 5),
        body_entry_lane_offsets=(1,) if body_channel_dispersion and config_name == "quick" else (1, 2) if config_name == "quick" else (1, 2, 3),
        enable_body_channel_dispersion=body_channel_dispersion,
        body_channel_offsets=(2, 4) if config_name == "quick" else (2, 4, 6, 8),
        body_channel_depths=(1, 2) if config_name == "quick" else (1, 2, 3),
        preserve_body_channel_families_in_pruning=body_channel_dispersion,
        min_body_channel_patterns_per_edge=2,
        max_body_channel_candidates_per_edge=8 if config_name == "quick" else 32,
        enable_conflict_aware_pruning=conflict_aware_pruning,
        preserve_low_conflict_body_channel_candidates=conflict_aware_pruning,
        min_low_conflict_candidates_per_edge=int(
            min_low_conflict_candidates_per_edge
            if min_low_conflict_candidates_per_edge is not None
            else (4 if config_name == "quick" else 8)
        ),
        max_conflict_aware_candidates_per_edge=int(
            max_conflict_aware_candidates_per_edge
            if max_conflict_aware_candidates_per_edge is not None
            else (12 if config_name == "quick" else 40)
        ),
        body_pressure_weight=float(body_pressure_weight if body_pressure_weight is not None else 1.0),
        pairwise_conflict_weight=float(pairwise_conflict_weight if pairwise_conflict_weight is not None else 2.0),
        funnel_hotspot_weight=float(funnel_hotspot_weight if funnel_hotspot_weight is not None else 3.0),
        enable_coordinated_body_channel_assignment=coordinated_body_channel,
        preserve_lane_assignment_candidates_in_pruning=coordinated_body_channel,
        max_lane_assignments_per_layer=1,
        lane_assignment_strategy="greedy",
        lane_capacity_penalty=2.0,
        funnel_reuse_penalty=2.0,
        body_vertex_reuse_penalty=2.0,
        enable_body_skeleton_assignment=body_skeleton_assignment,
        max_skeletons_per_edge=12 if config_name == "quick" else 20,
        preserve_body_skeleton_candidates_in_pruning=body_skeleton_assignment,
    )


def build_summary(
    *,
    output_dir: Path,
    input_planar_candidate_count: int,
    selected_candidate_count: int,
    current_legal_records: Sequence[Mapping[str, Any]],
    new_legal_records: Sequence[Mapping[str, Any]],
    failed_records: Sequence[Mapping[str, Any]],
    trial_records: Sequence[Mapping[str, Any]],
    exact_cover_attempt_count: int,
    found_full_solution: bool,
    config: CandidateRouteConfig,
    pin_access_upgrade_enabled: bool = False,
    terminal_stub_pattern_upgrade_enabled: bool = False,
    body_entry_dispersion_enabled: bool = False,
    body_channel_dispersion_enabled: bool = False,
    conflict_aware_pruning_enabled: bool = False,
    coordinated_body_channel_enabled: bool = False,
    body_skeleton_assignment_enabled: bool = False,
) -> dict[str, Any]:
    before_edges = set(edge_counts(current_legal_records))
    after_records = dedupe_records_by_edge_set([*current_legal_records, *new_legal_records])
    after_edges = set(edge_counts(after_records))
    failure_histogram = Counter(str(record.get("failure_type")) for record in failed_records if record.get("failure_type"))
    new_unique_hashes = {edge_set_hash(record.get("edge_list", [])) for record in new_legal_records}
    current_hashes = {edge_set_hash(record.get("edge_list", [])) for record in current_legal_records}
    return {
        "output_dir": str(output_dir),
        "input_planar_candidate_count": input_planar_candidate_count,
        "selected_candidate_count": selected_candidate_count,
        "tested_layer_count": len(trial_records),
        "completed_candidate_count": sum(1 for record in trial_records if not record.get("routing_timeout")),
        "timeout_candidate_count": sum(1 for record in trial_records if record.get("routing_timeout")),
        "legal_layer_count": len(new_legal_records),
        "mutated_legal_count": sum(1 for record in new_legal_records if record.get("candidate_source_type") != "seed"),
        "new_legal_layer_count": len(new_unique_hashes - current_hashes),
        "pin_access_upgrade_enabled": pin_access_upgrade_enabled,
        "terminal_stub_pattern_upgrade_enabled": terminal_stub_pattern_upgrade_enabled,
        "body_entry_dispersion_enabled": body_entry_dispersion_enabled,
        "body_channel_dispersion_enabled": body_channel_dispersion_enabled,
        "conflict_aware_pruning_enabled": conflict_aware_pruning_enabled,
        "coordinated_body_channel_enabled": coordinated_body_channel_enabled,
        "body_skeleton_assignment_enabled": body_skeleton_assignment_enabled,
        "pin_escape_family_counts": aggregate_counter(trial_records, "pin_escape_family_counts"),
        "terminal_escape_depth_histogram": aggregate_counter(trial_records, "terminal_escape_depth_histogram"),
        "terminal_pattern_family_counts": aggregate_counter(trial_records, "terminal_pattern_family_counts"),
        "terminal_pattern_retention_ratio": average_numeric(trial_records, "terminal_pattern_retention_ratio"),
        "body_entry_family_counts": aggregate_counter(trial_records, "body_entry_family_counts"),
        "body_entry_pattern_retention_ratio": average_numeric(trial_records, "body_entry_pattern_retention_ratio"),
        "body_channel_family_counts": aggregate_counter(trial_records, "body_channel_family_counts"),
        "body_channel_retention_ratio": average_numeric(trial_records, "body_channel_retention_ratio"),
        "lane_assignment_count": lane_assignment_count(trial_records),
        "average_lane_conflict_score": average_coordinated_numeric(trial_records, "estimated_lane_conflict_score"),
        "average_funnel_conflict_score": average_coordinated_numeric(trial_records, "estimated_funnel_conflict_score"),
        "overloaded_lane_count": overloaded_lane_count(trial_records),
        "body_channel_lane_usage_histogram": aggregate_lane_usage_histogram(trial_records),
        "macro_feasible_count": macro_status_count(trial_records, {"OPTIMAL", "FEASIBLE"}),
        "macro_infeasible_count": macro_status_count(trial_records, {"INFEASIBLE"}),
        "macro_unknown_count": macro_status_count(trial_records, {"UNKNOWN", ""}),
        "average_macro_max_assignable_edge_count": average_body_skeleton_numeric(trial_records, "macro_max_assignable_edge_count"),
        "average_macro_objective_score": average_body_skeleton_numeric(trial_records, "macro_objective_score"),
        "average_body_pressure_score_before": average_candidate_report_numeric(trial_records, "average_raw_body_pressure_score"),
        "average_body_pressure_score_after": average_candidate_report_numeric(trial_records, "average_final_body_pressure_score"),
        "average_pairwise_conflict_before": average_candidate_report_numeric(trial_records, "average_raw_pairwise_conflict"),
        "average_pairwise_conflict_after": average_candidate_report_numeric(trial_records, "average_final_pairwise_conflict"),
        "average_funnel_hotspot_before": average_candidate_report_numeric(trial_records, "average_raw_funnel_pressure"),
        "average_funnel_hotspot_after": average_candidate_report_numeric(trial_records, "average_final_funnel_pressure"),
        "unique_body_channel_pattern_count": unique_body_channel_pattern_count(trial_records),
        "edges_without_body_channel_family": edges_without_body_channel_family(trial_records),
        "top_body_channel_hotspots_after": top_body_channel_hotspots(trial_records),
        "top_body_vertex_hotspots_after": top_body_vertex_hotspots(trial_records),
        "grid_vertices_only_infeasible_count": resource_status_count(trial_records, "grid_vertices_only", "INFEASIBLE"),
        "body_grid_edges_only_infeasible_count": resource_status_count(trial_records, "body_grid_edges_only", "INFEASIBLE"),
        "average_max_routable_subset_count": average_numeric(trial_records, "max_routable_subset_count"),
        "local_stub_feasible_candidate_count": sum(1 for record in trial_records if _all_local_stub_nodes_feasible(record)),
        "local_stub_infeasible_candidate_count": sum(1 for record in trial_records if record.get("terminal_stub_compatibility_report") and not _all_local_stub_nodes_feasible(record)),
        "deficient_node_count": sum(len(record.get("terminal_stub_compatibility_report", {}).get("deficient_nodes", [])) for record in trial_records),
        "average_local_stub_feasible_node_ratio": average_local_stub_feasible_node_ratio(trial_records),
        "local_body_entry_feasible_candidate_count": sum(1 for record in trial_records if _all_body_entry_nodes_feasible(record)),
        "local_body_entry_infeasible_candidate_count": sum(1 for record in trial_records if record.get("body_entry_compatibility_report") and not _all_body_entry_nodes_feasible(record)),
        "average_body_entry_feasible_node_ratio": average_body_entry_feasible_node_ratio(trial_records),
        "top_body_entry_vertices_after": top_body_entry_vertices(trial_records),
        "terminal_to_body_funnel_hotspot_count_after": terminal_to_body_funnel_hotspot_count(trial_records),
        "body_entry_merge_hotspot_count_after": body_entry_merge_hotspot_count(trial_records),
        "pin_access_upgrade_touched_candidate_count": sum(
            1 for record in trial_records if sum(int(value) for value in record.get("pin_escape_family_counts", {}).values()) > 0
        ),
        "pin_access_upgrade_touched_candidate_ratio": (
            sum(1 for record in trial_records if sum(int(value) for value in record.get("pin_escape_family_counts", {}).values()) > 0) / len(trial_records)
            if trial_records
            else 0.0
        ),
        "legal_layer_count_before_upgrade": 0 if pin_access_upgrade_enabled else len(new_legal_records),
        "legal_layer_count_after_upgrade": len(new_legal_records),
        "legal_layer_count_before": 0 if (pin_access_upgrade_enabled or terminal_stub_pattern_upgrade_enabled or body_entry_dispersion_enabled) else len(new_legal_records),
        "legal_layer_count_after": len(new_legal_records),
        "unique_legal_edge_count_before": len(before_edges),
        "unique_legal_edge_count_after": len(after_edges),
        "newly_covered_edge_count_total": len(after_edges - before_edges),
        "legal_edge_coverage_ratio_before": len(before_edges) / len(K16_EDGE_LIST),
        "legal_edge_coverage_ratio_after": len(after_edges) / len(K16_EDGE_LIST),
        "uncovered_edges_after": sorted(all_edge_keys() - after_edges),
        "failure_type_histogram": dict(sorted(failure_histogram.items())),
        "best_legal_candidates_by_new_coverage": summarize_best_records(new_legal_records, legal=True),
        "best_failed_candidates_by_priority": summarize_best_records(failed_records, legal=False),
        "coverage_stalled": len(after_edges) == len(before_edges),
        "exact_cover_possible_by_coverage": len(after_edges) == len(K16_EDGE_LIST) and len(after_records) >= 4,
        "exact_cover_attempt_count": exact_cover_attempt_count,
        "found_full_solution": found_full_solution,
        "config": {
            "config_name": config.config_name,
            "max_routes_per_edge": config.max_routes_per_edge,
            "grid_margin": config.grid_margin,
            "time_limit_seconds": config.time_limit_seconds,
        },
    }


def aggregate_counter(records: Sequence[Mapping[str, Any]], key: str) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for record in records:
        counts.update({str(item_key): int(value) for item_key, value in record.get(key, {}).items()})
    return dict(sorted(counts.items()))


def average_numeric(records: Sequence[Mapping[str, Any]], key: str) -> float:
    values = [float(record.get(key, 0.0) or 0.0) for record in records if key in record]
    return sum(values) / len(values) if values else 0.0


def average_candidate_report_numeric(records: Sequence[Mapping[str, Any]], key: str) -> float:
    values: list[float] = []
    for record in records:
        report = record.get("candidate_diversity_report", {})
        if not isinstance(report, Mapping):
            continue
        if key in report:
            values.append(float(report.get(key, 0.0) or 0.0))
    return sum(values) / len(values) if values else 0.0


def _all_local_stub_nodes_feasible(record: Mapping[str, Any]) -> bool:
    report = record.get("terminal_stub_compatibility_report", {})
    feasible_by_node = report.get("local_stub_feasible_by_node", {}) if isinstance(report, Mapping) else {}
    return bool(feasible_by_node) and all(bool(value) for value in feasible_by_node.values())


def _all_body_entry_nodes_feasible(record: Mapping[str, Any]) -> bool:
    report = record.get("body_entry_compatibility_report", {})
    feasible_by_node = report.get("local_body_entry_feasible_by_node", {}) if isinstance(report, Mapping) else {}
    return bool(feasible_by_node) and all(bool(value) for value in feasible_by_node.values())


def average_local_stub_feasible_node_ratio(records: Sequence[Mapping[str, Any]]) -> float:
    ratios: list[float] = []
    for record in records:
        report = record.get("terminal_stub_compatibility_report", {})
        feasible_by_node = report.get("local_stub_feasible_by_node", {}) if isinstance(report, Mapping) else {}
        if not feasible_by_node:
            continue
        values = [bool(value) for value in feasible_by_node.values()]
        ratios.append(sum(1 for value in values if value) / len(values))
    return sum(ratios) / len(ratios) if ratios else 0.0


def average_body_entry_feasible_node_ratio(records: Sequence[Mapping[str, Any]]) -> float:
    ratios: list[float] = []
    for record in records:
        report = record.get("body_entry_compatibility_report", {})
        feasible_by_node = report.get("local_body_entry_feasible_by_node", {}) if isinstance(report, Mapping) else {}
        if not feasible_by_node:
            continue
        values = [bool(value) for value in feasible_by_node.values()]
        ratios.append(sum(1 for value in values if value) / len(values))
    return sum(ratios) / len(ratios) if ratios else 0.0


def top_body_entry_vertices(records: Sequence[Mapping[str, Any]], limit: int = 10) -> list[dict[str, Any]]:
    counts: Counter[str] = Counter()
    for record in records:
        report = record.get("body_entry_compatibility_report", {})
        for conflict in report.get("top_body_entry_conflicts", []) if isinstance(report, Mapping) else []:
            vertex = conflict.get("body_entry_vertex")
            if vertex:
                counts[str(tuple(vertex))] += int(conflict.get("usage_count", 1) or 1)
    return [{"body_entry_vertex": key, "usage_count": value} for key, value in counts.most_common(limit)]


def terminal_to_body_funnel_hotspot_count(records: Sequence[Mapping[str, Any]]) -> int:
    return sum(
        1
        for record in records
        for conflict in record.get("body_entry_compatibility_report", {}).get("top_body_entry_conflicts", [])
        if conflict.get("conflict_type") in {None, "", "TERMINAL_TO_BODY_FUNNEL_HOTSPOT"}
    )


def body_entry_merge_hotspot_count(records: Sequence[Mapping[str, Any]]) -> int:
    return sum(
        1
        for record in records
        for conflict in record.get("body_entry_compatibility_report", {}).get("top_body_entry_conflicts", [])
        if conflict.get("conflict_type") == "BODY_ENTRY_MERGE_HOTSPOT"
    )


def pin_escape_family_counts(route_options_by_edge: Mapping[Edge, Sequence[Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for options in route_options_by_edge.values():
        for option in options:
            family = str(getattr(option, "route_family", ""))
            if (
                family.startswith("PIN_")
                or family.startswith("LENGTH20_TERMINAL_ESCAPE")
                or family.startswith("LENGTH30_TERMINAL_ESCAPE")
                or family == "LONG_EDGE_PIN_FANOUT"
            ):
                counts[family] += 1
    return dict(sorted(counts.items()))


def terminal_escape_depth_histogram(route_options_by_edge: Mapping[Edge, Sequence[Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for options in route_options_by_edge.values():
        for option in options:
            depth = int(getattr(option, "terminal_escape_depth", 0) or 0)
            family = str(getattr(option, "route_family", ""))
            if depth > 0 and (
                family.startswith("PIN_")
                or family.startswith("LENGTH20_TERMINAL_ESCAPE")
                or family.startswith("LENGTH30_TERMINAL_ESCAPE")
                or family == "LONG_EDGE_PIN_FANOUT"
            ):
                counts[str(depth)] += 1
    return dict(sorted(counts.items(), key=lambda item: int(item[0])))


def terminal_pattern_family_counts(route_options_by_edge: Mapping[Edge, Sequence[Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for options in route_options_by_edge.values():
        for option in options:
            pattern = str(getattr(option, "terminal_pattern_type", "") or getattr(option, "route_family", ""))
            if pattern.startswith("TERMINAL_PATTERN_") or getattr(option, "terminal_pattern_id", ""):
                counts[pattern] += 1
    return dict(sorted(counts.items()))


def terminal_pattern_retention_ratio(candidate_report: Mapping[str, Any]) -> float:
    raw_count = 0
    final_count = 0
    for edge_report in candidate_report.get("edges", []):
        raw_count += int(edge_report.get("raw_terminal_pattern_count", 0) or 0)
        final_count += int(edge_report.get("final_terminal_pattern_count", 0) or 0)
    return final_count / raw_count if raw_count else 0.0


def body_entry_family_counts(route_options_by_edge: Mapping[Edge, Sequence[Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for options in route_options_by_edge.values():
        for option in options:
            family = str(getattr(option, "route_family", ""))
            if family.startswith("BODY_ENTRY_") or family.startswith("FUNNEL_SPLIT") or family.startswith("ENTRY_MERGE") or getattr(option, "body_entry_pattern_id", ""):
                counts[family] += 1
    return dict(sorted(counts.items()))


def body_entry_pattern_retention_ratio(candidate_report: Mapping[str, Any]) -> float:
    raw_count = 0
    final_count = 0
    for edge_report in candidate_report.get("edges", []):
        raw_count += int(edge_report.get("raw_body_entry_pattern_count", 0) or 0)
        final_count += int(edge_report.get("final_body_entry_pattern_count", 0) or 0)
    return final_count / raw_count if raw_count else 0.0


def body_channel_family_counts(route_options_by_edge: Mapping[Edge, Sequence[Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for options in route_options_by_edge.values():
        for option in options:
            family = str(getattr(option, "body_channel_family", "") or getattr(option, "route_family", ""))
            if (
                getattr(option, "body_channel_id", "")
                or family.startswith("BODY_CHANNEL_")
                or family.startswith("MIDGRID_")
                or family.startswith("COORDINATED_BODY_CHANNEL")
                or family == "LONG_EDGE_BODY_CHANNEL"
            ):
                counts[family] += 1
    return dict(sorted(counts.items()))


def body_channel_retention_ratio(candidate_report: Mapping[str, Any]) -> float:
    raw_count = 0
    final_count = 0
    for edge_report in candidate_report.get("edges", []):
        raw_count += int(edge_report.get("raw_body_channel_pattern_count", 0) or 0)
        final_count += int(edge_report.get("final_body_channel_pattern_count", 0) or 0)
    return final_count / raw_count if raw_count else 0.0


def coordinated_report(record: Mapping[str, Any]) -> Mapping[str, Any]:
    report = record.get("candidate_diversity_report", {})
    if not isinstance(report, Mapping):
        return {}
    coordinated = report.get("coordinated_body_channel", {})
    return coordinated if isinstance(coordinated, Mapping) else {}


def lane_assignment_count(records: Sequence[Mapping[str, Any]]) -> int:
    ids = {
        str(coordinated_report(record).get("lane_assignment_id", ""))
        for record in records
        if coordinated_report(record).get("lane_assignment_id")
    }
    return len(ids)


def average_coordinated_numeric(records: Sequence[Mapping[str, Any]], key: str) -> float:
    values = [float(coordinated_report(record).get(key, 0.0) or 0.0) for record in records if key in coordinated_report(record)]
    return sum(values) / len(values) if values else 0.0


def overloaded_lane_count(records: Sequence[Mapping[str, Any]]) -> int:
    return sum(len(coordinated_report(record).get("overloaded_lanes", []) or []) for record in records)


def aggregate_lane_usage_histogram(records: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for record in records:
        counts.update({str(key): int(value) for key, value in coordinated_report(record).get("lane_usage_histogram", {}).items()})
    return dict(sorted(counts.items()))


def body_skeleton_report(record: Mapping[str, Any]) -> Mapping[str, Any]:
    report = record.get("candidate_diversity_report", {})
    if not isinstance(report, Mapping):
        return {}
    skeleton = report.get("body_skeleton_assignment", {})
    return skeleton if isinstance(skeleton, Mapping) else {}


def macro_status_count(records: Sequence[Mapping[str, Any]], statuses: set[str]) -> int:
    normalized = {status.upper() for status in statuses}
    count = 0
    for record in records:
        status = str(body_skeleton_report(record).get("macro_status", "")).upper()
        if status in normalized:
            count += 1
    return count


def average_body_skeleton_numeric(records: Sequence[Mapping[str, Any]], key: str) -> float:
    values = [float(body_skeleton_report(record).get(key, 0.0) or 0.0) for record in records if key in body_skeleton_report(record)]
    return sum(values) / len(values) if values else 0.0


def unique_body_channel_pattern_count(records: Sequence[Mapping[str, Any]]) -> int:
    ids = set()
    for record in records:
        report = record.get("candidate_diversity_report", {})
        for edge_report in report.get("edges", []) if isinstance(report, Mapping) else []:
            for signature in edge_report.get("final_body_channel_signatures", []):
                if signature.get("body_channel_id"):
                    ids.add(str(signature["body_channel_id"]))
    return len(ids)


def edges_without_body_channel_family(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    missing = []
    for record in records:
        report = record.get("candidate_diversity_report", {})
        for edge_report in report.get("edges", []) if isinstance(report, Mapping) else []:
            if int(edge_report.get("final_body_channel_pattern_count", 0) or 0) == 0:
                missing.append({"candidate_id": record.get("candidate_id"), "edge": edge_report.get("edge", [])})
    return missing[:50]


def top_body_channel_hotspots(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    counts: Counter[str] = Counter()
    for record in records:
        report = record.get("body_channel_pressure_report", {})
        for item in report.get("top_body_channel_hotspots", []) if isinstance(report, Mapping) else []:
            counts[str(item.get("body_channel_id", ""))] += int(item.get("usage_count", 0) or 0)
    return [{"body_channel_id": key, "usage_count": count} for key, count in counts.most_common(20)]


def top_body_vertex_hotspots(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    counts: Counter[tuple[int, int]] = Counter()
    for record in records:
        report = record.get("body_channel_pressure_report", {})
        for item in report.get("top_body_vertex_hotspots", []) if isinstance(report, Mapping) else []:
            vertex = item.get("body_vertex", [])
            if len(vertex) == 2:
                counts[(int(vertex[0]), int(vertex[1]))] += int(item.get("usage_count", 0) or 0)
    return [{"body_vertex": list(vertex), "usage_count": count} for vertex, count in counts.most_common(20)]


def resource_status_count(records: Sequence[Mapping[str, Any]], key: str, status: str) -> int:
    count = 0
    for record in records:
        report = record.get("failure_report", {})
        resource = report.get("resource_relaxation_status", {}) if isinstance(report, Mapping) else {}
        if str(resource.get(key, "")) == status:
            count += 1
    return count


def _failure_type_for_result(result: Mapping[str, Any]) -> str | None:
    if result.get("status") in {"OPTIMAL", "FEASIBLE"} and result.get("verify_report", {}).get("is_legal"):
        return None
    if result.get("status") in {"OPTIMAL", "FEASIBLE"}:
        return "VERIFY_ILLEGAL"
    failure_report = result.get("failure_report") or {}
    if isinstance(failure_report, Mapping) and failure_report.get("failure_type"):
        return str(failure_report["failure_type"])
    return str(result.get("status", "UNKNOWN_FAILURE"))


def summarize_best_records(records: Sequence[Mapping[str, Any]], *, legal: bool) -> list[dict[str, Any]]:
    if legal:
        ordered = sorted(records, key=lambda record: (-int(record.get("newly_covered_edge_count_after_accept", record.get("newly_covered_edge_count", 0))), record.get("edge_set_hash", "")))
    else:
        ordered = sorted(records, key=lambda record: priority_sort_key(record.get("priority_metrics", {})))
    return [
        {
            "candidate_id": record.get("candidate_id"),
            "edge_set_hash": record.get("edge_set_hash"),
            "newly_covered_edge_count": record.get("newly_covered_edge_count_after_accept", record.get("newly_covered_edge_count", 0)),
            "uncovered_edges_hit_count": record.get("uncovered_edges_hit_count", 0),
            "selection_buckets": record.get("selection_buckets", []),
            "cpsat_status": record.get("cpsat_status"),
            "failure_type": record.get("failure_type"),
        }
        for record in ordered[:10]
    ]


def add_record_to_coverage(record: Mapping[str, Any], edge_counts_map: Counter[str]) -> list[str]:
    newly_covered = []
    for edge in record.get("edge_list", []):
        key = edge_key(normalize_edge(edge))
        if edge_counts_map.get(key, 0) == 0:
            newly_covered.append(key)
        edge_counts_map[key] += 1
    return sorted(newly_covered)


def edge_counts(records: Sequence[Mapping[str, Any]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for record in records:
        for edge in record.get("edge_list", []):
            counts[edge_key(normalize_edge(edge))] += 1
    return counts


def find_exact_cover(legal_records: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]] | None:
    target = all_edge_keys()
    edge_sets = [{edge_key(normalize_edge(edge)) for edge in record.get("edge_list", [])} for record in legal_records]

    def backtrack(start: int, selected: list[int], covered: set[str]) -> list[int] | None:
        if len(selected) == 4:
            return selected if covered == target else None
        if len(target - covered) > (4 - len(selected)) * 30:
            return None
        for index in range(start, len(edge_sets)):
            edges = edge_sets[index]
            if covered & edges:
                continue
            result = backtrack(index + 1, [*selected, index], covered | edges)
            if result is not None:
                return result
        return None

    selected_indexes = backtrack(0, [], set())
    return [legal_records[index] for index in selected_indexes] if selected_indexes else None


def all_edge_keys() -> set[str]:
    return {edge_key(edge) for edge in K16_EDGE_LIST}


def edge_set_hash(edge_list: Sequence[Sequence[int]]) -> str:
    return "|".join(edge_key(normalize_edge(edge)) for edge in sorted(normalize_edge(edge) for edge in edge_list))


def normalize_edge(edge: Sequence[int]) -> Edge:
    left, right = int(edge[0]), int(edge[1])
    return (left, right) if left <= right else (right, left)


def edge_to_json(edge: Sequence[int]) -> list[int]:
    left, right = normalize_edge(edge)
    return [left, right]


def edge_key(edge: Edge) -> str:
    return f"({edge[0]},{edge[1]})"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Targeted routing triage for planar structural candidates.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--config", choices=sorted(CONFIG_PRESETS), default=None)
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "legal_layer_pool" / "structural_routing")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--time-limit-per-layer", type=float, default=None)
    parser.add_argument("--max-routes-per-edge", type=int, default=None)
    parser.add_argument("--grid-margin", type=int, default=None)
    parser.add_argument("--pin-access-upgrade", action="store_true")
    parser.add_argument("--terminal-stub-pattern-upgrade", action="store_true")
    parser.add_argument("--body-entry-dispersion", action="store_true")
    parser.add_argument("--body-channel-dispersion", action="store_true")
    parser.add_argument("--coordinated-body-channel", action="store_true")
    parser.add_argument("--body-skeleton-assignment", action="store_true")
    parser.add_argument("--conflict-aware-pruning", action="store_true")
    parser.add_argument("--planar-candidates-file", type=Path, default=DEFAULT_PLANAR_CANDIDATES)
    parser.add_argument("--legal-layer-file", action="append", dest="legal_layer_files", type=Path, default=None)
    return parser.parse_args(argv)


def main(args: argparse.Namespace | None = None) -> dict[str, Any]:
    parsed = args or parse_args()
    quick = bool(parsed.quick)
    config_name = parsed.config or ("quick" if quick else "medium")
    body_channel_dispersion = bool(getattr(parsed, "body_channel_dispersion", False))
    body_entry_dispersion = bool(getattr(parsed, "body_entry_dispersion", False))
    terminal_stub_pattern_upgrade = bool(getattr(parsed, "terminal_stub_pattern_upgrade", False))
    sample_size = parsed.sample_size if parsed.sample_size is not None else (1 if quick and body_channel_dispersion else 3 if quick and body_entry_dispersion else 10 if quick and terminal_stub_pattern_upgrade else 50 if quick else 150)
    return run_targeted_structural_routing(
        planar_candidates_file=getattr(parsed, "planar_candidates_file", DEFAULT_PLANAR_CANDIDATES),
        legal_layer_files=parsed.legal_layer_files if getattr(parsed, "legal_layer_files", None) is not None else DEFAULT_LEGAL_LAYER_FILES,
        output_dir=getattr(parsed, "output_dir", ROOT / "outputs" / "legal_layer_pool" / "structural_routing"),
        sample_size=sample_size,
        config_name=config_name,
        seed=getattr(parsed, "seed", 0),
        resume=bool(getattr(parsed, "resume", False)),
        time_limit_per_layer=getattr(parsed, "time_limit_per_layer", None),
        max_routes_per_edge=getattr(parsed, "max_routes_per_edge", None),
        grid_margin=getattr(parsed, "grid_margin", None),
        pin_access_upgrade=bool(getattr(parsed, "pin_access_upgrade", False) or quick),
        terminal_stub_pattern_upgrade=terminal_stub_pattern_upgrade,
        body_entry_dispersion=body_entry_dispersion,
        body_channel_dispersion=body_channel_dispersion,
        conflict_aware_pruning=bool(getattr(parsed, "conflict_aware_pruning", False)),
        coordinated_body_channel=bool(getattr(parsed, "coordinated_body_channel", False)),
        body_skeleton_assignment=bool(getattr(parsed, "body_skeleton_assignment", False)),
    )


if __name__ == "__main__":
    main()
