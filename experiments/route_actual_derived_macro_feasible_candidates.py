from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import route_planar_structural_candidates as structural  # noqa: E402
from k16_router.problem import GRID_COORDS, K16_EDGE_LIST  # noqa: E402
from k16_router.route_generation import (  # noqa: E402
    diagnose_template_generated_skeleton_route_failure,
    generate_route_options_for_layer,
    make_template_generated_skeleton_route_options,
)
from k16_router.cpsat_router import solve_route_options  # noqa: E402
from k16_router.terminal import build_terminal_boxes  # noqa: E402

DEFAULT_MACRO_FEASIBLE = ROOT / "outputs" / "legal_layer_pool" / "body_skeleton_scan_actual_derived_full" / "macro_feasible_candidates.jsonl"
DEFAULT_PLANAR_CANDIDATES = ROOT / "outputs" / "legal_layer_pool" / "structural_coverage" / "planar_structural_candidates.jsonl"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "legal_layer_pool" / "actual_derived_macro_routing"
DEFAULT_TEMPLATE_FILE = ROOT / "outputs" / "legal_layer_pool" / "body_skeleton_templates" / "actual_derived_templates.jsonl"


@dataclass(frozen=True)
class SkeletonPreparationResult:
    normalized_selected_skeletons_by_edge: dict[tuple[int, int], dict[str, Any]]
    selected_skeleton_count: int
    selected_skeleton_map_hash: str
    selected_skeleton_ids_by_edge: dict[str, str]
    route_options_by_edge: dict[tuple[int, int], list[Any]]
    raw_skeleton_candidate_count_by_edge: dict[str, int]
    legal_skeleton_candidate_count_by_edge: dict[str, int]
    final_skeleton_candidate_count_by_edge: dict[str, int]
    edges_without_selected_skeleton: list[list[int]]
    edges_without_final_skeleton_candidate: list[list[int]]
    average_body_skeleton_retention_ratio: float
    skeleton_consistency_ready: bool
    failure_reasons_by_edge: dict[str, str]
    candidate_diagnostics: dict[str, Any]
    terminal_boxes: Mapping[int, Any]
    route_option_hash: str


def run_routing(
    *,
    macro_feasible_file: str | Path = DEFAULT_MACRO_FEASIBLE,
    planar_candidates_file: str | Path = DEFAULT_PLANAR_CANDIDATES,
    legal_layer_files: Sequence[str | Path] | None = None,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    sample_size: int = 20,
    seed: int = 0,
    time_limit_per_layer: float = 30.0,
    max_routes_per_edge: int = 80,
    actual_derived_template_file: str | Path = DEFAULT_TEMPLATE_FILE,
    skeleton_constrained_routing: bool = False,
    diagnostic_only: bool = False,
    verify_preparation_parity: bool = False,
    resume: bool = False,
    clean_output: bool = False,
    allow_mixed_skeleton_and_generic_candidates: bool = False,
) -> dict[str, Any]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    paths = {
        "summary": output_path / "summary.json",
        "trials": output_path / "routing_trials.jsonl",
        "legal": output_path / "legal_layers.jsonl",
        "failed": output_path / "failed_layers.jsonl",
        "consistency": output_path / "skeleton_consistency.jsonl",
        "edge_diagnostics": output_path / "skeleton_edge_realization_diagnostics.jsonl",
        "failure_details": output_path / "skeleton_realization_failure_details.jsonl",
    }
    if clean_output or not resume:
        for path in paths.values():
            path.write_text("", encoding="utf-8")

    macro_records = read_jsonl(macro_feasible_file)
    structural_records = read_jsonl(planar_candidates_file)
    full_candidates = join_macro_records_to_structural_candidates(macro_records, structural_records)
    current_legal_records = structural.load_legal_pool(structural.DEFAULT_LEGAL_LAYER_FILES if legal_layer_files is None else legal_layer_files)
    legal_edge_counts = structural.edge_counts(current_legal_records)
    selected = select_macro_feasible_candidates(full_candidates, legal_edge_counts, sample_size=sample_size, seed=seed)
    config = build_actual_derived_routing_config(
        time_limit_per_layer=time_limit_per_layer,
        max_routes_per_edge=max_routes_per_edge,
        template_file=actual_derived_template_file,
        skeleton_constrained_routing=skeleton_constrained_routing,
    )
    run_metadata = _run_metadata(
        diagnostic_only=diagnostic_only,
        skeleton_constrained_routing=skeleton_constrained_routing,
        skeleton_only_mode=bool(skeleton_constrained_routing and not allow_mixed_skeleton_and_generic_candidates),
        template_file=actual_derived_template_file,
        selected_candidate_ids=[candidate.get("candidate_id") for candidate in selected],
    )

    trial_records: list[dict[str, Any]] = []
    legal_records: list[dict[str, Any]] = []
    failed_records: list[dict[str, Any]] = []
    consistency_records: list[dict[str, Any]] = []
    edge_diagnostics_records: list[dict[str, Any]] = []
    current_hashes = {structural.edge_set_hash(record.get("edge_list", [])) for record in current_legal_records}

    with (
        paths["trials"].open("a", encoding="utf-8") as trials_file,
        paths["legal"].open("a", encoding="utf-8") as legal_file,
        paths["failed"].open("a", encoding="utf-8") as failed_file,
        paths["consistency"].open("a", encoding="utf-8") as consistency_file,
        paths["edge_diagnostics"].open("a", encoding="utf-8") as edge_diagnostics_file,
        paths["failure_details"].open("a", encoding="utf-8") as failure_details_file,
    ):
        for candidate in selected:
            trial = (
                _run_skeleton_constrained_trial(
                    candidate,
                    config,
                    diagnostic_only=diagnostic_only,
                    verify_preparation_parity=verify_preparation_parity,
                    allow_mixed_skeleton_and_generic_candidates=allow_mixed_skeleton_and_generic_candidates,
                )
                if skeleton_constrained_routing or diagnostic_only
                else structural.solve_single_candidate(candidate, config)
            )
            trial = {**trial, **run_metadata}
            trial["macro_status"] = candidate.get("macro_status")
            trial["macro_objective_score"] = candidate.get("macro_objective_score")
            trial["macro_max_assignable_edge_count"] = candidate.get("macro_max_assignable_edge_count")
            trial["selected_macro_skeletons"] = candidate.get("selected_skeletons", [])
            consistency = skeleton_consistency_record(trial, candidate)
            edge_diagnostics = skeleton_edge_realization_diagnostics(trial, candidate)
            consistency_records.append(consistency)
            edge_diagnostics_records.extend(edge_diagnostics)
            trial_records.append(trial)
            _append(trials_file, trial)
            _append(consistency_file, consistency)
            for edge_diagnostic in edge_diagnostics:
                _append(edge_diagnostics_file, edge_diagnostic)
                if edge_diagnostic.get("failure_reason") != "OK":
                    _append(failure_details_file, _failure_detail_record(edge_diagnostic))
            if trial.get("verify_is_legal"):
                edge_hash = structural.edge_set_hash(trial.get("edge_list", []))
                if edge_hash not in current_hashes:
                    current_hashes.add(edge_hash)
                    legal_records.append(trial)
                    _append(legal_file, trial)
                else:
                    failed_records.append({**trial, "failure_type": "DUPLICATE_LEGAL_EDGE_SET"})
                    _append(failed_file, failed_records[-1])
            else:
                failed_records.append(trial)
                _append(failed_file, trial)

    summary = build_summary(
        macro_records=macro_records,
        selected=selected,
        current_legal_records=current_legal_records,
    legal_records=legal_records,
    failed_records=failed_records,
    trial_records=trial_records,
    consistency_records=consistency_records,
        output_dir=output_path,
    edge_diagnostics_records=edge_diagnostics_records,
    run_metadata=run_metadata,
)
    paths["summary"].write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        return []
    return [json.loads(line) for line in file_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def join_macro_records_to_structural_candidates(
    macro_records: Sequence[Mapping[str, Any]],
    structural_records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    structural_by_hash = {
        str(record.get("edge_set_hash") or structural.edge_set_hash(record.get("edge_list", []))): record
        for record in structural_records
    }
    joined: list[dict[str, Any]] = []
    seen: set[str] = set()
    for macro in macro_records:
        edge_hash = str(macro.get("edge_set_hash") or structural.edge_set_hash(macro.get("edge_list", [])))
        if edge_hash in seen:
            continue
        seen.add(edge_hash)
        base = dict(structural_by_hash.get(edge_hash, macro))
        base.update(
            {
                "macro_status": macro.get("macro_status"),
                "macro_objective_score": macro.get("macro_objective_score", 0),
                "macro_max_assignable_edge_count": macro.get("macro_max_assignable_edge_count", 0),
                "selected_skeletons": macro.get("selected_skeletons", []),
                "edge_set_hash": edge_hash,
            }
        )
        joined.append(base)
    return joined


def select_macro_feasible_candidates(
    candidates: Sequence[Mapping[str, Any]],
    legal_edge_counts: Mapping[str, int],
    *,
    sample_size: int,
    seed: int,
) -> list[dict[str, Any]]:
    rare_counts = structural.uncovered_edge_candidate_counts(candidates, legal_edge_counts)
    annotated = []
    for candidate in candidates:
        metrics = structural.candidate_priority_metrics(candidate, legal_edge_counts, rare_counts)
        annotated.append(dict(candidate, priority_metrics=metrics, selection_buckets=[]))
    rng = random.Random(seed)
    bucket_limit = max(1, sample_size // 7)
    selected: dict[str, dict[str, Any]] = {}

    def add(bucket: str, rows: Sequence[Mapping[str, Any]], limit: int = bucket_limit) -> None:
        count = 0
        for row in rows:
            if len(selected) >= sample_size or count >= limit:
                break
            edge_hash = str(row.get("edge_set_hash") or structural.edge_set_hash(row.get("edge_list", [])))
            if edge_hash in selected:
                if bucket not in selected[edge_hash]["selection_buckets"]:
                    selected[edge_hash]["selection_buckets"].append(bucket)
                continue
            selected[edge_hash] = dict(row, selection_buckets=[bucket])
            count += 1

    add("top_newly_covered", sorted(annotated, key=lambda row: structural.priority_sort_key(row["priority_metrics"])))
    add("top_uncovered_hit", sorted(annotated, key=lambda row: (-row["priority_metrics"]["uncovered_edges_hit_count"], structural.priority_sort_key(row["priority_metrics"]))))
    add("low_macro_objective", sorted(annotated, key=lambda row: (int(row.get("macro_objective_score", 0) or 0), structural.priority_sort_key(row["priority_metrics"]))))
    add("low_body_pressure", sorted(annotated, key=lambda row: (row["priority_metrics"]["estimated_vertex_pressure"], int(row.get("macro_objective_score", 0) or 0))))
    add("diverse_quotient_profiles", _round_robin(annotated, "profile_assignment_id", rng))
    add("diverse_group_partitions", _round_robin(annotated, "group_partition_id", rng))
    add("rare_uncovered_edge_hit", sorted(annotated, key=lambda row: (-row["priority_metrics"]["rare_uncovered_score"], structural.priority_sort_key(row["priority_metrics"]))))
    if len(selected) < sample_size:
        add("priority_fill", sorted(annotated, key=lambda row: structural.priority_sort_key(row["priority_metrics"])), limit=sample_size)
    result = list(selected.values())
    result.sort(key=lambda row: structural.priority_sort_key(row["priority_metrics"]))
    return result[:sample_size]


def build_actual_derived_routing_config(
    *,
    time_limit_per_layer: float,
    max_routes_per_edge: int,
    template_file: str | Path,
    skeleton_constrained_routing: bool = False,
):
    base = structural.build_routing_config(
        "medium",
        time_limit_per_layer=time_limit_per_layer,
        max_routes_per_edge=max_routes_per_edge,
        pin_access_upgrade=True,
        terminal_stub_pattern_upgrade=True,
        body_entry_dispersion=True,
        body_channel_dispersion=True,
        conflict_aware_pruning=True,
        coordinated_body_channel=True,
        body_skeleton_assignment=True,
        max_conflict_aware_candidates_per_edge=max(40, max_routes_per_edge // 2),
    )
    return replace(
        base,
        config_name="Stage 6D.3 actual-derived macro feasible routing",
        enable_actual_derived_skeleton_palette=True,
        actual_derived_template_file=str(template_file),
        max_actual_derived_skeletons_per_edge=200,
        preserve_actual_derived_skeletons_in_selection=True,
        max_skeletons_per_edge=60,
        preserve_body_skeleton_candidates_in_pruning=True,
        enable_skeleton_constrained_routing=bool(skeleton_constrained_routing),
        preserve_selected_skeleton_candidates_in_pruning=bool(skeleton_constrained_routing),
        preserve_template_generated_skeleton_candidates_in_pruning=bool(skeleton_constrained_routing),
        min_skeleton_candidates_per_edge=1,
        min_template_skeleton_candidates_per_edge=1,
        max_skeleton_realizations_per_edge=8,
        max_template_skeleton_realization_attempts=32,
        skeleton_candidate_score_bonus=-500.0 if skeleton_constrained_routing else 0.0,
        skeleton_realization_template_file=str(template_file),
    )


def prepare_skeleton_constrained_route_options(
    candidate_record: Mapping[str, Any],
    coords: Sequence[tuple[int, int]],
    config: Any,
    *,
    allow_mixed_skeleton_and_generic_candidates: bool = False,
) -> SkeletonPreparationResult:
    """Build the selected-skeleton candidate pool used by every Stage 6D.4 path."""
    edge_list = [structural.normalize_edge(edge) for edge in candidate_record.get("edge_list", [])]
    selected_skeletons_by_edge = selected_skeleton_override_by_edge(candidate_record)
    terminal_boxes = build_terminal_boxes(coords, edge_list, config)
    candidate_diagnostics: dict[str, Any] = {}
    generated_options = generate_route_options_for_layer(
        edge_list,
        coords,
        terminal_boxes,
        config,
        candidate_diagnostics=candidate_diagnostics,
        selected_body_skeleton_by_edge_override=selected_skeletons_by_edge,
    )

    reports_by_edge = {
        structural.edge_key(structural.normalize_edge(report.get("edge", []))): report
        for report in candidate_diagnostics.get("edges", [])
        if report.get("edge")
    }
    route_options_by_edge: dict[tuple[int, int], list[Any]] = {}
    raw_counts: dict[str, int] = {}
    legal_counts: dict[str, int] = {}
    final_counts: dict[str, int] = {}
    failure_reasons: dict[str, str] = {}
    missing_selected: list[list[int]] = []
    missing_final: list[list[int]] = []

    for edge in edge_list:
        key = structural.edge_key(edge)
        report = reports_by_edge.get(key, {})
        options = list(generated_options.get(edge, []))
        skeleton_options = [option for option in options if bool(getattr(option, "follows_selected_skeleton", False))]
        route_options_by_edge[edge] = options if allow_mixed_skeleton_and_generic_candidates else skeleton_options
        raw_counts[key] = int(report.get("raw_selected_skeleton_candidate_count", 0) or 0)
        legal_counts[key] = len(skeleton_options)
        final_counts[key] = len(skeleton_options)
        if edge not in selected_skeletons_by_edge:
            missing_selected.append(list(edge))
            failure_reasons[key] = "NO_SELECTED_SKELETON"
        elif not skeleton_options:
            missing_final.append(list(edge))
            failure_detail = diagnose_template_generated_skeleton_route_failure(
                edge,
                selected_skeletons_by_edge.get(edge),
                coords,
                terminal_boxes,
                config,
            )
            report["selected_skeleton_failure_detail"] = failure_detail
            failure_reasons[key] = str(
                failure_detail.get("failure_reason")
                or report.get("selected_skeleton_candidate_failure_reason")
                or "SELECTED_SKELETON_REALIZATION_FAILED_LEGALITY"
            )
        else:
            failure_reasons[key] = "OK"

    selected_ids = {
        structural.edge_key(edge): str(skeleton.get("skeleton_id", ""))
        for edge, skeleton in sorted(selected_skeletons_by_edge.items())
    }
    selected_map_payload = [
        {"edge": list(edge), "skeleton": selected_skeletons_by_edge[edge]}
        for edge in sorted(selected_skeletons_by_edge)
    ]
    route_payload = [
        {
            "edge": list(edge),
            "options": [
                {
                    "skeleton_id": str(getattr(option, "body_skeleton_id", "")),
                    "ports": list(getattr(option, "used_ports", ())),
                    "polyline": [list(point) for point in getattr(option, "resource_polyline", ())],
                    "family": str(getattr(option, "route_family", "")),
                }
                for option in route_options_by_edge.get(edge, [])
            ],
        }
        for edge in edge_list
    ]
    final_total = sum(final_counts.values())
    return SkeletonPreparationResult(
        normalized_selected_skeletons_by_edge=selected_skeletons_by_edge,
        selected_skeleton_count=len(selected_skeletons_by_edge),
        selected_skeleton_map_hash=_stable_hash(selected_map_payload),
        selected_skeleton_ids_by_edge=selected_ids,
        route_options_by_edge=route_options_by_edge,
        raw_skeleton_candidate_count_by_edge=raw_counts,
        legal_skeleton_candidate_count_by_edge=legal_counts,
        final_skeleton_candidate_count_by_edge=final_counts,
        edges_without_selected_skeleton=missing_selected,
        edges_without_final_skeleton_candidate=missing_final,
        average_body_skeleton_retention_ratio=(final_total / len(edge_list) if edge_list else 0.0),
        skeleton_consistency_ready=(
            len(edge_list) == len(selected_skeletons_by_edge)
            and not missing_selected
            and not missing_final
            and all(final_counts.get(structural.edge_key(edge), 0) > 0 for edge in edge_list)
        ),
        failure_reasons_by_edge=failure_reasons,
        candidate_diagnostics=candidate_diagnostics,
        terminal_boxes=terminal_boxes,
        route_option_hash=_stable_hash(route_payload),
    )


def _run_skeleton_constrained_trial(
    candidate: Mapping[str, Any],
    config: Any,
    *,
    diagnostic_only: bool = False,
    verify_preparation_parity: bool = False,
    allow_mixed_skeleton_and_generic_candidates: bool = False,
) -> dict[str, Any]:
    """Run one Stage 6D.4 trial from the shared selected-skeleton preparation result."""
    metrics = structural.candidate_priority_metrics(candidate, {}, {})
    record = structural.routing_record_base(candidate, metrics)
    preparation = prepare_skeleton_constrained_route_options(
        candidate,
        GRID_COORDS,
        config,
        allow_mixed_skeleton_and_generic_candidates=allow_mixed_skeleton_and_generic_candidates,
    )
    parity_preparation = (
        prepare_skeleton_constrained_route_options(
            candidate,
            GRID_COORDS,
            config,
            allow_mixed_skeleton_and_generic_candidates=allow_mixed_skeleton_and_generic_candidates,
        )
        if verify_preparation_parity
        else preparation
    )
    maps_match = preparation.selected_skeleton_map_hash == parity_preparation.selected_skeleton_map_hash
    route_options_match = preparation.route_option_hash == parity_preparation.route_option_hash
    edge_list = [structural.normalize_edge(edge) for edge in candidate.get("edge_list", [])]
    cp_sat_input = _cp_sat_input_summary(edge_list, preparation.route_options_by_edge)
    common = {
        "candidate_diversity_report": preparation.candidate_diagnostics,
        "selected_skeleton_ids_by_edge": preparation.selected_skeleton_ids_by_edge,
        "selected_skeleton_map_hash": preparation.selected_skeleton_map_hash,
        "diagnostic_selected_skeleton_map_hash": preparation.selected_skeleton_map_hash,
        "solve_selected_skeleton_map_hash": parity_preparation.selected_skeleton_map_hash,
        "diagnostic_route_option_hash": preparation.route_option_hash,
        "solve_route_option_hash": parity_preparation.route_option_hash,
        "selected_skeleton_maps_match": maps_match,
        "route_option_preparation_match": route_options_match,
        "diagnostic_final_skeleton_count": sum(preparation.final_skeleton_candidate_count_by_edge.values()),
        "solve_final_skeleton_count": sum(parity_preparation.final_skeleton_candidate_count_by_edge.values()),
        "skeleton_preparation": _preparation_summary(preparation),
        **cp_sat_input,
    }
    if verify_preparation_parity:
        if not maps_match or not route_options_match:
            return {
                **record,
                **common,
                "cpsat_status": "SKELETON_PREPARATION_PATH_MISMATCH",
                "verify_is_legal": False,
                "failure_type": "SKELETON_PREPARATION_PATH_MISMATCH",
                "selected_route_count": 0,
                "solve_time": 0.0,
            }
        return {
            **record,
            **common,
            "cpsat_status": "SKIPPED_PREPARATION_PARITY_VERIFIED",
            "verify_is_legal": False,
            "failure_type": "PREPARATION_PARITY_ONLY",
            "selected_route_count": 0,
            "solve_time": 0.0,
        }
    if not preparation.skeleton_consistency_ready or not _skeleton_only_cp_sat_input_ready(edge_list, cp_sat_input, allow_mixed_skeleton_and_generic_candidates):
        return {
            **record,
            **common,
            "cpsat_status": "SKIPPED_SKELETON_CONSISTENCY_NOT_READY",
            "verify_is_legal": False,
            "failure_type": "SKELETON_CANDIDATE_PREPARATION_INCOMPLETE",
            "selected_route_count": 0,
            "solve_time": 0.0,
        }
    if diagnostic_only:
        return {
            **record,
            **common,
            "cpsat_status": "SKIPPED_DIAGNOSTIC_ONLY",
            "verify_is_legal": False,
            "failure_type": "DIAGNOSTIC_ONLY",
            "selected_route_count": 0,
            "solve_time": 0.0,
        }
    started_at = perf_counter()
    result = solve_route_options(
        edge_list,
        preparation.route_options_by_edge,
        config,
        terminal_boxes=preparation.terminal_boxes,
        coords=GRID_COORDS,
        include_failure_diagnostics=True,
    )
    return {
        **record,
        **common,
        "cpsat_status": result.get("status"),
        "verify_is_legal": bool(result.get("verify_report", {}).get("is_legal")),
        "failure_type": structural._failure_type_for_result(result),
        "selected_route_count": int(result.get("selected_route_count", 0) or 0),
        "solve_time": perf_counter() - started_at,
        "failure_report": result.get("failure_report", {}),
    }


def _preparation_summary(preparation: SkeletonPreparationResult) -> dict[str, Any]:
    return {
        "selected_skeleton_count": preparation.selected_skeleton_count,
        "selected_skeleton_map_hash": preparation.selected_skeleton_map_hash,
        "route_option_hash": preparation.route_option_hash,
        "raw_skeleton_candidate_count_by_edge": preparation.raw_skeleton_candidate_count_by_edge,
        "legal_skeleton_candidate_count_by_edge": preparation.legal_skeleton_candidate_count_by_edge,
        "final_skeleton_candidate_count_by_edge": preparation.final_skeleton_candidate_count_by_edge,
        "edges_without_selected_skeleton": preparation.edges_without_selected_skeleton,
        "edges_without_final_skeleton_candidate": preparation.edges_without_final_skeleton_candidate,
        "average_body_skeleton_retention_ratio": preparation.average_body_skeleton_retention_ratio,
        "skeleton_consistency_ready": preparation.skeleton_consistency_ready,
        "failure_reasons_by_edge": preparation.failure_reasons_by_edge,
    }


def _cp_sat_input_summary(edge_list: Sequence[tuple[int, int]], route_options_by_edge: Mapping[tuple[int, int], Sequence[Any]]) -> dict[str, Any]:
    skeleton_counts = {
        structural.edge_key(edge): sum(1 for option in route_options_by_edge.get(edge, []) if getattr(option, "follows_selected_skeleton", False))
        for edge in edge_list
    }
    generic_count = sum(
        1
        for options in route_options_by_edge.values()
        for option in options
        if not getattr(option, "follows_selected_skeleton", False)
    )
    payload = [
        {
            "edge": list(edge),
            "options": [
                {
                    "skeleton": bool(getattr(option, "follows_selected_skeleton", False)),
                    "ports": list(getattr(option, "used_ports", ())),
                    "polyline": [list(point) for point in getattr(option, "resource_polyline", ())],
                }
                for option in route_options_by_edge.get(edge, [])
            ],
        }
        for edge in edge_list
    ]
    return {
        "cp_sat_input_edge_count": len(edge_list),
        "cp_sat_input_candidate_count": sum(len(options) for options in route_options_by_edge.values()),
        "cp_sat_input_skeleton_candidate_count": sum(skeleton_counts.values()),
        "cp_sat_input_generic_candidate_count": generic_count,
        "cp_sat_edges_with_skeleton_candidate": sum(1 for count in skeleton_counts.values() if count > 0),
        "cp_sat_edges_without_skeleton_candidate": [list(edge) for edge in edge_list if skeleton_counts.get(structural.edge_key(edge), 0) == 0],
        "cp_sat_candidate_pool_hash": _stable_hash(payload),
    }


def _skeleton_only_cp_sat_input_ready(
    edge_list: Sequence[tuple[int, int]],
    cp_sat_input: Mapping[str, Any],
    allow_mixed_skeleton_and_generic_candidates: bool,
) -> bool:
    return (
        int(cp_sat_input.get("cp_sat_input_edge_count", 0) or 0) == len(edge_list)
        and int(cp_sat_input.get("cp_sat_edges_with_skeleton_candidate", 0) or 0) == len(edge_list)
        and not cp_sat_input.get("cp_sat_edges_without_skeleton_candidate")
        and (
            allow_mixed_skeleton_and_generic_candidates
            or int(cp_sat_input.get("cp_sat_input_generic_candidate_count", 0) or 0) == 0
        )
    )


def _stable_hash(value: Any) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()


def skeleton_consistency_record(trial: Mapping[str, Any], macro: Mapping[str, Any]) -> dict[str, Any]:
    edge_reports = trial.get("candidate_diversity_report", {}).get("edges", []) if isinstance(trial.get("candidate_diversity_report"), Mapping) else []
    raw_count = sum(int(report.get("raw_body_skeleton_count", 0) or 0) for report in edge_reports)
    final_count = sum(int(report.get("final_body_skeleton_count", 0) or 0) for report in edge_reports)
    def final_selected_candidate_count(report: Mapping[str, Any]) -> int:
        if "final_selected_skeleton_candidate_count" in report:
            return int(report.get("final_selected_skeleton_candidate_count", 0) or 0)
        return int(report.get("final_body_skeleton_count", 0) or 0)

    final_selected_count = sum(final_selected_candidate_count(report) for report in edge_reports)
    edges_with_final_selected_candidate = sum(
        1 for report in edge_reports if final_selected_candidate_count(report) > 0
    )
    edges_without_actual = []
    edges_without_selected = []
    macro_by_edge = {
        structural.edge_key(structural.normalize_edge(item.get("edge", []))): str(item.get("skeleton_id", ""))
        for item in macro.get("selected_skeletons", [])
        if item.get("edge")
    }
    covered_selected = 0
    for report in edge_reports:
        edge = report.get("edge", [])
        key = structural.edge_key(structural.normalize_edge(edge)) if edge else ""
        signatures = report.get("final_body_skeleton_signatures", []) or []
        ids = {str(sig.get("body_skeleton_id", "")) for sig in signatures}
        if not any("actual_derived" in skeleton_id for skeleton_id in ids):
            edges_without_actual.append(edge)
        macro_id = macro_by_edge.get(key)
        if macro_id and macro_id in ids:
            covered_selected += 1
        elif macro_id:
            edges_without_selected.append(edge)
    return {
        "candidate_id": trial.get("candidate_id"),
        "edge_set_hash": trial.get("edge_set_hash") or macro.get("edge_set_hash"),
        "macro_status": macro.get("macro_status"),
        "selected_macro_skeleton_count": len(macro.get("selected_skeletons", []) or []),
        "selected_macro_skeletons": macro.get("selected_skeletons", []),
        "detailed_route_skeleton_id_coverage": covered_selected,
        "body_skeleton_retention_ratio": final_count / raw_count if raw_count else 0.0,
        "final_skeleton_candidate_count": final_selected_count,
        "edges_with_at_least_one_final_skeleton_candidate": edges_with_final_selected_candidate,
        "edges_with_final_skeleton_candidate": final_selected_count,
        "edges_with_final_skeleton_candidate_deprecated": True,
        "edges_without_actual_derived_skeleton": edges_without_actual,
        "edges_without_selected_skeleton_candidate": edges_without_selected,
        "cpsat_status": trial.get("cpsat_status"),
        "verify_is_legal": bool(trial.get("verify_is_legal")),
        "failure_type": trial.get("failure_type"),
        "grid_vertices_only": trial.get("failure_report", {}).get("resource_relaxation_status", {}).get("grid_vertices_only"),
        "body_grid_edges_only": trial.get("failure_report", {}).get("resource_relaxation_status", {}).get("body_grid_edges_only"),
    }


def skeleton_edge_realization_diagnostics(trial: Mapping[str, Any], macro: Mapping[str, Any]) -> list[dict[str, Any]]:
    edge_reports = trial.get("candidate_diversity_report", {}).get("edges", []) if isinstance(trial.get("candidate_diversity_report"), Mapping) else []
    report_by_edge = {
        structural.edge_key(structural.normalize_edge(report.get("edge", []))): report
        for report in edge_reports
        if report.get("edge")
    }
    selected_by_edge = {
        structural.edge_key(structural.normalize_edge(item.get("edge", []))): item
        for item in macro.get("selected_skeletons", []) or []
        if item.get("edge")
    }
    rows: list[dict[str, Any]] = []
    for raw_edge in macro.get("edge_list", []) or []:
        edge = structural.normalize_edge(raw_edge)
        key = structural.edge_key(edge)
        skeleton = selected_by_edge.get(key)
        report = report_by_edge.get(key, {})
        failure_detail = report.get("selected_skeleton_failure_detail", {}) if isinstance(report.get("selected_skeleton_failure_detail"), Mapping) else {}
        raw_selected = int(report.get("raw_selected_skeleton_candidate_count", 0) or 0)
        final_selected = int(report.get("final_selected_skeleton_candidate_count", 0) or 0)
        row = {
            "candidate_id": trial.get("candidate_id") or macro.get("candidate_id"),
            "edge": list(edge),
            "selected_skeleton_id": skeleton.get("skeleton_id") if isinstance(skeleton, Mapping) else None,
            "skeleton_family": skeleton.get("skeleton_family") if isinstance(skeleton, Mapping) else None,
            "skeleton_template_id": skeleton.get("skeleton_template_id") if isinstance(skeleton, Mapping) else None,
            "has_ordered_body_waypoints": bool(_points(skeleton.get("ordered_body_waypoints", [])) if isinstance(skeleton, Mapping) else False),
            "has_skeleton_polyline_points": bool(_points(skeleton.get("skeleton_polyline_points", [])) if isinstance(skeleton, Mapping) else False),
            "body_entry_vertex": skeleton.get("body_entry_vertex") if isinstance(skeleton, Mapping) else None,
            "body_exit_vertex": skeleton.get("body_exit_vertex") if isinstance(skeleton, Mapping) else None,
            "body_vertices_count": len(skeleton.get("body_vertices", []) or []) if isinstance(skeleton, Mapping) else 0,
            "body_grid_edges_count": len(skeleton.get("body_grid_edges", []) or []) if isinstance(skeleton, Mapping) else 0,
            "realization_attempted": bool(skeleton),
            "raw_skeleton_route_candidate_count": raw_selected,
            "legal_skeleton_route_candidate_count": raw_selected,
            "final_skeleton_route_candidate_count": final_selected,
            "failure_reason": _skeleton_edge_failure_reason(skeleton, report),
            "route_points": failure_detail.get("route_points", []),
            "rejected_segment": failure_detail.get("rejected_segment"),
            "verifier_reason": failure_detail.get("verifier_reason", ""),
            "verifier_message": failure_detail.get("verifier_message", ""),
            "illegal_node": failure_detail.get("illegal_node"),
            "illegal_coord": _illegal_coord(failure_detail),
            "attempt_count": failure_detail.get("attempt_count", 0),
            "failure_reason_histogram": failure_detail.get("failure_reason_histogram", {}),
            "skeleton_realization_family": failure_detail.get("route_family", ""),
        }
        rows.append(row)
    return rows


def _skeleton_edge_failure_reason(skeleton: Mapping[str, Any] | None, report: Mapping[str, Any]) -> str:
    if not skeleton:
        return "NO_SELECTED_SKELETON"
    if not _points(skeleton.get("ordered_body_waypoints", [])) and not _points(skeleton.get("skeleton_polyline_points", [])) and not skeleton.get("body_grid_edges"):
        return "SELECTED_SKELETON_MISSING_ORDERED_GEOMETRY"
    if not skeleton.get("body_entry_vertex") or not skeleton.get("body_exit_vertex"):
        return "SELECTED_SKELETON_MISSING_ENTRY_EXIT"
    raw_selected = int(report.get("raw_selected_skeleton_candidate_count", 0) or 0)
    final_selected = int(report.get("final_selected_skeleton_candidate_count", 0) or 0)
    if final_selected > 0:
        return "OK"
    if raw_selected > 0:
        return "SKELETON_CANDIDATE_PRUNED"
    reason = str(report.get("selected_skeleton_candidate_failure_reason") or "")
    detail = report.get("selected_skeleton_failure_detail")
    if isinstance(detail, Mapping) and detail.get("failure_reason") and detail.get("failure_reason") != "OK":
        return str(detail["failure_reason"])
    if reason == "SELECTED_SKELETON_REALIZATION_FAILED_LEGALITY":
        return "GENERATED_ROUTE_LEGALITY_REJECTED"
    if reason == "REALIZATION_FAILED_LEGALITY":
        return "GENERATED_ROUTE_LEGALITY_REJECTED"
    if reason == "NO_SELECTED_SKELETON":
        return "NO_SELECTED_SKELETON"
    return reason or "TEMPLATE_GENERATED_REALIZATION_NOT_IMPLEMENTED"


def _failure_detail_record(edge_diagnostic: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "candidate_id": edge_diagnostic.get("candidate_id"),
        "edge": edge_diagnostic.get("edge"),
        "selected_skeleton_id": edge_diagnostic.get("selected_skeleton_id"),
        "skeleton_family": edge_diagnostic.get("skeleton_family"),
        "skeleton_template_id": edge_diagnostic.get("skeleton_template_id"),
        "body_entry_vertex": edge_diagnostic.get("body_entry_vertex"),
        "body_exit_vertex": edge_diagnostic.get("body_exit_vertex"),
        "route_points": edge_diagnostic.get("route_points", []),
        "rejected_segment": edge_diagnostic.get("rejected_segment"),
        "verifier_reason": edge_diagnostic.get("verifier_reason", ""),
        "verifier_message": edge_diagnostic.get("verifier_message", ""),
        "illegal_node": edge_diagnostic.get("illegal_node"),
        "illegal_coord": edge_diagnostic.get("illegal_coord"),
        "failure_reason": edge_diagnostic.get("failure_reason", "UNKNOWN_LEGALITY_REJECT"),
        "failure_reason_histogram": edge_diagnostic.get("failure_reason_histogram", {}),
        "attempt_count": edge_diagnostic.get("attempt_count", 0),
        "skeleton_realization_family": edge_diagnostic.get("skeleton_realization_family", ""),
    }


def _illegal_coord(failure_detail: Mapping[str, Any]) -> list[int] | None:
    illegal_node = failure_detail.get("illegal_node")
    if isinstance(illegal_node, int) and 0 <= illegal_node < len(GRID_COORDS):
        coord = GRID_COORDS[illegal_node]
        return [int(coord[0]), int(coord[1])]
    return None


def _points(raw: Any) -> list[tuple[int, int]]:
    if not isinstance(raw, (list, tuple)):
        return []
    points = []
    for point in raw:
        if isinstance(point, (list, tuple)) and len(point) == 2:
            points.append((int(point[0]), int(point[1])))
    return points


def build_summary(
    *,
    macro_records: Sequence[Mapping[str, Any]],
    selected: Sequence[Mapping[str, Any]],
    current_legal_records: Sequence[Mapping[str, Any]],
    legal_records: Sequence[Mapping[str, Any]],
    failed_records: Sequence[Mapping[str, Any]],
    trial_records: Sequence[Mapping[str, Any]],
    consistency_records: Sequence[Mapping[str, Any]],
    output_dir: Path,
    edge_diagnostics_records: Sequence[Mapping[str, Any]] = (),
    run_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    before_edges = set(structural.edge_counts(current_legal_records))
    after_edges = set(structural.edge_counts([*current_legal_records, *legal_records]))
    failure_hist = Counter(str(record.get("failure_type")) for record in failed_records if record.get("failure_type"))
    status_hist = Counter(str(record.get("cpsat_status")) for record in trial_records if record.get("cpsat_status"))
    edge_failure_hist = Counter(
        str(record.get("failure_reason", "UNKNOWN"))
        for record in edge_diagnostics_records
        if record.get("failure_reason") != "OK"
    )
    failed_edge_counter = Counter(
        structural.edge_key(structural.normalize_edge(record.get("edge", [])))
        for record in edge_diagnostics_records
        if record.get("failure_reason") != "OK" and record.get("edge")
    )
    failed_family_counter = Counter(
        str(record.get("skeleton_family") or "")
        for record in edge_diagnostics_records
        if record.get("failure_reason") != "OK"
    )
    fixed_node_counter = Counter(
        str(record.get("illegal_node"))
        for record in edge_diagnostics_records
        if record.get("failure_reason") != "OK" and isinstance(record.get("illegal_node"), int)
    )
    preparation_failures = sum(
        1
        for record in trial_records
        if record.get("cpsat_status") == "SKIPPED_SKELETON_CONSISTENCY_NOT_READY"
    )
    received_skeleton_candidates = sum(int(record.get("cp_sat_input_skeleton_candidate_count", 0) or 0) for record in trial_records)
    received_generic_candidates = sum(int(record.get("cp_sat_input_generic_candidate_count", 0) or 0) for record in trial_records)
    exact_possible = len(after_edges) == len(K16_EDGE_LIST) and len([*current_legal_records, *legal_records]) >= 4
    return {
        **dict(run_metadata or {}),
        "output_dir": str(output_dir),
        "input_macro_feasible_count": len(macro_records),
        "selected_candidate_count": len(selected),
        "tested_layer_count": len(trial_records),
        "legal_layer_count": len(legal_records),
        "new_legal_layer_count": len(legal_records),
        "unique_legal_edge_count_before": len(before_edges),
        "unique_legal_edge_count_after": len(after_edges),
        "newly_covered_edge_count_total": len(after_edges - before_edges),
        "legal_edge_coverage_ratio_after": len(after_edges) / len(K16_EDGE_LIST),
        "failure_type_histogram": dict(sorted(failure_hist.items())),
        "cpsat_status_histogram": dict(sorted(status_hist.items())),
        "grid_vertices_only_infeasible_count": sum(1 for record in consistency_records if record.get("grid_vertices_only") == "INFEASIBLE"),
        "body_grid_edges_only_infeasible_count": sum(1 for record in consistency_records if record.get("body_grid_edges_only") == "INFEASIBLE"),
        "average_body_skeleton_retention_ratio": _avg(record.get("body_skeleton_retention_ratio", 0.0) for record in consistency_records),
        "skeleton_consistency_ready_count": sum(
            1
            for record in consistency_records
            if int(record.get("edges_with_at_least_one_final_skeleton_candidate", 0) or 0) >= 30
        ),
        "average_edges_with_selected_skeleton": _avg(len(record.get("selected_macro_skeletons", []) or []) for record in consistency_records),
        "average_final_skeleton_candidate_count_per_layer": _avg(
            record.get("final_skeleton_candidate_count", record.get("edges_with_final_skeleton_candidate", 0))
            for record in consistency_records
        ),
        "average_edges_with_at_least_one_final_skeleton_candidate": _avg(
            record.get("edges_with_at_least_one_final_skeleton_candidate", 0)
            for record in consistency_records
        ),
        "average_final_skeleton_candidates_per_edge": _avg(
            int(record.get("final_skeleton_candidate_count", record.get("edges_with_final_skeleton_candidate", 0)) or 0)
            / max(1, len(record.get("selected_macro_skeletons", []) or []))
            for record in consistency_records
        ),
        "average_edges_with_final_skeleton_candidate": _avg(
            record.get("final_skeleton_candidate_count", record.get("edges_with_final_skeleton_candidate", 0))
            for record in consistency_records
        ),
        "average_edges_with_final_skeleton_candidate_deprecated": True,
        "edges_without_selected_skeleton_candidate_count": sum(len(record.get("edges_without_selected_skeleton_candidate", [])) for record in consistency_records),
        "skeleton_edge_realization_failure_histogram": dict(edge_failure_hist.most_common()),
        "failure_reason_histogram": dict(edge_failure_hist.most_common()),
        "failed_edge_count": sum(1 for record in edge_diagnostics_records if record.get("failure_reason") != "OK"),
        "failed_candidate_count": len({record.get("candidate_id") for record in edge_diagnostics_records if record.get("failure_reason") != "OK"}),
        "top_failed_edges": [{"edge": key, "count": count} for key, count in failed_edge_counter.most_common(10)],
        "top_failed_skeleton_families": [{"skeleton_family": key, "count": count} for key, count in failed_family_counter.most_common(10)],
        "fixed_node_pass_through_by_node": [
            {"node": int(node), "coord": [int(GRID_COORDS[int(node)][0]), int(GRID_COORDS[int(node)][1])], "count": count}
            for node, count in fixed_node_counter.most_common(10)
        ],
        "dominant_skeleton_edge_realization_failure_reason": edge_failure_hist.most_common(1)[0][0] if edge_failure_hist else "OK",
        "skeleton_only_mode": bool((run_metadata or {}).get("skeleton_only_mode", False)),
        "skeleton_preparation_pass_count": sum(
            1 for record in trial_records if record.get("skeleton_preparation", {}).get("skeleton_consistency_ready")
        ),
        "skeleton_preparation_fail_count": preparation_failures,
        "cp_sat_skipped_due_to_skeleton_consistency_count": preparation_failures,
        "cp_sat_received_skeleton_candidate_count": received_skeleton_candidates,
        "cp_sat_received_non_skeleton_candidate_count": received_generic_candidates,
        "macro_feasible_but_detailed_infeasible_count": sum(
            1
            for record in trial_records
            if not record.get("verify_is_legal")
            and record.get("cpsat_status") not in {
                "SKIPPED_DIAGNOSTIC_ONLY",
                "SKIPPED_PREPARATION_PARITY_VERIFIED",
                "SKIPPED_SKELETON_CONSISTENCY_NOT_READY",
                "SKELETON_PREPARATION_PATH_MISMATCH",
            }
        ),
        "best_legal_layers_by_new_coverage": structural.summarize_best_records(legal_records, legal=True),
        "best_failed_layers_by_macro_score": _best_failed_by_macro_score(failed_records),
        "exact_cover_possible_by_coverage": exact_possible,
        "exact_cover_attempt_count": 0,
        "recommended_next_action": (
            "Attempt exact cover only after coverage reaches 120 edges."
            if not exact_possible
            else "Run exact cover over strict-legal layers."
        ),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Route actual-derived macro-feasible structural candidates with strict verifier.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--macro-feasible-file", type=Path, default=DEFAULT_MACRO_FEASIBLE)
    parser.add_argument("--planar-candidates-file", type=Path, default=DEFAULT_PLANAR_CANDIDATES)
    parser.add_argument("--legal-layer-file", dest="legal_layer_files", action="append", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--time-limit-per-layer", type=float, default=None)
    parser.add_argument("--max-routes-per-edge", type=int, default=None)
    parser.add_argument("--actual-derived-template-file", type=Path, default=DEFAULT_TEMPLATE_FILE)
    parser.add_argument("--skeleton-constrained-routing", action="store_true")
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--diagnostic-only", action="store_true")
    parser.add_argument("--verify-preparation-parity", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--clean-output", action="store_true")
    skeleton_pool_mode = parser.add_mutually_exclusive_group()
    skeleton_pool_mode.add_argument(
        "--skeleton-only",
        action="store_true",
        help="Explicitly require a selected-skeleton candidate for every routed edge (the default constrained mode).",
    )
    skeleton_pool_mode.add_argument("--allow-mixed-skeleton-and-generic-candidates", action="store_true")
    return parser.parse_args(argv)


def main(args: argparse.Namespace | None = None) -> dict[str, Any]:
    parsed = args or parse_args()
    sample_size = int(parsed.sample_size if parsed.sample_size is not None else (5 if parsed.compact else 20 if parsed.quick else 50))
    time_limit = float(parsed.time_limit_per_layer if parsed.time_limit_per_layer is not None else (20 if parsed.compact else 30 if parsed.quick else 60))
    max_routes = int(parsed.max_routes_per_edge if parsed.max_routes_per_edge is not None else 80)
    return run_routing(
        macro_feasible_file=parsed.macro_feasible_file,
        planar_candidates_file=parsed.planar_candidates_file,
        legal_layer_files=parsed.legal_layer_files,
        output_dir=parsed.output_dir,
        sample_size=sample_size,
        seed=int(parsed.seed),
        time_limit_per_layer=time_limit,
        max_routes_per_edge=max_routes,
        actual_derived_template_file=parsed.actual_derived_template_file,
        skeleton_constrained_routing=bool(parsed.skeleton_constrained_routing),
        diagnostic_only=bool(parsed.diagnostic_only),
        verify_preparation_parity=bool(getattr(parsed, "verify_preparation_parity", False)),
        resume=bool(getattr(parsed, "resume", False)),
        clean_output=bool(getattr(parsed, "clean_output", False)),
        allow_mixed_skeleton_and_generic_candidates=bool(
            getattr(parsed, "allow_mixed_skeleton_and_generic_candidates", False)
        ),
    )


def _diagnostic_only_trial(candidate: Mapping[str, Any], config: Any) -> dict[str, Any]:
    return _run_skeleton_constrained_trial(candidate, config, diagnostic_only=True)


def selected_skeleton_override_by_edge(candidate: Mapping[str, Any]) -> dict[tuple[int, int], dict[str, Any]]:
    result: dict[tuple[int, int], dict[str, Any]] = {}
    for skeleton in candidate.get("selected_skeletons", []) or []:
        if not isinstance(skeleton, Mapping) or not skeleton.get("edge"):
            continue
        edge = structural.normalize_edge(skeleton["edge"])
        result[edge] = dict(skeleton)
    return result


def _diagnostic_realization_failure_reason(skeleton: Mapping[str, Any] | None, failure_detail: Mapping[str, Any] | None = None) -> str:
    if not skeleton:
        return "NO_SELECTED_SKELETON"
    if not skeleton.get("body_entry_vertex") or not skeleton.get("body_exit_vertex"):
        return "SELECTED_SKELETON_MISSING_ENTRY_EXIT"
    if not _points(skeleton.get("ordered_body_waypoints", [])) and not _points(skeleton.get("skeleton_polyline_points", [])) and not skeleton.get("body_grid_edges"):
        return "SELECTED_SKELETON_MISSING_ORDERED_GEOMETRY"
    detail_reason = str((failure_detail or {}).get("failure_reason") or "")
    return detail_reason if detail_reason and detail_reason != "OK" else "GENERATED_ROUTE_LEGALITY_REJECTED"


def _round_robin(candidates: Sequence[Mapping[str, Any]], field: str, rng: random.Random) -> list[Mapping[str, Any]]:
    buckets: dict[str, list[Mapping[str, Any]]] = {}
    for candidate in candidates:
        buckets.setdefault(str(candidate.get(field, "")), []).append(candidate)
    for bucket in buckets.values():
        bucket.sort(key=lambda row: structural.priority_sort_key(row["priority_metrics"]))
    keys = list(buckets)
    rng.shuffle(keys)
    ordered: list[Mapping[str, Any]] = []
    while keys:
        next_keys = []
        for key in keys:
            if buckets[key]:
                ordered.append(buckets[key].pop(0))
            if buckets[key]:
                next_keys.append(key)
        keys = next_keys
    return ordered


def _best_failed_by_macro_score(records: Sequence[Mapping[str, Any]], limit: int = 10) -> list[dict[str, Any]]:
    ordered = sorted(records, key=lambda record: (int(record.get("macro_objective_score", 10**9) or 10**9), str(record.get("edge_set_hash", ""))))
    return [
        {
            "candidate_id": record.get("candidate_id"),
            "edge_set_hash": record.get("edge_set_hash"),
            "macro_objective_score": record.get("macro_objective_score"),
            "cpsat_status": record.get("cpsat_status"),
            "failure_type": record.get("failure_type"),
        }
        for record in ordered[:limit]
    ]


def _avg(values: Any) -> float:
    items = [float(value or 0.0) for value in values]
    return sum(items) / len(items) if items else 0.0


def _append(handle: Any, record: Mapping[str, Any]) -> None:
    handle.write(json.dumps(record, sort_keys=True) + "\n")
    handle.flush()


def _run_metadata(
    *,
    diagnostic_only: bool,
    skeleton_constrained_routing: bool,
    skeleton_only_mode: bool,
    template_file: str | Path,
    selected_candidate_ids: Sequence[Any],
) -> dict[str, Any]:
    started_at = datetime.now(timezone.utc)
    run_id = f"stage6d4g_{started_at.strftime('%Y%m%dT%H%M%SZ')}_{started_at.microsecond:06d}"
    try:
        commit_hash = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit_hash = "unavailable"
    return {
        "run_id": run_id,
        "run_started_at": started_at.isoformat(),
        "diagnostic_only": diagnostic_only,
        "skeleton_constrained_routing": skeleton_constrained_routing,
        "skeleton_only_mode": skeleton_only_mode,
        "template_file": str(template_file),
        "selected_candidate_ids": list(selected_candidate_ids),
        "git_commit_hash": commit_hash,
    }


if __name__ == "__main__":
    main()
