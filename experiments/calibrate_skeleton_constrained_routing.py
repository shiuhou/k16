from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k16_router.cpsat_router import solve_route_options, verify_selected_route_options  # noqa: E402
from k16_router.geometry import polyline_to_grid_edges, validate_polyline  # noqa: E402
from k16_router.problem import GRID_COORDS  # noqa: E402
from k16_router.route_generation import CandidateRouteConfig, generate_route_options_for_layer  # noqa: E402
from k16_router.terminal import build_terminal_boxes  # noqa: E402

DEFAULT_KNOWN_GOOD = ROOT / "outputs" / "legal_layer_pool" / "calibration" / "known_good_layers.jsonl"
DEFAULT_ACTUAL_SKELETONS = ROOT / "outputs" / "legal_layer_pool" / "body_skeleton_calibration" / "actual_skeletons.jsonl"
DEFAULT_TEMPLATE_FILE = ROOT / "outputs" / "legal_layer_pool" / "body_skeleton_templates" / "actual_derived_templates_v3.jsonl"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "legal_layer_pool" / "skeleton_realization_calibration"


def run_calibration(
    *,
    known_good_layers_file: str | Path = DEFAULT_KNOWN_GOOD,
    actual_skeletons_file: str | Path | None = None,
    template_file: str | Path = DEFAULT_TEMPLATE_FILE,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    max_layers: int | None = None,
    selected_skeleton_mapping_mode: str = "actual_direct",
) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    layer_results_path = output / "layer_results.jsonl"
    failures_path = output / "edge_realization_failures.jsonl"
    replay_diagnosis_path = output / "replay_failure_diagnosis.jsonl"
    replay_forensics_path = output / "replay_failure_forensics.json"
    layer_results_path.write_text("", encoding="utf-8")
    failures_path.write_text("", encoding="utf-8")
    replay_diagnosis_path.write_text("", encoding="utf-8")

    layers = read_jsonl(known_good_layers_file)
    if max_layers is not None:
        layers = layers[: int(max_layers)]
    config = build_skeleton_constrained_config(template_file)
    actual_skeleton_rows = read_jsonl(actual_skeletons_file or DEFAULT_ACTUAL_SKELETONS)
    template_rows = read_jsonl(template_file)
    selected_skeleton_index = build_selected_skeleton_index(actual_skeleton_rows)
    saved_route_index = build_saved_route_index(layers, known_good_layers_file)
    selected_skeletons_by_layer_and_edge = build_selected_skeletons_by_layer_and_edge(
        layers,
        selected_skeleton_index,
        saved_route_index=saved_route_index,
        source_file=known_good_layers_file,
        actual_skeleton_file_empty=not actual_skeleton_rows,
        template_file_empty=not template_rows,
    )
    layer_results: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []
    replay_diagnosis_rows: list[dict[str, Any]] = []
    selected_skeleton_count = 0
    selected_skeleton_count_by_layer: dict[str, int] = {}
    edges_missing_selected_skeleton_count = 0
    mapping_failure_counter: Counter[str] = Counter()
    selected_skeleton_source_counter: Counter[str] = Counter()
    selected_skeleton_source_mismatch_count = 0

    with layer_results_path.open("a", encoding="utf-8") as layer_file, failures_path.open("a", encoding="utf-8") as failure_file, replay_diagnosis_path.open("a", encoding="utf-8") as diagnosis_file:
        for index, layer in enumerate(layers):
            edges = [tuple(map(int, edge)) for edge in layer.get("edge_list", [])]
            layer_id = normalize_layer_id(layer.get("layer_id", layer.get("calibration_layer_id", index)))
            selected_skeletons_for_layer: dict[tuple[int, int], dict[str, Any]] = {}
            missing_selected_reasons: dict[tuple[int, int], str] = {}
            if selected_skeleton_mapping_mode == "actual_direct":
                layer_mapping = selected_skeletons_by_layer_and_edge.get(layer_id, {})
                selected_skeletons_for_layer = {edge: dict(skeleton) for edge, skeleton in layer_mapping.get("selected", {}).items()}
                missing_selected_reasons = dict(layer_mapping.get("missing", {}))
            selected_skeleton_count += len(selected_skeletons_for_layer)
            selected_skeleton_count_by_layer[layer_id] = len(selected_skeletons_for_layer)
            edges_missing_selected_skeleton_count += len(missing_selected_reasons)
            mapping_failure_counter.update(missing_selected_reasons.values())
            layer_edge_hash = str(layer.get("edge_set_hash") or edge_set_hash_for_edges(edges))
            terminal_boxes = build_terminal_boxes(GRID_COORDS, edges, config)
            for skeleton in selected_skeletons_for_layer.values():
                selected_skeleton_source_counter.update([_source_key_for_skeleton(skeleton)])
                if skeleton.get("edge_set_hash") and str(skeleton.get("edge_set_hash")) != layer_edge_hash:
                    selected_skeleton_source_mismatch_count += 1
            diagnostics: dict[str, Any] = {}
            route_options = generate_route_options_for_layer(
                edges,
                GRID_COORDS,
                terminal_boxes,
                config=config,
                candidate_diagnostics=diagnostics,
                selected_body_skeleton_by_edge_override=selected_skeletons_for_layer
                if selected_skeleton_mapping_mode == "actual_direct"
                else None,
            )
            edge_reports = diagnostics.get("edges", [])
            if selected_skeleton_mapping_mode == "generated_palette_assignment":
                generated_selected = _selected_skeletons_from_assignment_report(diagnostics.get("body_skeleton_assignment", {}))
                selected_skeleton_count += len(generated_selected)
                selected_skeleton_count_by_layer[layer_id] = len(generated_selected)
            final_candidate_field = (
                "final_actual_replay_candidate_count"
                if selected_skeleton_mapping_mode == "actual_direct"
                else "final_selected_skeleton_candidate_count"
            )
            final_skeleton_counts = {
                normalize_edge_key(report.get("edge", [])): int(report.get(final_candidate_field, 0) or 0)
                for report in edge_reports
            }
            missing_edges = [list(edge) for edge in edges if final_skeleton_counts.get(normalize_edge_key(edge), 0) <= 0]
            result = (
                solve_route_options(
                    edges,
                    route_options,
                    config,
                    terminal_boxes=terminal_boxes,
                    coords=GRID_COORDS,
                )
                if not missing_edges
                else {"status": "SKIPPED_MISSING_SKELETON_CANDIDATES", "selected_route_options": []}
            )
            verify_report = {"is_legal": False}
            if result.get("selected_route_options"):
                verify_report = verify_selected_route_options(
                    result["selected_route_options"],
                    terminal_boxes=terminal_boxes,
                    coords=GRID_COORDS,
                    config=config,
                    layer_edges=edges,
                )
            row = {
                "calibration_layer_id": layer_id,
                "edge_set_hash": layer.get("edge_set_hash"),
                "selected_skeleton_mapping_mode": selected_skeleton_mapping_mode,
                "selected_skeleton_count": len(selected_skeletons_for_layer),
                "edges_missing_selected_skeleton_count": len(missing_selected_reasons),
                "strict_baseline_legal": bool(layer.get("verify_is_legal", layer.get("strict_verifier_passed", True))),
                "edges_with_selected_skeleton": len(selected_skeletons_for_layer),
                "edges_with_raw_skeleton_realization": sum(1 for report in edge_reports if int(report.get("raw_selected_skeleton_candidate_count", 0) or 0) > 0),
                "edges_with_legal_skeleton_realization": sum(1 for report in edge_reports if int(report.get("raw_selected_skeleton_candidate_count", 0) or 0) > 0),
                "edges_with_final_skeleton_candidate": len(edges) - len(missing_edges),
                "actual_replay_raw_candidate_count": sum(int(report.get("raw_actual_replay_candidate_count", 0) or 0) for report in edge_reports),
                "actual_replay_final_candidate_count": sum(int(report.get("final_actual_replay_candidate_count", 0) or 0) for report in edge_reports),
                "skeleton_candidate_retention_ratio": _retention_ratio(edge_reports),
                "cpsat_status": result.get("status"),
                "verify_is_legal": bool(verify_report.get("is_legal")),
                "missing_skeleton_candidate_edges": missing_edges,
            }
            layer_results.append(row)
            layer_file.write(json.dumps(row, sort_keys=True) + "\n")
            layer_file.flush()
            for report in edge_reports:
                if int(report.get(final_candidate_field, 0) or 0) > 0:
                    continue
                edge_key = normalize_edge_key(report.get("edge", []))
                skeleton = selected_skeletons_for_layer.get(edge_key) or {}
                reason = missing_selected_reasons.get(edge_key)
                if not reason:
                    reason = report.get("selected_skeleton_candidate_failure_reason", "UNKNOWN")
                    if selected_skeleton_mapping_mode == "actual_direct" and reason == "NO_SELECTED_SKELETON":
                        reason = "SELECTED_SKELETON_NOT_PASSED_TO_ROUTE_GENERATION"
                    elif selected_skeleton_mapping_mode == "generated_palette_assignment" and reason == "NO_SELECTED_SKELETON":
                        if not diagnostics.get("body_skeleton_assignment"):
                            reason = "MACRO_ASSIGNMENT_NOT_RUN"
                        else:
                            reason = "MACRO_ASSIGNMENT_NO_SELECTED_SKELETON"
                diagnosis = diagnose_replay_failure(
                    layer=layer,
                    layer_index=index,
                    edge=edge_key,
                    skeleton=skeleton,
                    report=report,
                    reason=reason,
                    source_file=known_good_layers_file,
                )
                failure = {
                    "calibration_layer_id": row["calibration_layer_id"],
                    "edge": report.get("edge"),
                    "skeleton_id": skeleton.get("skeleton_id"),
                    "skeleton_template_id": skeleton.get("skeleton_template_id"),
                    "route_points": skeleton.get("full_route_points_ordered", []),
                    "failure_stage": diagnosis["failure_stage"],
                    "reason": diagnosis["failure_stage"],
                    "legality_message": diagnosis["exact_error_message"],
                    "raw_selected_skeleton_candidate_count": report.get("raw_selected_skeleton_candidate_count", 0),
                    "final_selected_skeleton_candidate_count": report.get("final_selected_skeleton_candidate_count", 0),
                    "raw_actual_replay_candidate_count": report.get("raw_actual_replay_candidate_count", 0),
                    "final_actual_replay_candidate_count": report.get("final_actual_replay_candidate_count", 0),
                }
                failure_rows.append(failure)
                replay_diagnosis_rows.append(diagnosis)
                failure_file.write(json.dumps(failure, sort_keys=True) + "\n")
                failure_file.flush()
                diagnosis_file.write(json.dumps(diagnosis, sort_keys=True) + "\n")
                diagnosis_file.flush()

    summary = build_summary(
        layer_results,
        failure_rows,
        output,
        actual_skeleton_loaded_count=len(actual_skeleton_rows),
        selected_skeleton_count=selected_skeleton_count,
        selected_skeleton_count_by_layer=selected_skeleton_count_by_layer,
        edges_missing_selected_skeleton_count=edges_missing_selected_skeleton_count,
        selected_skeleton_mapping_mode=selected_skeleton_mapping_mode,
        mapping_failure_counts=mapping_failure_counter,
        selected_skeleton_source_count_by_source=selected_skeleton_source_counter,
        layer_uid_collision_count=int(selected_skeleton_index.get("stats", {}).get("layer_uid_collision_count", 0)),
        selected_skeleton_source_mismatch_count=selected_skeleton_source_mismatch_count,
    )
    replay_forensics = build_replay_failure_forensics(replay_diagnosis_rows, failure_rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    replay_forensics_path.write_text(json.dumps(replay_forensics, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def build_skeleton_constrained_config(template_file: str | Path) -> CandidateRouteConfig:
    return CandidateRouteConfig(
        config_name="Stage 6D.4 skeleton-constrained calibration",
        max_routes_per_edge=80,
        time_limit_seconds=10,
        enable_body_skeleton_assignment=True,
        enable_actual_derived_skeleton_palette=True,
        actual_derived_template_file=str(template_file),
        max_actual_derived_skeletons_per_edge=200,
        preserve_actual_derived_skeletons_in_selection=True,
        enable_skeleton_constrained_routing=True,
        preserve_selected_skeleton_candidates_in_pruning=True,
        preserve_actual_replay_candidates_in_pruning=True,
        min_skeleton_candidates_per_edge=1,
        max_skeleton_realizations_per_edge=8,
        skeleton_candidate_score_bonus=-500.0,
        skeleton_realization_template_file=str(template_file),
    )


def build_summary(
    layer_results: Sequence[Mapping[str, Any]],
    failure_rows: Sequence[Mapping[str, Any]],
    output_dir: Path,
    *,
    actual_skeleton_loaded_count: int = 0,
    selected_skeleton_count: int = 0,
    selected_skeleton_count_by_layer: Mapping[str, int] | None = None,
    edges_missing_selected_skeleton_count: int = 0,
    selected_skeleton_mapping_mode: str = "generated_palette_assignment",
    mapping_failure_counts: Mapping[str, int] | None = None,
    selected_skeleton_source_count_by_source: Mapping[str, int] | None = None,
    layer_uid_collision_count: int = 0,
    selected_skeleton_source_mismatch_count: int = 0,
) -> dict[str, Any]:
    tested = len(layer_results)
    final_counts = [int(row.get("edges_with_final_skeleton_candidate", 0) or 0) for row in layer_results]
    strict_legal = sum(1 for row in layer_results if row.get("verify_is_legal"))
    expected_selected_count = sum(30 for _ in layer_results)
    selected_skeleton_wiring_ok = bool(tested and selected_skeleton_count == expected_selected_count and not edges_missing_selected_skeleton_count)
    actual_replay_raw = sum(int(row.get("actual_replay_raw_candidate_count", 0) or 0) for row in layer_results)
    actual_replay_final = sum(int(row.get("actual_replay_final_candidate_count", 0) or 0) for row in layer_results)
    return {
        "output_dir": str(output_dir),
        "tested_known_legal_layer_count": tested,
        "actual_skeleton_loaded_count": actual_skeleton_loaded_count,
        "selected_skeleton_count": selected_skeleton_count,
        "selected_skeleton_count_by_layer": dict(selected_skeleton_count_by_layer or {}),
        "edges_missing_selected_skeleton_count": edges_missing_selected_skeleton_count,
        "selected_skeleton_mapping_mode": selected_skeleton_mapping_mode,
        "selected_skeleton_wiring_ok": selected_skeleton_wiring_ok,
        "selected_skeleton_mapping_failure_counts": dict(mapping_failure_counts or {}),
        "actual_skeleton_source_count": len(selected_skeleton_source_count_by_source or {}),
        "selected_skeleton_source_count_by_source": dict(selected_skeleton_source_count_by_source or {}),
        "layer_uid_collision_count": int(layer_uid_collision_count),
        "selected_skeleton_source_mismatch_count": int(selected_skeleton_source_mismatch_count),
        "strict_baseline_pass_count": sum(1 for row in layer_results if row.get("strict_baseline_legal")),
        "skeleton_realization_candidate_success_count": sum(1 for row in layer_results if int(row.get("edges_with_final_skeleton_candidate", 0) or 0) >= 30),
        "actual_replay_raw_candidate_count": actual_replay_raw,
        "actual_replay_final_candidate_count": actual_replay_final,
        "actual_replay_pruned_count": max(0, actual_replay_raw - actual_replay_final),
        "replay_candidates_preserved": bool(actual_replay_raw == actual_replay_final),
        "actual_replay_edges_with_candidate": actual_replay_final
        if selected_skeleton_mapping_mode == "actual_direct"
        else 0,
        "actual_replay_edges_without_candidate": max(0, expected_selected_count - actual_replay_final)
        if selected_skeleton_mapping_mode == "actual_direct"
        else 0,
        "actual_replay_cpsat_optimal_count": sum(1 for row in layer_results if selected_skeleton_mapping_mode == "actual_direct" and row.get("cpsat_status") == "OPTIMAL"),
        "actual_replay_strict_legal_count": strict_legal if selected_skeleton_mapping_mode == "actual_direct" else 0,
        "template_generated_edges_with_candidate": sum(int(row.get("edges_with_final_skeleton_candidate", 0) or 0) for row in layer_results)
        if selected_skeleton_mapping_mode == "generated_palette_assignment"
        else 0,
        "template_generated_edges_without_candidate": sum(max(0, 30 - int(row.get("edges_with_final_skeleton_candidate", 0) or 0)) for row in layer_results)
        if selected_skeleton_mapping_mode == "generated_palette_assignment"
        else 0,
        "template_generated_cpsat_optimal_count": sum(
            1 for row in layer_results if selected_skeleton_mapping_mode == "generated_palette_assignment" and row.get("cpsat_status") == "OPTIMAL"
        ),
        "template_generated_strict_legal_count": strict_legal if selected_skeleton_mapping_mode == "generated_palette_assignment" else 0,
        "skeleton_constrained_cpsat_optimal_count": sum(1 for row in layer_results if row.get("cpsat_status") == "OPTIMAL"),
        "skeleton_constrained_strict_legal_count": strict_legal,
        "average_edges_with_final_skeleton_candidate": sum(final_counts) / tested if tested else 0.0,
        "edges_without_final_skeleton_candidate_count": sum(max(0, 30 - count) for count in final_counts),
        "top_realization_failure_reasons": dict(Counter(str(row.get("reason", "UNKNOWN")) for row in failure_rows).most_common(10)),
        "skeleton_realization_calibrated": bool(tested and strict_legal == tested),
    }


def build_replay_failure_forensics(
    replay_diagnosis_rows: Sequence[Mapping[str, Any]],
    failure_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    failure_stage_histogram = Counter(str(row.get("failure_stage", "UNKNOWN")) for row in replay_diagnosis_rows)
    failure_stage_by_layer: dict[str, Counter[str]] = {}
    for row in replay_diagnosis_rows:
        layer_id = str(row.get("layer_id", row.get("calibration_layer_id", "unknown")))
        failure_stage_by_layer.setdefault(layer_id, Counter()).update([str(row.get("failure_stage", "UNKNOWN"))])

    comparisons = []
    for row in replay_diagnosis_rows[:10]:
        comparisons.append(
            {
                "layer_id": row.get("layer_id"),
                "edge": row.get("edge"),
                "skeleton_id": row.get("skeleton_id"),
                "skeleton_template_id": row.get("skeleton_template_id"),
                "failure_stage": row.get("failure_stage"),
                "source_route_points": row.get("source_route_points", []),
                "stored_full_route_points": row.get("stored_full_route_points", []),
                "replay_route_points": row.get("replay_route_points", []),
                "source_route_missing": bool(row.get("source_route_missing")),
                "source_stored_resource_match": bool(row.get("source_stored_resource_match")),
                "source_replay_resource_match": bool(row.get("source_replay_resource_match")),
                "stored_replay_resource_match": bool(row.get("stored_replay_resource_match")),
                "exact_error_message": row.get("exact_error_message"),
            }
        )

    return {
        "failed_edge_count": len(replay_diagnosis_rows),
        "failure_stage_histogram": dict(failure_stage_histogram.most_common()),
        "failure_stage_by_layer": {
            layer_id: dict(counter.most_common())
            for layer_id, counter in sorted(failure_stage_by_layer.items())
        },
        "source_route_missing_count": sum(1 for row in replay_diagnosis_rows if row.get("source_route_missing")),
        "source_replay_resource_mismatch_count": sum(
            1
            for row in replay_diagnosis_rows
            if row.get("source_route_points") and row.get("replay_route_points") and not row.get("source_replay_resource_match")
        ),
        "stored_replay_resource_mismatch_count": sum(
            1
            for row in replay_diagnosis_rows
            if row.get("stored_full_route_points") and row.get("replay_route_points") and not row.get("stored_replay_resource_match")
        ),
        "source_vs_replay_comparisons": comparisons,
        "failure_rows_written": len(failure_rows),
    }


def _failure_stage_for_reason(reason: str) -> str:
    if reason in {"REALIZATION_PRUNED", "REPLAY_ROUTE_PRUNED"}:
        return "REPLAY_PRUNED"
    if reason in {"SELECTED_SKELETON_REALIZATION_FAILED_LEGALITY", "REALIZATION_FAILED_LEGALITY"}:
        return "REPLAY_LEGALITY_FILTER_FAILED"
    if reason in {
        "MISSING_ACTUAL_SKELETON_FOR_EDGE",
        "LAYER_ID_MISMATCH",
        "EDGE_KEY_MISMATCH",
        "TEMPLATE_FILE_EMPTY",
        "MACRO_ASSIGNMENT_NOT_RUN",
        "MACRO_ASSIGNMENT_NO_SELECTED_SKELETON",
        "SELECTED_SKELETON_NOT_PASSED_TO_ROUTE_GENERATION",
    }:
        return reason
    if reason == "TEMPLATE_FILE_EMPTY":
        return "TEMPLATE_FILE_EMPTY"
    if reason.startswith("MACRO_ASSIGNMENT"):
        return reason
    return "REPLAY_LEGALITY_FILTER_FAILED"


def diagnose_replay_failure(
    *,
    layer: Mapping[str, Any],
    layer_index: int,
    edge: tuple[int, int],
    skeleton: Mapping[str, Any],
    report: Mapping[str, Any],
    reason: str,
    source_file: str | Path,
) -> dict[str, Any]:
    route_points = [_point(point) for point in skeleton.get("full_route_points_ordered", []) if _point_like(point)]
    source_route_points = [_point(point) for point in skeleton.get("source_full_route_points_ordered", []) if _point_like(point)]
    if not source_route_points:
        source_route_points = [_point(point) for point in skeleton.get("source_route_points_ordered", []) if _point_like(point)]
    replay_route_points = _actual_replay_points_for_edge(edge, skeleton)
    normalized_edge = normalize_edge_key(edge)
    expected_coords = [list(_coord(GRID_COORDS, normalized_edge[0])), list(_coord(GRID_COORDS, normalized_edge[1]))]
    start_port_id = str(skeleton.get("start_port_id") or skeleton.get("start_port") or "")
    end_port_id = str(skeleton.get("end_port_id") or skeleton.get("end_port") or "")
    failure_stage = _detailed_replay_failure_stage(skeleton, report, reason, edge=edge)
    return {
        "source_file": str(skeleton.get("source_file") or source_file),
        "source_layer_uid": skeleton.get("source_layer_uid") or _source_layer_uid(layer, layer_index, source_file),
        "layer_id": normalize_layer_id(layer.get("layer_id", layer.get("calibration_layer_id", layer_index))),
        "edge": list(edge),
        "normalized_edge": list(normalized_edge),
        "skeleton_id": skeleton.get("skeleton_id"),
        "skeleton_template_id": skeleton.get("skeleton_template_id"),
        "has_full_route_points_ordered": bool(route_points),
        "full_route_point_count": len(route_points),
        "has_start_port": bool(start_port_id),
        "has_end_port": bool(end_port_id),
        "start_port_id": start_port_id,
        "end_port_id": end_port_id,
        "route_endpoint_points": [list(route_points[0]), list(route_points[-1])] if route_points else [],
        "expected_edge_endpoint_coords": expected_coords,
        "source_route_points": [list(point) for point in source_route_points],
        "stored_full_route_points": [list(point) for point in route_points],
        "replay_route_points": [list(point) for point in replay_route_points],
        "source_route_missing": not bool(source_route_points),
        "source_stored_resource_match": bool(source_route_points and route_points and tuple(source_route_points) == tuple(route_points)),
        "source_replay_resource_match": bool(source_route_points and replay_route_points and tuple(source_route_points) == tuple(replay_route_points)),
        "stored_replay_resource_match": bool(route_points and replay_route_points and tuple(route_points) == tuple(replay_route_points)),
        "failure_stage": failure_stage,
        "exact_error_message": str(report.get("actual_replay_candidate_failure_reason") or report.get("selected_skeleton_candidate_failure_reason") or reason),
        "raw_actual_replay_candidate_count": int(report.get("raw_actual_replay_candidate_count", 0) or 0),
        "final_actual_replay_candidate_count": int(report.get("final_actual_replay_candidate_count", 0) or 0),
    }


def _detailed_replay_failure_stage(
    skeleton: Mapping[str, Any],
    report: Mapping[str, Any],
    reason: str,
    *,
    edge: tuple[int, int] | None = None,
) -> str:
    route_points = [_point(point) for point in skeleton.get("full_route_points_ordered", []) if _point_like(point)]
    if not route_points:
        return "FULL_ROUTE_POINTS_MISSING"
    if len(route_points) < 2:
        return "FULL_ROUTE_POINTS_TOO_SHORT"
    if not validate_polyline(route_points):
        return "FULL_ROUTE_NON_MANHATTAN"
    try:
        polyline_to_grid_edges(route_points, track_step=1)
    except ValueError:
        return "REPLAY_RESOURCE_EXTRACTION_FAILED"
    if not (skeleton.get("start_port_id") or skeleton.get("start_port")) or not (skeleton.get("end_port_id") or skeleton.get("end_port")):
        return "EDGE_ENDPOINT_MISMATCH"
    if edge is not None and not _actual_replay_points_for_edge(edge, skeleton):
        return "EDGE_ORIENTATION_MISMATCH_NOT_FIXED"
    source_route_points = [_point(point) for point in skeleton.get("source_full_route_points_ordered", []) if _point_like(point)]
    if source_route_points:
        replay_route_points = _actual_replay_points_for_edge(edge or normalize_edge_key(skeleton.get("edge", (0, 0))), skeleton)
        if replay_route_points and tuple(source_route_points) != tuple(replay_route_points):
            return "SOURCE_REPLAY_RESOURCE_MISMATCH"
    elif not skeleton.get("source_file") and not skeleton.get("source_collection"):
        return "SOURCE_ROUTE_MISSING"
    replay_reason = str(report.get("actual_replay_candidate_failure_reason") or "")
    if replay_reason in {"REPLAY_PRUNED", "REPLAY_ROUTE_PRUNED"}:
        return "REPLAY_PRUNED"
    if int(report.get("raw_actual_replay_candidate_count", 0) or 0) <= 0:
        return "REPLAY_LEGALITY_FILTER_FAILED"
    if reason == "REALIZATION_PRUNED":
        return "REPLAY_PRUNED"
    return _failure_stage_for_reason(reason)


def _actual_replay_points_for_edge(edge: tuple[int, int], skeleton: Mapping[str, Any]) -> tuple[tuple[int, int], ...]:
    route_points = tuple(_point(point) for point in skeleton.get("full_route_points_ordered", []) if _point_like(point))
    if len(route_points) < 2:
        return ()
    source_edge_raw = skeleton.get("source_edge") or skeleton.get("edge") or edge
    try:
        source_edge = (int(source_edge_raw[0]), int(source_edge_raw[1]))
    except (TypeError, ValueError, IndexError):
        source_edge = edge
    if source_edge == (int(edge[1]), int(edge[0])):
        return tuple(reversed(route_points))
    return route_points


def _point_like(value: Any) -> bool:
    return isinstance(value, (list, tuple)) and len(value) == 2


def _point(value: Any) -> tuple[int, int]:
    return (int(value[0]), int(value[1]))


def _coord(coords: Sequence[Sequence[int]], node: int) -> tuple[int, int]:
    point = coords[int(node)]
    return (int(point[0]), int(point[1]))


def build_saved_route_index(
    layers: Sequence[Mapping[str, Any]],
    known_good_layers_file: str | Path,
) -> dict[tuple[str, str, tuple[int, int]], dict[str, Any]]:
    index: dict[tuple[str, str, tuple[int, int]], dict[str, Any]] = {}
    source_path = Path(known_good_layers_file)
    for layer_index, layer in enumerate(layers):
        edges = [normalize_edge_key(edge) for edge in layer.get("edge_list", [])]
        edge_hash = str(layer.get("edge_set_hash") or edge_set_hash_for_edges(edges))
        solution = _find_saved_solution(layer, source_path)
        if not solution:
            continue
        layer_id = normalize_layer_id(layer.get("layer_id", layer.get("calibration_layer_id", layer_index)))
        source_layer_uid = _source_layer_uid(layer, layer_index, source_path)
        for route in solution.get("selected_routes", []):
            edge = normalize_edge_key(route.get("edge", ()))
            full_route_points = [_point(point) for point in route.get("polyline", []) if _point_like(point)]
            if not full_route_points:
                continue
            record = {
                "source_file": str(_saved_solution_path(layer, source_path) or source_path),
                "source_collection": str(source_path),
                "source_layer_uid": source_layer_uid,
                "layer_id": layer_id,
                "calibration_layer_id": layer_id,
                "edge_set_hash": edge_hash,
                "layer_edge_set_hash": edge_hash,
                "source_edge": list(route.get("edge", edge)),
                "normalized_edge": list(edge),
                "start_port_id": str(route.get("start_port", "")),
                "end_port_id": str(route.get("end_port", "")),
                "start_port": str(route.get("start_port", "")),
                "end_port": str(route.get("end_port", "")),
                "source_full_route_points_ordered": [list(point) for point in full_route_points],
                "full_route_points_ordered": [list(point) for point in full_route_points],
                "full_route_segments_ordered": [[list(a), list(b)] for a, b in zip(full_route_points, full_route_points[1:])],
                "route_family": str(route.get("route_family", "SAVED_SELECTED_ROUTE")),
                "source_route_index": int(route.get("route_index", 0) or 0),
                "source_route_length": int(route.get("length", 0) or 0),
                "source_route_bend_count": int(route.get("bend_count", 0) or 0),
            }
            index[(source_layer_uid, edge_hash, edge)] = record
    return index


def enrich_skeleton_with_saved_route(
    skeleton: dict[str, Any],
    saved_route: Mapping[str, Any] | None,
    *,
    layer: Mapping[str, Any],
    layer_index: int,
) -> dict[str, Any]:
    if saved_route:
        for key, value in saved_route.items():
            if key in {
                "full_route_points_ordered",
                "source_full_route_points_ordered",
                "full_route_segments_ordered",
                "start_port_id",
                "end_port_id",
                "start_port",
                "end_port",
                "source_edge",
                "normalized_edge",
                "source_file",
                "source_collection",
                "source_layer_uid",
                "layer_edge_set_hash",
                "route_family",
                "source_route_index",
                "source_route_length",
                "source_route_bend_count",
            } or not skeleton.get(key):
                skeleton[key] = value
    skeleton.setdefault("source_layer_uid", _source_layer_uid(layer, layer_index, skeleton.get("source_collection") or skeleton.get("source_file") or ""))
    skeleton.setdefault("layer_edge_set_hash", skeleton.get("edge_set_hash") or edge_set_hash_for_edges(layer.get("edge_list", [])))
    skeleton.setdefault("normalized_edge", list(normalize_edge_key(skeleton.get("edge", (0, 0)))))
    return skeleton


def _find_saved_solution(layer: Mapping[str, Any], source_path: Path) -> dict[str, Any] | None:
    path = _saved_solution_path(layer, source_path)
    if path is None:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _saved_solution_path(layer: Mapping[str, Any], source_path: Path) -> Path | None:
    layer_id = layer.get("layer_id", layer.get("calibration_layer_id"))
    if layer_id is None:
        return None
    try:
        filename = f"layer_{int(layer_id)}.json"
    except (TypeError, ValueError):
        return None
    parent = source_path.parent
    candidates = [
        parent / "legal_layers" / filename,
        parent / "legal_layer_files" / filename,
        parent / "gate1_template_quick" / "legal_layers" / filename,
        parent / "gate0_known_good" / "legal_layers" / filename,
    ]
    expected_hash = str(layer.get("edge_set_hash") or edge_set_hash_for_edges(layer.get("edge_list", [])))
    for candidate in candidates:
        if not candidate.exists():
            continue
        try:
            solution = json.loads(candidate.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if edge_set_hash_for_edges(solution.get("edge_list", [])) == expected_hash:
            return candidate
    return None


def _source_key_for_skeleton(row: Mapping[str, Any]) -> str:
    return str(
        row.get("source_file")
        or row.get("source_collection")
        or row.get("source_path")
        or row.get("_source_file")
        or "unknown_source"
    )


def _stable_skeleton_uid(row: Mapping[str, Any]) -> str:
    layer_id = normalize_layer_id(row.get("calibration_layer_id", row.get("layer_id", "")))
    edge_hash = str(row.get("edge_set_hash") or row.get("layer_edge_set_hash") or "")
    if not layer_id or not edge_hash:
        return ""
    return f"{_source_key_for_skeleton(row)}|{layer_id}|{edge_hash}"


def _source_layer_uid(layer: Mapping[str, Any], layer_index: int, source_file: str | Path) -> str:
    layer_id = normalize_layer_id(layer.get("layer_id", layer.get("calibration_layer_id", layer_index)))
    edge_hash = str(layer.get("edge_set_hash") or edge_set_hash_for_edges(layer.get("edge_list", [])))
    return f"{source_file}|{layer_id}|{edge_hash}"


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        return []
    return [json.loads(line) for line in file_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def normalize_edge_key(edge: Any) -> tuple[int, int]:
    if isinstance(edge, str):
        parts = edge.strip().strip("()[]").split(",")
        if len(parts) != 2:
            raise ValueError(f"Invalid edge key: {edge!r}")
        edge = (parts[0], parts[1])
    if not isinstance(edge, Sequence) or len(edge) != 2:
        raise ValueError(f"Invalid edge key: {edge!r}")
    u, v = int(edge[0]), int(edge[1])
    return (u, v) if u <= v else (v, u)


def normalize_layer_id(layer_id: Any) -> str:
    return str(layer_id)


def build_selected_skeleton_index(
    actual_skeleton_rows: Sequence[Mapping[str, Any]],
) -> dict[str, dict[tuple[str, tuple[int, int]], dict[str, Any]]]:
    by_layer_and_edge: dict[tuple[str, tuple[int, int]], dict[str, Any]] = {}
    by_hash_and_edge: dict[tuple[str, tuple[int, int]], dict[str, Any]] = {}
    by_stable_uid_and_edge: dict[tuple[str, tuple[int, int]], dict[str, Any]] = {}
    seen_layer_edge_hashes: dict[tuple[str, tuple[int, int]], set[str]] = {}
    stable_seen: set[tuple[str, tuple[int, int]]] = set()
    layer_uid_collision_count = 0
    for row in actual_skeleton_rows:
        edge = normalize_edge_key(row.get("edge", ()))
        skeleton = dict(row)
        skeleton.setdefault("skeleton_source", "actual_direct")
        skeleton.setdefault("skeleton_template_id", skeleton.get("skeleton_id", "actual_direct"))
        skeleton.setdefault("source_collection", _source_key_for_skeleton(row))
        if "calibration_layer_id" in row or "layer_id" in row:
            layer_id = normalize_layer_id(row.get("calibration_layer_id", row.get("layer_id")))
            by_layer_and_edge[(layer_id, edge)] = skeleton
            edge_set_hash_for_row = str(row.get("edge_set_hash") or "")
            if edge_set_hash_for_row:
                seen_layer_edge_hashes.setdefault((layer_id, edge), set()).add(edge_set_hash_for_row)
        edge_set_hash = row.get("edge_set_hash")
        if edge_set_hash:
            by_hash_and_edge[(str(edge_set_hash), edge)] = skeleton
        stable_uid = _stable_skeleton_uid(row)
        if stable_uid:
            stable_key = (stable_uid, edge)
            if stable_key in stable_seen:
                layer_uid_collision_count += 1
            stable_seen.add(stable_key)
            by_stable_uid_and_edge[stable_key] = skeleton
    layer_uid_collision_count += sum(max(0, len(hashes) - 1) for hashes in seen_layer_edge_hashes.values())
    return {
        "by_layer_and_edge": by_layer_and_edge,
        "by_hash_and_edge": by_hash_and_edge,
        "by_stable_uid_and_edge": by_stable_uid_and_edge,
        "stats": {"layer_uid_collision_count": layer_uid_collision_count},
    }


def build_selected_skeletons_by_layer_and_edge(
    layers: Sequence[Mapping[str, Any]],
    selected_skeleton_index: Mapping[str, Mapping[tuple[Any, tuple[int, int]], Mapping[str, Any]]],
    *,
    saved_route_index: Mapping[tuple[str, str, tuple[int, int]], Mapping[str, Any]] | None = None,
    source_file: str | Path = "",
    actual_skeleton_file_empty: bool = False,
    template_file_empty: bool = False,
) -> dict[str, dict[str, dict[tuple[int, int], dict[str, Any]] | dict[tuple[int, int], str]]]:
    """Build actual-direct selected skeletons keyed by layer_id and normalized edge."""
    mapping: dict[str, dict[str, dict[tuple[int, int], dict[str, Any]] | dict[tuple[int, int], str]]] = {}
    for layer_index, layer in enumerate(layers):
        layer_id = normalize_layer_id(layer.get("layer_id", layer.get("calibration_layer_id", layer_index)))
        edges = [normalize_edge_key(edge) for edge in layer.get("edge_list", [])]
        selected, missing = select_actual_skeletons_for_layer(
            layer,
            layer_index,
            edges,
            selected_skeleton_index,
            saved_route_index=saved_route_index or {},
            source_file=source_file,
            actual_skeleton_file_empty=actual_skeleton_file_empty,
            template_file_empty=template_file_empty,
        )
        mapping[layer_id] = {"selected": selected, "missing": missing}
    return mapping


def _selected_skeletons_from_assignment_report(report: Mapping[str, Any]) -> dict[tuple[int, int], dict[str, Any]]:
    selected = report.get("selected_skeleton_by_edge", {}) if isinstance(report, Mapping) else {}
    result: dict[tuple[int, int], dict[str, Any]] = {}
    if not isinstance(selected, Mapping):
        return result
    for raw_edge, skeleton in selected.items():
        try:
            edge = normalize_edge_key(raw_edge)
        except (TypeError, ValueError):
            continue
        if isinstance(skeleton, Mapping):
            result[edge] = dict(skeleton)
    return result


def select_actual_skeletons_for_layer(
    layer: Mapping[str, Any],
    layer_index: int,
    edges: Sequence[tuple[int, int]],
    selected_skeleton_index: Mapping[str, Mapping[tuple[Any, tuple[int, int]], Mapping[str, Any]]],
    *,
    saved_route_index: Mapping[tuple[str, str, tuple[int, int]], Mapping[str, Any]] | None = None,
    source_file: str | Path = "",
    actual_skeleton_file_empty: bool = False,
    template_file_empty: bool = False,
) -> tuple[dict[tuple[int, int], dict[str, Any]], dict[tuple[int, int], str]]:
    selected: dict[tuple[int, int], dict[str, Any]] = {}
    missing: dict[tuple[int, int], str] = {}
    layer_id = normalize_layer_id(layer.get("layer_id", layer.get("calibration_layer_id", layer_index)))
    edge_set_hash = str(layer.get("edge_set_hash") or edge_set_hash_for_edges(edges))
    by_layer = selected_skeleton_index.get("by_layer_and_edge", {})
    by_hash = selected_skeleton_index.get("by_hash_and_edge", {})
    by_stable = selected_skeleton_index.get("by_stable_uid_and_edge", {})
    stable_uid = _source_layer_uid(layer, layer_index, source_file or layer.get("source_file") or "")
    for edge in edges:
        edge_key = normalize_edge_key(edge)
        skeleton = by_stable.get((stable_uid, edge_key))
        if not skeleton:
            layer_skeleton = by_layer.get((layer_id, edge_key))
            layer_skeleton_hash = str(layer_skeleton.get("edge_set_hash") or "") if layer_skeleton else ""
            if layer_skeleton and (not edge_set_hash or not layer_skeleton_hash or layer_skeleton_hash == edge_set_hash):
                skeleton = layer_skeleton
        if not skeleton and edge_set_hash:
            skeleton = by_hash.get((edge_set_hash, edge_key))
        if not skeleton:
            skeleton = by_layer.get((layer_id, edge_key))
        if skeleton:
            enriched = enrich_skeleton_with_saved_route(
                dict(skeleton),
                saved_route_index.get((stable_uid, edge_set_hash, edge_key)) if saved_route_index else None,
                layer=layer,
                layer_index=layer_index,
            )
            selected[edge_key] = enriched
            continue
        if actual_skeleton_file_empty:
            missing[edge_key] = "MISSING_ACTUAL_SKELETON_FOR_EDGE"
        elif template_file_empty:
            missing[edge_key] = "TEMPLATE_FILE_EMPTY"
        elif any(key[1] == edge_key for key in by_layer):
            missing[edge_key] = "LAYER_ID_MISMATCH"
        elif any(key[0] == layer_id for key in by_layer):
            missing[edge_key] = "EDGE_KEY_MISMATCH"
        else:
            missing[edge_key] = "MISSING_ACTUAL_SKELETON_FOR_EDGE"
    return selected, missing


def edge_set_hash_for_edges(edges: Sequence[Sequence[int] | tuple[int, int]]) -> str:
    return "|".join(f"({u},{v})" for u, v in sorted(normalize_edge_key(edge) for edge in edges))


def _retention_ratio(edge_reports: Sequence[Mapping[str, Any]]) -> float:
    raw = sum(int(report.get("raw_selected_skeleton_candidate_count", 0) or 0) for report in edge_reports)
    final = sum(int(report.get("final_selected_skeleton_candidate_count", 0) or 0) for report in edge_reports)
    return final / raw if raw else 0.0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate skeleton-constrained detailed routing on known legal layers.")
    parser.add_argument("--known-good-layers-file", type=Path, default=DEFAULT_KNOWN_GOOD)
    parser.add_argument("--actual-skeletons-file", type=Path, default=None)
    parser.add_argument("--template-file", type=Path, default=DEFAULT_TEMPLATE_FILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-layers", type=int, default=None)
    parser.add_argument(
        "--selected-skeleton-mapping-mode",
        choices=("actual_direct", "generated_palette_assignment"),
        default="actual_direct",
    )
    return parser.parse_args(argv)


def main(args: argparse.Namespace | None = None) -> dict[str, Any]:
    parsed = args or parse_args()
    return run_calibration(
        known_good_layers_file=parsed.known_good_layers_file,
        actual_skeletons_file=parsed.actual_skeletons_file,
        template_file=parsed.template_file,
        output_dir=parsed.output_dir,
        max_layers=parsed.max_layers,
        selected_skeleton_mapping_mode=parsed.selected_skeleton_mapping_mode,
    )


if __name__ == "__main__":
    main()
