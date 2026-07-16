from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import calibrate_skeleton_constrained_routing as skeleton_calibration  # noqa: E402
from experiments import calibrate_body_skeleton_oracle as skeleton_oracle  # noqa: E402
from experiments.stage6d7_run_metadata import (  # noqa: E402
    build_run_metadata,
    finalize_run_metadata,
    prepare_clean_output,
    write_run_metadata,
)
from k16_router.cpsat_router import solve_route_options, verify_selected_route_options  # noqa: E402
from k16_router.joint_skeleton_connector_assignment import (  # noqa: E402
    JointAssignmentConfig,
    build_joint_options_from_selected_skeleton_routes,
    diagnose_joint_max_assignable,
    is_actual_replay_route_option,
    run_joint_then_detailed,
)
from k16_router.problem import GRID_COORDS  # noqa: E402
from k16_router.route_generation import make_actual_replay_route_option  # noqa: E402
from k16_router.terminal import build_terminal_boxes  # noqa: E402

DEFAULT_KNOWN_GOOD = ROOT / "outputs/legal_layer_pool/calibration/known_good_layers.jsonl"
DEFAULT_ACTUAL_SKELETONS = ROOT / "outputs/legal_layer_pool/body_skeleton_calibration/actual_skeletons.jsonl"
DEFAULT_TEMPLATES = ROOT / "outputs/legal_layer_pool/body_skeleton_templates/actual_derived_templates_v3.jsonl"
DEFAULT_OUTPUT = ROOT / "outputs/legal_layer_pool/joint_skeleton_connector_calibration"
CODE_PATH_VERSION = "stage6d7-joint-calibration-v2"
OUTPUT_NAMES = (
    "summary.json",
    "run_metadata.json",
    "calibration_trials.jsonl",
    "layer_results.jsonl",
    "joint_option_stats.jsonl",
    "failure_details.jsonl",
)


def run_calibration(
    *,
    known_good_file: str | Path = DEFAULT_KNOWN_GOOD,
    actual_skeletons_file: str | Path = DEFAULT_ACTUAL_SKELETONS,
    template_file: str | Path = DEFAULT_TEMPLATES,
    output_dir: str | Path = DEFAULT_OUTPUT,
    max_layers: int = 8,
    time_limit_per_layer: float = 30.0,
    max_routes_per_edge: int = 200,
) -> dict[str, Any]:
    all_known_good = read_jsonl(known_good_file)
    known_good = all_known_good[:max_layers]
    output = prepare_clean_output(output_dir, OUTPUT_NAMES)
    trials_path = output / "layer_results.jsonl"
    legacy_trials_path = output / "calibration_trials.jsonl"
    option_stats_path = output / "joint_option_stats.jsonl"
    failures_path = output / "failure_details.jsonl"
    summary_path = output / "summary.json"
    metadata_path = output / "run_metadata.json"
    template_path = Path(template_file)
    run_metadata = build_run_metadata(
        root=ROOT,
        template_file=template_path,
        calibration_layer_ids=[
            layer.get("layer_id", layer.get("calibration_layer_id", index))
            for index, layer in enumerate(known_good)
        ],
        code_path_version=CODE_PATH_VERSION,
        clean_output=True,
    )
    run_metadata.update(
        {
            "known_good_file": str(known_good_file),
            "actual_skeletons_file": str(actual_skeletons_file),
            "max_layers": int(max_layers),
            "time_limit_per_layer": float(time_limit_per_layer),
            "max_routes_per_edge": int(max_routes_per_edge),
        }
    )
    write_run_metadata(metadata_path, run_metadata)
    for path in (trials_path, legacy_trials_path, option_stats_path, failures_path):
        path.write_text("", encoding="utf-8")
    if not template_path.exists():
        summary = _template_failure_summary(template_path, "TEMPLATE_FILE_MISSING", run_metadata)
        run_metadata = finalize_run_metadata(run_metadata)
        summary.update(run_metadata)
        write_run_metadata(metadata_path, run_metadata)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return summary
    template_record_count = sum(1 for line in template_path.read_text(encoding="utf-8").splitlines() if line.strip())
    if template_record_count == 0:
        summary = _template_failure_summary(template_path, "TEMPLATE_FILE_EMPTY", run_metadata)
        run_metadata = finalize_run_metadata(run_metadata)
        summary.update(run_metadata)
        write_run_metadata(metadata_path, run_metadata)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return summary
    actual_skeleton_rows = read_jsonl(actual_skeletons_file)
    saved_route_index = skeleton_calibration.build_saved_route_index(known_good, known_good_file)
    route_config = replace(
        skeleton_calibration.build_skeleton_constrained_config(template_file),
        max_routes_per_edge=max_routes_per_edge,
        time_limit_seconds=time_limit_per_layer,
        skeleton_envelope_policy="RADIUS_1_ENVELOPE",
        skeleton_envelope_radius=1,
        reject_body_resource_leakage=True,
        preserve_envelope_compliant_candidates_in_pruning=True,
    )
    joint_config = JointAssignmentConfig(time_limit_seconds=time_limit_per_layer)
    trials: list[dict[str, Any]] = []
    all_option_stats: list[dict[str, Any]] = []
    failure_details: list[dict[str, Any]] = []
    selected_skeleton_total = 0
    seen_layer_uids: set[str] = set()
    for layer_index, layer in enumerate(known_good):
        layer_started = perf_counter()
        edges = [_normalize_edge(edge) for edge in layer.get("edge_list", [])]
        boxes = build_terminal_boxes(GRID_COORDS, edges, route_config)
        layer_id = skeleton_calibration.normalize_layer_id(
            layer.get("layer_id", layer.get("calibration_layer_id", layer_index))
        )
        layer_hash = str(
            layer.get("edge_set_hash")
            or skeleton_calibration.edge_set_hash_for_edges(edges)
        )
        source_layer_uid = skeleton_calibration._source_layer_uid(
            layer,
            layer_index,
            known_good_file,
        )
        stable_uid = f"{source_layer_uid}|transform={layer.get('transform', '')}"
        layer_uid_collision = stable_uid in seen_layer_uids
        seen_layer_uids.add(stable_uid)
        source_solution_path = skeleton_calibration._saved_solution_path(layer, Path(known_good_file))
        source_solution = skeleton_calibration._find_saved_solution(layer, Path(known_good_file)) or {}
        source_solution_claims_legal = bool(
            source_solution.get(
                "is_legal",
                source_solution.get(
                    "verify_is_legal",
                    source_solution.get("verify_report", {}).get("is_legal", False),
                ),
            )
        )
        selected_skeletons: dict[tuple[int, int], dict[str, Any]] = {}
        route_options: dict[tuple[int, int], list[Any]] = {}
        replay_selected_routes: list[dict[str, Any]] = []
        source_route_present: dict[tuple[int, int], bool] = {}
        metadata_missing_by_edge: dict[tuple[int, int], list[str]] = {}
        u_shape_regression_edges: list[list[int]] = []
        for edge in edges:
            saved_route = saved_route_index.get((source_layer_uid, layer_hash, edge))
            source_route_present[edge] = saved_route is not None
            if not saved_route:
                route_options[edge] = []
                continue
            replay_option = make_actual_replay_route_option(
                saved_route,
                edge,
                route_config,
                coords=GRID_COORDS,
                terminal_boxes=boxes,
            )
            if replay_option is None:
                route_options[edge] = []
                continue
            actual_skeleton = skeleton_oracle.extract_actual_body_skeleton(
                edge,
                replay_option,
                GRID_COORDS,
            )
            skeleton_record = actual_skeleton.to_json()
            skeleton_record.update(saved_route)
            skeleton_record["skeleton_id"] = actual_skeleton.skeleton_id
            skeleton_record["skeleton_template_id"] = actual_skeleton.skeleton_id
            skeleton_record["skeleton_source"] = "known_good_saved_route_actual_direct"
            missing_metadata = _actual_route_metadata_missing(skeleton_record, replay_option)
            if missing_metadata:
                metadata_missing_by_edge[edge] = missing_metadata
            if _has_u_shape_entry_exit_regression(skeleton_record, replay_option):
                u_shape_regression_edges.append(list(edge))
            selected_skeletons[edge] = skeleton_record
            route_options[edge] = [replay_option]
            replay_selected_routes.append(
                {"edge": edge, "route_index": 0, "route_option": replay_option}
            )
        strict_baseline_report = (
            verify_selected_route_options(
                replay_selected_routes,
                terminal_boxes=boxes,
                coords=GRID_COORDS,
                config=route_config,
                layer_edges=edges,
            )
            if len(replay_selected_routes) == len(edges)
            else {
                "is_legal": False,
                "violations": [
                    {
                        "type": "missing_saved_strict_route",
                        "edges": [list(edge) for edge in edges if not route_options.get(edge)],
                    }
                ],
            }
        )
        actual_route_metadata_complete = bool(
            len(selected_skeletons) == len(edges)
            and not metadata_missing_by_edge
            and not u_shape_regression_edges
        )
        selected_skeleton_total += len(selected_skeletons)
        options_by_edge, option_stats = build_joint_options_from_selected_skeleton_routes(
            edges,
            selected_skeletons,
            route_options,
            GRID_COORDS,
            config=joint_config,
            require_actual_replay=True,
        )
        enriched_option_stats = []
        for row in option_stats:
            edge = _normalize_edge(row["edge"])
            enriched_option_stats.append(
                {
                    "run_id": run_metadata["run_id"],
                    "layer_uid": stable_uid,
                    "layer_id": layer_id,
                    "transform_name": layer.get("transform"),
                    "edge_set_hash": layer_hash,
                    "source_layer_path": str(source_solution_path) if source_solution_path else None,
                    "source_route_present": source_route_present.get(edge, False),
                    "actual_replay_metadata_complete": edge not in metadata_missing_by_edge,
                    "actual_replay_missing_fields": metadata_missing_by_edge.get(edge, []),
                    "source_route_index": selected_skeletons.get(edge, {}).get("source_route_index"),
                    "start_port_id": selected_skeletons.get(edge, {}).get("start_port_id"),
                    "end_port_id": selected_skeletons.get(edge, {}).get("end_port_id"),
                    "skeleton_id": selected_skeletons.get(edge, {}).get("skeleton_id"),
                    **row,
                }
            )
        all_option_stats.extend(enriched_option_stats)

        def detailed_solver(selected_options: Mapping[tuple[int, int], Sequence[Any]]) -> Mapping[str, Any]:
            return solve_route_options(
                edges,
                selected_options,
                route_config,
                terminal_boxes=boxes,
                coords=GRID_COORDS,
                include_failure_diagnostics=True,
            )

        result = run_joint_then_detailed(
            edges,
            options_by_edge,
            config=joint_config,
            detailed_solver=detailed_solver,
        )
        zero_edges = [row["edge"] for row in option_stats if int(row.get("joint_option_count", 0) or 0) == 0]
        joint_feasible = result.get("joint_status") in {"OPTIMAL", "FEASIBLE"}
        max_diagnostic = (
            {
                "joint_max_assignable_status": result.get("joint_status"),
                "joint_max_assignable_edge_count": len(edges),
                "unassigned_edges": [],
                "top_blocking_vertices": [],
                "top_blocking_zone_pairs": [],
            }
            if joint_feasible
            else diagnose_joint_max_assignable(edges, options_by_edge, joint_config)
        )
        failure_stage, failure_reason = _calibration_failure(
            source_solution_path=source_solution_path,
            source_solution_claims_legal=source_solution_claims_legal,
            layer_uid_collision=layer_uid_collision,
            metadata_complete=actual_route_metadata_complete,
            u_shape_regression_edges=u_shape_regression_edges,
            zero_edges=zero_edges,
            result=result,
        )
        detailed_result = result.get("detailed_result", {})
        detailed_verify_report = detailed_result.get("verify_report", {})
        row = {
            "run_id": run_metadata["run_id"],
            "layer_uid": stable_uid,
            "source_layer_uid": source_layer_uid,
            "layer_id": layer.get("layer_id"),
            "calibration_layer_id": layer_id,
            "transform": layer.get("transform"),
            "transform_name": layer.get("transform"),
            "source_layer_path": str(source_solution_path) if source_solution_path else None,
            "source_collection": str(known_good_file),
            "edge_set_hash": layer_hash,
            "selected_skeleton_mapping_mode": "known_good_saved_route_actual_direct",
            "source_solution_claims_legal": source_solution_claims_legal,
            "source_route_count": sum(source_route_present.values()),
            "selected_skeleton_count": len(selected_skeletons),
            "edge_count": len(edges),
            "strict_baseline_is_legal": bool(strict_baseline_report.get("is_legal")),
            "strict_baseline_violation_count": len(strict_baseline_report.get("violations", [])),
            "actual_route_metadata_complete": actual_route_metadata_complete,
            "actual_replay_metadata_missing_by_edge": {
                _edge_key(edge): missing for edge, missing in metadata_missing_by_edge.items()
            },
            "u_shape_entry_exit_regression_edges": u_shape_regression_edges,
            "joint_option_count": sum(int(item.get("joint_option_count", 0) or 0) for item in option_stats),
            "joint_option_count_by_edge": {
                _edge_key(_normalize_edge(item["edge"])): int(item.get("joint_option_count", 0) or 0)
                for item in option_stats
            },
            "edges_with_zero_joint_options": zero_edges,
            "all_edges_have_joint_options": not zero_edges and len(edges) == 30,
            "joint_status": result.get("joint_status"),
            "joint_feasible": joint_feasible,
            "joint_max_assignable_edge_count": max_diagnostic.get("joint_max_assignable_edge_count", 0),
            "joint_unassigned_edges": max_diagnostic.get("unassigned_edges", []),
            "selected_joint_option_count": len(result.get("selected_joint_options", [])),
            "top_blocking_vertices": max_diagnostic.get("top_blocking_vertices", []),
            "top_blocking_zone_pairs": max_diagnostic.get("top_blocking_zone_pairs", []),
            "full_detailed_tested": result.get("full_detailed_tested", False),
            "full_detailed_status": result.get("full_detailed_status"),
            "full_detailed_optimal": result.get("full_detailed_status") == "OPTIMAL",
            "strict_verify_is_legal": result.get("strict_verify_is_legal", False),
            "strict_verify_violation_count": len(detailed_verify_report.get("violations", [])),
            "joint_failure_type": result.get("failure_type"),
            "failure_stage": failure_stage,
            "failure_reason": failure_reason,
            "failure_type": failure_reason,
            "joint_solve_time": float(result.get("solve_time", 0.0) or 0.0),
            "solve_time": perf_counter() - layer_started,
        }
        trials.append(row)
        if failure_reason:
            failure_details.append(
                {
                    "run_id": run_metadata["run_id"],
                    "layer_uid": stable_uid,
                    "transform_name": layer.get("transform"),
                    "source_layer_path": row["source_layer_path"],
                    "source_route_exists": bool(source_solution_path),
                    "actual_route_metadata_complete": actual_route_metadata_complete,
                    "edge_mapping_hit_count": sum(source_route_present.values()),
                    "joint_option_count": row["joint_option_count"],
                    "zero_joint_option_edges": zero_edges,
                    "joint_status": row["joint_status"],
                    "full_detailed_status": row["full_detailed_status"],
                    "strict_verify_is_legal": row["strict_verify_is_legal"],
                    "failure_stage": failure_stage,
                    "failure_reason": failure_reason,
                }
            )
    _write_jsonl(trials_path, trials)
    _write_jsonl(legacy_trials_path, trials)
    _write_jsonl(option_stats_path, all_option_stats)
    _write_jsonl(failures_path, failure_details)
    status_histogram = Counter(str(row.get("joint_status")) for row in trials)
    failure_histogram = Counter(
        str(row.get("failure_reason")) for row in trials if row.get("failure_reason")
    )
    expected_count = min(max_layers, 8)
    summary = {
        "known_good_input_count": len(all_known_good),
        "tested_layer_count": len(trials),
        "tested_known_good_layer_count": len(trials),
        "layers_with_joint_options_count": sum(1 for row in trials if row["all_edges_have_joint_options"]),
        "joint_feasible_count": sum(1 for row in trials if row["joint_feasible"]),
        "joint_infeasible_count": sum(1 for row in trials if row["joint_status"] in {"INFEASIBLE", "NO_CANDIDATES"}),
        "full_detailed_tested_count": sum(1 for row in trials if row["full_detailed_tested"]),
        "full_detailed_optimal_count": sum(1 for row in trials if row["full_detailed_optimal"]),
        "strict_legal_count": sum(1 for row in trials if row["strict_verify_is_legal"]),
        "strict_baseline_pass_count": sum(1 for row in trials if row["strict_baseline_is_legal"]),
        "actual_route_metadata_complete_count": sum(1 for row in trials if row["actual_route_metadata_complete"]),
        "no_candidate_layer_count": sum(1 for row in trials if row["joint_status"] == "NO_CANDIDATES"),
        "zero_joint_option_edge_count": sum(len(row["edges_with_zero_joint_options"]) for row in trials),
        "failure_type_histogram": dict(failure_histogram),
        "joint_status_histogram": dict(status_histogram),
        "template_file": str(template_file),
        "template_file_exists": True,
        "template_record_count": template_record_count,
        "actual_skeleton_loaded_count": len(actual_skeleton_rows),
        "selected_skeleton_count": selected_skeleton_total,
        "selected_skeleton_mapping_mode": "known_good_saved_route_actual_direct",
        "calibration_passed": bool(
            len(trials) == expected_count
            and expected_count == 8
            and all(
                row["all_edges_have_joint_options"]
                and row["strict_baseline_is_legal"]
                and row["actual_route_metadata_complete"]
                and row["joint_feasible"]
                and row["full_detailed_optimal"]
                and row["strict_verify_is_legal"]
                for row in trials
            )
        ),
    }
    if not summary["calibration_passed"]:
        summary["failure_reason"] = "KNOWN_GOOD_JOINT_CALIBRATION_FAILED"
    run_metadata = finalize_run_metadata(run_metadata)
    summary.update(run_metadata)
    write_run_metadata(metadata_path, run_metadata)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def _template_failure_summary(
    template_path: Path,
    reason: str,
    run_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "known_good_input_count": 0,
        "tested_layer_count": 0,
        "tested_known_good_layer_count": 0,
        "layers_with_joint_options_count": 0,
        "joint_feasible_count": 0,
        "joint_infeasible_count": 0,
        "full_detailed_tested_count": 0,
        "full_detailed_optimal_count": 0,
        "strict_legal_count": 0,
        "no_candidate_layer_count": 0,
        "zero_joint_option_edge_count": 0,
        "failure_type_histogram": {reason: 1},
        "joint_status_histogram": {},
        "template_file": str(template_path),
        "template_file_exists": template_path.exists(),
        "template_record_count": 0,
        "calibration_passed": False,
        "failure_reason": reason,
        **dict(run_metadata or {}),
    }


def _actual_route_metadata_missing(skeleton: Mapping[str, Any], replay_option: Any) -> list[str]:
    required = (
        "skeleton_id",
        "body_entry_vertex",
        "body_exit_vertex",
        "body_vertices",
        "body_grid_edges",
        "full_route_points_ordered",
        "source_layer_uid",
        "normalized_edge",
        "start_port_id",
        "end_port_id",
    )
    missing = [key for key in required if key not in skeleton or skeleton.get(key) is None]
    if not is_actual_replay_route_option(replay_option):
        missing.append("actual_replay_identity")
    return missing


def _has_u_shape_entry_exit_regression(skeleton: Mapping[str, Any], replay_option: Any) -> bool:
    body_vertices = {
        (int(point[0]), int(point[1]))
        for point in skeleton.get("body_vertices", [])
        if isinstance(point, (list, tuple)) and len(point) == 2
    }
    entry = skeleton.get("body_entry_vertex")
    exit_vertex = skeleton.get("body_exit_vertex")
    polyline = getattr(replay_option, "resource_polyline", ())
    return bool(
        len(body_vertices) > 1
        and len(polyline) >= 4
        and entry is not None
        and entry == exit_vertex
    )


def _calibration_failure(
    *,
    source_solution_path: Path | None,
    source_solution_claims_legal: bool,
    layer_uid_collision: bool,
    metadata_complete: bool,
    u_shape_regression_edges: Sequence[Sequence[int]],
    zero_edges: Sequence[Sequence[int]],
    result: Mapping[str, Any],
) -> tuple[str | None, str | None]:
    if source_solution_path is None or not source_solution_claims_legal:
        return "saved_strict_route", "CAL1: SAVED_STRICT_ROUTE_MISSING"
    if layer_uid_collision:
        return "layer_identity", "CAL2: LAYER_UID_OR_D4_MAPPING_COLLISION"
    if u_shape_regression_edges:
        return "actual_replay_metadata", "CAL8: U_SHAPE_ENTRY_EXIT_REGRESSION"
    if not metadata_complete:
        return "actual_replay_metadata", "CAL3: ACTUAL_REPLAY_METADATA_INCOMPLETE"
    if zero_edges or result.get("joint_status") == "NO_CANDIDATES":
        return "joint_option_generation", "CAL4: ZERO_JOINT_OPTION_EDGE"
    if result.get("joint_status") not in {"OPTIMAL", "FEASIBLE"}:
        return "joint_assignment", "CAL5: JOINT_ASSIGNMENT_INFEASIBLE"
    if result.get("full_detailed_status") not in {"OPTIMAL", "FEASIBLE"}:
        return "full_detailed", "CAL6: JOINT_FEASIBLE_BUT_DETAILED_INFEASIBLE"
    if not result.get("strict_verify_is_legal", False):
        return "strict_verifier", "CAL7: DETAILED_OPTIMAL_BUT_STRICT_VERIFY_FAILED"
    return None, None


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        return []
    return [json.loads(line) for line in file_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def _normalize_edge(edge: Sequence[int]) -> tuple[int, int]:
    left, right = int(edge[0]), int(edge[1])
    return (left, right) if left <= right else (right, left)


def _edge_key(edge: Sequence[int]) -> str:
    normalized = _normalize_edge(edge)
    return f"({normalized[0]},{normalized[1]})"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate joint skeleton + connector assignment on known-good D4 layers.")
    parser.add_argument("--known-good-file", type=Path, default=DEFAULT_KNOWN_GOOD)
    parser.add_argument("--actual-skeletons-file", type=Path, default=DEFAULT_ACTUAL_SKELETONS)
    parser.add_argument("--actual-derived-template-file", "--template-file", dest="template_file", type=Path, default=DEFAULT_TEMPLATES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-layers", type=int, default=8)
    parser.add_argument("--time-limit-per-layer", type=float, default=30.0)
    parser.add_argument("--max-routes-per-edge", type=int, default=200)
    return parser.parse_args(argv)


def main(args: argparse.Namespace | None = None) -> dict[str, Any]:
    parsed = args or parse_args()
    return run_calibration(
        known_good_file=parsed.known_good_file,
        actual_skeletons_file=parsed.actual_skeletons_file,
        template_file=parsed.template_file,
        output_dir=parsed.output_dir,
        max_layers=int(parsed.max_layers),
        time_limit_per_layer=float(parsed.time_limit_per_layer),
        max_routes_per_edge=int(parsed.max_routes_per_edge),
    )


if __name__ == "__main__":
    main()
