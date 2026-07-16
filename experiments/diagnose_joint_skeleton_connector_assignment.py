from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import route_actual_derived_macro_feasible_candidates as macro_routing  # noqa: E402
from experiments.stage6d7_run_metadata import (  # noqa: E402
    build_run_metadata,
    finalize_run_metadata,
    prepare_clean_output,
    write_run_metadata,
)
from k16_router.cpsat_router import solve_route_options  # noqa: E402
from k16_router.joint_skeleton_connector_assignment import (  # noqa: E402
    JointAssignmentConfig,
    diagnose_joint_max_assignable,
    generate_joint_options_for_layer,
    run_joint_then_detailed,
)
from k16_router.problem import GRID_COORDS  # noqa: E402
from k16_router.terminal import build_terminal_boxes  # noqa: E402

DEFAULT_MACRO = ROOT / "outputs/legal_layer_pool/body_skeleton_scan_actual_derived_full/macro_feasible_candidates.jsonl"
DEFAULT_TEMPLATES = ROOT / "outputs/legal_layer_pool/body_skeleton_templates/actual_derived_templates_v3.jsonl"
DEFAULT_CALIBRATION = ROOT / "outputs/legal_layer_pool/joint_skeleton_connector_calibration/summary.json"
DEFAULT_OUTPUT = ROOT / "outputs/legal_layer_pool/joint_skeleton_connector"
CODE_PATH_VERSION = "stage6d7-joint-structural-bounded-v2"
OUTPUT_NAMES = (
    "summary.json",
    "run_metadata.json",
    "joint_option_stats.jsonl",
    "joint_assignment_trials.jsonl",
    "max_assignable_diagnostics.jsonl",
    "detailed_trials.jsonl",
    "legal_layers.jsonl",
)


def run_diagnosis(
    *,
    macro_feasible_file: str | Path = DEFAULT_MACRO,
    template_file: str | Path = DEFAULT_TEMPLATES,
    calibration_summary_file: str | Path = DEFAULT_CALIBRATION,
    output_dir: str | Path = DEFAULT_OUTPUT,
    max_candidates: int = 2,
    time_limit_per_layer: float = 30.0,
    max_routes_per_edge: int = 200,
) -> dict[str, Any]:
    calibration = _read_json(calibration_summary_file)
    candidate_limit = min(2, max(0, int(max_candidates)))
    candidates = _select_candidates(read_jsonl(macro_feasible_file), max_candidates=candidate_limit)
    output = prepare_clean_output(output_dir, OUTPUT_NAMES)
    paths = _output_paths(output)
    for key, path in paths.items():
        if key in {"summary", "run_metadata"}:
            continue
        path.write_text("", encoding="utf-8")
    run_metadata = build_run_metadata(
        root=ROOT,
        template_file=template_file,
        calibration_layer_ids=calibration.get("calibration_layer_ids", []),
        code_path_version=CODE_PATH_VERSION,
        clean_output=True,
    )
    run_metadata.update(
        {
            "calibration_summary_file": str(calibration_summary_file),
            "macro_feasible_file": str(macro_feasible_file),
            "requested_candidate_limit": int(max_candidates),
            "effective_candidate_limit": candidate_limit,
            "selected_candidate_ids": [row.get("candidate_id") for row in candidates],
            "selected_candidate_hashes": [row.get("edge_set_hash") for row in candidates],
            "time_limit_per_layer": float(time_limit_per_layer),
            "max_routes_per_edge": int(max_routes_per_edge),
        }
    )
    write_run_metadata(paths["run_metadata"], run_metadata)
    if not _calibration_gate_passes(calibration):
        summary = build_summary(option_stats=[], assignment_trials=[], max_diagnostics=[], detailed_trials=[], legal_layers=[])
        summary.update(
            {
                "calibration_gate_passed": False,
                "main_bottleneck_conclusion": "JSC0: KNOWN_GOOD_JOINT_CALIBRATION_FAILED",
                "recommended_next_action": "Run and pass known-good joint calibration before structural candidates.",
            }
        )
        run_metadata = finalize_run_metadata(run_metadata)
        summary.update(run_metadata)
        write_run_metadata(paths["run_metadata"], run_metadata)
        paths["summary"].write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    route_config = macro_routing.build_actual_derived_routing_config(
        time_limit_per_layer=time_limit_per_layer,
        max_routes_per_edge=max_routes_per_edge,
        template_file=template_file,
        skeleton_constrained_routing=True,
    )
    joint_config = JointAssignmentConfig(time_limit_seconds=time_limit_per_layer)
    option_stats: list[dict[str, Any]] = []
    assignment_trials: list[dict[str, Any]] = []
    max_diagnostics: list[dict[str, Any]] = []
    detailed_trials: list[dict[str, Any]] = []
    legal_layers: list[dict[str, Any]] = []

    for candidate in candidates:
        candidate_started = perf_counter()
        edges = [_normalize_edge(edge) for edge in candidate.get("edge_list", [])]
        boxes = build_terminal_boxes(GRID_COORDS, edges, route_config)
        options_by_edge, stats = generate_joint_options_for_layer(
            edges,
            GRID_COORDS,
            boxes,
            route_config,
            config=joint_config,
        )
        enriched_stats = [
            {
                "run_id": run_metadata["run_id"],
                "candidate_id": candidate.get("candidate_id"),
                "edge_set_hash": candidate.get("edge_set_hash"),
                **row,
            }
            for row in stats
        ]
        option_stats.extend(enriched_stats)
        option_count_by_edge = {
            _edge_key(_normalize_edge(row["edge"])): int(row.get("joint_option_count", 0) or 0)
            for row in stats
        }
        zero_joint_option_edges = [
            row["edge"] for row in stats if int(row.get("joint_option_count", 0) or 0) == 0
        ]

        def detailed_solver(selected_options: Mapping[tuple[int, int], Sequence[Any]]) -> Mapping[str, Any]:
            return solve_route_options(
                edges,
                selected_options,
                route_config,
                terminal_boxes=boxes,
                coords=GRID_COORDS,
                include_failure_diagnostics=True,
            )

        trial = run_joint_then_detailed(
            edges,
            options_by_edge,
            config=joint_config,
            detailed_solver=detailed_solver,
        )
        if trial["joint_status"] in {"OPTIMAL", "FEASIBLE"}:
            diagnostic = {
                "joint_max_assignable_status": trial["joint_status"],
                "joint_max_assignable_edge_count": len(edges),
                "unassigned_edges": [],
                "edges_with_zero_joint_options": zero_joint_option_edges,
                "top_blocking_vertices": [],
                "top_blocking_zone_pairs": [],
                "top_edge_pairs_by_joint_conflict_ratio": [],
                "joint_option_count_by_edge": option_count_by_edge,
                "failure_type": None,
            }
        else:
            diagnostic = diagnose_joint_max_assignable(edges, options_by_edge, joint_config)
        diagnostic_row = {
            "run_id": run_metadata["run_id"],
            "candidate_id": candidate.get("candidate_id"),
            "edge_set_hash": candidate.get("edge_set_hash"),
            "edge_list": [list(edge) for edge in edges],
            "trigger_joint_status": trial.get("joint_status"),
            **diagnostic,
        }
        max_diagnostics.append(diagnostic_row)
        assignment_row = {
            "run_id": run_metadata["run_id"],
            "candidate_id": candidate.get("candidate_id"),
            "edge_set_hash": candidate.get("edge_set_hash"),
            "edge_list": [list(edge) for edge in edges],
            "candidate_selection_reason": candidate.get("candidate_selection_reason"),
            "joint_option_count_total": sum(option_count_by_edge.values()),
            "joint_option_count_by_edge": option_count_by_edge,
            "zero_joint_option_edges": zero_joint_option_edges,
            "joint_max_assignable_edge_count": diagnostic.get("joint_max_assignable_edge_count", 0),
            "joint_unassigned_edges": diagnostic.get("unassigned_edges", []),
            "top_blocking_vertices": diagnostic.get("top_blocking_vertices", []),
            "top_blocking_zone_pairs": diagnostic.get("top_blocking_zone_pairs", []),
            **_joint_result_json(trial),
            "selected_joint_option_count": len(trial.get("selected_joint_options", [])),
            "strict_verifier_invoked": bool(
                trial.get("full_detailed_tested")
                and "verify_report" in trial.get("detailed_result", {})
            ),
            "timeout_status": trial.get("joint_status") == "UNKNOWN",
            "total_elapsed_time": perf_counter() - candidate_started,
        }
        assignment_trials.append(assignment_row)
        if trial.get("full_detailed_tested"):
            detailed_row = {
                "run_id": run_metadata["run_id"],
                "candidate_id": candidate.get("candidate_id"),
                "edge_set_hash": candidate.get("edge_set_hash"),
                "joint_status": trial.get("joint_status"),
                "joint_failure_type": trial.get("failure_type"),
                "full_detailed_status": trial.get("full_detailed_status"),
                "full_detailed_optimal": trial.get("full_detailed_status") == "OPTIMAL",
                "strict_verify_is_legal": trial.get("strict_verify_is_legal", False),
                "strict_verifier_invoked": "verify_report" in trial.get("detailed_result", {}),
                "solve_time": trial.get("detailed_result", {}).get("solve_time", 0.0),
                "verify_report": trial.get("detailed_result", {}).get("verify_report", {}),
                "selected_routes": trial.get("detailed_result", {}).get("selected_routes", []),
            }
            detailed_trials.append(detailed_row)
            if detailed_row["strict_verify_is_legal"]:
                legal_layers.append({**candidate, **detailed_row})
                break

    _write_jsonl(paths["option_stats"], option_stats)
    _write_jsonl(paths["assignments"], assignment_trials)
    _write_jsonl(paths["max_assignable"], max_diagnostics)
    _write_jsonl(paths["detailed"], detailed_trials)
    _write_jsonl(paths["legal"], legal_layers)
    summary = build_summary(
        option_stats=option_stats,
        assignment_trials=assignment_trials,
        max_diagnostics=max_diagnostics,
        detailed_trials=detailed_trials,
        legal_layers=legal_layers,
    )
    summary["calibration_gate_passed"] = True
    summary.update(
        {
            "requested_candidate_limit": int(max_candidates),
            "effective_candidate_limit": candidate_limit,
            "selected_candidate_ids": [row.get("candidate_id") for row in candidates],
            "selected_candidate_hashes": [row.get("edge_set_hash") for row in candidates],
            "selection_complete": len(candidates) == candidate_limit,
        }
    )
    run_metadata = finalize_run_metadata(run_metadata)
    summary.update(run_metadata)
    write_run_metadata(paths["run_metadata"], run_metadata)
    paths["summary"].write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def build_summary(
    *,
    option_stats: Sequence[Mapping[str, Any]],
    assignment_trials: Sequence[Mapping[str, Any]],
    max_diagnostics: Sequence[Mapping[str, Any]],
    detailed_trials: Sequence[Mapping[str, Any]],
    legal_layers: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    statuses = Counter(str(row.get("joint_status", "UNKNOWN")) for row in assignment_trials)
    failures = Counter(str(row.get("failure_type")) for row in assignment_trials if row.get("failure_type"))
    blocking_pairs = Counter()
    for row in max_diagnostics:
        for item in row.get("top_blocking_zone_pairs", []):
            blocking_pairs[" x ".join(item.get("zone_pair", []))] += int(item.get("count", 0) or 0)
    max_counts = [int(row.get("joint_max_assignable_edge_count", 0) or 0) for row in max_diagnostics]
    diagnosed_ids = {row.get("candidate_id") for row in assignment_trials}
    feasible_count = statuses["OPTIMAL"] + statuses["FEASIBLE"]
    zero_option_candidate_count = len(
        {row.get("candidate_id") for row in option_stats if int(row.get("joint_option_count", 0) or 0) == 0}
    )
    detailed_optimal_count = sum(1 for row in detailed_trials if row.get("full_detailed_status") == "OPTIMAL")
    if legal_layers:
        conclusion = "JSC5: NEW_STRICT_LEGAL_LAYER_FOUND"
        action = "Stop the bounded run and add the strict legal layer to the legal pool."
    elif detailed_optimal_count:
        conclusion = "JSC4: DETAILED_SOLVER_VERIFIER_MISMATCH"
        action = "Audit the detailed solver/verifier contract before any broader run."
    elif feasible_count:
        conclusion = "JSC3: JOINT_MACRO_FEASIBLE_BUT_DETAILED_CONFLICT"
        action = "Inspect strict detailed conflicts while preserving the joint assignment."
    elif statuses["UNKNOWN"] and not (statuses["INFEASIBLE"] or statuses["NO_CANDIDATES"]):
        conclusion = "JSC_TIMEOUT: BOUNDED_JOINT_SOLVER_TIMEOUT"
        action = "Repeat only the timed-out bounded candidates with a slightly larger per-layer limit."
    elif assignment_trials and zero_option_candidate_count == len(diagnosed_ids):
        conclusion = "JSC1: JOINT_OPTION_PALETTE_INSUFFICIENT"
        action = "Audit zero-option edges in the joint option palette."
    elif assignment_trials:
        conclusion = "JSC2: STRUCTURAL_CANDIDATE_JOINT_INFEASIBLE"
        action = "Use max-assignable zone diagnostics to improve connector-aware palettes."
    else:
        conclusion = "JSC0: NO_CANDIDATES_TESTED"
        action = "Pass calibration, then run the bounded two-candidate experiment."
    return {
        "diagnosed_candidate_count": len(diagnosed_ids),
        "joint_option_candidate_count": sum(int(row.get("joint_option_count", 0) or 0) for row in option_stats),
        "candidates_with_zero_joint_option_edges": zero_option_candidate_count,
        "joint_feasible_count": feasible_count,
        "joint_infeasible_count": statuses["INFEASIBLE"] + statuses["NO_CANDIDATES"],
        "joint_unknown_count": statuses["UNKNOWN"],
        "joint_timeout_count": statuses["UNKNOWN"],
        "average_joint_max_assignable_edge_count": mean(max_counts) if max_counts else 0.0,
        "best_joint_max_assignable_edge_count": max(max_counts, default=0),
        "full_detailed_tested_count": len(detailed_trials),
        "full_detailed_feasible_count": sum(1 for row in detailed_trials if row.get("full_detailed_status") in {"OPTIMAL", "FEASIBLE"}),
        "full_detailed_optimal_count": detailed_optimal_count,
        "strict_verifier_invoked_count": sum(1 for row in detailed_trials if row.get("strict_verifier_invoked")),
        "strict_legal_count": len(legal_layers),
        "failure_type_histogram": dict(failures),
        "top_blocking_zone_pairs": [
            {"zone_pair": key, "count": count} for key, count in blocking_pairs.most_common(20)
        ],
        "main_bottleneck_conclusion": conclusion,
        "recommended_next_action": action,
    }


def _output_paths(output: Path) -> dict[str, Path]:
    return {
        "summary": output / "summary.json",
        "run_metadata": output / "run_metadata.json",
        "option_stats": output / "joint_option_stats.jsonl",
        "assignments": output / "joint_assignment_trials.jsonl",
        "max_assignable": output / "max_assignable_diagnostics.jsonl",
        "detailed": output / "detailed_trials.jsonl",
        "legal": output / "legal_layers.jsonl",
    }


def _select_candidates(records: Sequence[Mapping[str, Any]], *, max_candidates: int) -> list[dict[str, Any]]:
    bounded_limit = min(2, max(0, int(max_candidates)))
    if not records or bounded_limit <= 0:
        return []
    candidate_zero = next((row for row in records if int(row.get("candidate_id", -1)) == 0), records[0])
    first = dict(candidate_zero)
    first["candidate_selection_reason"] = "candidate_0"
    result = [first]
    for row in sorted(records, key=lambda item: (int(item.get("macro_objective_score", 10**9) or 10**9), str(item.get("edge_set_hash", "")))):
        if row.get("edge_set_hash") != candidate_zero.get("edge_set_hash"):
            selected = dict(row)
            selected["candidate_selection_reason"] = "lowest_macro_objective_distinct_edge_set"
            result.append(selected)
            break
    return result[:bounded_limit]


def _joint_result_json(result: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in result.items() if not key.startswith("_") and key != "detailed_result"}


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        return []
    return [json.loads(line) for line in file_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _read_json(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    return json.loads(file_path.read_text(encoding="utf-8")) if file_path.exists() else {}


def _calibration_gate_passes(calibration: Mapping[str, Any]) -> bool:
    tested = int(
        calibration.get(
            "tested_layer_count",
            calibration.get("tested_known_good_layer_count", 0),
        )
        or 0
    )
    return bool(
        calibration.get("calibration_passed", False)
        and tested == 8
        and int(calibration.get("layers_with_joint_options_count", 0) or 0) == 8
        and int(calibration.get("joint_feasible_count", 0) or 0) == 8
        and int(calibration.get("full_detailed_optimal_count", 0) or 0) == 8
        and int(calibration.get("strict_legal_count", 0) or 0) == 8
    )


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
    parser = argparse.ArgumentParser(description="Bounded joint skeleton + connector assignment diagnosis.")
    parser.add_argument("--macro-feasible-file", type=Path, default=DEFAULT_MACRO)
    parser.add_argument("--actual-derived-template-file", "--template-file", dest="template_file", type=Path, default=DEFAULT_TEMPLATES)
    parser.add_argument("--calibration-summary-file", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-candidates", type=int, default=2)
    parser.add_argument("--time-limit-per-layer", type=float, default=30.0)
    parser.add_argument("--max-routes-per-edge", type=int, default=200)
    parser.add_argument("--quick", action="store_true")
    return parser.parse_args(argv)


def main(args: argparse.Namespace | None = None) -> dict[str, Any]:
    parsed = args or parse_args()
    return run_diagnosis(
        macro_feasible_file=parsed.macro_feasible_file,
        template_file=parsed.template_file,
        calibration_summary_file=parsed.calibration_summary_file,
        output_dir=parsed.output_dir,
        max_candidates=min(2, int(parsed.max_candidates)),
        time_limit_per_layer=float(parsed.time_limit_per_layer),
        max_routes_per_edge=int(parsed.max_routes_per_edge),
    )


if __name__ == "__main__":
    main()
