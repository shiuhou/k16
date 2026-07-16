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

DEFAULT_CONSISTENCY = ROOT / "outputs" / "legal_layer_pool" / "actual_derived_macro_routing" / "skeleton_consistency.jsonl"
DEFAULT_CALIBRATION_SUMMARY = ROOT / "outputs" / "legal_layer_pool" / "skeleton_realization_calibration" / "summary.json"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "legal_layer_pool" / "skeleton_realization_diagnostics"


def run_diagnostics(
    *,
    consistency_file: str | Path = DEFAULT_CONSISTENCY,
    calibration_summary_file: str | Path = DEFAULT_CALIBRATION_SUMMARY,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    records = read_jsonl(consistency_file)
    calibration = read_json(calibration_summary_file)
    edge_failures: list[dict[str, Any]] = []
    for record in records:
        for edge in record.get("edges_without_selected_skeleton_candidate", []) or []:
            edge_failures.append(
                {
                    "candidate_id": record.get("candidate_id"),
                    "edge_set_hash": record.get("edge_set_hash"),
                    "edge": edge,
                    "diagnosis": classify_record(record, calibration),
                    "macro_status": record.get("macro_status"),
                    "cpsat_status": record.get("cpsat_status"),
                    "failure_type": record.get("failure_type"),
                }
            )
    summary = {
        "input_consistency_count": len(records),
        "calibration_summary_file": str(calibration_summary_file),
        "skeleton_realization_calibrated": bool(calibration.get("skeleton_realization_calibrated", False)),
        "diagnosis_type_histogram": dict(Counter(classify_record(record, calibration) for record in records).most_common()),
        "edge_failure_count": len(edge_failures),
        "top_edge_failure_diagnoses": dict(Counter(row["diagnosis"] for row in edge_failures).most_common()),
        "recommended_next_action": recommended_next_action(records, calibration),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output / "edge_failures.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in edge_failures),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return summary


def classify_record(record: Mapping[str, Any], calibration: Mapping[str, Any]) -> str:
    if not calibration.get("skeleton_realization_calibrated", False):
        calibrated_count = int(calibration.get("skeleton_realization_candidate_success_count", 0) or 0)
        if calibrated_count <= 0:
            return "SRG3: detailed_route_realization_failed"
    if int(record.get("selected_macro_skeleton_count", 0) or 0) <= 0:
        return "SRG1: ordered_skeleton_missing"
    missing = len(record.get("edges_without_selected_skeleton_candidate", []) or [])
    if missing:
        if float(record.get("body_skeleton_retention_ratio", 0.0) or 0.0) <= 0.0:
            return "SRG5: pruning_dropped_skeleton_routes"
        return "SRG4: legality_filter_rejected_skeleton_routes"
    if record.get("grid_vertices_only") == "INFEASIBLE" or record.get("cpsat_status") == "INFEASIBLE":
        return "SRG7: cpsat_infeasible_despite_skeleton_candidates"
    if record.get("failure_type") == "RESOURCE_EXTRACTION_FAILED":
        return "SRG6: resource_extraction_failed"
    return "OK"


def recommended_next_action(records: Sequence[Mapping[str, Any]], calibration: Mapping[str, Any]) -> str:
    histogram = Counter(classify_record(record, calibration) for record in records)
    if not records:
        return "Run skeleton-constrained calibration and compact macro routing diagnostics."
    top = histogram.most_common(1)[0][0]
    if top.startswith("SRG5"):
        return "Increase selected-skeleton pruning quota or inspect selected skeleton route legality before CP-SAT."
    if top.startswith("SRG3") or top.startswith("SRG4"):
        return "Fix skeleton-to-route realization on known legal layers before routing macro-feasible candidates."
    if top.startswith("SRG7"):
        return "Skeleton candidates survive; diagnose strict grid-vertex conflicts under skeleton-constrained candidates."
    return "Review edge_failures.jsonl for remaining skeleton realization gaps."


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        return []
    return [json.loads(line) for line in file_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_json(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.exists():
        return {}
    return json.loads(file_path.read_text(encoding="utf-8"))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose selected macro skeleton to detailed route realization gaps.")
    parser.add_argument("--consistency-file", type=Path, default=DEFAULT_CONSISTENCY)
    parser.add_argument("--calibration-summary-file", type=Path, default=DEFAULT_CALIBRATION_SUMMARY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args(argv)


def main(args: argparse.Namespace | None = None) -> dict[str, Any]:
    parsed = args or parse_args()
    return run_diagnostics(
        consistency_file=parsed.consistency_file,
        calibration_summary_file=parsed.calibration_summary_file,
        output_dir=parsed.output_dir,
    )


if __name__ == "__main__":
    main()
