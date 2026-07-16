from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import route_planar_structural_candidates as structural  # noqa: E402

DEFAULT_BASELINE_DIR = ROOT / "outputs" / "legal_layer_pool" / "structural_routing_body_channel_fair"
DEFAULT_CONFLICT_AWARE_DIR = ROOT / "outputs" / "legal_layer_pool" / "structural_routing_conflict_aware"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "legal_layer_pool" / "conflict_aware_diagnostics"


def run_conflict_aware_diagnostics(
    *,
    baseline_dir: str | Path = DEFAULT_BASELINE_DIR,
    conflict_aware_dir: str | Path = DEFAULT_CONFLICT_AWARE_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    quick: bool = False,
) -> dict[str, Any]:
    del quick
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    diff_path = output_path / "candidate_diff.jsonl"
    pressure_path = output_path / "final_pool_pressure.jsonl"
    diff_path.write_text("", encoding="utf-8")
    pressure_path.write_text("", encoding="utf-8")

    before_records = _records_by_hash(Path(baseline_dir) / "routing_trials.jsonl")
    after_records = _records_by_hash(Path(conflict_aware_dir) / "routing_trials.jsonl")
    hashes = sorted(after_records)
    diffs: list[dict[str, Any]] = []
    for edge_hash in hashes:
        before = before_records.get(edge_hash, _missing_record(edge_hash))
        after = after_records[edge_hash]
        diff = _candidate_diff(edge_hash, before, after)
        diffs.append(diff)
        _append_jsonl(diff_path, diff)
        _append_jsonl(pressure_path, _final_pool_pressure(edge_hash, after))

    before_summary = _read_json(Path(baseline_dir) / "summary.json")
    after_summary = _read_json(Path(conflict_aware_dir) / "summary.json")
    improved = sum(1 for item in diffs if float(item["max_subset_after"]) > float(item["max_subset_before"]))
    worsened = sum(1 for item in diffs if float(item["max_subset_after"]) < float(item["max_subset_before"]))
    unchanged = len(diffs) - improved - worsened
    summary = {
        "compared_candidate_count": len(diffs),
        "average_body_pressure_before": _average(diffs, "body_pressure_before"),
        "average_body_pressure_after": _average(diffs, "body_pressure_after"),
        "average_pairwise_conflict_before": _average(diffs, "pairwise_conflict_before"),
        "average_pairwise_conflict_after": _average(diffs, "pairwise_conflict_after"),
        "average_funnel_hotspot_before": _average(diffs, "funnel_hotspot_before"),
        "average_funnel_hotspot_after": _average(diffs, "funnel_hotspot_after"),
        "grid_vertices_only_infeasible_before": _status_count(diffs, "grid_vertices_only_before", "INFEASIBLE"),
        "grid_vertices_only_infeasible_after": int(after_summary.get("grid_vertices_only_infeasible_count", _status_count(diffs, "grid_vertices_only_after", "INFEASIBLE")) or 0),
        "legal_layer_count_before": int(before_summary.get("legal_layer_count", before_summary.get("legal_layer_count_after", 0)) or 0),
        "legal_layer_count_after": int(after_summary.get("legal_layer_count", after_summary.get("legal_layer_count_after", 0)) or 0),
        "unique_legal_edge_count_before": int(before_summary.get("unique_legal_edge_count_after", 0) or 0),
        "unique_legal_edge_count_after": int(after_summary.get("unique_legal_edge_count_after", 0) or 0),
        "candidates_improved_count": improved,
        "candidates_worsened_count": worsened,
        "candidates_unchanged_count": unchanged,
    }
    summary["main_bottleneck_conclusion"] = _classify(summary)
    summary["recommended_next_action"] = _recommend(summary["main_bottleneck_conclusion"])
    (output_path / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def _records_by_hash(path: Path) -> dict[str, dict[str, Any]]:
    records = {}
    for record in structural.read_jsonl(path):
        edge_hash = str(record.get("edge_set_hash") or structural.edge_set_hash(record.get("edge_list", [])))
        records[edge_hash] = dict(record, edge_set_hash=edge_hash)
    return records


def _candidate_diff(edge_hash: str, before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    before_resource = _resource_status(before)
    after_resource = _resource_status(after)
    before_report = before.get("candidate_diversity_report", {}) if isinstance(before.get("candidate_diversity_report"), Mapping) else {}
    after_report = after.get("candidate_diversity_report", {}) if isinstance(after.get("candidate_diversity_report"), Mapping) else {}
    return {
        "edge_set_hash": edge_hash,
        "candidate_id": after.get("candidate_id", before.get("candidate_id")),
        "body_pressure_before": float(before_report.get("average_final_body_pressure_score", 0.0) or 0.0),
        "body_pressure_after": float(after_report.get("average_final_body_pressure_score", 0.0) or 0.0),
        "pairwise_conflict_before": float(before_report.get("average_final_pairwise_conflict", 0.0) or 0.0),
        "pairwise_conflict_after": float(after_report.get("average_final_pairwise_conflict", 0.0) or 0.0),
        "funnel_hotspot_before": float(before_report.get("average_final_funnel_pressure", 0.0) or 0.0),
        "funnel_hotspot_after": float(after_report.get("average_final_funnel_pressure", 0.0) or 0.0),
        "grid_vertices_only_before": before_resource.get("grid_vertices_only", "UNKNOWN"),
        "grid_vertices_only_after": after_resource.get("grid_vertices_only", "UNKNOWN"),
        "max_subset_before": int(before.get("max_routable_subset_count", 0) or 0),
        "max_subset_after": int(after.get("max_routable_subset_count", 0) or 0),
        "cpsat_status_before": str(before.get("cpsat_status", "UNKNOWN")),
        "cpsat_status_after": str(after.get("cpsat_status", "UNKNOWN")),
        "failure_type_before": str(before.get("failure_type", "UNKNOWN")),
        "failure_type_after": str(after.get("failure_type", "UNKNOWN")),
        "verify_is_legal_before": bool(before.get("verify_is_legal")),
        "verify_is_legal_after": bool(after.get("verify_is_legal")),
    }


def _final_pool_pressure(edge_hash: str, record: Mapping[str, Any]) -> dict[str, Any]:
    report = record.get("candidate_diversity_report", {}) if isinstance(record.get("candidate_diversity_report"), Mapping) else {}
    return {
        "edge_set_hash": edge_hash,
        "candidate_id": record.get("candidate_id"),
        "average_final_body_pressure_score": report.get("average_final_body_pressure_score", 0.0),
        "average_final_pairwise_conflict": report.get("average_final_pairwise_conflict", 0.0),
        "average_final_funnel_pressure": report.get("average_final_funnel_pressure", 0.0),
        "top_body_hotspot_vertices_in_final_pool": report.get("top_body_hotspot_vertices_in_final_pool", []),
        "final_pool_pairwise_conflict_count": report.get("final_pool_pairwise_conflict_count", 0),
        "final_pool_funnel_conflict_count": report.get("final_pool_funnel_conflict_count", 0),
    }


def _missing_record(edge_hash: str) -> dict[str, Any]:
    return {
        "edge_set_hash": edge_hash,
        "cpsat_status": "MISSING_COMPARISON",
        "failure_type": "MISSING_COMPARISON",
        "failure_report": {"resource_relaxation_status": {}},
        "candidate_diversity_report": {},
    }


def _resource_status(record: Mapping[str, Any]) -> dict[str, str]:
    report = record.get("failure_report", {})
    resource = report.get("resource_relaxation_status", {}) if isinstance(report, Mapping) else {}
    return {str(key): str(value) for key, value in resource.items()}


def _status_count(records: Sequence[Mapping[str, Any]], key: str, status: str) -> int:
    return sum(1 for record in records if str(record.get(key)) == status)


def _average(records: Sequence[Mapping[str, Any]], key: str) -> float:
    values = [float(record.get(key, 0.0) or 0.0) for record in records]
    return sum(values) / len(values) if values else 0.0


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(record, sort_keys=True) + "\n")


def _classify(summary: Mapping[str, Any]) -> str:
    if int(summary.get("legal_layer_count_after", 0)) > int(summary.get("legal_layer_count_before", 0)):
        return "CA1: conflict_aware_pruning_created_legal_layers"
    if float(summary.get("average_pairwise_conflict_after", 0.0)) < float(summary.get("average_pairwise_conflict_before", 0.0)):
        return "CA2: conflict_aware_pruning_reduced_pairwise_pressure"
    if float(summary.get("average_funnel_hotspot_after", 0.0)) < float(summary.get("average_funnel_hotspot_before", 0.0)):
        return "CA3: conflict_aware_pruning_reduced_funnel_pressure"
    return "CA4: conflict_aware_pruning_not_effective_enough"


def _recommend(conclusion: str) -> str:
    if conclusion.startswith("CA1"):
        return "Scale conflict-aware structural routing to a medium sample."
    if conclusion.startswith("CA2") or conclusion.startswith("CA3"):
        return "Tune conflict-aware weights and rerun a bounded fair sample."
    return "Revise conflict-aware scoring inputs before adding more route families."


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare conflict-aware pruning against body-channel fair baseline.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE_DIR)
    parser.add_argument("--conflict-aware-dir", type=Path, default=DEFAULT_CONFLICT_AWARE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_conflict_aware_diagnostics(
        baseline_dir=args.baseline_dir,
        conflict_aware_dir=args.conflict_aware_dir,
        output_dir=args.output_dir,
        quick=args.quick,
    )


if __name__ == "__main__":
    main()
