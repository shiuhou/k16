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
DEFAULT_CONFLICT_DIR = ROOT / "outputs" / "legal_layer_pool" / "structural_routing_conflict_aware"
DEFAULT_COORDINATED_DIR = ROOT / "outputs" / "legal_layer_pool" / "structural_routing_coordinated_body_channel"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "legal_layer_pool" / "coordinated_body_channel_diagnostics"


def run_diagnostics(
    *,
    baseline_dir: str | Path = DEFAULT_BASELINE_DIR,
    conflict_dir: str | Path = DEFAULT_CONFLICT_DIR,
    coordinated_dir: str | Path = DEFAULT_COORDINATED_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    quick: bool = False,
) -> dict[str, Any]:
    del quick
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    candidate_diff_path = output_path / "candidate_diff.jsonl"
    lane_assignments_path = output_path / "lane_assignments.jsonl"
    residual_hotspots_path = output_path / "residual_hotspots.jsonl"
    for path in (candidate_diff_path, lane_assignments_path, residual_hotspots_path):
        path.write_text("", encoding="utf-8")

    baseline = _records_by_hash(Path(baseline_dir) / "routing_trials.jsonl")
    conflict = _records_by_hash(Path(conflict_dir) / "routing_trials.jsonl")
    coordinated = _records_by_hash(Path(coordinated_dir) / "routing_trials.jsonl")
    hashes = sorted(coordinated)
    diffs: list[dict[str, Any]] = []
    for edge_hash in hashes:
        before = baseline.get(edge_hash) or conflict.get(edge_hash) or _missing_record(edge_hash)
        conflict_record = conflict.get(edge_hash, before)
        after = coordinated[edge_hash]
        diff = _candidate_diff(edge_hash, before, conflict_record, after)
        diffs.append(diff)
        _append_jsonl(candidate_diff_path, diff)
        _append_jsonl(lane_assignments_path, _lane_assignment_record(edge_hash, after))
        _append_jsonl(residual_hotspots_path, _residual_hotspot_record(edge_hash, after))

    baseline_summary = _read_json(Path(baseline_dir) / "summary.json")
    coordinated_summary = _read_json(Path(coordinated_dir) / "summary.json")
    improved = sum(1 for item in diffs if float(item["max_subset_after"]) > float(item["max_subset_before"]))
    worsened = sum(1 for item in diffs if float(item["max_subset_after"]) < float(item["max_subset_before"]))
    unchanged = len(diffs) - improved - worsened
    summary = {
        "compared_candidate_count": len(diffs),
        "legal_layer_count_before": int(baseline_summary.get("legal_layer_count_after", baseline_summary.get("legal_layer_count", 0)) or 0),
        "legal_layer_count_after": int(coordinated_summary.get("legal_layer_count_after", coordinated_summary.get("legal_layer_count", 0)) or 0),
        "unique_legal_edge_count_before": int(baseline_summary.get("unique_legal_edge_count_after", 0) or 0),
        "unique_legal_edge_count_after": int(coordinated_summary.get("unique_legal_edge_count_after", 0) or 0),
        "average_pairwise_conflict_before": _average(diffs, "pairwise_conflict_before"),
        "average_pairwise_conflict_after": _average(diffs, "pairwise_conflict_after"),
        "average_funnel_hotspot_before": _average(diffs, "funnel_hotspot_before"),
        "average_funnel_hotspot_after": _average(diffs, "funnel_hotspot_after"),
        "average_lane_conflict_score": _average(diffs, "lane_conflict_score"),
        "grid_vertices_only_infeasible_before": _status_count(diffs, "grid_vertices_only_before", "INFEASIBLE"),
        "grid_vertices_only_infeasible_after": _status_count(diffs, "grid_vertices_only_after", "INFEASIBLE"),
        "body_grid_edges_only_infeasible_before": _status_count(diffs, "body_grid_edges_only_before", "INFEASIBLE"),
        "body_grid_edges_only_infeasible_after": _status_count(diffs, "body_grid_edges_only_after", "INFEASIBLE"),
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


def _candidate_diff(edge_hash: str, before: Mapping[str, Any], conflict_record: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    before_report = _candidate_report(before)
    conflict_report = _candidate_report(conflict_record)
    after_report = _candidate_report(after)
    before_resource = _resource_status(before)
    after_resource = _resource_status(after)
    coordinated = _coordinated_report(after)
    return {
        "edge_set_hash": edge_hash,
        "candidate_id": after.get("candidate_id", before.get("candidate_id")),
        "pairwise_conflict_before": float(conflict_report.get("average_final_pairwise_conflict", before_report.get("average_final_pairwise_conflict", 0.0)) or 0.0),
        "pairwise_conflict_after": float(after_report.get("average_final_pairwise_conflict", 0.0) or 0.0),
        "funnel_hotspot_before": float(conflict_report.get("average_final_funnel_pressure", before_report.get("average_final_funnel_pressure", 0.0)) or 0.0),
        "funnel_hotspot_after": float(after_report.get("average_final_funnel_pressure", 0.0) or 0.0),
        "lane_assignment_id": coordinated.get("lane_assignment_id", ""),
        "lane_conflict_score": float(coordinated.get("estimated_lane_conflict_score", 0.0) or 0.0),
        "funnel_conflict_score": float(coordinated.get("estimated_funnel_conflict_score", 0.0) or 0.0),
        "grid_vertices_only_before": before_resource.get("grid_vertices_only", "UNKNOWN"),
        "grid_vertices_only_after": after_resource.get("grid_vertices_only", "UNKNOWN"),
        "body_grid_edges_only_before": before_resource.get("body_grid_edges_only", "UNKNOWN"),
        "body_grid_edges_only_after": after_resource.get("body_grid_edges_only", "UNKNOWN"),
        "max_subset_before": int(before.get("max_routable_subset_count", 0) or 0),
        "max_subset_after": int(after.get("max_routable_subset_count", 0) or 0),
        "cpsat_status_before": str(before.get("cpsat_status", "UNKNOWN")),
        "cpsat_status_after": str(after.get("cpsat_status", "UNKNOWN")),
        "failure_type_before": str(before.get("failure_type", "UNKNOWN")),
        "failure_type_after": str(after.get("failure_type", "UNKNOWN")),
        "verify_is_legal_after": bool(after.get("verify_is_legal")),
    }


def _lane_assignment_record(edge_hash: str, record: Mapping[str, Any]) -> dict[str, Any]:
    coordinated = _coordinated_report(record)
    return {
        "edge_set_hash": edge_hash,
        "candidate_id": record.get("candidate_id"),
        "lane_assignment_id": coordinated.get("lane_assignment_id", ""),
        "estimated_lane_conflict_score": coordinated.get("estimated_lane_conflict_score", 0),
        "estimated_funnel_conflict_score": coordinated.get("estimated_funnel_conflict_score", 0),
        "lane_usage_histogram": coordinated.get("lane_usage_histogram", {}),
        "overloaded_lanes": coordinated.get("overloaded_lanes", []),
    }


def _residual_hotspot_record(edge_hash: str, record: Mapping[str, Any]) -> dict[str, Any]:
    report = _candidate_report(record)
    return {
        "edge_set_hash": edge_hash,
        "candidate_id": record.get("candidate_id"),
        "top_body_hotspot_vertices_in_final_pool": report.get("top_body_hotspot_vertices_in_final_pool", []),
        "final_pool_pairwise_conflict_count": report.get("final_pool_pairwise_conflict_count", 0),
        "final_pool_funnel_conflict_count": report.get("final_pool_funnel_conflict_count", 0),
    }


def _candidate_report(record: Mapping[str, Any]) -> Mapping[str, Any]:
    report = record.get("candidate_diversity_report", {})
    return report if isinstance(report, Mapping) else {}


def _coordinated_report(record: Mapping[str, Any]) -> Mapping[str, Any]:
    coordinated = _candidate_report(record).get("coordinated_body_channel", {})
    return coordinated if isinstance(coordinated, Mapping) else {}


def _resource_status(record: Mapping[str, Any]) -> dict[str, str]:
    report = record.get("failure_report", {})
    resource = report.get("resource_relaxation_status", {}) if isinstance(report, Mapping) else {}
    return {str(key): str(value) for key, value in resource.items()}


def _missing_record(edge_hash: str) -> dict[str, Any]:
    return {
        "edge_set_hash": edge_hash,
        "cpsat_status": "MISSING_COMPARISON",
        "failure_type": "MISSING_COMPARISON",
        "failure_report": {"resource_relaxation_status": {}},
        "candidate_diversity_report": {},
    }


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
        return "CBC1: coordinated_body_channel_created_legal_layers"
    if float(summary.get("average_pairwise_conflict_after", 0.0)) < float(summary.get("average_pairwise_conflict_before", 0.0)):
        return "CBC2: coordinated_body_channel_reduced_body_pressure"
    if int(summary.get("grid_vertices_only_infeasible_after", 0)) > 0:
        return "CBC3: coordinated_body_channel_still_grid_vertex_bottlenecked"
    return "CBC4: coordinated_body_channel_no_clear_signal"


def _recommend(conclusion: str) -> str:
    if conclusion.startswith("CBC1"):
        return "Run a bounded 1h coordinated body-channel legal layer pool expansion."
    if conclusion.startswith("CBC2"):
        return "Tune macro lane assignment costs before adding more route families."
    if conclusion.startswith("CBC3"):
        return "Proceed to explicit coordinated lane conflict constraints or structural filtering."
    return "Stop tuning body-channel assignment until a richer structural candidate family is available."


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare coordinated body-channel routing against previous quick runs.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE_DIR)
    parser.add_argument("--conflict-dir", type=Path, default=DEFAULT_CONFLICT_DIR)
    parser.add_argument("--coordinated-dir", type=Path, default=DEFAULT_COORDINATED_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_diagnostics(
        baseline_dir=args.baseline_dir,
        conflict_dir=args.conflict_dir,
        coordinated_dir=args.coordinated_dir,
        output_dir=args.output_dir,
        quick=args.quick,
    )


if __name__ == "__main__":
    main()
