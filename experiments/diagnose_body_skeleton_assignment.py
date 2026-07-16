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
DEFAULT_COORDINATED_DIR = ROOT / "outputs" / "legal_layer_pool" / "structural_routing_coordinated_body_channel"
DEFAULT_SKELETON_DIR = ROOT / "outputs" / "legal_layer_pool" / "structural_routing_body_skeleton"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "legal_layer_pool" / "body_skeleton_diagnostics"


def run_diagnostics(
    *,
    baseline_dir: str | Path = DEFAULT_BASELINE_DIR,
    coordinated_dir: str | Path = DEFAULT_COORDINATED_DIR,
    skeleton_dir: str | Path = DEFAULT_SKELETON_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    quick: bool = False,
) -> dict[str, Any]:
    del quick
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    candidate_diff_path = output_path / "candidate_diff.jsonl"
    macro_assignment_path = output_path / "macro_assignments.jsonl"
    macro_infeasibility_path = output_path / "macro_infeasibility.jsonl"
    for path in (candidate_diff_path, macro_assignment_path, macro_infeasibility_path):
        path.write_text("", encoding="utf-8")

    baseline = _records_by_hash(Path(baseline_dir) / "routing_trials.jsonl")
    coordinated = _records_by_hash(Path(coordinated_dir) / "routing_trials.jsonl")
    skeleton = _records_by_hash(Path(skeleton_dir) / "routing_trials.jsonl")
    diffs: list[dict[str, Any]] = []
    for edge_hash in sorted(skeleton):
        before = coordinated.get(edge_hash) or baseline.get(edge_hash) or _missing_record(edge_hash)
        after = skeleton[edge_hash]
        diff = _candidate_diff(edge_hash, before, after)
        diffs.append(diff)
        _append_jsonl(candidate_diff_path, diff)
        macro = _macro_report(after)
        _append_jsonl(macro_assignment_path, _macro_assignment_record(edge_hash, after, macro))
        if str(macro.get("macro_status", "")) == "INFEASIBLE":
            _append_jsonl(macro_infeasibility_path, _macro_infeasibility_record(edge_hash, after, macro))

    before_summary = _read_json(Path(coordinated_dir) / "summary.json") or _read_json(Path(baseline_dir) / "summary.json")
    after_summary = _read_json(Path(skeleton_dir) / "summary.json")
    summary = {
        "compared_candidate_count": len(diffs),
        "macro_feasible_count": sum(1 for item in diffs if item["macro_status"] in {"OPTIMAL", "FEASIBLE"}),
        "macro_infeasible_count": sum(1 for item in diffs if item["macro_status"] == "INFEASIBLE"),
        "macro_unknown_count": sum(1 for item in diffs if item["macro_status"] not in {"OPTIMAL", "FEASIBLE", "INFEASIBLE"}),
        "average_macro_max_assignable_edge_count": _average(diffs, "macro_max_assignable_edge_count"),
        "legal_layer_count_before": int(before_summary.get("legal_layer_count_after", before_summary.get("legal_layer_count", 0)) or 0),
        "legal_layer_count_after": int(after_summary.get("legal_layer_count_after", after_summary.get("legal_layer_count", 0)) or 0),
        "unique_legal_edge_count_before": int(before_summary.get("unique_legal_edge_count_after", 0) or 0),
        "unique_legal_edge_count_after": int(after_summary.get("unique_legal_edge_count_after", 0) or 0),
        "grid_vertices_only_infeasible_before": _status_count(diffs, "grid_vertices_only_before", "INFEASIBLE"),
        "grid_vertices_only_infeasible_after": _status_count(diffs, "grid_vertices_only_after", "INFEASIBLE"),
        "average_pairwise_conflict_before": _average(diffs, "pairwise_conflict_before"),
        "average_pairwise_conflict_after": _average(diffs, "pairwise_conflict_after"),
        "average_funnel_hotspot_before": _average(diffs, "funnel_hotspot_before"),
        "average_funnel_hotspot_after": _average(diffs, "funnel_hotspot_after"),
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
    before_report = _candidate_report(before)
    after_report = _candidate_report(after)
    before_resource = _resource_status(before)
    after_resource = _resource_status(after)
    macro = _macro_report(after)
    return {
        "edge_set_hash": edge_hash,
        "candidate_id": after.get("candidate_id", before.get("candidate_id")),
        "macro_status": str(macro.get("macro_status", "UNKNOWN")),
        "macro_objective_score": float(macro.get("macro_objective_score", 0.0) or 0.0),
        "macro_max_assignable_edge_count": int(macro.get("macro_max_assignable_edge_count", 0) or 0),
        "detailed_cpsat_status": str(after.get("cpsat_status", "UNKNOWN")),
        "verify_is_legal": bool(after.get("verify_is_legal")),
        "failure_type": str(after.get("failure_type", "UNKNOWN")),
        "grid_vertices_only_before": before_resource.get("grid_vertices_only", "UNKNOWN"),
        "grid_vertices_only_after": after_resource.get("grid_vertices_only", "UNKNOWN"),
        "body_grid_edges_only_before": before_resource.get("body_grid_edges_only", "UNKNOWN"),
        "body_grid_edges_only_after": after_resource.get("body_grid_edges_only", "UNKNOWN"),
        "pairwise_conflict_before": float(before_report.get("average_final_pairwise_conflict", 0.0) or 0.0),
        "pairwise_conflict_after": float(after_report.get("average_final_pairwise_conflict", 0.0) or 0.0),
        "funnel_hotspot_before": float(before_report.get("average_final_funnel_pressure", 0.0) or 0.0),
        "funnel_hotspot_after": float(after_report.get("average_final_funnel_pressure", 0.0) or 0.0),
        "body_vertex_hotspot_count": len(after_report.get("top_body_hotspot_vertices_in_final_pool", []) or []),
        "max_routable_subset_count": int(after.get("max_routable_subset_count", 0) or 0),
    }


def _macro_assignment_record(edge_hash: str, record: Mapping[str, Any], macro: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "edge_set_hash": edge_hash,
        "candidate_id": record.get("candidate_id"),
        "macro_status": macro.get("macro_status", "UNKNOWN"),
        "macro_objective_score": macro.get("macro_objective_score", 0),
        "selected_skeletons": macro.get("selected_skeletons", []),
    }


def _macro_infeasibility_record(edge_hash: str, record: Mapping[str, Any], macro: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "edge_set_hash": edge_hash,
        "candidate_id": record.get("candidate_id"),
        "macro_max_assignable_edge_count": macro.get("macro_max_assignable_edge_count", 0),
        "unassigned_edges": macro.get("unassigned_edges", []),
        "top_blocking_body_vertices": macro.get("top_blocking_body_vertices", []),
        "top_blocking_funnel_vertices": macro.get("top_blocking_funnel_vertices", []),
        "edge_pairs_with_high_skeleton_conflict_ratio": macro.get("edge_pairs_with_high_skeleton_conflict_ratio", []),
    }


def _candidate_report(record: Mapping[str, Any]) -> Mapping[str, Any]:
    report = record.get("candidate_diversity_report", {})
    return report if isinstance(report, Mapping) else {}


def _macro_report(record: Mapping[str, Any]) -> Mapping[str, Any]:
    macro = _candidate_report(record).get("body_skeleton_assignment", {})
    return macro if isinstance(macro, Mapping) else {}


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
        return "BS1: body_skeleton_created_legal_layers"
    if int(summary.get("macro_feasible_count", 0)) == 0:
        return "BS2: macro_body_skeleton_infeasible_for_sample"
    if float(summary.get("average_pairwise_conflict_after", 0.0)) < float(summary.get("average_pairwise_conflict_before", 0.0)):
        return "BS3: macro_body_skeleton_reduced_pressure_but_detail_failed"
    return "BS4: macro_body_skeleton_feasible_but_not_yet_correlated_with_detail"


def _recommend(conclusion: str) -> str:
    if conclusion.startswith("BS1"):
        return "Scale skeleton-constrained routing to a bounded medium sample."
    if conclusion.startswith("BS2"):
        return "Filter or deprioritize these structural candidates before detailed routing."
    if conclusion.startswith("BS3"):
        return "Constrain detailed route generation more tightly to selected skeletons."
    return "Improve skeleton-to-detailed-route compatibility before adding ordinary route families."


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare body-skeleton macro assignment against previous body-channel runs.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE_DIR)
    parser.add_argument("--coordinated-dir", type=Path, default=DEFAULT_COORDINATED_DIR)
    parser.add_argument("--skeleton-dir", type=Path, default=DEFAULT_SKELETON_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_diagnostics(
        baseline_dir=args.baseline_dir,
        coordinated_dir=args.coordinated_dir,
        skeleton_dir=args.skeleton_dir,
        output_dir=args.output_dir,
        quick=args.quick,
    )


if __name__ == "__main__":
    main()
