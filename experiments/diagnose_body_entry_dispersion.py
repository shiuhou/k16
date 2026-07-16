from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_BEFORE_DIR = ROOT / "outputs" / "legal_layer_pool" / "structural_routing_terminal_patterns"
DEFAULT_AFTER_DIR = ROOT / "outputs" / "legal_layer_pool" / "structural_routing_body_entry"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "legal_layer_pool" / "body_entry_diagnostics"


def run_body_entry_dispersion_diagnosis(
    *,
    before_dir: str | Path = DEFAULT_BEFORE_DIR,
    after_dir: str | Path = DEFAULT_AFTER_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    before_trials = read_jsonl(Path(before_dir) / "routing_trials.jsonl")
    after_trials = read_jsonl(Path(after_dir) / "routing_trials.jsonl")
    before_summary = read_json(Path(before_dir) / "summary.json")
    after_summary = read_json(Path(after_dir) / "summary.json")
    before_by_hash = {str(record.get("edge_set_hash")): record for record in before_trials}
    after_by_hash = {str(record.get("edge_set_hash")): record for record in after_trials}
    hashes = sorted(set(before_by_hash) & set(after_by_hash))
    diffs = [compare_candidate(before_by_hash[edge_hash], after_by_hash[edge_hash]) for edge_hash in hashes]
    summary = {
        "before_trial_count": len(before_trials),
        "after_trial_count": len(after_trials),
        "compared_candidate_count": len(diffs),
        "body_entry_hotspot_count_before": before_summary.get("terminal_to_body_funnel_hotspot_count_after"),
        "body_entry_hotspot_count_after": after_summary.get("terminal_to_body_funnel_hotspot_count_after"),
        "local_body_entry_feasible_before_count": sum(1 for record in before_trials if all_body_entry_feasible(record)),
        "local_body_entry_feasible_after_count": sum(1 for record in after_trials if all_body_entry_feasible(record)),
        "average_body_entry_feasible_node_ratio_before": average_ratio(before_trials),
        "average_body_entry_feasible_node_ratio_after": average_ratio(after_trials),
        "grid_vertices_only_infeasible_before_available": any(resource_status(record, "grid_vertices_only") == "INFEASIBLE" for record in before_trials),
        "grid_vertices_only_infeasible_after_available": any(resource_status(record, "grid_vertices_only") == "INFEASIBLE" for record in after_trials),
        "legal_layer_count_before": before_summary.get("legal_layer_count_after", before_summary.get("legal_layer_count", 0)),
        "legal_layer_count_after": after_summary.get("legal_layer_count_after", after_summary.get("legal_layer_count", 0)),
        "unique_legal_edge_count_before": before_summary.get("unique_legal_edge_count_after"),
        "unique_legal_edge_count_after": after_summary.get("unique_legal_edge_count_after"),
        "recommended_next_action": recommended_action(before_summary, after_summary),
    }
    (output_path / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_path / "candidate_diff.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in diffs), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def compare_candidate(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "candidate_id": after.get("candidate_id", before.get("candidate_id")),
        "edge_set_hash": after.get("edge_set_hash", before.get("edge_set_hash")),
        "local_body_entry_feasible_before": all_body_entry_feasible(before),
        "local_body_entry_feasible_after": all_body_entry_feasible(after),
        "body_entry_conflict_count_before": len(before.get("body_entry_compatibility_report", {}).get("top_body_entry_conflicts", [])),
        "body_entry_conflict_count_after": len(after.get("body_entry_compatibility_report", {}).get("top_body_entry_conflicts", [])),
        "failure_type_before": before.get("failure_type"),
        "failure_type_after": after.get("failure_type"),
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def all_body_entry_feasible(record: Mapping[str, Any]) -> bool:
    report = record.get("body_entry_compatibility_report", {})
    feasible = report.get("local_body_entry_feasible_by_node", {}) if isinstance(report, Mapping) else {}
    return bool(feasible) and all(bool(value) for value in feasible.values())


def average_ratio(records: Sequence[Mapping[str, Any]]) -> float | None:
    ratios = []
    for record in records:
        report = record.get("body_entry_compatibility_report", {})
        feasible = report.get("local_body_entry_feasible_by_node", {}) if isinstance(report, Mapping) else {}
        if feasible:
            values = [bool(value) for value in feasible.values()]
            ratios.append(sum(1 for value in values if value) / len(values))
    return mean(ratios) if ratios else None


def resource_status(record: Mapping[str, Any], key: str) -> str:
    report = record.get("failure_report", {})
    resource = report.get("resource_relaxation_status", {}) if isinstance(report, Mapping) else {}
    return str(resource.get(key, "UNKNOWN"))


def recommended_action(before_summary: Mapping[str, Any], after_summary: Mapping[str, Any]) -> str:
    before_hotspots = int(before_summary.get("terminal_to_body_funnel_hotspot_count_after", 0) or 0)
    after_hotspots = int(after_summary.get("terminal_to_body_funnel_hotspot_count_after", 0) or 0)
    if after_hotspots < before_hotspots:
        return "Body-entry dispersion reduced funnel hotspots; next inspect whether grid vertex infeasibility moved to downstream body channels."
    if after_summary.get("legal_layer_count_after", 0):
        return "Body-entry dispersion produced legal layers; add them to the legal pool before broader search."
    return "Body-entry dispersion is retained but did not reduce funnel hotspots enough; inspect body-entry pattern retention and downstream shared vertices."


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare terminal-pattern routing with body-entry dispersion routing outputs.")
    parser.add_argument("--before-dir", type=Path, default=DEFAULT_BEFORE_DIR)
    parser.add_argument("--after-dir", type=Path, default=DEFAULT_AFTER_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args(argv)


def main(args: argparse.Namespace | None = None) -> dict[str, Any]:
    parsed = args or parse_args()
    return run_body_entry_dispersion_diagnosis(before_dir=parsed.before_dir, after_dir=parsed.after_dir, output_dir=parsed.output_dir)


if __name__ == "__main__":
    main()
