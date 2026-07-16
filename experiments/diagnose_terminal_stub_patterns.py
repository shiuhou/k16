from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_PIN_ONLY_DIR = ROOT / "outputs" / "legal_layer_pool" / "structural_routing_pin_access"
DEFAULT_PATTERN_DIR = ROOT / "outputs" / "legal_layer_pool" / "structural_routing_terminal_patterns"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "legal_layer_pool" / "terminal_pattern_diagnostics"


def run_terminal_stub_pattern_diagnosis(
    *,
    pin_only_dir: str | Path = DEFAULT_PIN_ONLY_DIR,
    pattern_dir: str | Path = DEFAULT_PATTERN_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    pin_trials = read_jsonl(Path(pin_only_dir) / "routing_trials.jsonl")
    pattern_trials = read_jsonl(Path(pattern_dir) / "routing_trials.jsonl")
    pin_by_hash = {str(record.get("edge_set_hash")): record for record in pin_trials}
    pattern_by_hash = {str(record.get("edge_set_hash")): record for record in pattern_trials}
    compared_hashes = sorted(set(pin_by_hash) & set(pattern_by_hash))

    diff_records = []
    for edge_hash in compared_hashes:
        diff_records.append(compare_record(pin_by_hash[edge_hash], pattern_by_hash[edge_hash]))

    summary = {
        "pin_only_trial_count": len(pin_trials),
        "terminal_pattern_trial_count": len(pattern_trials),
        "compared_candidate_count": len(compared_hashes),
        "local_stub_feasible_before_count": sum(1 for record in diff_records if record["local_stub_feasible_before"] is True),
        "local_stub_feasible_after_count": sum(1 for record in diff_records if record["local_stub_feasible_after"] is True),
        "average_local_stub_feasible_node_ratio_before": average_field(diff_records, "local_stub_feasible_node_ratio_before"),
        "average_local_stub_feasible_node_ratio_after": average_field(diff_records, "local_stub_feasible_node_ratio_after"),
        "terminal_pattern_family_counts_after": aggregate_counter(pattern_trials, "terminal_pattern_family_counts"),
        "average_terminal_pattern_retention_ratio_after": average_field(pattern_trials, "terminal_pattern_retention_ratio"),
        "failure_type_before_histogram": histogram(pin_trials, "failure_type"),
        "failure_type_after_histogram": histogram(pattern_trials, "failure_type"),
        "max_routable_subset_before_available": any("max_routable_subset_count" in record for record in pin_trials),
        "max_routable_subset_after_available": any("max_routable_subset_count" in record for record in pattern_trials),
        "recommended_next_action": recommended_action(diff_records, pattern_trials),
    }
    (output_path / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_jsonl(output_path / "candidate_diff.jsonl", diff_records)
    print(json.dumps(summary, indent=2))
    return summary


def compare_record(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "candidate_id": after.get("candidate_id", before.get("candidate_id")),
        "edge_set_hash": after.get("edge_set_hash", before.get("edge_set_hash")),
        "local_stub_feasible_before": all_local_stub_nodes_feasible(before),
        "local_stub_feasible_after": all_local_stub_nodes_feasible(after),
        "local_stub_feasible_node_ratio_before": local_stub_feasible_node_ratio(before),
        "local_stub_feasible_node_ratio_after": local_stub_feasible_node_ratio(after),
        "terminal_stub_edges_only_before": resource_status(before, "terminal_stub_edges_only"),
        "terminal_stub_edges_only_after": resource_status(after, "terminal_stub_edges_only"),
        "max_routable_subset_count_before": before.get("max_routable_subset_count"),
        "max_routable_subset_count_after": after.get("max_routable_subset_count"),
        "failure_type_before": before.get("failure_type"),
        "failure_type_after": after.get("failure_type"),
        "terminal_pattern_family_counts_after": after.get("terminal_pattern_family_counts", {}),
        "terminal_pattern_retention_ratio_after": after.get("terminal_pattern_retention_ratio", 0.0),
    }


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        return []
    return [json.loads(line) for line in file_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def all_local_stub_nodes_feasible(record: Mapping[str, Any]) -> bool | None:
    report = record.get("terminal_stub_compatibility_report", {})
    feasible = report.get("local_stub_feasible_by_node", {}) if isinstance(report, Mapping) else {}
    if not feasible:
        return None
    return all(bool(value) for value in feasible.values())


def local_stub_feasible_node_ratio(record: Mapping[str, Any]) -> float | None:
    report = record.get("terminal_stub_compatibility_report", {})
    feasible = report.get("local_stub_feasible_by_node", {}) if isinstance(report, Mapping) else {}
    if not feasible:
        return None
    values = [bool(value) for value in feasible.values()]
    return sum(1 for value in values if value) / len(values)


def resource_status(record: Mapping[str, Any], key: str) -> str:
    failure_report = record.get("failure_report", {})
    if isinstance(failure_report, Mapping):
        resource = failure_report.get("resource_relaxation_status", {})
        if isinstance(resource, Mapping) and key in resource:
            return str(resource[key])
    return "UNKNOWN"


def aggregate_counter(records: Sequence[Mapping[str, Any]], key: str) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for record in records:
        counts.update({str(item_key): int(value) for item_key, value in record.get(key, {}).items()})
    return dict(sorted(counts.items()))


def histogram(records: Sequence[Mapping[str, Any]], key: str) -> dict[str, int]:
    return dict(sorted(Counter(str(record.get(key, "UNKNOWN")) for record in records).items()))


def average_field(records: Sequence[Mapping[str, Any]], key: str) -> float | None:
    values = [float(record[key]) for record in records if record.get(key) is not None]
    return mean(values) if values else None


def recommended_action(diff_records: Sequence[Mapping[str, Any]], pattern_trials: Sequence[Mapping[str, Any]]) -> str:
    after_ratios = [record.get("local_stub_feasible_node_ratio_after") for record in diff_records if record.get("local_stub_feasible_node_ratio_after") is not None]
    if after_ratios and min(after_ratios) >= 1.0:
        return "Terminal-local compatibility is feasible for tested candidates; remaining failures should be diagnosed as global grid/vertex pressure rather than missing local stub lanes."
    if aggregate_counter(pattern_trials, "terminal_pattern_family_counts"):
        return "Terminal pattern candidates are retained but local compatibility is incomplete; preserve more pattern ids per incident edge."
    return "Terminal pattern families did not survive pruning; increase pattern preservation before solver."


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare pin-only routing with terminal-stub pattern routing outputs.")
    parser.add_argument("--pin-only-dir", type=Path, default=DEFAULT_PIN_ONLY_DIR)
    parser.add_argument("--pattern-dir", type=Path, default=DEFAULT_PATTERN_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args(argv)


def main(args: argparse.Namespace | None = None) -> dict[str, Any]:
    parsed = args or parse_args()
    return run_terminal_stub_pattern_diagnosis(
        pin_only_dir=parsed.pin_only_dir,
        pattern_dir=parsed.pattern_dir,
        output_dir=parsed.output_dir,
    )


if __name__ == "__main__":
    main()
