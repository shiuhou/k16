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

from experiments import route_planar_structural_candidates as structural  # noqa: E402

DEFAULT_TERMINAL_DIR = ROOT / "outputs" / "legal_layer_pool" / "structural_routing_terminal_patterns"
DEFAULT_BODY_ENTRY_DIR = ROOT / "outputs" / "legal_layer_pool" / "structural_routing_body_entry"
DEFAULT_BODY_CHANNEL_DIR = ROOT / "outputs" / "legal_layer_pool" / "structural_routing_body_channel"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "legal_layer_pool" / "body_channel_diagnostics"


def run_body_channel_diagnostics(
    *,
    terminal_dir: str | Path = DEFAULT_TERMINAL_DIR,
    body_entry_dir: str | Path = DEFAULT_BODY_ENTRY_DIR,
    body_channel_dir: str | Path = DEFAULT_BODY_CHANNEL_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    quick: bool = False,
) -> dict[str, Any]:
    del quick
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    diff_path = output_path / "candidate_diff.jsonl"
    hotspot_path = output_path / "body_channel_hotspots.jsonl"
    residual_path = output_path / "residual_hotspots.jsonl"
    diff_path.write_text("", encoding="utf-8")
    hotspot_path.write_text("", encoding="utf-8")
    residual_path.write_text("", encoding="utf-8")

    terminal_trials = _records_by_hash(Path(terminal_dir) / "routing_trials.jsonl")
    body_entry_trials = _records_by_hash(Path(body_entry_dir) / "routing_trials.jsonl")
    body_channel_trials = _records_by_hash(Path(body_channel_dir) / "routing_trials.jsonl")
    comparable_hashes = sorted(body_channel_trials)

    diffs = []
    for edge_hash in comparable_hashes:
        terminal = terminal_trials.get(edge_hash, _missing_record(edge_hash, "terminal_pattern"))
        body_entry = body_entry_trials.get(edge_hash, _missing_record(edge_hash, "body_entry_dispersion"))
        before = body_entry if not body_entry.get("missing_comparison") else terminal
        after = body_channel_trials[edge_hash]
        diff = _candidate_diff(edge_hash, terminal, body_entry, after)
        diffs.append(diff)
        _append_jsonl(diff_path, diff)
        for item in after.get("body_channel_pressure_report", {}).get("top_body_vertex_hotspots", [])[:20]:
            _append_jsonl(hotspot_path, {"edge_set_hash": edge_hash, **item})
        if not after.get("verify_is_legal"):
            _append_jsonl(residual_path, _residual_hotspot_record(after))

    before_summary = _read_json(Path(body_entry_dir) / "summary.json") or _read_json(Path(terminal_dir) / "summary.json")
    after_summary = _read_json(Path(body_channel_dir) / "summary.json")
    improved = sum(1 for item in diffs if int(item.get("max_subset_after", 0)) > int(item.get("max_subset_before", 0)))
    worsened = sum(1 for item in diffs if int(item.get("max_subset_after", 0)) < int(item.get("max_subset_before", 0)))
    unchanged = len(diffs) - improved - worsened
    summary = {
        "compared_candidate_count": len(diffs),
        "body_channel_retention_ratio": float(after_summary.get("body_channel_retention_ratio", _average(diffs, "body_channel_retention_ratio_after")) or 0.0),
        "average_funnel_hotspot_before": _average(diffs, "terminal_to_body_funnel_hotspot_count_before"),
        "average_funnel_hotspot_after": _average(diffs, "terminal_to_body_funnel_hotspot_count_after"),
        "average_body_channel_hotspot_after": _average(diffs, "body_channel_hotspot_count_after"),
        "average_max_subset_before": _average(diffs, "max_subset_before"),
        "average_max_subset_after": _average(diffs, "max_subset_after"),
        "candidates_improved_count": improved,
        "candidates_worsened_count": worsened,
        "candidates_unchanged_count": unchanged,
        "grid_vertices_only_infeasible_before": _resource_count(diffs, "grid_vertices_only_before", "INFEASIBLE"),
        "grid_vertices_only_infeasible_after": int(after_summary.get("grid_vertices_only_infeasible_count", _resource_count(diffs, "grid_vertices_only_after", "INFEASIBLE")) or 0),
        "body_grid_edges_only_infeasible_before": _resource_count(diffs, "body_grid_edges_only_before", "INFEASIBLE"),
        "body_grid_edges_only_infeasible_after": int(after_summary.get("body_grid_edges_only_infeasible_count", _resource_count(diffs, "body_grid_edges_only_after", "INFEASIBLE")) or 0),
        "top_body_vertex_hotspot_count_before": sum(int(item.get("top_body_vertex_hotspot_count_before", 0)) for item in diffs),
        "top_body_vertex_hotspot_count_after": sum(int(item.get("top_body_vertex_hotspot_count_after", 0)) for item in diffs),
        "terminal_to_body_funnel_hotspot_count_before": int(before_summary.get("terminal_to_body_funnel_hotspot_count_after", 0) or 0),
        "terminal_to_body_funnel_hotspot_count_after": int(after_summary.get("terminal_to_body_funnel_hotspot_count_after", 0) or 0),
        "legal_layer_count_before": int(before_summary.get("legal_layer_count_after", before_summary.get("legal_layer_count", 0)) or 0),
        "legal_layer_count_after": int(after_summary.get("legal_layer_count_after", after_summary.get("legal_layer_count", 0)) or 0),
        "unique_legal_edge_count_before": int(before_summary.get("unique_legal_edge_count_after", 0) or 0),
        "unique_legal_edge_count_after": int(after_summary.get("unique_legal_edge_count_after", 0) or 0),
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


def _candidate_diff(edge_hash: str, terminal: Mapping[str, Any], body_entry: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    before = body_entry if not body_entry.get("missing_comparison") else terminal
    before_resource = _resource_status(before)
    after_resource = _resource_status(after)
    terminal_config = _config_summary(terminal)
    body_entry_config = _config_summary(body_entry)
    body_channel_config = _config_summary(after)
    return {
        "edge_set_hash": edge_hash,
        "candidate_id": after.get("candidate_id", before.get("candidate_id")),
        "configs": {
            "terminal_pattern": terminal_config,
            "body_entry_dispersion": body_entry_config,
            "body_channel_dispersion": body_channel_config,
        },
        "max_subset_before": int(before.get("max_routable_subset_count", 0) or 0),
        "max_subset_after": int(after.get("max_routable_subset_count", 0) or 0),
        "body_channel_retention_ratio_after": float(after.get("body_channel_retention_ratio", 0.0) or 0.0),
        "grid_vertices_only_before": before_resource.get("grid_vertices_only", "UNKNOWN"),
        "grid_vertices_only_after": after_resource.get("grid_vertices_only", "UNKNOWN"),
        "body_grid_edges_only_before": before_resource.get("body_grid_edges_only", "UNKNOWN"),
        "body_grid_edges_only_after": after_resource.get("body_grid_edges_only", "UNKNOWN"),
        "terminal_to_body_funnel_hotspot_count_before": _funnel_hotspot_count(before),
        "terminal_to_body_funnel_hotspot_count_after": _funnel_hotspot_count(after),
        "body_entry_merge_hotspot_count_before": _body_entry_merge_hotspot_count(before),
        "body_entry_merge_hotspot_count_after": _body_entry_merge_hotspot_count(after),
        "body_channel_hotspot_count_after": _body_channel_hotspot_count(after),
        "top_remaining_body_vertices": after.get("body_channel_pressure_report", {}).get("top_body_vertex_hotspots", [])[:10]
        if isinstance(after.get("body_channel_pressure_report"), Mapping)
        else [],
        "top_body_vertex_hotspot_count_before": len(before.get("body_channel_pressure_report", {}).get("top_body_vertex_hotspots", [])) if isinstance(before.get("body_channel_pressure_report"), Mapping) else 0,
        "top_body_vertex_hotspot_count_after": len(after.get("body_channel_pressure_report", {}).get("top_body_vertex_hotspots", [])) if isinstance(after.get("body_channel_pressure_report"), Mapping) else 0,
        "legal_before": bool(before.get("verify_is_legal")),
        "legal_after": bool(after.get("verify_is_legal")),
    }


def _missing_record(edge_hash: str, config_name: str) -> dict[str, Any]:
    return {
        "edge_set_hash": edge_hash,
        "candidate_id": None,
        "missing_comparison": True,
        "config_name": config_name,
        "cpsat_status": "MISSING_COMPARISON",
        "verify_is_legal": False,
        "failure_type": "MISSING_COMPARISON",
        "max_routable_subset_count": 0,
        "failure_report": {"resource_relaxation_status": {}},
    }


def _config_summary(record: Mapping[str, Any]) -> dict[str, Any]:
    resource = _resource_status(record)
    return {
        "cpsat_status": str(record.get("cpsat_status", "UNKNOWN")),
        "verify_is_legal": bool(record.get("verify_is_legal")),
        "failure_type": str(record.get("failure_type", "UNKNOWN")),
        "grid_vertices_only": resource.get("grid_vertices_only", "UNKNOWN"),
        "body_grid_edges_only": resource.get("body_grid_edges_only", "UNKNOWN"),
        "max_routable_subset_count": int(record.get("max_routable_subset_count", 0) or 0),
        "terminal_to_body_funnel_hotspot_count": _funnel_hotspot_count(record),
        "body_entry_merge_hotspot_count": _body_entry_merge_hotspot_count(record),
        "body_channel_hotspot_count": _body_channel_hotspot_count(record),
        "top_remaining_body_vertices": record.get("body_channel_pressure_report", {}).get("top_body_vertex_hotspots", [])[:10]
        if isinstance(record.get("body_channel_pressure_report"), Mapping)
        else [],
    }


def classify_residual_hotspot(record: Mapping[str, Any]) -> str:
    if record.get("routing_timeout"):
        return "RH7: candidate_generation_still_too_local"
    if _funnel_hotspot_count(record) > 0:
        return "RH1: residual_terminal_to_body_funnel"
    pressure = record.get("body_channel_pressure_report", {})
    if isinstance(pressure, Mapping):
        families = Counter()
        for item in pressure.get("body_channel_conflict_pairs", []):
            for family in item.get("route_families", []):
                families[str(family)] += 1
        if any("LONG" in family or "OUTER" in family for family in families):
            return "RH5: long_edge_lane_conflict"
        if pressure.get("top_body_vertex_hotspots"):
            return "RH4: body_channel_merge_hotspot"
    resource = _resource_status(record)
    if resource.get("grid_vertices_only") == "INFEASIBLE":
        return "RH6: structural_candidate_too_congested"
    if resource.get("body_grid_edges_only") == "INFEASIBLE":
        return "RH2: midgrid_channel_crossing"
    return "RH7: candidate_generation_still_too_local"


def _residual_hotspot_record(record: Mapping[str, Any]) -> dict[str, Any]:
    pressure = record.get("body_channel_pressure_report", {}) if isinstance(record.get("body_channel_pressure_report"), Mapping) else {}
    top_vertices = pressure.get("top_body_vertex_hotspots", [])[:10] if isinstance(pressure, Mapping) else []
    conflict_pairs = pressure.get("body_channel_conflict_pairs", [])[:20] if isinstance(pressure, Mapping) else []
    involved_edges: list[Any] = []
    for pair in conflict_pairs:
        for key in ("edge_a", "edge_b"):
            if pair.get(key) is not None:
                involved_edges.append(pair[key])
    subtype = classify_residual_hotspot(record)
    return {
        "candidate_id": record.get("candidate_id"),
        "edge_set_hash": record.get("edge_set_hash") or structural.edge_set_hash(record.get("edge_list", [])),
        "dominant_residual_hotspot_type": subtype,
        "top_10_hotspot_vertices": top_vertices,
        "involved_edges": involved_edges[:20],
        "route_families_involved": sorted({str(family) for pair in conflict_pairs for family in pair.get("route_families", [])}),
        "hotspot_region": _hotspot_region(subtype),
        "suggested_next_action": _residual_action(subtype),
    }


def _hotspot_region(subtype: str) -> str:
    if subtype.startswith("RH1"):
        return "body-entry"
    if subtype.startswith("RH5"):
        return "outer-lane"
    if subtype.startswith("RH2") or subtype.startswith("RH3") or subtype.startswith("RH4"):
        return "midgrid"
    return "global"


def _residual_action(subtype: str) -> str:
    if subtype.startswith("RH1"):
        return "Coordinate terminal-to-body entry lanes before adding more route families."
    if subtype.startswith("RH4"):
        return "Implement coordinated body-channel lane assignment."
    if subtype.startswith("RH6"):
        return "Treat this structural candidate as globally congested under current strict vertex rules."
    return "Inspect candidate generation and retained body routes for missing nonlocal alternatives."


def _funnel_hotspot_count(record: Mapping[str, Any]) -> int:
    report = record.get("body_entry_compatibility_report", {})
    if not isinstance(report, Mapping):
        return 0
    conflicts = report.get("top_body_entry_conflicts", [])
    return sum(1 for item in conflicts if str(item.get("conflict_type")) == "TERMINAL_TO_BODY_FUNNEL_HOTSPOT")


def _body_entry_merge_hotspot_count(record: Mapping[str, Any]) -> int:
    report = record.get("body_entry_compatibility_report", {})
    if not isinstance(report, Mapping):
        return 0
    conflicts = report.get("top_body_entry_conflicts", [])
    return sum(1 for item in conflicts if str(item.get("conflict_type")) == "BODY_ENTRY_MERGE_HOTSPOT")


def _body_channel_hotspot_count(record: Mapping[str, Any]) -> int:
    report = record.get("body_channel_pressure_report", {})
    if not isinstance(report, Mapping):
        return 0
    return len(report.get("top_body_vertex_hotspots", []))


def _resource_status(record: Mapping[str, Any]) -> dict[str, str]:
    report = record.get("failure_report", {})
    resource = report.get("resource_relaxation_status", {}) if isinstance(report, Mapping) else {}
    return {str(key): str(value) for key, value in resource.items()}


def _resource_count(records: Sequence[Mapping[str, Any]], key: str, status: str) -> int:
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
        return "BC1: body_channel_dispersion_created_legal_layers"
    if float(summary.get("average_max_subset_after", 0.0)) > float(summary.get("average_max_subset_before", 0.0)):
        return "BC2: body_channel_dispersion_improved_subset"
    if int(summary.get("grid_vertices_only_infeasible_after", 0)) < int(summary.get("grid_vertices_only_infeasible_before", 0)):
        return "BC3: body_channel_reduced_grid_vertex_pressure"
    if float(summary.get("average_funnel_hotspot_after", 0.0)) >= float(summary.get("average_funnel_hotspot_before", 0.0)):
        return "BC5: body_channel_generation_or_retention_insufficient"
    if float(summary.get("body_channel_retention_ratio", 0.0)) > 0:
        return "BC4: body_channels_retained_but_global_vertex_pressure_remains"
    return "BC5: body_channel_generation_or_retention_insufficient"


def _recommend(conclusion: str) -> str:
    if conclusion.startswith("BC1"):
        return "Scale body-channel guided routing to medium sample."
    if conclusion.startswith("BC2") or conclusion.startswith("BC3"):
        return "Implement coordinated body-channel lane assignment."
    if conclusion.startswith("BC4"):
        return "Implement coordinated body-channel lane assignment."
    return "Revise body-channel generation/scoring before adding more families."


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare body-channel dispersion against earlier structural routing runs.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--input-dir", type=Path, default=None, help="Alias for --body-channel-dir used by fair diagnostics.")
    parser.add_argument("--terminal-dir", type=Path, default=DEFAULT_TERMINAL_DIR)
    parser.add_argument("--body-entry-dir", type=Path, default=DEFAULT_BODY_ENTRY_DIR)
    parser.add_argument("--body-channel-dir", type=Path, default=DEFAULT_BODY_CHANNEL_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    body_channel_dir = args.input_dir if args.input_dir is not None else args.body_channel_dir
    run_body_channel_diagnostics(
        terminal_dir=args.terminal_dir,
        body_entry_dir=args.body_entry_dir,
        body_channel_dir=body_channel_dir,
        output_dir=args.output_dir,
        quick=args.quick,
    )


if __name__ == "__main__":
    main()
