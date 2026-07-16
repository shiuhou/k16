from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import route_planar_structural_candidates as structural_routing  # noqa: E402
from k16_router.problem import GRID_COORDS  # noqa: E402

DEFAULT_ROUTING_TRIALS = ROOT / "outputs" / "legal_layer_pool" / "structural_routing_terminal_patterns" / "routing_trials.jsonl"
DEFAULT_FAILED_LAYERS = ROOT / "outputs" / "legal_layer_pool" / "structural_routing_terminal_patterns" / "failed_layers.jsonl"
DEFAULT_TERMINAL_PATTERN_SUMMARY = ROOT / "outputs" / "legal_layer_pool" / "terminal_pattern_diagnostics" / "summary.json"
DEFAULT_PLANAR_CANDIDATES = ROOT / "outputs" / "legal_layer_pool" / "structural_coverage" / "planar_structural_candidates.jsonl"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "legal_layer_pool" / "body_grid_diagnostics"

RESOURCE_KEYS = (
    "exactly_one_only",
    "ports_only",
    "terminal_stub_edges_only",
    "terminal_adjacent_edges_only",
    "body_grid_edges_only",
    "grid_vertices_only",
    "full_model",
)

VERTEX_KEYS = (
    "strict_vertex_capacity",
    "crossing_only_vertex_rule",
    "no_vertex_capacity",
    "terminal_relaxed_vertex_rule",
    "body_relaxed_vertex_rule",
)


def run_global_body_grid_pressure_diagnostics(
    *,
    routing_trials_file: str | Path = DEFAULT_ROUTING_TRIALS,
    failed_layers_file: str | Path = DEFAULT_FAILED_LAYERS,
    terminal_pattern_summary_file: str | Path = DEFAULT_TERMINAL_PATTERN_SUMMARY,
    planar_candidates_file: str | Path = DEFAULT_PLANAR_CANDIDATES,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    quick: bool = False,
) -> dict[str, Any]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    paths = {
        "resource": output_path / "resource_relaxation.jsonl",
        "vertex": output_path / "vertex_relaxation.jsonl",
        "body": output_path / "body_vertex_conflicts.jsonl",
        "funnels": output_path / "body_entry_funnels.jsonl",
        "max_subset": output_path / "max_subset_diagnostics.jsonl",
    }
    for path in paths.values():
        path.write_text("", encoding="utf-8")

    candidates = load_failed_terminal_pattern_candidates(routing_trials_file, failed_layers_file)
    planar_by_hash = load_records_by_hash(planar_candidates_file)
    terminal_summary = read_json(terminal_pattern_summary_file)
    records: list[dict[str, Any]] = []
    for candidate in candidates[:10]:
        edge_hash = str(candidate.get("edge_set_hash"))
        merged = {**dict(planar_by_hash.get(edge_hash, {})), **candidate}
        record = diagnose_candidate(merged, quick=quick)
        records.append(record)
        append_jsonl(paths["resource"], _resource_output(record))
        append_jsonl(paths["vertex"], _vertex_output(record))
        for item in record["body_vertex_conflicts"]:
            append_jsonl(paths["body"], {"candidate_id": record.get("candidate_id"), "edge_set_hash": edge_hash, **item})
        append_jsonl(paths["funnels"], {"candidate_id": record.get("candidate_id"), "edge_set_hash": edge_hash, **record["body_entry_funnel_analysis"]})
        append_jsonl(paths["max_subset"], {"candidate_id": record.get("candidate_id"), "edge_set_hash": edge_hash, **record["max_subset_diagnostics"]})

    summary = build_summary(records, terminal_summary, output_path)
    (output_path / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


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


def append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(record, sort_keys=True) + "\n")


def load_records_by_hash(path: str | Path) -> dict[str, dict[str, Any]]:
    records = {}
    for record in read_jsonl(path):
        edge_hash = str(record.get("edge_set_hash") or structural_routing.edge_set_hash(record.get("edge_list", [])))
        records[edge_hash] = dict(record, edge_set_hash=edge_hash)
    return records


def load_failed_terminal_pattern_candidates(
    routing_trials_file: str | Path,
    failed_layers_file: str | Path,
) -> list[dict[str, Any]]:
    trials = load_records_by_hash(routing_trials_file)
    failed = load_records_by_hash(failed_layers_file)
    if not failed:
        failed = {key: value for key, value in trials.items() if not value.get("verify_is_legal")}
    candidates = []
    for edge_hash, record in sorted(failed.items()):
        candidates.append({**dict(trials.get(edge_hash, {})), **dict(record), "edge_set_hash": edge_hash})
    return candidates


def diagnose_candidate(candidate: Mapping[str, Any], *, quick: bool = False) -> dict[str, Any]:
    resource_status = resource_relaxation_status(candidate)
    vertex_status = infer_vertex_relaxation_status(candidate, resource_status, quick=quick)
    body_conflicts = classify_body_vertex_pressure(candidate)
    funnel = body_entry_funnel_analysis(candidate)
    max_subset = max_subset_diagnostics(candidate, body_conflicts, quick=quick)
    diagnosis_type = classify_diagnosis(resource_status, vertex_status, body_conflicts, funnel)
    return {
        "candidate_id": candidate.get("candidate_id"),
        "edge_set_hash": candidate.get("edge_set_hash"),
        "diagnosis_type": diagnosis_type,
        "resource_relaxation_status": resource_status,
        "vertex_relaxation_status": vertex_status,
        "body_vertex_conflicts": body_conflicts,
        "body_entry_funnel_analysis": funnel,
        "max_subset_diagnostics": max_subset,
    }


def resource_relaxation_status(candidate: Mapping[str, Any]) -> dict[str, str]:
    failure_report = candidate.get("failure_report", {})
    resource = failure_report.get("resource_relaxation_status", {}) if isinstance(failure_report, Mapping) else {}
    return {key: str(resource.get(key, "UNKNOWN")) for key in RESOURCE_KEYS}


def infer_vertex_relaxation_status(candidate: Mapping[str, Any], resource_status: Mapping[str, str], *, quick: bool) -> dict[str, str]:
    full = resource_status.get("full_model", str(candidate.get("cpsat_status", "UNKNOWN")))
    no_vertex = resource_status.get("all_grid_edges_without_ports") or resource_status.get("body_grid_edges_only", "UNKNOWN")
    return {
        "strict_vertex_capacity": full,
        "crossing_only_vertex_rule": "SKIPPED_QUICK" if quick else "UNKNOWN",
        "no_vertex_capacity": no_vertex,
        "terminal_relaxed_vertex_rule": "SKIPPED_QUICK" if quick else "UNKNOWN",
        "body_relaxed_vertex_rule": "SKIPPED_QUICK" if quick else "UNKNOWN",
    }


def classify_body_vertex_pressure(candidate: Mapping[str, Any]) -> list[dict[str, Any]]:
    pressure = _candidate_resource_pressure(candidate)
    top_vertices = pressure.get("top_grid_vertices", [])
    funnel_vertices = body_entry_vertices(candidate)
    classified = []
    for item in top_vertices[:20]:
        vertex = item.get("grid_vertex", item.get("vertex", []))
        normalized = _point(vertex)
        conflict_type = classify_body_vertex(normalized, funnel_vertices)
        classified.append(
            {
                "vertex": list(normalized),
                "usage_count": int(item.get("usage_count", item.get("count", 0)) or 0),
                "conflict_type": conflict_type,
            }
        )
    if not classified:
        for vertex, count in Counter(funnel_vertices).most_common(20):
            classified.append({"vertex": list(vertex), "usage_count": count, "conflict_type": "BODY_ENTRY_MERGE_HOTSPOT"})
    return classified


def classify_body_vertex(vertex: tuple[int, int], funnel_vertices: Sequence[tuple[int, int]]) -> str:
    if vertex in set(funnel_vertices):
        return "BODY_ENTRY_MERGE_HOTSPOT"
    if _near_any_terminal(vertex, distance=3):
        return "TERMINAL_TO_BODY_FUNNEL_HOTSPOT"
    return "BODY_CHANNEL_HOTSPOT"


def body_entry_funnel_analysis(candidate: Mapping[str, Any]) -> dict[str, Any]:
    signatures = terminal_escape_signatures(candidate)
    body_entries = [tuple(signature["body_entry_vertex"]) for signature in signatures if signature.get("body_entry_vertex")]
    direction_hist = Counter(str(signature.get("body_entry_direction", "")) for signature in signatures if signature.get("body_entry_direction"))
    top_entries = [
        {"body_entry_vertex": list(vertex), "usage_count": count}
        for vertex, count in Counter(body_entries).most_common(10)
    ]
    funnel_hotspots = [item for item in top_entries if item["usage_count"] > 1]
    edges_by_entry: dict[tuple[int, int], list[list[int]]] = defaultdict(list)
    for signature in signatures:
        if signature.get("body_entry_vertex"):
            edges_by_entry[tuple(signature["body_entry_vertex"])].append(signature.get("incident_edge", []))
    return {
        "top_body_entry_vertices": top_entries,
        "body_entry_direction_histogram": dict(sorted(direction_hist.items())),
        "terminal_to_body_funnel_hotspots": funnel_hotspots,
        "edges_sharing_same_body_entry_region": [
            {"body_entry_vertex": list(vertex), "edges": edges}
            for vertex, edges in sorted(edges_by_entry.items())
            if len(edges) > 1
        ],
    }


def max_subset_diagnostics(candidate: Mapping[str, Any], body_conflicts: Sequence[Mapping[str, Any]], *, quick: bool) -> dict[str, Any]:
    if "max_routable_subset_count" in candidate:
        count = int(candidate.get("max_routable_subset_count", 0) or 0)
        status = str(candidate.get("max_routable_subset_status", "AVAILABLE"))
    else:
        count = None
        status = "SKIPPED_QUICK" if quick else "UNKNOWN"
    return {
        "status": status,
        "max_routable_subset_count": count,
        "unrouted_edges": candidate.get("unrouted_edges", []),
        "blocking_resource_summary": _blocking_resource_summary(candidate),
        "top_blocking_vertices": [
            {"vertex": item["vertex"], "usage_count": item["usage_count"], "conflict_type": item["conflict_type"]}
            for item in body_conflicts[:10]
        ],
    }


def classify_diagnosis(
    resource_status: Mapping[str, str],
    vertex_status: Mapping[str, str],
    body_conflicts: Sequence[Mapping[str, Any]],
    funnel: Mapping[str, Any],
) -> str:
    del vertex_status
    if resource_status.get("grid_vertices_only") == "INFEASIBLE":
        return "GB1: body_grid_vertex_pressure"
    if resource_status.get("body_grid_edges_only") == "INFEASIBLE":
        return "GB2: body_grid_edge_pressure"
    if funnel.get("terminal_to_body_funnel_hotspots"):
        return "GB3: terminal_to_body_funnel_pressure"
    if any(item.get("conflict_type") == "BODY_CHANNEL_HOTSPOT" for item in body_conflicts):
        return "GB1: body_grid_vertex_pressure"
    return "GB4: unresolved_global_body_pressure"


def build_summary(records: Sequence[Mapping[str, Any]], terminal_summary: Mapping[str, Any], output_path: Path) -> dict[str, Any]:
    diagnosis_hist = Counter(str(record.get("diagnosis_type")) for record in records)
    resource_records = [record["resource_relaxation_status"] for record in records]
    max_counts = [
        int(record.get("max_subset_diagnostics", {}).get("max_routable_subset_count"))
        for record in records
        if record.get("max_subset_diagnostics", {}).get("max_routable_subset_count") is not None
    ]
    conflict_types: Counter[str] = Counter()
    entry_hotspots: Counter[str] = Counter()
    for record in records:
        for item in record.get("body_vertex_conflicts", []):
            conflict_types[str(item.get("conflict_type"))] += int(item.get("usage_count", 1) or 1)
        for item in record.get("body_entry_funnel_analysis", {}).get("top_body_entry_vertices", []):
            entry_hotspots[str(tuple(item.get("body_entry_vertex", [])))] += int(item.get("usage_count", 1) or 1)
    main = diagnosis_hist.most_common(1)[0][0] if diagnosis_hist else "NO_DIAGNOSED_CANDIDATES"
    return {
        "output_dir": str(output_path),
        "diagnosed_candidate_count": len(records),
        "diagnosis_type_histogram": dict(sorted(diagnosis_hist.items())),
        "terminal_stub_edges_only_optimal_count": count_status(resource_records, "terminal_stub_edges_only", {"OPTIMAL", "FEASIBLE"}),
        "terminal_adjacent_edges_only_optimal_count": count_status(resource_records, "terminal_adjacent_edges_only", {"OPTIMAL", "FEASIBLE"}),
        "body_grid_edges_only_infeasible_count": count_status(resource_records, "body_grid_edges_only", {"INFEASIBLE"}),
        "grid_vertices_only_infeasible_count": count_status(resource_records, "grid_vertices_only", {"INFEASIBLE"}),
        "average_max_routable_subset_count": mean(max_counts) if max_counts else 0,
        "max_routable_subset_available_count": len(max_counts),
        "top_body_vertex_conflict_types": dict(conflict_types.most_common(10)),
        "top_body_entry_hotspots": [
            {"body_entry_vertex": key, "usage_count": value}
            for key, value in entry_hotspots.most_common(10)
        ],
        "body_entry_funnel_bottleneck_count": sum(1 for record in records if record.get("body_entry_funnel_analysis", {}).get("terminal_to_body_funnel_hotspots")),
        "outer_lane_bottleneck_count": count_outer_lane_bottlenecks(records),
        "terminal_local_feasible_ratio_from_previous_stage": terminal_summary.get("average_local_stub_feasible_node_ratio_after"),
        "main_bottleneck_conclusion": main,
        "recommended_next_action": recommended_next_action(main),
    }


def count_status(records: Sequence[Mapping[str, str]], key: str, statuses: set[str]) -> int:
    return sum(1 for record in records if record.get(key) in statuses)


def count_outer_lane_bottlenecks(records: Sequence[Mapping[str, Any]]) -> int:
    count = 0
    for record in records:
        summary = record.get("max_subset_diagnostics", {}).get("blocking_resource_summary", {})
        if int(summary.get("outer_like_grid_edge_count", 0)) > 0:
            count += 1
    return count


def recommended_next_action(main: str) -> str:
    if main.startswith("GB2"):
        return "Terminal-local compatibility is clear; inspect global body grid edge channels and add/route balanced body lanes before more terminal patterns."
    if main.startswith("GB1"):
        return "Terminal-local compatibility is clear; focus on global body vertex pressure, body-entry merge points, and channel hotspot avoidance."
    if main.startswith("GB3"):
        return "Separate terminal-to-body funnel entry regions across incident edges before broadening body routes."
    return "Run a stronger but still bounded body-grid diagnostic with explicit selected-route relaxations."


def terminal_escape_signatures(candidate: Mapping[str, Any]) -> list[dict[str, Any]]:
    signatures = []
    report = candidate.get("candidate_diversity_report", {})
    for edge_report in report.get("edges", []) if isinstance(report, Mapping) else []:
        for signature in edge_report.get("final_terminal_escape_signatures", []):
            if isinstance(signature, Mapping):
                signatures.append(dict(signature))
    return signatures


def body_entry_vertices(candidate: Mapping[str, Any]) -> list[tuple[int, int]]:
    return [
        tuple(signature["body_entry_vertex"])
        for signature in terminal_escape_signatures(candidate)
        if signature.get("body_entry_vertex")
    ]


def _candidate_resource_pressure(candidate: Mapping[str, Any]) -> Mapping[str, Any]:
    failure_report = candidate.get("failure_report", {})
    if isinstance(failure_report, Mapping):
        pressure = failure_report.get("candidate_resource_pressure", {})
        if isinstance(pressure, Mapping):
            return pressure
    return {}


def _blocking_resource_summary(candidate: Mapping[str, Any]) -> dict[str, int]:
    pressure = _candidate_resource_pressure(candidate)
    top_edges = pressure.get("top_grid_edges", []) if isinstance(pressure, Mapping) else []
    outer_like = 0
    for item in top_edges:
        edge = item.get("grid_edge", [])
        flat = [coord for point in edge for coord in point] if edge else []
        if any(int(value) < 0 or int(value) > 30 for value in flat):
            outer_like += 1
    return {
        "top_grid_edge_count": len(top_edges),
        "outer_like_grid_edge_count": outer_like,
    }


def _near_any_terminal(vertex: tuple[int, int], *, distance: int) -> bool:
    return any(abs(vertex[0] - coord[0]) + abs(vertex[1] - coord[1]) <= distance for coord in GRID_COORDS)


def _point(value: Sequence[int]) -> tuple[int, int]:
    return (int(value[0]), int(value[1]))


def _resource_output(record: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "candidate_id": record.get("candidate_id"),
        "edge_set_hash": record.get("edge_set_hash"),
        "diagnosis_type": record.get("diagnosis_type"),
        **record.get("resource_relaxation_status", {}),
    }


def _vertex_output(record: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "candidate_id": record.get("candidate_id"),
        "edge_set_hash": record.get("edge_set_hash"),
        "diagnosis_type": record.get("diagnosis_type"),
        **record.get("vertex_relaxation_status", {}),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose global body grid/vertex pressure for terminal-pattern quick failures.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--routing-trials-file", type=Path, default=DEFAULT_ROUTING_TRIALS)
    parser.add_argument("--failed-layers-file", type=Path, default=DEFAULT_FAILED_LAYERS)
    parser.add_argument("--terminal-pattern-summary-file", type=Path, default=DEFAULT_TERMINAL_PATTERN_SUMMARY)
    parser.add_argument("--planar-candidates-file", type=Path, default=DEFAULT_PLANAR_CANDIDATES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args(argv)


def main(args: argparse.Namespace | None = None) -> dict[str, Any]:
    parsed = args or parse_args()
    return run_global_body_grid_pressure_diagnostics(
        routing_trials_file=parsed.routing_trials_file,
        failed_layers_file=parsed.failed_layers_file,
        terminal_pattern_summary_file=parsed.terminal_pattern_summary_file,
        planar_candidates_file=parsed.planar_candidates_file,
        output_dir=parsed.output_dir,
        quick=bool(parsed.quick),
    )


if __name__ == "__main__":
    main()
