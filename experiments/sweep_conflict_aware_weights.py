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

DEFAULT_PLANAR_CANDIDATES = ROOT / "outputs" / "legal_layer_pool" / "structural_coverage" / "planar_structural_candidates.jsonl"
DEFAULT_BASELINE_TRIALS = ROOT / "outputs" / "legal_layer_pool" / "structural_routing_conflict_aware" / "routing_trials.jsonl"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "legal_layer_pool" / "conflict_weight_sweep"


SWEEP_CONFIGS: list[dict[str, Any]] = [
    {
        "name": "baseline_current",
        "conflict_aware_pruning": False,
        "max_routes_per_edge": None,
        "body_pressure_weight": None,
        "pairwise_conflict_weight": None,
        "funnel_hotspot_weight": None,
        "min_low_conflict_candidates_per_edge": None,
        "max_conflict_aware_candidates_per_edge": None,
    },
    {
        "name": "conflict_aware_current",
        "conflict_aware_pruning": True,
        "max_routes_per_edge": None,
        "body_pressure_weight": 1,
        "pairwise_conflict_weight": 2,
        "funnel_hotspot_weight": 3,
        "min_low_conflict_candidates_per_edge": 4,
        "max_conflict_aware_candidates_per_edge": 12,
    },
    {
        "name": "aggressive_funnel_avoidance",
        "conflict_aware_pruning": True,
        "max_routes_per_edge": 50,
        "body_pressure_weight": 5,
        "pairwise_conflict_weight": 5,
        "funnel_hotspot_weight": 50,
        "min_low_conflict_candidates_per_edge": 20,
        "max_conflict_aware_candidates_per_edge": 200,
    },
    {
        "name": "aggressive_pairwise_avoidance",
        "conflict_aware_pruning": True,
        "max_routes_per_edge": 50,
        "body_pressure_weight": 5,
        "pairwise_conflict_weight": 50,
        "funnel_hotspot_weight": 10,
        "min_low_conflict_candidates_per_edge": 20,
        "max_conflict_aware_candidates_per_edge": 200,
    },
    {
        "name": "aggressive_body_pressure_avoidance",
        "conflict_aware_pruning": True,
        "max_routes_per_edge": 50,
        "body_pressure_weight": 50,
        "pairwise_conflict_weight": 10,
        "funnel_hotspot_weight": 10,
        "min_low_conflict_candidates_per_edge": 20,
        "max_conflict_aware_candidates_per_edge": 200,
    },
    {
        "name": "balanced_aggressive_conflict_aware",
        "conflict_aware_pruning": True,
        "max_routes_per_edge": 50,
        "body_pressure_weight": 20,
        "pairwise_conflict_weight": 20,
        "funnel_hotspot_weight": 20,
        "min_low_conflict_candidates_per_edge": 50,
        "max_conflict_aware_candidates_per_edge": 300,
    },
]

BEST_CONFIG_NAMES = {"baseline_current", "balanced_aggressive_conflict_aware"}


def run_weight_sweep(
    *,
    planar_candidates_file: str | Path = DEFAULT_PLANAR_CANDIDATES,
    baseline_trials_file: str | Path = DEFAULT_BASELINE_TRIALS,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    sample_size: int = 5,
    seed: int = 0,
    quick: bool = False,
    medium: bool = False,
    best_config_only: bool = False,
    time_limit_per_layer: float | None = None,
    max_routes_per_edge: int | None = None,
) -> dict[str, Any]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    trials_path = output_path / "config_trials.jsonl"
    pressure_path = output_path / "final_pool_pressure.jsonl"
    relaxation_path = output_path / "relaxation_results.jsonl"
    for path in [trials_path, pressure_path, relaxation_path, output_path / "summary.json"]:
        path.write_text("", encoding="utf-8")

    if medium and sample_size == 5:
        sample_size = 20
    candidate_rows = select_fixed_candidates(
        planar_candidates_file=Path(planar_candidates_file),
        baseline_trials_file=Path(baseline_trials_file),
        sample_size=sample_size,
        seed=seed,
        mixed_buckets=medium,
    )
    fixed_candidates_path = output_path / "selected_candidates.jsonl"
    fixed_candidates_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in candidate_rows), encoding="utf-8")
    selected_candidate_ids = [int(row.get("candidate_id", index)) for index, row in enumerate(candidate_rows)]

    config_summaries: dict[str, dict[str, Any]] = {}
    config_trials: list[dict[str, Any]] = []
    selected_configs = sweep_configs_for_mode(medium=medium, best_config_only=best_config_only)
    for config in selected_configs:
        config_name = str(config["name"])
        config_dir = output_path / config_name
        effective_max_routes = (
            max_routes_per_edge
            if max_routes_per_edge is not None
            else (200 if medium else config.get("max_routes_per_edge"))
        )
        summary = structural.run_targeted_structural_routing(
            planar_candidates_file=fixed_candidates_path,
            legal_layer_files=structural.DEFAULT_LEGAL_LAYER_FILES,
            output_dir=config_dir,
            sample_size=len(candidate_rows),
            config_name="quick",
            seed=seed,
            resume=False,
            time_limit_per_layer=time_limit_per_layer if time_limit_per_layer is not None else (30 if medium else None),
            max_routes_per_edge=effective_max_routes,
            grid_margin=None,
            pin_access_upgrade=True,
            terminal_stub_pattern_upgrade=True,
            body_entry_dispersion=True,
            body_channel_dispersion=True,
            conflict_aware_pruning=bool(config.get("conflict_aware_pruning")),
            body_pressure_weight=config.get("body_pressure_weight"),
            pairwise_conflict_weight=config.get("pairwise_conflict_weight"),
            funnel_hotspot_weight=config.get("funnel_hotspot_weight"),
            min_low_conflict_candidates_per_edge=config.get("min_low_conflict_candidates_per_edge"),
            max_conflict_aware_candidates_per_edge=config.get("max_conflict_aware_candidates_per_edge"),
        )
        config_summaries[config_name] = summary
        for trial in read_jsonl(config_dir / "routing_trials.jsonl"):
            trial_record = {**trial, "sweep_config": config_name}
            config_trials.append(trial_record)
            append_jsonl(trials_path, trial_record)
            append_jsonl(pressure_path, final_pool_pressure_record(trial_record))
            append_jsonl(relaxation_path, relaxation_record(trial_record))

    timeout_count = count_timeouts(config_trials)
    summary = build_sweep_summary(
        selected_candidate_ids=selected_candidate_ids,
        config_summaries=config_summaries,
        config_trials=config_trials,
        timeout_count=timeout_count,
        medium=medium,
    )
    summary.update(
        {
            "selected_candidate_ids": selected_candidate_ids,
            "candidate_selection_bucket": {
                str(int(row.get("candidate_id", index))): list(row.get("selection_buckets", []))
                for index, row in enumerate(candidate_rows)
            },
            "selected_candidate_feature_summary": selected_candidate_feature_summary(candidate_rows),
            "comparable_candidate_count": len(candidate_rows),
            "uncomparable_candidate_count": 0,
            "timeout_candidate_count": timeout_count,
            "mode": "medium" if medium else "quick",
        }
    )
    write_aggregated_layers(output_path, config_trials)
    (output_path / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def select_fixed_candidates(
    *,
    planar_candidates_file: Path,
    baseline_trials_file: Path,
    sample_size: int,
    seed: int,
    mixed_buckets: bool = False,
) -> list[dict[str, Any]]:
    all_candidates = read_jsonl(planar_candidates_file)
    if mixed_buckets:
        legal_records = structural.load_legal_pool(structural.DEFAULT_LEGAL_LAYER_FILES)
        legal_counts = structural.edge_counts(legal_records)
        filtered = structural.filter_candidates(
            all_candidates,
            legal_edge_hashes={structural.edge_set_hash(record.get("edge_list", [])) for record in legal_records},
            failed_edge_hashes=set(),
        )
        return structural.select_candidates_for_routing(filtered, legal_counts, sample_size=sample_size, seed=seed)
    by_hash = {str(row.get("edge_set_hash") or structural.edge_set_hash(row.get("edge_list", []))): row for row in all_candidates}
    selected: list[dict[str, Any]] = []
    for trial in read_jsonl(baseline_trials_file):
        edge_hash = str(trial.get("edge_set_hash") or structural.edge_set_hash(trial.get("edge_list", [])))
        if edge_hash in by_hash and edge_hash not in {str(row.get("edge_set_hash")) for row in selected}:
            selected.append(by_hash[edge_hash])
        if len(selected) >= sample_size:
            break
    if len(selected) < sample_size:
        existing = {str(row.get("edge_set_hash") or structural.edge_set_hash(row.get("edge_list", []))) for row in selected}
        fallback = [
            row for row in all_candidates
            if str(row.get("edge_set_hash") or structural.edge_set_hash(row.get("edge_list", []))) not in existing
        ]
        selected.extend(fallback[: max(0, sample_size - len(selected))])
    return selected[:sample_size]


def sweep_configs_for_mode(*, medium: bool, best_config_only: bool) -> list[dict[str, Any]]:
    if medium or best_config_only:
        return [config for config in SWEEP_CONFIGS if str(config["name"]) in BEST_CONFIG_NAMES]
    return list(SWEEP_CONFIGS)


def selected_candidate_feature_summary(candidates: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    summary = []
    for index, candidate in enumerate(candidates):
        feature = candidate.get("feature_summary", {}) if isinstance(candidate.get("feature_summary"), Mapping) else {}
        metrics = candidate.get("priority_metrics", {}) if isinstance(candidate.get("priority_metrics"), Mapping) else {}
        summary.append(
            {
                "candidate_id": int(candidate.get("candidate_id", index)),
                "edge_set_hash": str(candidate.get("edge_set_hash") or structural.edge_set_hash(candidate.get("edge_list", []))),
                "selection_buckets": list(candidate.get("selection_buckets", [])),
                "newly_covered_edge_count": int(metrics.get("newly_covered_edge_count", candidate.get("newly_covered_edge_count", 0)) or 0),
                "uncovered_edges_hit_count": int(metrics.get("uncovered_edges_hit_count", candidate.get("uncovered_edges_hit_count", 0)) or 0),
                "estimated_vertex_pressure": int(metrics.get("estimated_vertex_pressure", candidate.get("estimated_vertex_pressure", feature.get("estimated_vertex_pressure", 0))) or 0),
                "total_manhattan_length": int(metrics.get("total_manhattan_length", candidate.get("total_manhattan_length", feature.get("total_manhattan_length", 0))) or 0),
                "profile_assignment_id": candidate.get("profile_assignment_id"),
                "group_partition_id": candidate.get("group_partition_id"),
            }
        )
    return summary


def build_sweep_summary(
    *,
    selected_candidate_ids: Sequence[int],
    config_summaries: Mapping[str, Mapping[str, Any]],
    config_trials: Sequence[Mapping[str, Any]],
    timeout_count: int,
    medium: bool = False,
) -> dict[str, Any]:
    legal_by_config = {
        name: int(summary.get("legal_layer_count", summary.get("legal_layer_count_after", 0)) or 0)
        for name, summary in config_summaries.items()
    }
    pairwise_by_config = {
        name: float(summary.get("average_pairwise_conflict_after", 0.0) or 0.0)
        for name, summary in config_summaries.items()
    }
    funnel_by_config = {
        name: float(summary.get("average_funnel_hotspot_after", 0.0) or 0.0)
        for name, summary in config_summaries.items()
    }
    body_by_config = {
        name: float(summary.get("average_body_pressure_score_after", 0.0) or 0.0)
        for name, summary in config_summaries.items()
    }
    max_subset_by_config = {
        name: float(summary.get("average_max_routable_subset_count", 0.0) or 0.0)
        for name, summary in config_summaries.items()
    }
    grid_vertices_by_config = {
        name: int(summary.get("grid_vertices_only_infeasible_count", 0) or 0)
        for name, summary in config_summaries.items()
    }
    body_edges_by_config = {
        name: int(summary.get("body_grid_edges_only_infeasible_count", 0) or 0)
        for name, summary in config_summaries.items()
    }
    failure_type_by_config = {
        name: dict(summary.get("failure_type_histogram", {}) or {})
        for name, summary in config_summaries.items()
    }
    unique_before = min(
        [int(summary.get("unique_legal_edge_count_before", 0) or 0) for summary in config_summaries.values()],
        default=0,
    )
    unique_after = max(
        [int(summary.get("unique_legal_edge_count_after", 0) or 0) for summary in config_summaries.values()],
        default=0,
    )
    new_legal_layer_count = sum(1 for trial in config_trials if bool(trial.get("verify_is_legal")))
    reductions = pressure_reduction_by_config(
        [
            {"sweep_config": name, "average_pairwise_conflict_after": value}
            for name, value in pairwise_by_config.items()
        ],
        baseline_config="baseline_current",
    )
    best_pressure = max(reductions, key=lambda name: reductions[name]) if reductions else ""
    best_subset = max(max_subset_by_config, key=lambda name: max_subset_by_config[name]) if max_subset_by_config else ""
    summary = {
        "tested_candidate_count": len(selected_candidate_ids),
        "compared_config_count": len(config_summaries),
        "legal_layer_count_by_config": legal_by_config,
        "average_pairwise_conflict_by_config": pairwise_by_config,
        "average_funnel_hotspot_by_config": funnel_by_config,
        "average_body_pressure_by_config": body_by_config,
        "grid_vertices_only_infeasible_count_by_config": grid_vertices_by_config,
        "body_grid_edges_only_infeasible_count_by_config": body_edges_by_config,
        "average_max_subset_by_config": max_subset_by_config,
        "failure_type_histogram_by_config": failure_type_by_config,
        "new_legal_layer_count": new_legal_layer_count,
        "unique_legal_edge_count_before": unique_before,
        "unique_legal_edge_count_after": unique_after,
        "newly_covered_edge_count_total": max(0, unique_after - unique_before),
        "candidates_improved_count": improved_candidate_count(config_trials, baseline_config="baseline_current", comparison_config="balanced_aggressive_conflict_aware"),
        "candidates_unchanged_count": unchanged_candidate_count(config_trials, baseline_config="baseline_current", comparison_config="balanced_aggressive_conflict_aware"),
        "candidates_worsened_count": worsened_candidate_count(config_trials, baseline_config="baseline_current", comparison_config="balanced_aggressive_conflict_aware"),
        "best_config_by_pressure_reduction": best_pressure,
        "best_config_by_max_subset": best_subset,
        "pressure_reduction_by_config": reductions,
    }
    conclusion = classify_medium_sweep(summary) if medium else classify_sweep(summary, timeout_count=timeout_count)
    summary["conclusion"] = conclusion
    summary["recommended_next_action"] = recommend_next_action(conclusion)
    return summary


def _trials_by_config_and_hash(records: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Mapping[str, Any]]]:
    grouped: dict[str, dict[str, Mapping[str, Any]]] = {}
    for record in records:
        config = str(record.get("sweep_config", ""))
        edge_hash = str(record.get("edge_set_hash") or structural.edge_set_hash(record.get("edge_list", [])))
        grouped.setdefault(config, {})[edge_hash] = record
    return grouped


def improved_candidate_count(records: Sequence[Mapping[str, Any]], *, baseline_config: str, comparison_config: str) -> int:
    grouped = _trials_by_config_and_hash(records)
    baseline = grouped.get(baseline_config, {})
    comparison = grouped.get(comparison_config, {})
    count = 0
    for edge_hash, before in baseline.items():
        after = comparison.get(edge_hash)
        if after and int(after.get("max_routable_subset_count", 0) or 0) > int(before.get("max_routable_subset_count", 0) or 0):
            count += 1
    return count


def worsened_candidate_count(records: Sequence[Mapping[str, Any]], *, baseline_config: str, comparison_config: str) -> int:
    grouped = _trials_by_config_and_hash(records)
    baseline = grouped.get(baseline_config, {})
    comparison = grouped.get(comparison_config, {})
    count = 0
    for edge_hash, before in baseline.items():
        after = comparison.get(edge_hash)
        if after and int(after.get("max_routable_subset_count", 0) or 0) < int(before.get("max_routable_subset_count", 0) or 0):
            count += 1
    return count


def unchanged_candidate_count(records: Sequence[Mapping[str, Any]], *, baseline_config: str, comparison_config: str) -> int:
    grouped = _trials_by_config_and_hash(records)
    baseline = grouped.get(baseline_config, {})
    comparison = grouped.get(comparison_config, {})
    count = 0
    for edge_hash, before in baseline.items():
        after = comparison.get(edge_hash)
        if after and int(after.get("max_routable_subset_count", 0) or 0) == int(before.get("max_routable_subset_count", 0) or 0):
            count += 1
    return count


def pressure_reduction_by_config(records: Sequence[Mapping[str, Any]], *, baseline_config: str) -> dict[str, float]:
    values = {str(record["sweep_config"]): float(record.get("average_pairwise_conflict_after", 0.0) or 0.0) for record in records}
    baseline = values.get(baseline_config, 0.0)
    if baseline <= 0:
        return {name: 0.0 for name in values}
    return {name: max(0.0, (baseline - value) / baseline) for name, value in values.items()}


def classify_sweep(summary: Mapping[str, Any], *, timeout_count: int) -> str:
    tested = int(summary.get("tested_candidate_count", 0) or 0)
    configs = int(summary.get("compared_config_count", 0) or 0)
    if tested and configs and timeout_count > (tested * configs) // 2:
        return "CAW5: insufficient_valid_trials_due_to_timeout"
    legal_by_config = summary.get("legal_layer_count_by_config", {})
    if any(int(value or 0) > 0 for value in legal_by_config.values()):
        return "CAW2: conflict_weights_find_legal_layer"
    reductions = summary.get("pressure_reduction_by_config", {})
    best_reduction = max([float(value) for value in reductions.values()], default=0.0)
    max_subset = summary.get("average_max_subset_by_config", {})
    baseline_subset = float(max_subset.get("baseline_current", 0.0) or 0.0) if isinstance(max_subset, Mapping) else 0.0
    best_subset = max([float(value or 0.0) for value in max_subset.values()], default=0.0) if isinstance(max_subset, Mapping) else 0.0
    if best_reduction >= 0.25 or best_subset > baseline_subset:
        return "CAW1: conflict_weights_help"
    if best_reduction >= 0.05:
        return "CAW3: conflict_weights_reduce_pressure_but_not_enough"
    return "CAW4: conflict_aware_pruning_not_main_bottleneck"


def classify_medium_sweep(summary: Mapping[str, Any]) -> str:
    legal_by_config = summary.get("legal_layer_count_by_config", {})
    best_legal = max([int(value or 0) for value in legal_by_config.values()], default=0) if isinstance(legal_by_config, Mapping) else 0
    if best_legal > 0:
        return "CAW_MEDIUM_LEGAL_LAYER_FOUND"
    if int(summary.get("unique_legal_edge_count_after", 0) or 0) > int(summary.get("unique_legal_edge_count_before", 0) or 0):
        return "CAW_MEDIUM_COVERAGE_IMPROVED"
    reductions = summary.get("pressure_reduction_by_config", {})
    best_reduction = max([float(value) for value in reductions.values()], default=0.0) if isinstance(reductions, Mapping) else 0.0
    max_subset = summary.get("average_max_subset_by_config", {})
    baseline_subset = float(max_subset.get("baseline_current", 0.0) or 0.0) if isinstance(max_subset, Mapping) else 0.0
    best_subset = max([float(value or 0.0) for value in max_subset.values()], default=0.0) if isinstance(max_subset, Mapping) else 0.0
    if best_reduction > 0.05 and best_subset <= baseline_subset:
        return "CAW_MEDIUM_PRESSURE_REDUCED_BUT_STILL_INFEASIBLE"
    return "CAW_MEDIUM_NO_USEFUL_IMPROVEMENT"


def recommend_next_action(conclusion: str) -> str:
    if conclusion == "CAW_MEDIUM_LEGAL_LAYER_FOUND":
        return "Scale conflict-aware routing to 1h pilot."
    if conclusion == "CAW_MEDIUM_COVERAGE_IMPROVED":
        return "Run bounded 1h conflict-aware legal layer pool expansion."
    if conclusion in {"CAW_MEDIUM_PRESSURE_REDUCED_BUT_STILL_INFEASIBLE", "CAW_MEDIUM_NO_USEFUL_IMPROVEMENT"}:
        return "Proceed to coordinated body-channel lane assignment."
    if conclusion.startswith("CAW1"):
        return "Run one bounded medium sweep on the best weight profile."
    if conclusion.startswith("CAW2"):
        return "Promote the legal layers to the pool and verify exact-cover coverage impact."
    if conclusion.startswith("CAW5"):
        return "Reduce candidate budget or add per-candidate timeout before drawing conclusions."
    return "Proceed to coordinated body-channel lane assignment."


def write_aggregated_layers(output_path: Path, config_trials: Sequence[Mapping[str, Any]]) -> None:
    legal_path = output_path / "legal_layers.jsonl"
    failed_path = output_path / "failed_layers.jsonl"
    legal_path.write_text("", encoding="utf-8")
    failed_path.write_text("", encoding="utf-8")
    for record in config_trials:
        if record.get("routing_timeout") or record.get("cpsat_status") == "ROUTING_TIMEOUT":
            continue
        if record.get("verify_is_legal"):
            append_jsonl(legal_path, record)
        else:
            append_jsonl(failed_path, record)


def final_pool_pressure_record(record: Mapping[str, Any]) -> dict[str, Any]:
    report = record.get("candidate_diversity_report", {}) if isinstance(record.get("candidate_diversity_report"), Mapping) else {}
    return {
        "sweep_config": record.get("sweep_config"),
        "candidate_id": record.get("candidate_id"),
        "edge_set_hash": record.get("edge_set_hash"),
        "average_body_pressure_score": report.get("average_final_body_pressure_score", 0.0),
        "average_pairwise_conflict": report.get("average_final_pairwise_conflict", 0.0),
        "average_funnel_hotspot": report.get("average_final_funnel_pressure", 0.0),
        "top_body_hotspot_vertices_in_final_pool": report.get("top_body_hotspot_vertices_in_final_pool", []),
    }


def relaxation_record(record: Mapping[str, Any]) -> dict[str, Any]:
    resource = record.get("failure_report", {}).get("resource_relaxation_status", {}) if isinstance(record.get("failure_report"), Mapping) else {}
    return {
        "sweep_config": record.get("sweep_config"),
        "candidate_id": record.get("candidate_id"),
        "edge_set_hash": record.get("edge_set_hash"),
        "cpsat_status": record.get("cpsat_status"),
        "routing_timeout": bool(record.get("routing_timeout")),
        "grid_vertices_only": resource.get("grid_vertices_only", "UNKNOWN"),
        "body_grid_edges_only": resource.get("body_grid_edges_only", "UNKNOWN"),
        "max_routable_subset_count": int(record.get("max_routable_subset_count", 0) or 0),
        "failure_type": record.get("failure_type"),
    }


def count_status(records: Sequence[Mapping[str, Any]], key: str, status: str) -> int:
    count = 0
    for record in records:
        if record.get("routing_timeout") or record.get("cpsat_status") == "ROUTING_TIMEOUT":
            continue
        resource = record.get("failure_report", {}).get("resource_relaxation_status", {}) if isinstance(record.get("failure_report"), Mapping) else {}
        if str(resource.get(key)) == status:
            count += 1
    return count


def count_timeouts(records: Sequence[Mapping[str, Any]]) -> int:
    return sum(1 for record in records if record.get("routing_timeout") or record.get("cpsat_status") == "ROUTING_TIMEOUT")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        return []
    return [json.loads(line) for line in file_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(record, sort_keys=True) + "\n")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bounded conflict-aware pruning weight sweep.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--medium", action="store_true")
    parser.add_argument("--best-config-only", action="store_true")
    parser.add_argument("--sample-size", type=int, default=5)
    parser.add_argument("--time-limit-per-layer", type=float, default=None)
    parser.add_argument("--max-routes-per-edge", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--planar-candidates-file", type=Path, default=DEFAULT_PLANAR_CANDIDATES)
    parser.add_argument("--baseline-trials-file", type=Path, default=DEFAULT_BASELINE_TRIALS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_weight_sweep(
        planar_candidates_file=args.planar_candidates_file,
        baseline_trials_file=args.baseline_trials_file,
        output_dir=args.output_dir,
        sample_size=args.sample_size,
        seed=args.seed,
        quick=args.quick,
        medium=args.medium,
        best_config_only=args.best_config_only,
        time_limit_per_layer=args.time_limit_per_layer,
        max_routes_per_edge=args.max_routes_per_edge,
    )


if __name__ == "__main__":
    main()
