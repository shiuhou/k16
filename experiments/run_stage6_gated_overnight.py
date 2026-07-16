from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.calibrate_known_good_layers import run_known_good_calibration  # noqa: E402
from experiments.generate_template_legal_layers import (  # noqa: E402
    _build_candidate,
    _degree_preserving_inter_edge_swap_candidates,
    _degree_preserving_two_inter_edge_swap_candidates,
    _edge_length,
    _edge_coverage,
    _evaluate_candidate,
    _feature_distance,
    _fast_structural_check,
    _save_legal_layer,
    _same_group_pair_endpoint_disjoint_swap_candidates,
    _structural_count_summary,
    build_solver_config,
    generate_compact_group_partition_candidates,
    generate_template_candidates,
    read_known_good_layers,
)
from k16_router.problem import K16_EDGE_LIST  # noqa: E402

Edge = tuple[int, int]


def run_gated_overnight(
    *,
    output_dir: str | Path,
    time_budget_hours: float,
    seed: int = 0,
    resume: bool = False,
) -> dict[str, Any]:
    output_path = Path(output_dir)
    if not resume:
        _clear_gated_run_outputs(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    summary_path = output_path / "summary.json"
    started_at = time.time()
    deadline = started_at + max(0.0, float(time_budget_hours)) * 3600.0
    state = _load_summary(summary_path) if resume and summary_path.exists() else _initial_summary(output_path, seed, time_budget_hours)
    _write_summary(summary_path, state)

    gate0_summary = _gate0_known_good(output_path, state, deadline, resume=resume)
    if not _gate0_passed(gate0_summary):
        state["pipeline_status"] = "pipeline_failed"
        state["stop_reason"] = "known_good_calibration_failed"
        _write_summary(summary_path, state)
        return state

    gate1_summary = _gate1_template_quick(output_path, state, seed, deadline, resume=resume)
    if _time_exhausted(deadline):
        state["pipeline_status"] = "time_budget_exhausted"
        _write_summary(summary_path, state)
        return state

    gate2_summary = _gate2_mutation_sensitivity(output_path, state, seed, deadline, resume=resume)
    legal_signal = _gate_summary_has_new_legal_coverage(gate1_summary) or _gate2_has_legal_mutation(gate2_summary)
    if not legal_signal and not gate2_summary.get("found_full_solution"):
        state["pipeline_status"] = "stopped_no_legal_mutation_family"
        state["stop_reason"] = "no legal layers from template quick or mutation sensitivity"

    state["elapsed_seconds"] = time.time() - started_at
    if state.get("pipeline_status") == "running":
        state["pipeline_status"] = "complete"
    _write_summary(summary_path, state)
    return state


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 6 gated overnight workflow.")
    parser.add_argument("--time-budget-hours", type=float, default=12.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "overnight" / "gated")
    return parser.parse_args(argv)


def main(args: argparse.Namespace | None = None) -> dict[str, Any]:
    parsed = args or parse_args()
    summary = run_gated_overnight(
        output_dir=parsed.output_dir,
        time_budget_hours=parsed.time_budget_hours,
        seed=parsed.seed,
        resume=parsed.resume,
    )
    print(json.dumps(summary, indent=2))
    return summary


def _gate0_known_good(output_path: Path, state: dict[str, Any], deadline: float, *, resume: bool) -> dict[str, Any]:
    gate_dir = output_path / "gate0_known_good"
    summary_path = gate_dir / "known_good_summary.json"
    if resume and summary_path.exists():
        summary = json.loads(summary_path.read_text())
    else:
        _ensure_time(deadline, "Gate 0 known-good calibration")
        summary = run_known_good_calibration(output_dir=gate_dir)
    state["gates"]["gate0_known_good"] = _compact_gate_summary(summary)
    _write_summary(output_path / "summary.json", state)
    return summary


def _gate1_template_quick(output_path: Path, state: dict[str, Any], seed: int, deadline: float, *, resume: bool) -> dict[str, Any]:
    gate_dir = output_path / "gate1_template_quick"
    summary_path = gate_dir / "layer_pool_summary.json"
    if resume and summary_path.exists():
        summary = json.loads(summary_path.read_text())
    else:
        _ensure_time(deadline, "Gate 1 template quick")
        from experiments.generate_template_legal_layers import run_template_legal_layer_generation

        summary = run_template_legal_layer_generation(
            known_good_file=output_path / "gate0_known_good" / "known_good_layers.jsonl",
            output_dir=gate_dir,
            seed=seed,
            max_candidates=200,
            max_routed_layers=100,
            time_limit_per_layer=15,
            config_name="medium",
            resume=False,
        )
    state["gates"]["gate1_template_quick"] = _compact_gate_summary(summary)
    _write_summary(output_path / "summary.json", state)
    return summary


def _gate2_mutation_sensitivity(output_path: Path, state: dict[str, Any], seed: int, deadline: float, *, resume: bool) -> dict[str, Any]:
    summary_path = output_path / "mutation_sensitivity_summary.json"
    trials_path = output_path / "mutation_sensitivity_trials.jsonl"
    if resume and summary_path.exists():
        summary = json.loads(summary_path.read_text())
        state["gates"]["gate2_mutation_sensitivity"] = summary
        _write_summary(output_path / "summary.json", state)
        return summary

    known_good_layers = read_known_good_layers(output_path / "gate0_known_good" / "known_good_layers.jsonl")
    baseline_edges = _known_good_covered_edges(known_good_layers)
    baseline_uncovered_edges = _all_edge_keys() - baseline_edges
    config = build_solver_config("medium", time_limit_per_layer=15)
    records_by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    tested_keys_by_type: dict[str, set[tuple[Edge, ...]]] = defaultdict(set)
    legal_pool_records = _read_gate1_legal_records(output_path / "gate1_template_quick" / "layer_pool_trials.jsonl")
    legal_edge_counts = _edge_counts_for_records(legal_pool_records)
    known_good_unique_edge_count = len(baseline_edges)
    seen_edge_sets = {_edge_set_hash(record.get("edge_list", [])) for record in legal_pool_records}
    legal_layers_path = output_path / "legal_layers.jsonl"
    failed_layers_path = output_path / "failed_layers.jsonl"
    candidate_trials_path = output_path / "candidate_trials.jsonl"
    exact_cover_attempts_path = output_path / "exact_cover_attempts.jsonl"
    legal_layers_path.write_text("".join(json.dumps(record, sort_keys=True) + "\n" for record in legal_pool_records), encoding="utf-8")
    failed_layers_path.write_text("", encoding="utf-8")
    candidate_trials_path.write_text("", encoding="utf-8")
    exact_cover_attempts_path.write_text("", encoding="utf-8")
    legal_without_new_coverage = 0
    compact_triggered = False
    exact_cover_attempt_count = 0
    found_full_solution = False
    last_summary_update = 0.0
    with (
        trials_path.open("w", encoding="utf-8") as trials_file,
        candidate_trials_path.open("a", encoding="utf-8") as candidate_trials_file,
        legal_layers_path.open("a", encoding="utf-8") as legal_layers_file,
        failed_layers_path.open("a", encoding="utf-8") as failed_layers_file,
        exact_cover_attempts_path.open("a", encoding="utf-8") as exact_cover_attempts_file,
    ):
        round_index = 0
        while not _time_exhausted(deadline):
            mutation_groups = _mutation_candidate_groups(
                known_good_layers,
                seed=seed + round_index * 7919,
                max_per_type=100,
                uncovered_edges=baseline_uncovered_edges,
                include_compact_diversity=compact_triggered,
            )
            evaluated_this_round = 0
            new_coverage_this_round = 0
            for mutation_type, candidates in mutation_groups.items():
                ranked_candidates = _rank_candidates_by_coverage(candidates, legal_edge_counts, seen_edge_sets)
                for candidate in ranked_candidates[:100]:
                    if _time_exhausted(deadline):
                        break
                    candidate_key = tuple(_normalize_edge(edge) for edge in candidate["edge_list"])
                    edge_set_hash = _edge_set_hash(candidate["edge_list"])
                    duplicate_edge_set = edge_set_hash in seen_edge_sets
                    coverage_metrics = _candidate_coverage_metrics(candidate["edge_list"], legal_edge_counts)
                    base_trial = {
                        "candidate_id": candidate.get("candidate_id"),
                        "candidate_source_type": candidate.get("candidate_source_type", "template_mutation"),
                        "mutation_type": mutation_type,
                        "group_partition_id": candidate.get("group_partition_id"),
                        "inter_edge_matching_id": candidate.get("inter_edge_matching_id"),
                        "edge_list": candidate.get("edge_list", []),
                        "feature_summary": candidate.get("feature_summary", {}),
                        "candidate_edge_set_hash": edge_set_hash,
                        "duplicate_layer": duplicate_edge_set,
                        "duplicate_edge_set": duplicate_edge_set,
                        **coverage_metrics,
                    }
                    if candidate_key in tested_keys_by_type[mutation_type]:
                        skipped = {
                            **base_trial,
                            "structure_check_status": "SKIPPED_DUPLICATE_CANDIDATE",
                            "planarity_status": "SKIPPED_DUPLICATE_CANDIDATE",
                            "cpsat_status": "SKIPPED_DUPLICATE_CANDIDATE",
                            "verify_is_legal": False,
                            "failure_type": "SKIPPED_DUPLICATE_CANDIDATE",
                            "solve_time": 0.0,
                        }
                        candidate_trials_file.write(json.dumps(skipped, sort_keys=True) + "\n")
                        candidate_trials_file.flush()
                        continue
                    tested_keys_by_type[mutation_type].add(candidate_key)
                    if duplicate_edge_set:
                        record = {
                            **base_trial,
                            "layer_id": candidate.get("candidate_id"),
                            "source_transform": candidate.get("source_transform"),
                            "radius": candidate.get("radius", 0),
                            "mutation_steps": candidate.get("mutation_steps", []),
                            "groups": candidate.get("groups", []),
                            "inter_edges": candidate.get("inter_edges", []),
                            "structure": candidate.get("structure", {}),
                            "structural_checks": _fast_structural_check(candidate),
                            "structure_check_status": "SKIPPED_DUPLICATE_EDGE_SET",
                            "planarity_status": "SKIPPED_DUPLICATE_EDGE_SET",
                            "cpsat_status": "SKIPPED_DUPLICATE_EDGE_SET",
                            "verify_is_legal": False,
                            "failure_type": "SKIPPED_DUPLICATE_EDGE_SET",
                            "solve_time": 0.0,
                            "selected_route_count": 0,
                        }
                    else:
                        record, _result = _evaluate_candidate(candidate, config)
                        record.update(base_trial)
                        record["structure_check_status"] = "VALID" if record.get("structural_checks", {}).get("valid") else "STRUCTURAL_REJECT"
                        record["planarity_status"] = record.get("planarity", {}).get("is_planar")
                    record["mutation_type"] = mutation_type
                    record["mutation_round"] = round_index
                    record["feature_delta_from_known_good"] = _feature_delta(record.get("feature_summary", {}))
                    records_by_type[mutation_type].append(record)
                    evaluated_this_round += 1
                    trials_file.write(json.dumps(record, sort_keys=True) + "\n")
                    trials_file.flush()
                    candidate_trials_file.write(json.dumps(record, sort_keys=True) + "\n")
                    candidate_trials_file.flush()
                    if record.get("verify_is_legal") and not duplicate_edge_set:
                        seen_edge_sets.add(edge_set_hash)
                        added_edges = _add_legal_record_to_coverage(record, legal_edge_counts)
                        legal_pool_records.append(record)
                        record["newly_covered_edge_count"] = len(added_edges)
                        record["legal_edge_coverage_ratio_after_add"] = len(legal_edge_counts) / len(K16_EDGE_LIST)
                        legal_layers_file.write(json.dumps(record, sort_keys=True) + "\n")
                        legal_layers_file.flush()
                        if added_edges:
                            new_coverage_this_round += len(added_edges)
                            legal_without_new_coverage = 0
                        else:
                            legal_without_new_coverage += 1
                    elif record.get("cpsat_status") not in {"SKIPPED_DUPLICATE_EDGE_SET", "SKIPPED_DUPLICATE_CANDIDATE"}:
                        failed_layers_file.write(json.dumps(record, sort_keys=True) + "\n")
                        failed_layers_file.flush()
                    if legal_without_new_coverage >= 20:
                        compact_triggered = True
                    if len(legal_pool_records) >= 4 and len(legal_edge_counts) == len(K16_EDGE_LIST) and len(legal_pool_records) % 20 == 0:
                        exact_cover_attempt_count += 1
                        exact_cover = _find_exact_cover(legal_pool_records)
                        attempt = {
                            "attempt_index": exact_cover_attempt_count,
                            "legal_layer_count": len(legal_pool_records),
                            "status": "FOUND" if exact_cover else "NOT_FOUND",
                            "selected_layer_ids": [record.get("layer_id") for record in exact_cover] if exact_cover else [],
                        }
                        exact_cover_attempts_file.write(json.dumps(attempt, sort_keys=True) + "\n")
                        exact_cover_attempts_file.flush()
                        if exact_cover:
                            found_full_solution = True
                            (output_path / "full_solution.json").write_text(json.dumps({"layers": exact_cover}, indent=2), encoding="utf-8")
                            break
                    if time.time() - last_summary_update >= 300:
                        last_summary_update = time.time()
                        summary = _mutation_sensitivity_summary(
                            records_by_type,
                            baseline_edges=baseline_edges,
                            legal_pool_records=legal_pool_records,
                            legal_edge_counts=legal_edge_counts,
                            known_good_unique_edge_count=known_good_unique_edge_count,
                            compact_triggered=compact_triggered,
                            exact_cover_attempt_count=exact_cover_attempt_count,
                            found_full_solution=found_full_solution,
                        )
                        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
                        state["gates"]["gate2_mutation_sensitivity"] = summary
                        _write_summary(output_path / "summary.json", state)
                if found_full_solution:
                    break
                if _time_exhausted(deadline):
                    break
            if new_coverage_this_round == 0 and round_index >= 0:
                compact_triggered = True
            summary = _mutation_sensitivity_summary(
                records_by_type,
                baseline_edges=baseline_edges,
                legal_pool_records=legal_pool_records,
                legal_edge_counts=legal_edge_counts,
                known_good_unique_edge_count=known_good_unique_edge_count,
                compact_triggered=compact_triggered,
                exact_cover_attempt_count=exact_cover_attempt_count,
                found_full_solution=found_full_solution,
            )
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            state["gates"]["gate2_mutation_sensitivity"] = summary
            _write_summary(output_path / "summary.json", state)
            if found_full_solution:
                break
            if evaluated_this_round == 0:
                summary["candidate_space_exhausted"] = True
                summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
                state["gates"]["gate2_mutation_sensitivity"] = summary
                _write_summary(output_path / "summary.json", state)
                break
            round_index += 1
    summary = _mutation_sensitivity_summary(
        records_by_type,
        baseline_edges=baseline_edges,
        legal_pool_records=legal_pool_records,
        legal_edge_counts=legal_edge_counts,
        known_good_unique_edge_count=known_good_unique_edge_count,
        compact_triggered=compact_triggered,
        exact_cover_attempt_count=exact_cover_attempt_count,
        found_full_solution=found_full_solution,
    )
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    state["gates"]["gate2_mutation_sensitivity"] = summary
    _write_summary(output_path / "summary.json", state)
    return summary


def _gate3_long_legal_pool(
    output_path: Path,
    state: dict[str, Any],
    seed: int,
    deadline: float,
    *,
    selected_mutation_type: str,
    resume: bool,
) -> dict[str, Any]:
    gate_dir = output_path / "gate3_long_pool"
    legal_dir = gate_dir / "legal_layer_files"
    gate_dir.mkdir(parents=True, exist_ok=True)
    legal_dir.mkdir(parents=True, exist_ok=True)
    legal_jsonl = gate_dir / "legal_layers.jsonl"
    failed_jsonl = gate_dir / "failed_layers.jsonl"
    summary_path = gate_dir / "summary.json"
    records_legal = _read_jsonl(legal_jsonl) if resume else []
    records_failed = _read_jsonl(failed_jsonl) if resume else []
    if not resume:
        legal_jsonl.write_text("", encoding="utf-8")
        failed_jsonl.write_text("", encoding="utf-8")
        for child in legal_dir.glob("*"):
            if child.is_file():
                child.unlink()

    known_good_layers = read_known_good_layers(output_path / "gate0_known_good" / "known_good_layers.jsonl")
    baseline_edges = _known_good_covered_edges(known_good_layers)
    candidates = _mutation_candidate_groups(
        known_good_layers,
        seed=seed + 100_000,
        max_per_type=1000,
        uncovered_edges=_all_edge_keys() - baseline_edges,
    ).get(selected_mutation_type, [])
    config = build_solver_config("medium", time_limit_per_layer=15)
    tested_keys = {
        tuple(_normalize_edge(edge) for edge in record.get("edge_list", []))
        for record in [*records_legal, *records_failed]
    }
    last_summary_update = 0.0
    with legal_jsonl.open("a", encoding="utf-8") as legal_file, failed_jsonl.open("a", encoding="utf-8") as failed_file:
        for candidate in candidates:
            if _time_exhausted(deadline):
                break
            key = tuple(_normalize_edge(edge) for edge in candidate["edge_list"])
            if key in tested_keys and candidate.get("radius") != 0:
                continue
            tested_keys.add(key)
            record, result = _evaluate_candidate(candidate, config)
            record["mutation_type"] = selected_mutation_type
            if record["verify_is_legal"]:
                records_legal.append(record)
                legal_file.write(json.dumps(record, sort_keys=True) + "\n")
                legal_file.flush()
                _save_legal_layer(legal_dir, record, result, config)
            else:
                records_failed.append(record)
                failed_file.write(json.dumps(record, sort_keys=True) + "\n")
                failed_file.flush()
            if time.time() - last_summary_update >= 300:
                last_summary_update = time.time()
                summary = _long_pool_summary(selected_mutation_type, records_legal, records_failed)
                summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
                state["gates"]["gate3_long_pool"] = summary
                _write_summary(output_path / "summary.json", state)
    summary = _long_pool_summary(selected_mutation_type, records_legal, records_failed)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    state["gates"]["gate3_long_pool"] = summary
    _write_summary(output_path / "summary.json", state)
    return summary


def _gate4_exact_cover(output_path: Path, state: dict[str, Any], legal_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    solution = _find_exact_cover(legal_records)
    summary = {
        "attempted": True,
        "legal_layer_count": len(legal_records),
        "status": "FOUND" if solution else "NOT_FOUND",
        "selected_layer_ids": [record["layer_id"] for record in solution] if solution else [],
    }
    if solution:
        (output_path / "full_solution.json").write_text(json.dumps({"layers": solution}, indent=2), encoding="utf-8")
    state["gates"]["gate4_exact_cover"] = summary
    _write_summary(output_path / "summary.json", state)
    return summary


def _mutation_candidate_groups(
    known_good_layers: Sequence[Mapping[str, Any]],
    *,
    seed: int,
    max_per_type: int,
    uncovered_edges: Iterable[str | Edge] | None = None,
    include_compact_diversity: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    import random

    rng = random.Random(seed)
    all_candidates = generate_template_candidates(known_good_layers, max_candidates=max(1000, max_per_type * 6), seed=seed)
    radius0 = [candidate for candidate in all_candidates if candidate["radius"] == 0]
    degree_inter1: list[dict[str, Any]] = []
    same_pair1: list[dict[str, Any]] = []
    degree_inter2: list[dict[str, Any]] = []
    for layer in known_good_layers:
        degree_inter1.extend(_degree_preserving_inter_edge_swap_candidates(layer, radius=1, rng=rng))
        same_pair1.extend(_same_group_pair_endpoint_disjoint_swap_candidates(layer, rng=rng))
        degree_inter2.extend(_degree_preserving_two_inter_edge_swap_candidates(layer, rng=rng))
    targeted = _edge_targeted_uncovered_edge_insert_candidates(
        known_good_layers,
        uncovered_edges=uncovered_edges or [],
        rng=rng,
        max_candidates=max_per_type,
    )
    groups = {
        "radius_0_baseline": radius0[:max_per_type],
        "radius_1_degree_preserving_inter_edge_swap": _unique_candidates(degree_inter1)[:max_per_type],
        "radius_1_same_group_pair_endpoint_disjoint_swap": _unique_candidates(same_pair1)[:max_per_type],
        "radius_1_uncovered_edge_insert_degree_preserving": targeted[:max_per_type],
        "radius_2_degree_preserving_inter_edge_swap": _unique_candidates(degree_inter2)[:max_per_type],
    }
    if include_compact_diversity:
        groups["compact_group_partition_diversity"] = generate_compact_group_partition_candidates(
            max_compact_partitions=50,
            max_matchings_per_partition=30,
            seed=seed,
        )[:max_per_type]
    return groups


def _edge_targeted_uncovered_edge_insert_candidates(
    known_good_layers: Sequence[Mapping[str, Any]],
    *,
    uncovered_edges: Iterable[str | Edge],
    rng: Any,
    max_candidates: int,
) -> list[dict[str, Any]]:
    target_edges = sorted(
        {_parse_edge(edge) for edge in uncovered_edges},
        key=lambda edge: (_edge_length(edge), edge),
    )
    candidates: list[dict[str, Any]] = []
    seen: set[tuple[Edge, ...]] = set()
    for seed_layer in known_good_layers:
        groups = [tuple(int(node) for node in group) for group in seed_layer["groups"]]
        group_by_node = {node: group_index for group_index, group in enumerate(groups) for node in group}
        base_inter_edges = [_normalize_edge(edge) for edge in seed_layer["inter_edges"]]
        eligible_targets = [
            edge
            for edge in target_edges
            if group_by_node.get(edge[0]) != group_by_node.get(edge[1])
            and _edge_length(edge) in {10, 20, 30}
        ]
        for removed in base_inter_edges:
            for replacement in eligible_targets:
                if replacement in base_inter_edges:
                    continue
                if _group_pair_for_edge(replacement, group_by_node) != _group_pair_for_edge(removed, group_by_node):
                    continue
                used_nodes = {
                    node
                    for edge in base_inter_edges
                    for node in edge
                    if edge != removed
                }
                if replacement[0] in used_nodes or replacement[1] in used_nodes:
                    continue
                inter_edges = sorted({replacement, *[edge for edge in base_inter_edges if edge != removed]})
                if len(inter_edges) != 6:
                    continue
                candidate = _build_candidate(
                    source_transform=str(seed_layer.get("transform", "unknown")),
                    radius=1,
                    mutation_steps=[f"uncovered_edge_insert_degree_preserving:{removed}->{replacement}"],
                    groups=groups,
                    inter_edges=inter_edges,
                )
                if not candidate["structure"]["valid"]:
                    continue
                if not _fast_structural_check(candidate)["valid"]:
                    continue
                key = tuple(_normalize_edge(edge) for edge in candidate["edge_list"])
                if key in seen:
                    continue
                seen.add(key)
                candidates.append(candidate)
    rng.shuffle(candidates)
    candidates.sort(key=lambda candidate: (candidate["difficulty_score"], candidate["feature_summary"].get("inter_edge_total_length", 0)))
    for index, candidate in enumerate(candidates):
        candidate["candidate_id"] = 100_000 + index
    return candidates[:max_candidates]


def _mutation_sensitivity_summary(
    records_by_type: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    baseline_edges: set[str] | None = None,
    legal_pool_records: Sequence[Mapping[str, Any]] | None = None,
    legal_edge_counts: Counter[str] | None = None,
    known_good_unique_edge_count: int = 0,
    compact_triggered: bool = False,
    exact_cover_attempt_count: int = 0,
    found_full_solution: bool = False,
) -> dict[str, Any]:
    baseline_edges = baseline_edges or set()
    legal_pool_records = list(legal_pool_records or [])
    legal_edge_counts = legal_edge_counts or Counter()
    mutation_summaries: dict[str, Any] = {}
    for mutation_type, records in records_by_type.items():
        legal = [record for record in records if record.get("verify_is_legal")]
        failure_histogram = Counter(str(record.get("failure_type")) for record in records if record.get("failure_type"))
        deltas = [record.get("feature_delta_from_known_good", {}) for record in records]
        coverage = _edge_coverage(legal)
        legal_edges = set(_covered_edges_from_coverage(coverage))
        structural_counts = _structural_count_summary(records)
        mutation_summaries[mutation_type] = {
            "mutation_type": mutation_type,
            "radius": _mutation_radius(mutation_type),
            "tested_count": len(records),
            "legal_count": len(legal),
            "new_edge_coverage_count": len(legal_edges - baseline_edges),
            "unique_legal_edge_count": len(legal_edges),
            **structural_counts,
            "failure_type_histogram": dict(sorted(failure_histogram.items())),
            "average_feature_delta_from_known_good": _average_feature_delta(deltas),
            "best_candidate_features": _best_candidate_features(records),
        }
    all_records = [record for records in records_by_type.values() for record in records]
    overall_structural_counts = _structural_count_summary(all_records)
    legal_records = [record for record in legal_pool_records if record.get("verify_is_legal")]
    seed_legal_count = sum(1 for record in legal_records if int(record.get("radius", 0)) == 0)
    mutated_legal_count = sum(1 for record in legal_records if int(record.get("radius", 0)) > 0)
    unique_legal_edge_count = len(legal_edge_counts)
    uncovered_edges = sorted(_all_edge_keys() - set(legal_edge_counts))
    overrepresented_edges = [
        {"edge": edge, "count": count}
        for edge, count in sorted(legal_edge_counts.items())
        if count > 1
    ]
    return {
        "mutation_types": mutation_summaries,
        "total_tested_count": sum(item["tested_count"] for item in mutation_summaries.values()),
        "total_legal_count": sum(item["legal_count"] for item in mutation_summaries.values()),
        "seed_legal_count": seed_legal_count,
        "mutated_legal_count": mutated_legal_count,
        "unique_legal_layer_count": len({_edge_set_hash(record.get("edge_list", [])) for record in legal_records}),
        "unique_legal_edge_count": unique_legal_edge_count,
        "known_good_unique_edge_count": known_good_unique_edge_count,
        "legal_edge_coverage_ratio": unique_legal_edge_count / len(K16_EDGE_LIST),
        "newly_covered_edge_count_total": max(0, unique_legal_edge_count - known_good_unique_edge_count),
        "newly_covered_edge_count_vs_known_good": len(set(legal_edge_counts) - baseline_edges),
        "uncovered_edges": uncovered_edges,
        "overrepresented_edges": overrepresented_edges,
        "exact_cover_possible_by_coverage": unique_legal_edge_count == len(K16_EDGE_LIST) and len(legal_records) >= 4,
        "exact_cover_attempt_count": exact_cover_attempt_count,
        "found_full_solution": found_full_solution,
        "coverage_stalled": compact_triggered and not found_full_solution,
        "coverage_stall_reason": "switched_to_compact_group_partition_diversity" if compact_triggered else None,
        "compact_group_partition_diversity_triggered": compact_triggered,
        "best_mutation_type_by_new_coverage": _best_mutation_type_by_metric(mutation_summaries, "new_edge_coverage_count"),
        "best_mutation_type_by_legal_rate": _best_mutation_type_by_legal_rate(mutation_summaries),
        "best_group_partition_by_new_coverage": _best_group_partition_by_new_coverage(all_records),
        **overall_structural_counts,
    }


def _long_pool_summary(
    selected_mutation_type: str,
    legal_records: Sequence[Mapping[str, Any]],
    failed_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    failure_histogram = Counter(str(record.get("failure_type")) for record in failed_records if record.get("failure_type"))
    return {
        "selected_mutation_type": selected_mutation_type,
        "tested_layer_count": len(legal_records) + len(failed_records),
        "legal_layer_count": len(legal_records),
        "failed_layer_count": len(failed_records),
        "legal_layer_ids": [record.get("layer_id") for record in legal_records],
        "failure_type_histogram": dict(sorted(failure_histogram.items())),
    }


def _best_gate1_mutation_type(trials_path: Path) -> str | None:
    records = _read_jsonl(trials_path)
    if not records:
        return None
    buckets: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        buckets[_record_mutation_type(record)].append(record)
    return _best_legal_rate_bucket(buckets)


def _best_gate2_mutation_type(summary: Mapping[str, Any] | None) -> str | None:
    if not summary:
        return None
    mutation_types = summary.get("mutation_types", {})
    best_type = None
    best_rate = -1.0
    for mutation_type, data in mutation_types.items():
        tested = int(data.get("tested_count", 0))
        legal = int(data.get("legal_count", 0))
        new_coverage = int(data.get("new_edge_coverage_count", 0))
        if tested <= 0 or legal <= 0:
            continue
        rate = (legal / tested) + new_coverage
        if rate > best_rate:
            best_type = mutation_type
            best_rate = rate
    return best_type


def _best_legal_rate_bucket(buckets: Mapping[str, Sequence[Mapping[str, Any]]]) -> str | None:
    best_type = None
    best_rate = -1.0
    for mutation_type, records in buckets.items():
        if mutation_type == "radius_0_baseline":
            continue
        legal = sum(1 for record in records if record.get("verify_is_legal"))
        if not records or legal <= 0:
            continue
        rate = legal / len(records)
        if rate > best_rate:
            best_type = mutation_type
            best_rate = rate
    return best_type


def _find_exact_cover(legal_records: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]] | None:
    target = {_edge_key(edge) for edge in K16_EDGE_LIST}
    edge_sets = [
        {_edge_key(_normalize_edge(edge)) for edge in record.get("edge_list", [])}
        for record in legal_records
    ]
    order = sorted(range(len(legal_records)), key=lambda index: len(edge_sets[index]))

    def backtrack(start: int, selected: list[int], covered: set[str]) -> list[int] | None:
        if len(selected) == 4:
            return selected if covered == target else None
        remaining_slots = 4 - len(selected)
        if len(target - covered) > remaining_slots * 30:
            return None
        for pos in range(start, len(order)):
            index = order[pos]
            edges = edge_sets[index]
            if covered & edges:
                continue
            result = backtrack(pos + 1, [*selected, index], covered | edges)
            if result is not None:
                return result
        return None

    selected_indices = backtrack(0, [], set())
    return [legal_records[index] for index in selected_indices] if selected_indices else None


def _record_mutation_type(record: Mapping[str, Any]) -> str:
    radius = int(record.get("radius", 0))
    steps = record.get("mutation_steps", [])
    if radius == 0:
        return "radius_0_baseline"
    if any(str(step).startswith("uncovered_edge_insert_degree_preserving") for step in steps):
        return "radius_1_uncovered_edge_insert_degree_preserving"
    if any(str(step).startswith("same_group_pair_endpoint_disjoint_swap") for step in steps):
        return "radius_1_same_group_pair_endpoint_disjoint_swap"
    if any(str(step).startswith("degree_preserving_inter_edge_swap") for step in steps):
        return "radius_2_degree_preserving_inter_edge_swap" if radius == 2 else "radius_1_degree_preserving_inter_edge_swap"
    if radius == 2:
        return "radius_2_inter_edge_swap_only"
    if any(str(step).startswith("replace_inter_edge") for step in steps):
        if int(record.get("feature_summary", {}).get("inter_edge_total_length", 0)) <= 70:
            return "radius_1_short_inter_edge_swap_only"
        return "radius_1_inter_edge_swap_only"
    return "radius_1_local_edge_swap"


def _feature_delta(feature_summary: Mapping[str, Any]) -> dict[str, int]:
    keys = [
        "same_row_edge_count",
        "same_col_edge_count",
        "long_same_row_edge_count",
        "long_same_col_edge_count",
        "total_manhattan_length",
        "group_bounding_box_area",
        "inter_edge_total_length",
    ]
    return {key: abs(int(feature_summary.get(key, 0)) - _known_good_value(key)) for key in keys}


def _average_feature_delta(deltas: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    if not deltas:
        return {}
    keys = sorted({key for delta in deltas for key in delta})
    return {
        key: sum(float(delta.get(key, 0)) for delta in deltas) / len(deltas)
        for key in keys
    }


def _best_candidate_features(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not records:
        return {}
    best = min(records, key=lambda record: (not record.get("verify_is_legal"), int(record.get("difficulty_score", 0))))
    return {
        "layer_id": best.get("layer_id"),
        "verify_is_legal": best.get("verify_is_legal"),
        "difficulty_score": best.get("difficulty_score"),
        "feature_summary": best.get("feature_summary", {}),
    }


def _known_good_value(key: str) -> int:
    return {
        "same_row_edge_count": 12,
        "same_col_edge_count": 10,
        "long_same_row_edge_count": 0,
        "long_same_col_edge_count": 0,
        "total_manhattan_length": 380,
        "group_bounding_box_area": 400,
        "inter_edge_total_length": 60,
    }.get(key, 0)


def _gate0_passed(summary: Mapping[str, Any]) -> bool:
    return bool(summary.get("all_mapping_valid") and summary.get("all_transforms_strict_legal"))


def _gate2_has_legal_mutation(summary: Mapping[str, Any] | None) -> bool:
    if not summary:
        return False
    return any(
        int(data.get("legal_count", 0)) > 0 and int(data.get("new_edge_coverage_count", 0)) > 0
        for data in summary.get("mutation_types", {}).values()
    )


def _gate_summary_has_new_legal_coverage(summary: Mapping[str, Any]) -> bool:
    mutated_legal_count = int(summary.get("mutated_legal_count", 0))
    unique_legal_edge_count = int(summary.get("unique_legal_edge_count", 0))
    known_good_unique_edge_count = int(summary.get("known_good_unique_edge_count", 0))
    newly_covered = int(summary.get("newly_covered_edge_count_vs_known_good", 0))
    return mutated_legal_count > 0 and unique_legal_edge_count > known_good_unique_edge_count and newly_covered > 0


def _mutation_radius(mutation_type: str) -> int:
    if mutation_type.startswith("radius_0"):
        return 0
    if mutation_type.startswith("radius_2"):
        return 2
    return 1


def _known_good_covered_edges(known_good_layers: Sequence[Mapping[str, Any]]) -> set[str]:
    coverage = _edge_coverage({"edge_list": layer.get("edge_list", [])} for layer in known_good_layers if layer.get("verify_is_legal", True))
    return set(_covered_edges_from_coverage(coverage))


def _covered_edges_from_coverage(coverage: Mapping[str, Any]) -> list[str]:
    counts = coverage.get("counts", {})
    return [str(edge) for edge, count in counts.items() if int(count) > 0]


def _all_edge_keys() -> set[str]:
    return {_edge_key(edge) for edge in K16_EDGE_LIST}


def _parse_edge(edge: str | Edge) -> Edge:
    if isinstance(edge, str):
        stripped = edge.strip().strip("()")
        left, right = stripped.split(",")
        return _normalize_edge((int(left), int(right)))
    return _normalize_edge(edge)


def _read_gate1_legal_records(trials_path: Path) -> list[dict[str, Any]]:
    records = []
    for record in _read_jsonl(trials_path):
        if record.get("verify_is_legal"):
            enriched = dict(record)
            enriched.setdefault("candidate_source_type", "seed" if int(record.get("radius", 0)) == 0 else "template_mutation")
            enriched.setdefault("mutation_type", _record_mutation_type(record))
            enriched.setdefault("candidate_edge_set_hash", _edge_set_hash(record.get("edge_list", [])))
            records.append(enriched)
    return records


def _edge_counts_for_records(records: Sequence[Mapping[str, Any]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for record in records:
        for edge in record.get("edge_list", []):
            counts[_edge_key(_normalize_edge(edge))] += 1
    return counts


def _rank_candidates_by_coverage(
    candidates: Sequence[Mapping[str, Any]],
    legal_edge_counts: Counter[str],
    seen_edge_sets: set[str],
) -> list[dict[str, Any]]:
    ranked: list[dict[str, Any]] = []
    for candidate in candidates:
        candidate_copy = dict(candidate)
        metrics = _candidate_coverage_metrics(candidate_copy.get("edge_list", []), legal_edge_counts)
        candidate_copy.update(metrics)
        candidate_copy["duplicate_edge_set"] = _edge_set_hash(candidate_copy.get("edge_list", [])) in seen_edge_sets
        ranked.append(candidate_copy)
    return sorted(
        ranked,
        key=lambda candidate: (
            bool(candidate.get("duplicate_edge_set")),
            -int(candidate.get("uncovered_edges_hit_count", 0)),
            -int(candidate.get("newly_covered_edge_count", 0)),
            int(candidate.get("difficulty_score", 0)),
            str(candidate.get("group_partition_id", "")),
            str(candidate.get("inter_edge_matching_id", "")),
        ),
    )


def _candidate_coverage_metrics(edge_list: Sequence[Sequence[int]], legal_edge_counts: Counter[str]) -> dict[str, Any]:
    edge_keys = {_edge_key(_normalize_edge(edge)) for edge in edge_list}
    uncovered_hits = sorted(edge for edge in edge_keys if legal_edge_counts.get(edge, 0) == 0)
    after_count = len(set(legal_edge_counts) | edge_keys)
    return {
        "newly_covered_edge_count": len(uncovered_hits),
        "uncovered_edges_hit_count": len(uncovered_hits),
        "uncovered_edges_hit": uncovered_hits,
        "legal_edge_coverage_ratio_after_add": after_count / len(K16_EDGE_LIST),
    }


def _add_legal_record_to_coverage(record: Mapping[str, Any], legal_edge_counts: Counter[str]) -> list[str]:
    newly_covered: list[str] = []
    for edge in record.get("edge_list", []):
        edge_key = _edge_key(_normalize_edge(edge))
        if legal_edge_counts.get(edge_key, 0) == 0:
            newly_covered.append(edge_key)
        legal_edge_counts[edge_key] += 1
    return newly_covered


def _edge_set_hash(edge_list: Sequence[Sequence[int]]) -> str:
    return "|".join(_edge_key(_normalize_edge(edge)) for edge in sorted(_normalize_edge(edge) for edge in edge_list))


def _best_mutation_type_by_metric(mutation_summaries: Mapping[str, Mapping[str, Any]], metric: str) -> str | None:
    best_type = None
    best_value = 0
    for mutation_type, summary in mutation_summaries.items():
        value = int(summary.get(metric, 0))
        if value > best_value:
            best_type = mutation_type
            best_value = value
    return best_type


def _best_mutation_type_by_legal_rate(mutation_summaries: Mapping[str, Mapping[str, Any]]) -> str | None:
    best_type = None
    best_rate = -1.0
    for mutation_type, summary in mutation_summaries.items():
        tested = int(summary.get("tested_count", 0))
        legal = int(summary.get("legal_count", 0))
        if tested <= 0:
            continue
        if legal <= 0:
            continue
        rate = legal / tested
        if rate > best_rate:
            best_rate = rate
            best_type = mutation_type
    return best_type


def _best_group_partition_by_new_coverage(records: Sequence[Mapping[str, Any]]) -> str | None:
    coverage_by_partition: Counter[str] = Counter()
    for record in records:
        if record.get("verify_is_legal"):
            coverage_by_partition[str(record.get("group_partition_id"))] += int(record.get("newly_covered_edge_count", 0))
    if not coverage_by_partition:
        return None
    return coverage_by_partition.most_common(1)[0][0]


def _group_pair_for_edge(edge: Sequence[int], group_by_node: Mapping[int, int]) -> tuple[int, int]:
    left_group = int(group_by_node[int(edge[0])])
    right_group = int(group_by_node[int(edge[1])])
    return (left_group, right_group) if left_group <= right_group else (right_group, left_group)


def _unique_candidates(candidates: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: list[dict[str, Any]] = []
    seen: set[tuple[Edge, ...]] = set()
    for candidate in sorted(candidates, key=lambda item: (item.get("difficulty_score", 0), item.get("candidate_id", 0))):
        key = tuple(_normalize_edge(edge) for edge in candidate.get("edge_list", []))
        if key in seen:
            continue
        seen.add(key)
        candidate = dict(candidate)
        candidate["candidate_id"] = len(unique)
        unique.append(candidate)
    return unique


def _has_step(candidate: Mapping[str, Any], prefix: str) -> bool:
    return any(str(step).startswith(prefix) for step in candidate.get("mutation_steps", []))


def _compact_gate_summary(summary: Mapping[str, Any]) -> dict[str, Any]:
    keys = [
        "candidate_count",
        "generated_candidate_count",
        "tested_layer_count",
        "legal_layer_count",
        "legal_layer_ids",
        "seed_legal_count",
        "mutated_legal_count",
        "unique_legal_layer_count",
        "unique_legal_edge_count",
        "known_good_unique_edge_count",
        "legal_edge_coverage_ratio",
        "newly_covered_edge_count_total",
        "newly_covered_edge_count_vs_known_good",
        "known_good_uncovered_edge_count",
        "uncovered_edges",
        "overrepresented_edges",
        "exact_cover_possible_by_coverage",
        "exact_cover_attempt_count",
        "found_full_solution",
        "coverage_stalled",
        "coverage_stall_reason",
        "best_mutation_type_by_new_coverage",
        "best_mutation_type_by_legal_rate",
        "best_group_partition_by_new_coverage",
        "compact_group_partition_diversity_triggered",
        "structural_reject_count",
        "inter_degree_violation_count",
        "quotient_graph_violation_count",
        "degree_sequence_violation_count",
        "degree_preserving_candidate_count",
        "degree_preserving_legal_count",
        "cpsat_status_counts",
        "failure_type_counts",
        "failure_type_histogram",
        "all_mapping_valid",
        "all_transforms_strict_legal",
    ]
    return {key: summary[key] for key in keys if key in summary}


def _initial_summary(output_path: Path, seed: int, time_budget_hours: float) -> dict[str, Any]:
    return {
        "pipeline_status": "running",
        "output_dir": str(output_path),
        "seed": seed,
        "time_budget_hours": time_budget_hours,
        "gates": {},
        "stop_reason": None,
        "elapsed_seconds": 0.0,
    }


def _load_summary(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text()) if path.exists() else _initial_summary(path.parent, 0, 0)


def _write_summary(path: Path, state: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def _clear_gated_run_outputs(output_path: Path) -> None:
    for filename in [
        "summary.json",
        "mutation_sensitivity_summary.json",
        "mutation_sensitivity_trials.jsonl",
        "full_solution.json",
    ]:
        path = output_path / filename
        if path.exists():
            path.unlink()
    for dirname in ["gate0_known_good", "gate1_template_quick", "gate3_long_pool"]:
        path = output_path / dirname
        if path.exists():
            shutil.rmtree(path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _ensure_time(deadline: float, stage_name: str) -> None:
    if _time_exhausted(deadline):
        raise TimeoutError(f"time budget exhausted before {stage_name}")


def _time_exhausted(deadline: float) -> bool:
    return time.time() >= deadline


def _normalize_edge(edge: Sequence[int]) -> Edge:
    left, right = int(edge[0]), int(edge[1])
    return (left, right) if left <= right else (right, left)


def _edge_key(edge: Edge) -> str:
    return f"({edge[0]},{edge[1]})"


if __name__ == "__main__":
    main()
