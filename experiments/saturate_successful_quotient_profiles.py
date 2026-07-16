from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import generate_template_legal_layers as template  # noqa: E402
from k16_router.problem import K16_EDGE_LIST  # noqa: E402

Edge = tuple[int, int]
Group = tuple[int, int, int, int]
GroupPair = tuple[int, int]

DEFAULT_KNOWN_GOOD = ROOT / "outputs" / "legal_layer_pool" / "calibration" / "known_good_layers.jsonl"
DEFAULT_C63_CANDIDATES = [
    ROOT / "outputs" / "overnight" / "gated_degree_preserving_smoke_20260706_140119" / "legal_layers.jsonl",
    ROOT / "outputs" / "overnight" / "gated_degree_preserving_smoke_20260706_140119" / "gate3_long_pool" / "legal_layers.jsonl",
    ROOT / "outputs" / "overnight" / "gated_degree_preserving_smoke_20260706_140119" / "gate1_template_quick" / "layer_pool_trials.jsonl",
]
DEFAULT_C64 = ROOT / "outputs" / "overnight" / "gated_c64_smoke" / "legal_layers.jsonl"


def run_profile_saturation(
    *,
    known_good_file: str | Path = DEFAULT_KNOWN_GOOD,
    c63_legal_file: str | Path | None = None,
    c64_legal_file: str | Path = DEFAULT_C64,
    output_dir: str | Path = ROOT / "outputs" / "legal_layer_pool" / "profile_saturation",
    seed: int = 0,
    max_candidates: int = 300,
    max_routed_layers: int = 150,
    time_limit_per_layer: float = 15,
    resume: bool = False,
) -> dict[str, Any]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    if not resume:
        _clear_output_files(output_path)

    known_good_records = _load_legal_records(Path(known_good_file), dataset="known_good")
    c63_path = _resolve_c63_path(c63_legal_file)
    c63_records = _load_legal_records(c63_path, dataset="c63") if c63_path else []
    c64_records = _load_legal_records(Path(c64_legal_file), dataset="c64")
    seed_records, initial_legal_records = _dedupe_initial_legal_records([*known_good_records, *c63_records, *c64_records])
    successful_profiles = extract_successful_profiles(initial_legal_records)
    partitions = extract_group_partitions(initial_legal_records)
    candidates = generate_profile_candidates(
        partitions,
        sorted_profiles=successful_profiles,
        max_candidates=max_candidates,
        seed=seed,
    )
    config = template.build_solver_config("medium", time_limit_per_layer=time_limit_per_layer)

    legal_layers_path = output_path / "legal_layers.jsonl"
    failed_layers_path = output_path / "failed_layers.jsonl"
    candidate_trials_path = output_path / "candidate_trials.jsonl"
    exact_cover_attempts_path = output_path / "exact_cover_attempts.jsonl"
    if not resume:
        for path in [legal_layers_path, failed_layers_path, candidate_trials_path, exact_cover_attempts_path]:
            path.write_text("", encoding="utf-8")

    legal_records = list(_read_jsonl(legal_layers_path) if resume else initial_legal_records)
    failed_records = list(_read_jsonl(failed_layers_path) if resume else [])
    trial_records = list(_read_jsonl(candidate_trials_path) if resume else [])
    legal_edge_counts = _edge_counts(legal_records)
    seen_edge_sets = {_edge_set_hash(record.get("edge_list", [])) for record in legal_records}
    exact_cover_attempt_count = len(_read_jsonl(exact_cover_attempts_path))
    found_full_solution = (output_path / "full_solution.json").exists()

    with (
        legal_layers_path.open("a", encoding="utf-8") as legal_file,
        failed_layers_path.open("a", encoding="utf-8") as failed_file,
        candidate_trials_path.open("a", encoding="utf-8") as trials_file,
        exact_cover_attempts_path.open("a", encoding="utf-8") as exact_file,
    ):
        if not resume:
            for record in legal_records:
                legal_file.write(json.dumps(record, sort_keys=True) + "\n")
            legal_file.flush()

        routed_count = 0
        remaining = list(candidates)
        while remaining and routed_count < max_routed_layers:
            remaining.sort(key=lambda candidate: _candidate_sort_key(candidate, legal_edge_counts, seen_edge_sets))
            candidate = remaining.pop(0)
            edge_hash = _edge_set_hash(candidate["edge_list"])
            duplicate_edge_set = edge_hash in seen_edge_sets
            base = _candidate_trial_base(candidate, legal_edge_counts, duplicate_edge_set=duplicate_edge_set)
            if duplicate_edge_set:
                record = {
                    **base,
                    "structure_check_status": "SKIPPED_DUPLICATE_EDGE_SET",
                    "planarity_status": "SKIPPED_DUPLICATE_EDGE_SET",
                    "cpsat_status": "SKIPPED_DUPLICATE_EDGE_SET",
                    "verify_is_legal": False,
                    "failure_type": "SKIPPED_DUPLICATE_EDGE_SET",
                    "solve_time": 0.0,
                    "selected_route_count": 0,
                }
                trial_records.append(record)
                trials_file.write(json.dumps(record, sort_keys=True) + "\n")
                trials_file.flush()
                continue

            record, _result = template._evaluate_candidate(candidate, config)
            record.update(base)
            record["structure_check_status"] = "VALID" if record.get("structural_checks", {}).get("valid") else "STRUCTURAL_REJECT"
            record["planarity_status"] = record.get("planarity", {}).get("is_planar")
            routed_count += 1
            trial_records.append(record)
            trials_file.write(json.dumps(record, sort_keys=True) + "\n")
            trials_file.flush()

            if record.get("verify_is_legal"):
                newly_covered = _add_record_to_coverage(record, legal_edge_counts)
                record["newly_covered_edge_count"] = len(newly_covered)
                record["uncovered_edges_hit_count"] = len(newly_covered)
                record["legal_edge_coverage_ratio_after_add"] = len(legal_edge_counts) / len(K16_EDGE_LIST)
                seen_edge_sets.add(edge_hash)
                legal_records.append(record)
                legal_file.write(json.dumps(record, sort_keys=True) + "\n")
                legal_file.flush()
                if len(legal_edge_counts) == len(K16_EDGE_LIST) and len(legal_records) >= 4 and len(legal_records) % 20 == 0:
                    exact_cover_attempt_count += 1
                    exact_solution = _find_exact_cover(legal_records)
                    attempt = {
                        "attempt_index": exact_cover_attempt_count,
                        "legal_layer_count": len(legal_records),
                        "status": "FOUND" if exact_solution else "NOT_FOUND",
                        "selected_layer_ids": [item.get("layer_id") for item in exact_solution] if exact_solution else [],
                    }
                    exact_file.write(json.dumps(attempt, sort_keys=True) + "\n")
                    exact_file.flush()
                    if exact_solution:
                        found_full_solution = True
                        (output_path / "full_solution.json").write_text(json.dumps({"layers": exact_solution}, indent=2), encoding="utf-8")
                        break
            else:
                failed_records.append(record)
                failed_file.write(json.dumps(record, sort_keys=True) + "\n")
                failed_file.flush()

    summary = build_summary(
        output_dir=output_path,
        successful_profile_set=successful_profiles,
        candidates=candidates,
        legal_records=legal_records,
        seed_records=seed_records,
        failed_records=failed_records,
        trial_records=trial_records,
        exact_cover_attempt_count=exact_cover_attempt_count,
        found_full_solution=found_full_solution,
    )
    (output_path / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def extract_successful_profiles(records: Sequence[Mapping[str, Any]]) -> list[list[int]]:
    profiles = {
        tuple(sorted_quotient_profile(record.get("groups", []), record.get("inter_edges", [])))
        for record in records
        if record.get("verify_is_legal", True)
    }
    return [list(profile) for profile in sorted(profiles)]


def sorted_quotient_profile(groups: Sequence[Sequence[int]], inter_edges: Sequence[Sequence[int]]) -> list[int]:
    group_by_node = _group_by_node(groups)
    counts = quotient_pair_counts(inter_edges, group_by_node)
    return sorted(counts.get(pair, 0) for pair in _group_pairs())


def quotient_pair_counts(inter_edges: Sequence[Sequence[int]], group_by_node: Mapping[int, int]) -> Counter[GroupPair]:
    counts: Counter[GroupPair] = Counter()
    for edge in inter_edges:
        counts[_group_pair_for_edge(edge, group_by_node)] += 1
    return counts


def extract_group_partitions(records: Sequence[Mapping[str, Any]]) -> list[list[Group]]:
    partitions = []
    seen = set()
    for record in records:
        groups = [tuple(sorted(int(node) for node in group)) for group in record.get("groups", [])]
        key = _partition_hash(groups)
        if key in seen:
            continue
        seen.add(key)
        partitions.append(sorted(groups))
    return partitions


def generate_profile_candidates(
    partitions: Sequence[Sequence[Sequence[int]]],
    *,
    sorted_profiles: Sequence[Sequence[int]],
    max_candidates: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    candidates: list[dict[str, Any]] = []
    seen = set()
    for partition_index, groups in enumerate(partitions):
        for profile in sorted_profiles:
            assignments = profile_assignments(profile)
            matchings_per_assignment = max(1, max_candidates // max(1, len(partitions) * len(sorted_profiles) * len(assignments)))
            for assignment_index, assignment in enumerate(assignments):
                if len(candidates) >= max_candidates:
                    break
                matchings = enumerate_inter_edge_matchings(
                    groups,
                    assignment,
                    max_matchings=matchings_per_assignment,
                    rng=rng,
                )
                for matching_index, inter_edges in enumerate(matchings):
                    if len(candidates) >= max_candidates:
                        break
                    candidate = template._build_candidate(
                        source_transform=f"successful_profile_partition_{partition_index}",
                        radius=1,
                        mutation_steps=[f"successful_quotient_profile:{profile}:{assignment_index}:{matching_index}"],
                        groups=groups,
                        inter_edges=inter_edges,
                        candidate_source_type="successful_quotient_profile_matching",
                        mutation_type="successful_quotient_profile_matching",
                        group_partition_id=f"profile_partition_{partition_index}",
                        inter_edge_matching_id=f"profile_{','.join(map(str, profile))}_assignment_{assignment_index}_matching_{matching_index}",
                        require_quotient_k4=False,
                    )
                    checks = template._fast_structural_check(candidate)
                    if not checks["valid"]:
                        continue
                    if checks["quotient_pair_count_profile"] != list(profile):
                        continue
                    edge_hash = _edge_set_hash(candidate["edge_list"])
                    if edge_hash in seen:
                        continue
                    seen.add(edge_hash)
                    candidates.append(candidate)
            if len(candidates) >= max_candidates:
                break
        if len(candidates) >= max_candidates:
            break
    candidates.sort(key=lambda item: (item["difficulty_score"], item["feature_summary"].get("inter_edge_total_length", 0), item["inter_edge_matching_id"]))
    for candidate_id, candidate in enumerate(candidates[:max_candidates]):
        candidate["candidate_id"] = candidate_id
        candidate["layer_id"] = candidate_id
    return candidates[:max_candidates]


def profile_assignments(sorted_profile: Sequence[int]) -> list[dict[GroupPair, int]]:
    pairs = _group_pairs()
    unique_assignments: list[dict[GroupPair, int]] = []
    seen = set()
    values = list(sorted_profile)

    def backtrack(index: int, remaining: list[int], assigned: list[int]) -> None:
        if index == len(pairs):
            key = tuple(assigned)
            if key in seen:
                return
            seen.add(key)
            unique_assignments.append({pair: count for pair, count in zip(pairs, assigned)})
            return
        for value in sorted(set(remaining)):
            next_remaining = list(remaining)
            next_remaining.remove(value)
            backtrack(index + 1, next_remaining, [*assigned, value])

    backtrack(0, values, [])
    return unique_assignments


def enumerate_inter_edge_matchings(
    groups: Sequence[Sequence[int]],
    assignment: Mapping[GroupPair, int],
    *,
    max_matchings: int,
    rng: random.Random,
) -> list[list[Edge]]:
    options_by_pair = {
        pair: _edge_options_for_pair(groups, pair)
        for pair, count in assignment.items()
        if count > 0
    }
    ordered_pairs = sorted(options_by_pair, key=lambda pair: (assignment[pair], len(options_by_pair[pair])))
    matchings: list[list[Edge]] = []
    seen = set()

    def backtrack(pair_index: int, selected: list[Edge], used_nodes: set[int]) -> None:
        if len(matchings) >= max_matchings:
            return
        if pair_index == len(ordered_pairs):
            if len(selected) != 6:
                return
            if sum(_edge_length(edge) for edge in selected) > 90:
                return
            key = tuple(sorted(selected))
            if key in seen:
                return
            seen.add(key)
            matchings.append(sorted(selected))
            return
        pair = ordered_pairs[pair_index]
        count = int(assignment[pair])
        combo_options = [
            tuple(combo)
            for combo in combinations(options_by_pair[pair], count)
            if len({node for edge in combo for node in edge}) == count * 2
        ]
        rng.shuffle(combo_options)
        combo_options.sort(key=lambda combo: (sum(_edge_length(edge) for edge in combo), combo))
        for combo in combo_options:
            nodes = {node for edge in combo for node in edge}
            if used_nodes & nodes:
                continue
            backtrack(pair_index + 1, [*selected, *combo], used_nodes | nodes)

    backtrack(0, [], set())
    matchings.sort(key=lambda matching: (sum(_edge_length(edge) for edge in matching), sum(1 for edge in matching if _edge_length(edge) == 30), matching))
    return matchings[:max_matchings]


def build_summary(
    *,
    output_dir: Path,
    successful_profile_set: Sequence[Sequence[int]],
    candidates: Sequence[Mapping[str, Any]],
    legal_records: Sequence[Mapping[str, Any]],
    seed_records: Sequence[Mapping[str, Any]],
    failed_records: Sequence[Mapping[str, Any]],
    trial_records: Sequence[Mapping[str, Any]],
    exact_cover_attempt_count: int,
    found_full_solution: bool,
) -> dict[str, Any]:
    legal_edge_counts = _edge_counts(legal_records)
    failure_histogram = Counter(str(record.get("failure_type")) for record in failed_records if record.get("failure_type"))
    seed_hashes = {_edge_set_hash(record.get("edge_list", [])) for record in seed_records}
    mutated_legal = [record for record in legal_records if _edge_set_hash(record.get("edge_list", [])) not in seed_hashes]
    unique_legal_edge_count = len(legal_edge_counts)
    return {
        "output_dir": str(output_dir),
        "successful_profile_set": [list(profile) for profile in successful_profile_set],
        "tested_profile_assignments": len({record.get("inter_edge_matching_id", "").split("_matching_")[0] for record in trial_records}),
        "candidate_count": len(candidates),
        "tested_layer_count": sum(1 for record in trial_records if record.get("cpsat_status") != "SKIPPED_DUPLICATE_EDGE_SET"),
        "legal_layer_count": len(legal_records),
        "seed_legal_count": len(seed_records),
        "mutated_legal_count": len(mutated_legal),
        "unique_legal_layer_count": len({_edge_set_hash(record.get("edge_list", [])) for record in legal_records}),
        "unique_legal_edge_count": unique_legal_edge_count,
        "legal_edge_coverage_ratio": unique_legal_edge_count / len(K16_EDGE_LIST),
        "newly_covered_edge_count_total": max(0, unique_legal_edge_count - len(_edge_counts(seed_records))),
        "uncovered_edges": sorted(_all_edge_keys() - set(legal_edge_counts)),
        "failure_type_histogram": dict(sorted(failure_histogram.items())),
        "best_profile_assignment_by_coverage": _best_profile_assignment_by_coverage(legal_records),
        "coverage_stalled": unique_legal_edge_count < len(K16_EDGE_LIST),
        "exact_cover_possible_by_coverage": unique_legal_edge_count == len(K16_EDGE_LIST) and len(legal_records) >= 4,
        "exact_cover_attempt_count": exact_cover_attempt_count,
        "found_full_solution": found_full_solution,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Saturate successful quotient profile inter-edge matchings.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-candidates", type=int, default=None)
    parser.add_argument("--max-routed-layers", type=int, default=None)
    parser.add_argument("--time-limit-per-layer", type=float, default=None)
    parser.add_argument("--known-good-file", type=Path, default=DEFAULT_KNOWN_GOOD)
    parser.add_argument("--c63-legal-file", type=Path, default=None)
    parser.add_argument("--c64-legal-file", type=Path, default=DEFAULT_C64)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "legal_layer_pool" / "profile_saturation")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def main(args: argparse.Namespace | None = None) -> dict[str, Any]:
    parsed = args or parse_args()
    quick = bool(parsed.quick)
    return run_profile_saturation(
        known_good_file=parsed.known_good_file,
        c63_legal_file=parsed.c63_legal_file,
        c64_legal_file=parsed.c64_legal_file,
        output_dir=parsed.output_dir,
        seed=parsed.seed,
        max_candidates=parsed.max_candidates if parsed.max_candidates is not None else (300 if quick else 2000),
        max_routed_layers=parsed.max_routed_layers if parsed.max_routed_layers is not None else (150 if quick else 1000),
        time_limit_per_layer=parsed.time_limit_per_layer if parsed.time_limit_per_layer is not None else (15 if quick else 30),
        resume=parsed.resume,
    )


def _resolve_c63_path(path: str | Path | None) -> Path | None:
    if path is not None:
        return Path(path)
    for candidate in DEFAULT_C63_CANDIDATES:
        if candidate.exists():
            return candidate
    return DEFAULT_C63_CANDIDATES[0]


def _load_legal_records(path: Path, *, dataset: str) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        if not record.get("verify_is_legal", record.get("is_legal", False)):
            continue
        records.append(_normalize_record(record, dataset=dataset, source_file=path, source_line=line_no))
    return records


def _normalize_record(record: Mapping[str, Any], *, dataset: str, source_file: Path, source_line: int) -> dict[str, Any]:
    radius = int(record.get("radius", 0) or 0)
    source_type = record.get("candidate_source_type") or ("seed" if dataset == "known_good" or radius == 0 else "template_mutation")
    edge_list = [_edge_to_json(edge) for edge in record.get("edge_list", [])]
    groups = [[int(node) for node in group] for group in record.get("groups", [])]
    inter_edges = [_edge_to_json(edge) for edge in record.get("inter_edges", [])]
    return {
        "candidate_id": record.get("candidate_id"),
        "layer_id": record.get("layer_id"),
        "candidate_source_type": source_type,
        "mutation_type": record.get("mutation_type") or ("radius_0_baseline" if radius == 0 else "unknown_mutation"),
        "group_partition_id": record.get("group_partition_id") or _partition_hash(groups),
        "inter_edge_matching_id": record.get("inter_edge_matching_id") or _matching_hash(inter_edges),
        "candidate_edge_set_hash": _edge_set_hash(edge_list),
        "edge_list": edge_list,
        "groups": groups,
        "inter_edges": inter_edges,
        "feature_summary": record.get("feature_summary", {}),
        "verify_is_legal": True,
        "cpsat_status": record.get("cpsat_status") or record.get("status") or "OPTIMAL",
        "selected_route_count": record.get("selected_route_count"),
        "source_file": str(source_file),
        "source_line": source_line,
    }


def _dedupe_initial_legal_records(records: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    seed_records: list[dict[str, Any]] = []
    legal_records: list[dict[str, Any]] = []
    seen = set()
    for record in records:
        edge_hash = _edge_set_hash(record.get("edge_list", []))
        if edge_hash in seen:
            continue
        seen.add(edge_hash)
        normalized = dict(record)
        normalized["candidate_edge_set_hash"] = edge_hash
        if normalized.get("candidate_source_type") == "seed":
            seed_records.append(normalized)
        legal_records.append(normalized)
    return seed_records, legal_records


def _edge_options_for_pair(groups: Sequence[Sequence[int]], pair: GroupPair) -> list[Edge]:
    left_group, right_group = pair
    options = [
        _normalize_edge((left_node, right_node))
        for left_node in groups[left_group]
        for right_node in groups[right_group]
        if _edge_length((left_node, right_node)) in {10, 20, 30}
    ]
    return sorted(options, key=lambda edge: (_edge_length(edge), edge))


def _candidate_sort_key(candidate: Mapping[str, Any], legal_edge_counts: Counter[str], seen_edge_sets: set[str]) -> tuple[Any, ...]:
    metrics = _coverage_metrics(candidate.get("edge_list", []), legal_edge_counts)
    edge_hash = _edge_set_hash(candidate.get("edge_list", []))
    feature = candidate.get("feature_summary", {})
    return (
        edge_hash in seen_edge_sets,
        -metrics["uncovered_edges_hit_count"],
        -metrics["newly_covered_edge_count"],
        abs(int(feature.get("inter_edge_total_length", 0)) - 70),
        int(feature.get("edge_length_histogram", {}).get("30", 0)),
        int(candidate.get("difficulty_score", 0)),
        str(candidate.get("inter_edge_matching_id", "")),
    )


def _candidate_trial_base(candidate: Mapping[str, Any], legal_edge_counts: Counter[str], *, duplicate_edge_set: bool) -> dict[str, Any]:
    edge_list = candidate.get("edge_list", [])
    return {
        "candidate_id": candidate.get("candidate_id"),
        "candidate_source_type": candidate.get("candidate_source_type"),
        "mutation_type": candidate.get("mutation_type"),
        "group_partition_id": candidate.get("group_partition_id"),
        "inter_edge_matching_id": candidate.get("inter_edge_matching_id"),
        "candidate_edge_set_hash": _edge_set_hash(edge_list),
        "duplicate_edge_set": duplicate_edge_set,
        "duplicate_layer": duplicate_edge_set,
        "edge_list": edge_list,
        "groups": candidate.get("groups", []),
        "inter_edges": candidate.get("inter_edges", []),
        "feature_summary": candidate.get("feature_summary", {}),
        **_coverage_metrics(edge_list, legal_edge_counts),
    }


def _coverage_metrics(edge_list: Sequence[Sequence[int]], legal_edge_counts: Counter[str]) -> dict[str, Any]:
    edge_keys = {_edge_key(_normalize_edge(edge)) for edge in edge_list}
    uncovered_hits = sorted(edge for edge in edge_keys if legal_edge_counts.get(edge, 0) == 0)
    after_count = len(set(legal_edge_counts) | edge_keys)
    return {
        "newly_covered_edge_count": len(uncovered_hits),
        "uncovered_edges_hit_count": len(uncovered_hits),
        "uncovered_edges_hit": uncovered_hits,
        "legal_edge_coverage_ratio_after_add": after_count / len(K16_EDGE_LIST),
    }


def _add_record_to_coverage(record: Mapping[str, Any], edge_counts: Counter[str]) -> list[str]:
    newly_covered = []
    for edge in record.get("edge_list", []):
        edge_key = _edge_key(_normalize_edge(edge))
        if edge_counts.get(edge_key, 0) == 0:
            newly_covered.append(edge_key)
        edge_counts[edge_key] += 1
    return newly_covered


def _edge_counts(records: Sequence[Mapping[str, Any]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for record in records:
        for edge in record.get("edge_list", []):
            counts[_edge_key(_normalize_edge(edge))] += 1
    return counts


def _best_profile_assignment_by_coverage(legal_records: Sequence[Mapping[str, Any]]) -> str | None:
    counts: Counter[str] = Counter()
    for record in legal_records:
        if record.get("candidate_source_type") == "seed":
            continue
        counts[str(record.get("inter_edge_matching_id"))] += int(record.get("newly_covered_edge_count", 0))
    return counts.most_common(1)[0][0] if counts else None


def _find_exact_cover(legal_records: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]] | None:
    target = _all_edge_keys()
    edge_sets = [
        {_edge_key(_normalize_edge(edge)) for edge in record.get("edge_list", [])}
        for record in legal_records
    ]

    def backtrack(start: int, selected: list[int], covered: set[str]) -> list[int] | None:
        if len(selected) == 4:
            return selected if covered == target else None
        if len(target - covered) > (4 - len(selected)) * 30:
            return None
        for index in range(start, len(edge_sets)):
            edges = edge_sets[index]
            if covered & edges:
                continue
            result = backtrack(index + 1, [*selected, index], covered | edges)
            if result is not None:
                return result
        return None

    selected = backtrack(0, [], set())
    return [legal_records[index] for index in selected] if selected else None


def _group_pairs() -> list[GroupPair]:
    return list(combinations(range(4), 2))


def _group_by_node(groups: Sequence[Sequence[int]]) -> dict[int, int]:
    return {int(node): group_index for group_index, group in enumerate(groups) for node in group}


def _group_pair_for_edge(edge: Sequence[int], group_by_node: Mapping[int, int]) -> GroupPair:
    left_group = int(group_by_node[int(edge[0])])
    right_group = int(group_by_node[int(edge[1])])
    return (left_group, right_group) if left_group <= right_group else (right_group, left_group)


def _partition_hash(groups: Sequence[Sequence[int]]) -> str:
    return "|".join(",".join(str(node) for node in group) for group in sorted(tuple(sorted(int(node) for node in group)) for group in groups))


def _matching_hash(inter_edges: Sequence[Sequence[int]]) -> str:
    return "|".join(_edge_key(_normalize_edge(edge)) for edge in sorted(_normalize_edge(edge) for edge in inter_edges))


def _edge_set_hash(edge_list: Sequence[Sequence[int]]) -> str:
    return "|".join(_edge_key(_normalize_edge(edge)) for edge in sorted(_normalize_edge(edge) for edge in edge_list))


def _clear_output_files(output_path: Path) -> None:
    for filename in [
        "summary.json",
        "legal_layers.jsonl",
        "failed_layers.jsonl",
        "candidate_trials.jsonl",
        "exact_cover_attempts.jsonl",
        "full_solution.json",
    ]:
        path = output_path / filename
        if path.exists():
            path.unlink()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _all_edge_keys() -> set[str]:
    return {_edge_key(edge) for edge in K16_EDGE_LIST}


def _edge_length(edge: Sequence[int]) -> int:
    return template._edge_length(edge)


def _edge_to_json(edge: Sequence[int]) -> list[int]:
    left, right = _normalize_edge(edge)
    return [left, right]


def _normalize_edge(edge: Sequence[int]) -> Edge:
    left, right = int(edge[0]), int(edge[1])
    return (left, right) if left <= right else (right, left)


def _edge_key(edge: Edge) -> str:
    return f"({edge[0]},{edge[1]})"


if __name__ == "__main__":
    main()
