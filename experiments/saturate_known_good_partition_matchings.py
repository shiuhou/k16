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


def run_saturation(
    *,
    known_good_file: str | Path = ROOT / "outputs" / "legal_layer_pool" / "calibration" / "known_good_layers.jsonl",
    output_dir: str | Path = ROOT / "outputs" / "legal_layer_pool" / "saturation",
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

    known_good_layers = template.read_known_good_layers(known_good_file)
    partitions = extract_known_good_partitions(known_good_layers)
    candidates = generate_matching_candidates(partitions, max_candidates=max_candidates, seed=seed)
    config = template.build_solver_config("medium", time_limit_per_layer=time_limit_per_layer)

    legal_layers_path = output_path / "legal_layers.jsonl"
    failed_layers_path = output_path / "failed_layers.jsonl"
    candidate_trials_path = output_path / "candidate_trials.jsonl"
    exact_cover_attempts_path = output_path / "exact_cover_attempts.jsonl"

    existing_legal = _read_jsonl(legal_layers_path) if resume else []
    existing_failed = _read_jsonl(failed_layers_path) if resume else []
    existing_trials = _read_jsonl(candidate_trials_path) if resume else []
    seen_edge_sets = {str(record.get("candidate_edge_set_hash") or _edge_set_hash(record.get("edge_list", []))) for record in existing_legal}

    legal_records: list[dict[str, Any]] = list(existing_legal)
    failed_records: list[dict[str, Any]] = list(existing_failed)
    trial_records: list[dict[str, Any]] = list(existing_trials)
    if not resume:
        legal_layers_path.write_text("", encoding="utf-8")
        failed_layers_path.write_text("", encoding="utf-8")
        candidate_trials_path.write_text("", encoding="utf-8")
        exact_cover_attempts_path.write_text("", encoding="utf-8")

    legal_edge_counts: Counter[str] = Counter()
    if not resume:
        with legal_layers_path.open("a", encoding="utf-8") as legal_file:
            for record in _seed_legal_records(known_good_layers):
                edge_hash = _edge_set_hash(record["edge_list"])
                if edge_hash in seen_edge_sets:
                    continue
                seen_edge_sets.add(edge_hash)
                _add_record_to_coverage(record, legal_edge_counts)
                legal_records.append(record)
                legal_file.write(json.dumps(record, sort_keys=True) + "\n")
    else:
        for record in legal_records:
            _add_record_to_coverage(record, legal_edge_counts)

    routed_count = 0
    exact_cover_attempt_count = len(_read_jsonl(exact_cover_attempts_path))
    found_full_solution = (output_path / "full_solution.json").exists()

    with (
        legal_layers_path.open("a", encoding="utf-8") as legal_file,
        failed_layers_path.open("a", encoding="utf-8") as failed_file,
        candidate_trials_path.open("a", encoding="utf-8") as trials_file,
        exact_cover_attempts_path.open("a", encoding="utf-8") as exact_file,
    ):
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
                seen_edge_sets.add(edge_hash)
                newly_covered = _add_record_to_coverage(record, legal_edge_counts)
                record["newly_covered_edge_count"] = len(newly_covered)
                record["uncovered_edges_hit_count"] = len(newly_covered)
                record["legal_edge_coverage_ratio_after_add"] = len(legal_edge_counts) / len(K16_EDGE_LIST)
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
                        "selected_layer_ids": [record.get("layer_id") for record in exact_solution] if exact_solution else [],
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
        known_good_partition_count=len(partitions),
        candidate_matching_count=len(candidates),
        legal_records=legal_records,
        failed_records=failed_records,
        trial_records=trial_records,
        exact_cover_attempt_count=exact_cover_attempt_count,
        found_full_solution=found_full_solution,
    )
    (output_path / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def extract_known_good_partitions(known_good_layers: Sequence[Mapping[str, Any]]) -> list[list[Group]]:
    partitions: list[list[Group]] = []
    seen: set[str] = set()
    for layer in known_good_layers:
        groups = [tuple(sorted(int(node) for node in group)) for group in layer.get("groups", [])]
        partition = sorted(groups)
        partition_id = _group_partition_id(partition)
        if partition_id in seen:
            continue
        seen.add(partition_id)
        partitions.append(partition)
    return partitions


def generate_matching_candidates(
    partitions: Sequence[Sequence[Sequence[int]]],
    *,
    max_candidates: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    for partition_index, groups in enumerate(partitions):
        matchings = template._balanced_inter_edge_matchings(groups, max_matchings=max_candidates, rng=rng)
        for matching_index, inter_edges in enumerate(matchings):
            candidate = template._build_candidate(
                source_transform=f"known_good_partition_{partition_index}",
                radius=1,
                mutation_steps=[f"known_good_partition_balanced_matching:{partition_index}:{matching_index}"],
                groups=groups,
                inter_edges=inter_edges,
                candidate_source_type="known_good_partition_matching",
                mutation_type="known_good_partition_balanced_matching",
                group_partition_id=f"known_good_partition_{partition_index}",
                inter_edge_matching_id=f"known_good_partition_{partition_index}_matching_{matching_index}",
                require_quotient_k4=True,
            )
            if not template._fast_structural_check(candidate)["valid"]:
                continue
            edge_hash = _edge_set_hash(candidate["edge_list"])
            if edge_hash in seen:
                continue
            seen.add(edge_hash)
            candidates.append(candidate)
    candidates.sort(key=lambda candidate: (candidate["difficulty_score"], candidate["group_partition_id"], candidate["inter_edge_matching_id"]))
    for candidate_id, candidate in enumerate(candidates[:max_candidates]):
        candidate["candidate_id"] = candidate_id
        candidate["layer_id"] = candidate_id
    return candidates[:max_candidates]


def build_summary(
    *,
    output_dir: Path,
    known_good_partition_count: int,
    candidate_matching_count: int,
    legal_records: Sequence[Mapping[str, Any]],
    failed_records: Sequence[Mapping[str, Any]],
    trial_records: Sequence[Mapping[str, Any]],
    exact_cover_attempt_count: int,
    found_full_solution: bool,
) -> dict[str, Any]:
    legal_edge_counts = _edge_counts(legal_records)
    seed_legal_count = sum(1 for record in legal_records if record.get("candidate_source_type") == "seed")
    mutated_legal_count = sum(1 for record in legal_records if record.get("candidate_source_type") != "seed")
    failure_histogram = Counter(str(record.get("failure_type")) for record in failed_records if record.get("failure_type"))
    unique_legal_edge_count = len(legal_edge_counts)
    best_partition = _best_partition_by_coverage(legal_records)
    return {
        "output_dir": str(output_dir),
        "known_good_partition_count": known_good_partition_count,
        "candidate_matching_count": candidate_matching_count,
        "tested_layer_count": sum(1 for record in trial_records if record.get("cpsat_status") != "SKIPPED_DUPLICATE_EDGE_SET"),
        "legal_layer_count": len(legal_records),
        "seed_legal_count": seed_legal_count,
        "mutated_legal_count": mutated_legal_count,
        "unique_legal_layer_count": len({_edge_set_hash(record.get("edge_list", [])) for record in legal_records}),
        "unique_legal_edge_count": unique_legal_edge_count,
        "legal_edge_coverage_ratio": unique_legal_edge_count / len(K16_EDGE_LIST),
        "newly_covered_edge_count_total": max(0, unique_legal_edge_count - _seed_unique_edge_count(legal_records)),
        "uncovered_edges": sorted(_all_edge_keys() - set(legal_edge_counts)),
        "overrepresented_edges": [
            {"edge": edge, "count": count}
            for edge, count in sorted(legal_edge_counts.items())
            if count > 1
        ],
        "failure_type_histogram": dict(sorted(failure_histogram.items())),
        "best_partition_by_coverage": best_partition,
        "coverage_stalled": mutated_legal_count == 0 or unique_legal_edge_count < len(K16_EDGE_LIST),
        "exact_cover_possible_by_coverage": unique_legal_edge_count == len(K16_EDGE_LIST) and len(legal_records) >= 4,
        "exact_cover_attempt_count": exact_cover_attempt_count,
        "found_full_solution": found_full_solution,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Saturate balanced inter-edge matchings for known-good K4 partitions.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-candidates", type=int, default=None)
    parser.add_argument("--max-routed-layers", type=int, default=None)
    parser.add_argument("--time-limit-per-layer", type=float, default=None)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "legal_layer_pool" / "saturation")
    parser.add_argument("--known-good-file", type=Path, default=ROOT / "outputs" / "legal_layer_pool" / "calibration" / "known_good_layers.jsonl")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def main(args: argparse.Namespace | None = None) -> dict[str, Any]:
    parsed = args or parse_args()
    quick = bool(parsed.quick)
    return run_saturation(
        known_good_file=parsed.known_good_file,
        output_dir=parsed.output_dir,
        seed=parsed.seed,
        max_candidates=parsed.max_candidates if parsed.max_candidates is not None else (300 if quick else 2000),
        max_routed_layers=parsed.max_routed_layers if parsed.max_routed_layers is not None else (150 if quick else 1000),
        time_limit_per_layer=parsed.time_limit_per_layer if parsed.time_limit_per_layer is not None else (15 if quick else 30),
        resume=parsed.resume,
    )


def _seed_legal_records(known_good_layers: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    records = []
    for index, layer in enumerate(known_good_layers):
        if not layer.get("verify_is_legal"):
            continue
        edge_list = layer.get("edge_list", [])
        record = {
            "candidate_id": f"seed_{index}",
            "layer_id": f"seed_{index}",
            "candidate_source_type": "seed",
            "mutation_type": "seed_known_good",
            "group_partition_id": _group_partition_id(layer.get("groups", [])),
            "inter_edge_matching_id": _inter_edge_matching_id(layer.get("inter_edges", [])),
            "candidate_edge_set_hash": _edge_set_hash(edge_list),
            "duplicate_layer": False,
            "duplicate_edge_set": False,
            "edge_list": edge_list,
            "groups": layer.get("groups", []),
            "inter_edges": layer.get("inter_edges", []),
            "feature_summary": layer.get("feature_summary", {}),
            "structure_check_status": "SEED_KNOWN_GOOD",
            "planarity_status": layer.get("planarity", {}).get("is_planar", True),
            "cpsat_status": layer.get("cpsat_status", layer.get("status", "OPTIMAL")),
            "verify_is_legal": True,
            "failure_type": None,
            "newly_covered_edge_count": 0,
            "uncovered_edges_hit_count": 0,
            "legal_edge_coverage_ratio_after_add": 0.0,
            "solve_time": layer.get("solve_time", 0.0),
        }
        records.append(record)
    return records


def _candidate_sort_key(candidate: Mapping[str, Any], legal_edge_counts: Counter[str], seen_edge_sets: set[str]) -> tuple[Any, ...]:
    edge_hash = _edge_set_hash(candidate.get("edge_list", []))
    metrics = _coverage_metrics(candidate.get("edge_list", []), legal_edge_counts)
    feature = candidate.get("feature_summary", {})
    return (
        edge_hash in seen_edge_sets,
        -metrics["uncovered_edges_hit_count"],
        -metrics["newly_covered_edge_count"],
        abs(int(feature.get("inter_edge_total_length", 0)) - 60),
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
        "edge_list": edge_list,
        "groups": candidate.get("groups", []),
        "inter_edges": candidate.get("inter_edges", []),
        "feature_summary": candidate.get("feature_summary", {}),
        "candidate_edge_set_hash": _edge_set_hash(edge_list),
        "duplicate_layer": duplicate_edge_set,
        "duplicate_edge_set": duplicate_edge_set,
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


def _seed_unique_edge_count(legal_records: Sequence[Mapping[str, Any]]) -> int:
    return len(_edge_counts([record for record in legal_records if record.get("candidate_source_type") == "seed"]))


def _best_partition_by_coverage(legal_records: Sequence[Mapping[str, Any]]) -> str | None:
    coverage: Counter[str] = Counter()
    for record in legal_records:
        if record.get("candidate_source_type") == "seed":
            continue
        coverage[str(record.get("group_partition_id"))] += int(record.get("newly_covered_edge_count", 0))
    return coverage.most_common(1)[0][0] if coverage else None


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


def _group_partition_id(groups: Sequence[Sequence[int]]) -> str:
    return "|".join(",".join(str(node) for node in group) for group in sorted(tuple(sorted(int(node) for node in group)) for group in groups))


def _inter_edge_matching_id(inter_edges: Sequence[Sequence[int]]) -> str:
    return "|".join(f"{edge[0]}-{edge[1]}" for edge in sorted(_normalize_edge(edge) for edge in inter_edges))


def _edge_set_hash(edge_list: Sequence[Sequence[int]]) -> str:
    return "|".join(_edge_key(_normalize_edge(edge)) for edge in sorted(_normalize_edge(edge) for edge in edge_list))


def _all_edge_keys() -> set[str]:
    return {_edge_key(edge) for edge in K16_EDGE_LIST}


def _normalize_edge(edge: Sequence[int]) -> Edge:
    left, right = int(edge[0]), int(edge[1])
    return (left, right) if left <= right else (right, left)


def _edge_key(edge: Edge) -> str:
    return f"({edge[0]},{edge[1]})"


if __name__ == "__main__":
    main()
