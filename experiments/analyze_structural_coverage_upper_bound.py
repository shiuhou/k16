from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import generate_template_legal_layers as template  # noqa: E402
from experiments import saturate_successful_quotient_profiles as profile_sat  # noqa: E402
from k16_router.planarity import check_layer_planarity  # noqa: E402
from k16_router.problem import GRID_COORDS, K16_EDGE_LIST  # noqa: E402

Edge = tuple[int, int]
Group = tuple[int, int, int, int]

DEFAULT_KNOWN_GOOD = ROOT / "outputs" / "legal_layer_pool" / "calibration" / "known_good_layers.jsonl"
DEFAULT_EXTRA_LEGAL_FILES = [
    ROOT / "outputs" / "overnight" / "gated_degree_preserving_smoke_20260706_140119" / "legal_layers.jsonl",
    ROOT / "outputs" / "overnight" / "gated_degree_preserving_smoke_20260706_140119" / "gate3_long_pool" / "legal_layers.jsonl",
    ROOT / "outputs" / "overnight" / "gated_degree_preserving_smoke_20260706_140119" / "gate1_template_quick" / "layer_pool_trials.jsonl",
    ROOT / "outputs" / "overnight" / "gated_c64_smoke" / "legal_layers.jsonl",
    ROOT / "outputs" / "legal_layer_pool" / "profile_saturation" / "legal_layers.jsonl",
]
SUCCESSFUL_PROFILE = [0, 0, 1, 1, 2, 2]


def run_structural_coverage_analysis(
    *,
    known_good_file: str | Path = DEFAULT_KNOWN_GOOD,
    extra_legal_files: Sequence[str | Path] | None = None,
    output_dir: str | Path = ROOT / "outputs" / "legal_layer_pool" / "structural_coverage",
    sorted_profiles: Sequence[Sequence[int]] = (SUCCESSFUL_PROFILE,),
    max_candidates: int = 50_000,
    max_matchings_per_assignment: int = 2_000,
    seed: int = 0,
) -> dict[str, Any]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    structural_path = output_path / "structural_candidates.jsonl"
    planar_path = output_path / "planar_structural_candidates.jsonl"
    structural_path.write_text("", encoding="utf-8")
    planar_path.write_text("", encoding="utf-8")

    legal_records = load_successful_legal_records(
        known_good_file=known_good_file,
        extra_legal_files=DEFAULT_EXTRA_LEGAL_FILES if extra_legal_files is None else extra_legal_files,
    )
    deduped_legal_records = dedupe_records_by_edge_set(legal_records)
    legal_edge_counts = edge_counts(deduped_legal_records)
    current_legal_edges = set(legal_edge_counts)
    partitions = extract_group_partitions(deduped_legal_records)
    candidates = generate_structural_candidates(
        partitions,
        sorted_profiles=sorted_profiles,
        max_candidates=max_candidates,
        max_matchings_per_assignment=max_matchings_per_assignment,
        seed=seed,
    )

    raw_candidate_count = len(candidates)
    unique_records: list[dict[str, Any]] = []
    planar_records: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    reachable_edges = set(current_legal_edges)
    planar_reachable_edges = set(current_legal_edges)
    partition_coverage: dict[str, set[str]] = defaultdict(set)
    assignment_coverage: dict[str, set[str]] = defaultdict(set)

    with structural_path.open("a", encoding="utf-8") as structural_file, planar_path.open("a", encoding="utf-8") as planar_file:
        for candidate in candidates:
            edge_hash = edge_set_hash(candidate["edge_list"])
            if edge_hash in seen_hashes:
                continue
            seen_hashes.add(edge_hash)
            record = structural_candidate_record(candidate, current_legal_edges=current_legal_edges)
            unique_records.append(record)
            reachable_edges.update(record["edge_keys"])
            partition_coverage[str(record["group_partition_id"])].update(record["newly_coverable_edges"])
            assignment_coverage[str(record["profile_assignment_id"])].update(record["newly_coverable_edges"])
            structural_file.write(json.dumps(record, sort_keys=True) + "\n")

            if record["planarity_status"]["is_planar"]:
                planar_records.append(record)
                planar_reachable_edges.update(record["edge_keys"])
                planar_file.write(json.dumps(record, sort_keys=True) + "\n")

    summary = build_summary(
        output_dir=output_path,
        legal_records=deduped_legal_records,
        partitions=partitions,
        sorted_profiles=sorted_profiles,
        raw_candidate_count=raw_candidate_count,
        unique_records=unique_records,
        planar_records=planar_records,
        reachable_edges=reachable_edges,
        planar_reachable_edges=planar_reachable_edges,
        partition_coverage=partition_coverage,
        assignment_coverage=assignment_coverage,
        max_candidates=max_candidates,
        max_matchings_per_assignment=max_matchings_per_assignment,
    )
    (output_path / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def load_successful_legal_records(
    *,
    known_good_file: str | Path = DEFAULT_KNOWN_GOOD,
    extra_legal_files: Sequence[str | Path] | None = None,
) -> list[dict[str, Any]]:
    records = profile_sat._load_legal_records(Path(known_good_file), dataset="known_good")
    for index, path_like in enumerate(extra_legal_files or []):
        path = Path(path_like)
        if not path.exists():
            continue
        records.extend(profile_sat._load_legal_records(path, dataset=f"successful_{index}"))
    return records


def dedupe_records_by_edge_set(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for record in records:
        edge_hash = edge_set_hash(record.get("edge_list", []))
        if edge_hash in seen:
            continue
        seen.add(edge_hash)
        normalized = dict(record)
        normalized["candidate_edge_set_hash"] = edge_hash
        deduped.append(normalized)
    return deduped


def extract_group_partitions(records: Sequence[Mapping[str, Any]]) -> list[list[Group]]:
    return profile_sat.extract_group_partitions(records)


def extract_sorted_quotient_profiles(records: Sequence[Mapping[str, Any]]) -> list[list[int]]:
    profiles = {
        tuple(profile_sat.sorted_quotient_profile(record.get("groups", []), record.get("inter_edges", [])))
        for record in records
    }
    return [list(profile) for profile in sorted(profiles)]


def generate_structural_candidates(
    partitions: Sequence[Sequence[Sequence[int]]],
    *,
    sorted_profiles: Sequence[Sequence[int]],
    max_candidates: int,
    max_matchings_per_assignment: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    for partition_index, groups in enumerate(partitions):
        for profile in sorted_profiles:
            assignments = profile_sat.profile_assignments(profile)
            for assignment_index, assignment in enumerate(assignments):
                if len(candidates) >= max_candidates:
                    break
                matchings = profile_sat.enumerate_inter_edge_matchings(
                    groups,
                    assignment,
                    max_matchings=max_matchings_per_assignment,
                    rng=rng,
                )
                for matching_index, inter_edges in enumerate(matchings):
                    if len(candidates) >= max_candidates:
                        break
                    candidate = template._build_candidate(
                        source_transform=f"structural_partition_{partition_index}",
                        radius=1,
                        mutation_steps=[f"structural_successful_profile:{profile}:{assignment_index}:{matching_index}"],
                        groups=groups,
                        inter_edges=inter_edges,
                        candidate_source_type="structural_successful_profile_matching",
                        mutation_type="structural_successful_profile_matching",
                        group_partition_id=profile_sat._partition_hash(groups),
                        inter_edge_matching_id=profile_sat._matching_hash(inter_edges),
                        require_quotient_k4=False,
                    )
                    checks = template._fast_structural_check(candidate)
                    if not checks["valid"] or checks["quotient_pair_count_profile"] != list(profile):
                        continue
                    edge_hash = edge_set_hash(candidate["edge_list"])
                    if edge_hash in seen:
                        continue
                    seen.add(edge_hash)
                    candidate["candidate_id"] = len(candidates)
                    candidate["layer_id"] = len(candidates)
                    candidate["profile_assignment_id"] = profile_assignment_id(assignment)
                    candidate["profile_assignment_index"] = assignment_index
                    candidate["group_partition_index"] = partition_index
                    candidate["structural_checks"] = checks
                    candidates.append(candidate)
            if len(candidates) >= max_candidates:
                break
        if len(candidates) >= max_candidates:
            break
    candidates.sort(
        key=lambda candidate: (
            int(candidate["feature_summary"].get("inter_edge_total_length", 0)),
            int(candidate.get("difficulty_score", 0)),
            str(candidate.get("profile_assignment_id", "")),
            str(candidate.get("inter_edge_matching_id", "")),
        )
    )
    for candidate_id, candidate in enumerate(candidates):
        candidate["candidate_id"] = candidate_id
        candidate["layer_id"] = candidate_id
    return candidates


def structural_candidate_record(candidate: Mapping[str, Any], *, current_legal_edges: set[str]) -> dict[str, Any]:
    edge_list = [edge_to_json(edge) for edge in candidate.get("edge_list", [])]
    edge_keys = sorted(edge_key(normalize_edge(edge)) for edge in edge_list)
    feature_summary = dict(candidate.get("feature_summary", {}))
    planarity = check_layer_planarity(edge_list, nodes=range(len(GRID_COORDS)))
    group_by_node = profile_sat._group_by_node(candidate.get("groups", []))
    labeled_counts = profile_sat.quotient_pair_counts(candidate.get("inter_edges", []), group_by_node)
    newly_coverable = sorted(set(edge_keys) - current_legal_edges)
    return {
        "candidate_id": candidate.get("candidate_id"),
        "layer_id": candidate.get("layer_id"),
        "candidate_source_type": candidate.get("candidate_source_type"),
        "mutation_type": candidate.get("mutation_type"),
        "group_partition_id": candidate.get("group_partition_id"),
        "group_partition_index": candidate.get("group_partition_index"),
        "profile_assignment_id": candidate.get("profile_assignment_id"),
        "profile_assignment_index": candidate.get("profile_assignment_index"),
        "inter_edge_matching_id": candidate.get("inter_edge_matching_id"),
        "edge_set_hash": edge_set_hash(edge_list),
        "edge_keys": edge_keys,
        "edge_list": edge_list,
        "groups": [[int(node) for node in group] for group in candidate.get("groups", [])],
        "inter_edges": [edge_to_json(edge) for edge in candidate.get("inter_edges", [])],
        "sorted_quotient_profile": profile_sat.sorted_quotient_profile(candidate.get("groups", []), candidate.get("inter_edges", [])),
        "labeled_quotient_profile": {f"{pair[0]}-{pair[1]}": int(labeled_counts.get(pair, 0)) for pair in profile_sat._group_pairs()},
        "feature_summary": feature_summary,
        "planarity_status": planarity,
        "same_row_edge_count": int(feature_summary.get("same_row_edge_count", 0)),
        "same_col_edge_count": int(feature_summary.get("same_col_edge_count", 0)),
        "long_same_row_edge_count": int(feature_summary.get("long_same_row_edge_count", 0)),
        "long_same_col_edge_count": int(feature_summary.get("long_same_col_edge_count", 0)),
        "total_manhattan_length": int(feature_summary.get("total_manhattan_length", 0)),
        "inter_edge_total_length": int(feature_summary.get("inter_edge_total_length", 0)),
        "group_bounding_box_area": int(feature_summary.get("group_bounding_box_area", 0)),
        "estimated_vertex_pressure": int(template._estimated_vertex_pressure(feature_summary)),
        "newly_coverable_edges": newly_coverable,
        "newly_coverable_edge_count": len(newly_coverable),
        "structural_checks": candidate.get("structural_checks") or template._fast_structural_check(candidate),
    }


def build_summary(
    *,
    output_dir: Path,
    legal_records: Sequence[Mapping[str, Any]],
    partitions: Sequence[Sequence[Sequence[int]]],
    sorted_profiles: Sequence[Sequence[int]],
    raw_candidate_count: int,
    unique_records: Sequence[Mapping[str, Any]],
    planar_records: Sequence[Mapping[str, Any]],
    reachable_edges: set[str],
    planar_reachable_edges: set[str],
    partition_coverage: Mapping[str, set[str]],
    assignment_coverage: Mapping[str, set[str]],
    max_candidates: int,
    max_matchings_per_assignment: int,
) -> dict[str, Any]:
    all_edges = all_edge_keys()
    current_legal_edges = set(edge_counts(legal_records))
    structurally_unreachable = sorted(all_edges - reachable_edges)
    planar_unreachable = sorted(all_edges - planar_reachable_edges)
    return {
        "output_dir": str(output_dir),
        "input_legal_layer_count": len(legal_records),
        "known_good_partition_count": len(partitions),
        "successful_profile_set": [list(profile) for profile in sorted_profiles],
        "max_candidates": max_candidates,
        "max_matchings_per_assignment": max_matchings_per_assignment,
        "structural_candidate_count": raw_candidate_count,
        "unique_structural_candidate_count": len(unique_records),
        "structurally_reachable_edge_count": len(reachable_edges),
        "structurally_reachable_edge_ratio": len(reachable_edges) / len(K16_EDGE_LIST),
        "structurally_unreachable_edges": structurally_unreachable,
        "planar_structural_candidate_count": len(planar_records),
        "planar_reachable_edge_count": len(planar_reachable_edges),
        "planar_reachable_edge_ratio": len(planar_reachable_edges) / len(K16_EDGE_LIST),
        "planar_unreachable_edges": planar_unreachable,
        "current_legal_edge_count": len(current_legal_edges),
        "potential_new_edges_if_all_structural_worked": len(reachable_edges - current_legal_edges),
        "potential_new_edges_if_all_planar_structural_worked": len(planar_reachable_edges - current_legal_edges),
        "best_profile_assignment_by_structural_coverage": best_coverage_key(assignment_coverage),
        "best_partition_by_structural_coverage": best_coverage_key(partition_coverage),
        "planarity_histogram": dict(sorted(Counter("PLANAR" if record["planarity_status"]["is_planar"] else "NON_PLANAR" for record in unique_records).items())),
        "feature_ranges": feature_ranges(record.get("feature_summary", {}) for record in unique_records),
        "coverage_stalled_against_current_legal_pool": len(reachable_edges) == len(current_legal_edges),
    }


def edge_counts(records: Sequence[Mapping[str, Any]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for record in records:
        for edge in record.get("edge_list", []):
            counts[edge_key(normalize_edge(edge))] += 1
    return counts


def feature_ranges(features: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    keys = [
        "same_row_edge_count",
        "same_col_edge_count",
        "long_same_row_edge_count",
        "long_same_col_edge_count",
        "total_manhattan_length",
        "inter_edge_total_length",
        "group_bounding_box_area",
    ]
    ranges: dict[str, dict[str, int]] = {}
    feature_list = list(features)
    for key in keys:
        values = [int(feature.get(key, 0)) for feature in feature_list]
        ranges[key] = {"min": min(values), "max": max(values)} if values else {"min": 0, "max": 0}
    return ranges


def best_coverage_key(coverage: Mapping[str, set[str]]) -> dict[str, Any] | None:
    if not coverage:
        return None
    key, edges = max(coverage.items(), key=lambda item: (len(item[1]), item[0]))
    return {"id": key, "new_edge_count": len(edges), "new_edges": sorted(edges)}


def profile_assignment_id(assignment: Mapping[tuple[int, int], int]) -> str:
    return "|".join(f"{pair[0]}-{pair[1]}:{int(count)}" for pair, count in sorted(assignment.items()))


def all_edge_keys() -> set[str]:
    return {edge_key(edge) for edge in K16_EDGE_LIST}


def edge_set_hash(edge_list: Sequence[Sequence[int]]) -> str:
    return "|".join(edge_key(normalize_edge(edge)) for edge in sorted(normalize_edge(edge) for edge in edge_list))


def normalize_edge(edge: Sequence[int]) -> Edge:
    left, right = int(edge[0]), int(edge[1])
    return (left, right) if left <= right else (right, left)


def edge_to_json(edge: Sequence[int]) -> list[int]:
    left, right = normalize_edge(edge)
    return [left, right]


def edge_key(edge: Edge) -> str:
    return f"({edge[0]},{edge[1]})"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze structural coverage upper bound for successful quotient profile families.")
    parser.add_argument("--known-good-file", type=Path, default=DEFAULT_KNOWN_GOOD)
    parser.add_argument("--legal-file", action="append", dest="legal_files", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "legal_layer_pool" / "structural_coverage")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-candidates", type=int, default=50_000)
    parser.add_argument("--max-matchings-per-assignment", type=int, default=2_000)
    return parser.parse_args(argv)


def main(args: argparse.Namespace | None = None) -> dict[str, Any]:
    parsed = args or parse_args()
    return run_structural_coverage_analysis(
        known_good_file=parsed.known_good_file,
        extra_legal_files=parsed.legal_files if parsed.legal_files is not None else DEFAULT_EXTRA_LEGAL_FILES,
        output_dir=parsed.output_dir,
        max_candidates=parsed.max_candidates,
        max_matchings_per_assignment=parsed.max_matchings_per_assignment,
        seed=parsed.seed,
    )


if __name__ == "__main__":
    main()
