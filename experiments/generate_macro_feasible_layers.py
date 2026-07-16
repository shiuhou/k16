from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import generate_template_legal_layers as template  # noqa: E402
from experiments import route_planar_structural_candidates as structural  # noqa: E402
from experiments import scan_body_skeleton_feasibility as skeleton_scan  # noqa: E402
from experiments import saturate_successful_quotient_profiles as profile_sat  # noqa: E402
from k16_router.planarity import check_layer_planarity  # noqa: E402
from k16_router.problem import GRID_COORDS, K16_EDGE_LIST  # noqa: E402

Edge = tuple[int, int]
Group = tuple[int, int, int, int]

DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "legal_layer_pool" / "macro_guided"
DEFAULT_LEGAL_LAYER_FILES = structural.DEFAULT_LEGAL_LAYER_FILES


def run_macro_guided_generation(
    *,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    seed: int = 0,
    max_candidates: int = 300,
    quick: bool = False,
    route_feasible: bool = True,
    max_skeletons_per_edge: int = 20,
) -> dict[str, Any]:
    del quick
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    generated_path = output_path / "generated_candidates.jsonl"
    feasible_path = output_path / "macro_feasible_candidates.jsonl"
    near_path = output_path / "macro_near_feasible_candidates.jsonl"
    infeasible_path = output_path / "macro_infeasible_candidates.jsonl"
    for path in (generated_path, feasible_path, near_path, infeasible_path):
        path.write_text("", encoding="utf-8")

    candidates = generate_macro_guided_candidates(max_candidates=max_candidates, seed=seed)
    evaluated: list[dict[str, Any]] = []
    with (
        generated_path.open("a", encoding="utf-8") as generated_file,
        feasible_path.open("a", encoding="utf-8") as feasible_file,
        near_path.open("a", encoding="utf-8") as near_file,
        infeasible_path.open("a", encoding="utf-8") as infeasible_file,
    ):
        for candidate in candidates:
            record = evaluate_macro_candidate(candidate, max_skeletons_per_edge=max_skeletons_per_edge)
            evaluated.append(record)
            _append_jsonl(generated_file, record)
            classification = skeleton_scan.classify_macro_result(record)
            if classification == "macro_feasible":
                _append_jsonl(feasible_file, record)
            elif classification == "macro_near_feasible":
                _append_jsonl(near_file, record)
            else:
                _append_jsonl(infeasible_file, record)

    route_candidates = [
        record for record in evaluated if skeleton_scan.classify_macro_result(record) in {"macro_feasible", "macro_near_feasible"}
    ]
    if route_candidates:
        routed_summary = route_macro_candidates(route_candidates, output_dir=output_path, route_feasible=route_feasible)
    else:
        routed_summary = _empty_routed_summary(output_path)
    summary = build_summary(
        generated_records=evaluated,
        routed_summary=routed_summary,
        current_legal_edges=set(structural.edge_counts(structural.load_legal_pool(DEFAULT_LEGAL_LAYER_FILES))),
        output_dir=output_path,
    )
    (output_path / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def generate_macro_guided_candidates(*, max_candidates: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    partitions = generate_group_partitions(rng=rng)
    candidates: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    strategy_limits = {
        "compact_2x2_partition_variants": max(1, max_candidates // 5),
        "mixed_compact_partition": max(1, max_candidates // 5),
        "low_body_pressure_partition": max(1, max_candidates // 5),
        "macro_diverse_inter_edges": max(1, max_candidates // 5),
        "coverage_targeted_inter_edges": max(1, max_candidates // 5),
    }
    current_legal_edges = set(structural.edge_counts(structural.load_legal_pool(DEFAULT_LEGAL_LAYER_FILES)))

    for strategy, limit in strategy_limits.items():
        added = 0
        ordered_partitions = order_partitions_for_strategy(partitions, strategy)
        for partition_index, groups in enumerate(ordered_partitions):
            matchings = enumerate_inter_edge_matchings_for_strategy(
                groups,
                strategy=strategy,
                current_legal_edges=current_legal_edges,
                rng=rng,
                max_matchings=max(3, limit),
            )
            for matching_index, inter_edges in enumerate(matchings):
                candidate = build_candidate_from_groups_and_inter_edges(
                    groups=groups,
                    inter_edges=inter_edges,
                    strategy=strategy,
                    candidate_id=len(candidates),
                    group_partition_id=f"{strategy}_{partition_index}",
                    inter_edge_matching_id=f"{strategy}_{partition_index}_{matching_index}",
                )
                edge_hash = structural.edge_set_hash(candidate["edge_list"])
                if edge_hash in seen_hashes:
                    continue
                seen_hashes.add(edge_hash)
                candidates.append(candidate)
                added += 1
                if added >= limit or len(candidates) >= max_candidates:
                    break
            if added >= limit or len(candidates) >= max_candidates:
                break
        if len(candidates) >= max_candidates:
            break

    candidates.sort(key=lambda item: macro_guided_structural_sort_key(item, current_legal_edges))
    for candidate_id, candidate in enumerate(candidates[:max_candidates]):
        candidate["candidate_id"] = candidate_id
        candidate["layer_id"] = candidate_id
    return candidates[:max_candidates]


def generate_group_partitions(*, rng: random.Random) -> list[list[Group]]:
    partitions: list[list[Group]] = [
        [(0, 1, 4, 5), (2, 3, 6, 7), (8, 9, 12, 13), (10, 11, 14, 15)],
        [(0, 1, 2, 3), (4, 5, 8, 9), (6, 7, 10, 11), (12, 13, 14, 15)],
        [(0, 4, 8, 12), (1, 2, 5, 6), (3, 7, 10, 11), (9, 13, 14, 15)],
        [(0, 1, 4, 8), (2, 3, 6, 7), (5, 9, 12, 13), (10, 11, 14, 15)],
        [(0, 4, 5, 9), (1, 2, 6, 10), (3, 7, 11, 15), (8, 12, 13, 14)],
    ]
    compact_groups = [
        tuple(combo)
        for combo in combinations(range(16), 4)
        if group_bbox_area(combo) <= 600 and not group_is_line(combo)
    ]
    rng.shuffle(compact_groups)
    for first in compact_groups[:40]:
        remaining1 = set(range(16)) - set(first)
        for second in [group for group in compact_groups if set(group) <= remaining1][:10]:
            remaining2 = remaining1 - set(second)
            thirds = [group for group in compact_groups if set(group) <= remaining2]
            if not thirds:
                continue
            third = thirds[0]
            fourth = tuple(sorted(remaining2 - set(third)))
            if len(fourth) == 4 and group_bbox_area(fourth) <= 600 and not group_is_line(fourth):
                partitions.append([tuple(sorted(first)), tuple(sorted(second)), tuple(sorted(third)), tuple(sorted(fourth))])
                break
        if len(partitions) >= 30:
            break
    deduped: list[list[Group]] = []
    seen = set()
    for groups in partitions:
        key = tuple(sorted(tuple(sorted(group)) for group in groups))
        if key in seen:
            continue
        seen.add(key)
        deduped.append([tuple(group) for group in key])
    return deduped


def enumerate_inter_edge_matchings_for_strategy(
    groups: Sequence[Sequence[int]],
    *,
    strategy: str,
    current_legal_edges: set[str],
    rng: random.Random,
    max_matchings: int,
) -> list[list[Edge]]:
    options = [
        normalize_edge((left, right))
        for left_group, right_group in combinations(range(4), 2)
        for left in groups[left_group]
        for right in groups[right_group]
        if edge_length((left, right)) <= (40 if strategy == "coverage_targeted_inter_edges" else 30)
    ]
    options = sorted(set(options), key=lambda edge: inter_edge_sort_key(edge, strategy, current_legal_edges))
    if strategy == "macro_diverse_inter_edges":
        rng.shuffle(options)
        options.sort(key=lambda edge: (edge_body_midpoint_pressure(edge), edge_length(edge), edge))

    matchings: list[list[Edge]] = []
    seen = set()

    def backtrack(start_index: int, selected: list[Edge], used_nodes: set[int]) -> None:
        if len(matchings) >= max_matchings:
            return
        if len(selected) == 6:
            profile = quotient_profile(groups, selected)
            if profile not in ([0, 0, 1, 1, 2, 2], [1, 1, 1, 1, 1, 1]):
                return
            key = tuple(sorted(selected))
            if key in seen:
                return
            seen.add(key)
            matchings.append(sorted(selected))
            return
        for index in range(start_index, len(options)):
            edge = options[index]
            if edge[0] in used_nodes or edge[1] in used_nodes:
                continue
            if len(selected) >= 2 and strategy == "low_body_pressure_partition":
                mids = {edge_body_midpoint(e) for e in selected}
                if edge_body_midpoint(edge) in mids:
                    continue
            backtrack(index + 1, [*selected, edge], used_nodes | set(edge))

    backtrack(0, [], set())
    matchings.sort(key=lambda item: matching_sort_key(item, strategy, current_legal_edges))
    return matchings[:max_matchings]


def build_candidate_from_groups_and_inter_edges(
    *,
    groups: Sequence[Sequence[int]],
    inter_edges: Sequence[Sequence[int]],
    strategy: str,
    candidate_id: int,
    group_partition_id: str | None = None,
    inter_edge_matching_id: str | None = None,
) -> dict[str, Any]:
    candidate = template._build_candidate(
        source_transform=strategy,
        radius=0,
        mutation_steps=[strategy],
        groups=groups,
        inter_edges=inter_edges,
        candidate_source_type="macro_guided",
        mutation_type=strategy,
        group_partition_id=group_partition_id,
        inter_edge_matching_id=inter_edge_matching_id,
        require_quotient_k4=False,
    )
    candidate["candidate_id"] = candidate_id
    candidate["layer_id"] = candidate_id
    candidate["generator_strategy"] = strategy
    candidate["quotient_profile"] = quotient_profile(candidate["groups"], candidate["inter_edges"])
    candidate["estimated_body_pressure"] = int(candidate["feature_summary"].get("estimated_vertex_pressure", template._estimated_vertex_pressure(candidate["feature_summary"])))
    candidate["new_edge_coverage_count"] = 0
    return candidate


def evaluate_macro_candidate(candidate: Mapping[str, Any], *, max_skeletons_per_edge: int) -> dict[str, Any]:
    edge_list = [normalize_edge(edge) for edge in candidate.get("edge_list", [])]
    planarity = check_layer_planarity(edge_list, nodes=range(len(GRID_COORDS)))
    base = dict(candidate)
    base["planarity_status"] = planarity
    if not planarity.get("is_planar"):
        base.update(
            {
                "macro_status": "SKIPPED_NON_PLANAR",
                "macro_max_assignable_edge_count": 0,
                "macro_objective_score": 0,
            }
        )
        return base
    macro = skeleton_scan.run_macro_scan_for_candidate(
        base,
        max_skeletons_per_edge=max_skeletons_per_edge,
    )
    return {**base, **macro, "planarity_status": planarity}


def route_macro_candidates(
    candidates: Sequence[Mapping[str, Any]],
    *,
    output_dir: str | Path,
    route_feasible: bool = True,
) -> dict[str, Any]:
    output_path = Path(output_dir)
    routed_path = output_path / "routed_macro_candidates.jsonl"
    legal_path = output_path / "legal_layers.jsonl"
    failed_path = output_path / "failed_layers.jsonl"
    for path in (routed_path, legal_path, failed_path):
        path.write_text("", encoding="utf-8")
    selected = sorted(
        list(candidates),
        key=lambda item: (
            skeleton_scan.classify_macro_result(item) != "macro_feasible",
            -int(item.get("macro_max_assignable_edge_count", 0) or 0),
            -int(item.get("new_edge_coverage_count", 0) or 0),
        ),
    )[:40]
    if not route_feasible or not selected:
        return {
            "routed_candidate_count": 0,
            "legal_layer_count": 0,
            "unique_legal_edge_count_before": 40,
            "unique_legal_edge_count_after": 40,
            "newly_covered_edge_count_total": 0,
            "failure_type_histogram": {},
            "grid_vertices_only_infeasible_count": 0,
            "body_grid_edges_only_infeasible_count": 0,
            "best_generator_strategy_by_legal_count": {},
            "strict_verifier_passed": True,
        }
    temp_input = output_path / "_macro_route_input.jsonl"
    temp_input.write_text("".join(json.dumps(candidate, sort_keys=True) + "\n" for candidate in selected), encoding="utf-8")
    routed_dir = output_path / "_routed_macro"
    routed_summary = structural.run_targeted_structural_routing(
        planar_candidates_file=temp_input,
        legal_layer_files=DEFAULT_LEGAL_LAYER_FILES,
        output_dir=routed_dir,
        sample_size=len(selected),
        config_name="quick",
        pin_access_upgrade=True,
        terminal_stub_pattern_upgrade=True,
        body_entry_dispersion=True,
        body_channel_dispersion=True,
        coordinated_body_channel=True,
        body_skeleton_assignment=True,
        conflict_aware_pruning=True,
        max_routes_per_edge=16,
        time_limit_per_layer=2.0,
    )
    for src, dst in [
        (routed_dir / "routing_trials.jsonl", routed_path),
        (routed_dir / "legal_layers.jsonl", legal_path),
        (routed_dir / "failed_layers.jsonl", failed_path),
    ]:
        if src.exists():
            dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    legal_records = structural.read_jsonl(legal_path)
    return {
        "routed_candidate_count": int(routed_summary.get("tested_layer_count", 0) or 0),
        "legal_layer_count": int(routed_summary.get("legal_layer_count", 0) or 0),
        "unique_legal_edge_count_before": int(routed_summary.get("unique_legal_edge_count_before", 40) or 40),
        "unique_legal_edge_count_after": int(routed_summary.get("unique_legal_edge_count_after", 40) or 40),
        "newly_covered_edge_count_total": int(routed_summary.get("newly_covered_edge_count_total", 0) or 0),
        "failure_type_histogram": routed_summary.get("failure_type_histogram", {}),
        "grid_vertices_only_infeasible_count": int(routed_summary.get("grid_vertices_only_infeasible_count", 0) or 0),
        "body_grid_edges_only_infeasible_count": int(routed_summary.get("body_grid_edges_only_infeasible_count", 0) or 0),
        "best_generator_strategy_by_legal_count": dict(Counter(record.get("generator_strategy", "") for record in legal_records)),
        "strict_verifier_passed": all(bool(record.get("verify_is_legal")) for record in legal_records),
    }


def _empty_routed_summary(output_path: Path) -> dict[str, Any]:
    output_path.mkdir(parents=True, exist_ok=True)
    for name in ("routed_macro_candidates.jsonl", "legal_layers.jsonl", "failed_layers.jsonl"):
        (output_path / name).write_text("", encoding="utf-8")
    return {
        "routed_candidate_count": 0,
        "legal_layer_count": 0,
        "unique_legal_edge_count_before": 40,
        "unique_legal_edge_count_after": 40,
        "newly_covered_edge_count_total": 0,
        "failure_type_histogram": {},
        "grid_vertices_only_infeasible_count": 0,
        "body_grid_edges_only_infeasible_count": 0,
        "best_generator_strategy_by_legal_count": {},
        "strict_verifier_passed": True,
    }


def build_summary(
    *,
    generated_records: Sequence[Mapping[str, Any]],
    routed_summary: Mapping[str, Any],
    current_legal_edges: set[str],
    output_dir: Path,
) -> dict[str, Any]:
    del output_dir
    planar_records = [record for record in generated_records if record.get("planarity_status", {}).get("is_planar")]
    classifications = Counter(skeleton_scan.classify_macro_result(record) for record in planar_records)
    max_values = [int(record.get("macro_max_assignable_edge_count", 0) or 0) for record in planar_records]
    macro_feasible = [record for record in planar_records if skeleton_scan.classify_macro_result(record) == "macro_feasible"]
    macro_near = [record for record in planar_records if skeleton_scan.classify_macro_result(record) == "macro_near_feasible"]
    return {
        "generated_candidate_count": len(generated_records),
        "planar_candidate_count": len(planar_records),
        "macro_feasible_count": classifications["macro_feasible"],
        "macro_near_feasible_count": classifications["macro_near_feasible"],
        "macro_infeasible_count": classifications["macro_infeasible"],
        "best_macro_max_assignable_edge_count": max(max_values) if max_values else 0,
        "macro_max_assignable_histogram": {str(key): value for key, value in sorted(Counter(max_values).items())},
        "routed_candidate_count": int(routed_summary.get("routed_candidate_count", 0) or 0),
        "legal_layer_count": int(routed_summary.get("legal_layer_count", 0) or 0),
        "unique_legal_edge_count_before": int(routed_summary.get("unique_legal_edge_count_before", len(current_legal_edges)) or len(current_legal_edges)),
        "unique_legal_edge_count_after": int(routed_summary.get("unique_legal_edge_count_after", len(current_legal_edges)) or len(current_legal_edges)),
        "newly_covered_edge_count_total": int(routed_summary.get("newly_covered_edge_count_total", 0) or 0),
        "failure_type_histogram": routed_summary.get("failure_type_histogram", {}),
        "grid_vertices_only_infeasible_count": int(routed_summary.get("grid_vertices_only_infeasible_count", 0) or 0),
        "body_grid_edges_only_infeasible_count": int(routed_summary.get("body_grid_edges_only_infeasible_count", 0) or 0),
        "best_generator_strategy_by_macro_score": best_strategy_by_macro_score(planar_records),
        "best_generator_strategy_by_legal_count": routed_summary.get("best_generator_strategy_by_legal_count", {}),
        "best_quotient_profiles_by_macro_feasibility": best_quotient_profiles(planar_records),
        "exact_cover_possible_by_coverage": int(routed_summary.get("unique_legal_edge_count_after", 0) or 0) == len(K16_EDGE_LIST)
        and int(routed_summary.get("legal_layer_count", 0) or 0) >= 4,
        "recommended_next_action": recommended_next_action(macro_feasible, macro_near, routed_summary),
    }


def complete_existing_macro_scan(
    *,
    output_dir: str | Path = ROOT / "outputs" / "legal_layer_pool" / "body_skeleton_scan_full",
    max_skeletons_per_edge: int = 20,
) -> dict[str, Any]:
    summary = skeleton_scan.run_scan(
        planar_candidates_file=ROOT / "outputs" / "legal_layer_pool" / "structural_coverage" / "planar_structural_candidates.jsonl",
        output_dir=output_dir,
        quick=False,
        max_candidates=None,
        route_feasible=False,
        max_skeletons_per_edge=max_skeletons_per_edge,
    )
    summary["recommendation"] = (
        "Current structural family exhausted under macro skeleton oracle."
        if int(summary.get("macro_near_feasible_count", 0) or 0) == 0
        else "Route only macro feasible/near-feasible candidates."
    )
    path = Path(output_dir) / "summary.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def best_strategy_by_macro_score(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    best: dict[str, dict[str, Any]] = {}
    for record in records:
        strategy = str(record.get("generator_strategy", "unknown"))
        candidate = {
            "strategy": strategy,
            "best_macro_max_assignable_edge_count": int(record.get("macro_max_assignable_edge_count", 0) or 0),
            "macro_status": record.get("macro_status"),
            "candidate_id": record.get("candidate_id"),
        }
        if strategy not in best or candidate["best_macro_max_assignable_edge_count"] > best[strategy]["best_macro_max_assignable_edge_count"]:
            best[strategy] = candidate
    return dict(sorted(best.items()))


def best_quotient_profiles(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    best_assignable: Counter[str] = Counter()
    for record in records:
        profile = str(record.get("quotient_profile", []))
        counts[profile][skeleton_scan.classify_macro_result(record)] += 1
        best_assignable[profile] = max(best_assignable[profile], int(record.get("macro_max_assignable_edge_count", 0) or 0))
    return [
        {"quotient_profile": profile, "counts": dict(counter), "best_macro_max_assignable_edge_count": best_assignable[profile]}
        for profile, counter in sorted(counts.items(), key=lambda item: (-best_assignable[item[0]], item[0]))[:10]
    ]


def recommended_next_action(macro_feasible: Sequence[Mapping[str, Any]], macro_near: Sequence[Mapping[str, Any]], routed_summary: Mapping[str, Any]) -> str:
    if int(routed_summary.get("legal_layer_count", 0) or 0) > 0:
        return "Scale macro-guided routing to a bounded medium sample."
    if macro_feasible or macro_near:
        return "Route macro-feasible and near-feasible candidates with a bounded detailed sample."
    return "Revise topology generation; current quick macro-guided candidates are still macro-infeasible."


def order_partitions_for_strategy(partitions: Sequence[Sequence[Group]], strategy: str) -> list[list[Group]]:
    ordered = [list(groups) for groups in partitions]
    if strategy in {"compact_2x2_partition_variants", "mixed_compact_partition"}:
        ordered.sort(key=lambda groups: sum(group_bbox_area(group) for group in groups))
    elif strategy == "low_body_pressure_partition":
        ordered.sort(key=lambda groups: sum(group_center_pressure(group) for group in groups))
    return ordered


def macro_guided_structural_sort_key(candidate: Mapping[str, Any], current_legal_edges: set[str]) -> tuple[Any, ...]:
    edge_keys = {structural.edge_key(normalize_edge(edge)) for edge in candidate.get("edge_list", [])}
    new_count = len(edge_keys - current_legal_edges)
    feature = candidate.get("feature_summary", {})
    return (
        int(feature.get("estimated_vertex_pressure", template._estimated_vertex_pressure(feature))),
        -new_count,
        int(feature.get("total_manhattan_length", 0)),
        str(candidate.get("generator_strategy", "")),
        str(candidate.get("inter_edge_matching_id", "")),
    )


def inter_edge_sort_key(edge: Edge, strategy: str, current_legal_edges: set[str]) -> tuple[Any, ...]:
    new_bonus = 0 if structural.edge_key(edge) not in current_legal_edges else 1
    if strategy == "coverage_targeted_inter_edges":
        return (new_bonus, edge_length(edge), edge_body_midpoint_pressure(edge), edge)
    if strategy == "low_body_pressure_partition":
        return (edge_body_midpoint_pressure(edge), edge_length(edge), edge)
    return (edge_length(edge), edge_body_midpoint_pressure(edge), edge)


def matching_sort_key(matching: Sequence[Edge], strategy: str, current_legal_edges: set[str]) -> tuple[Any, ...]:
    new_count = sum(1 for edge in matching if structural.edge_key(edge) not in current_legal_edges)
    total_length = sum(edge_length(edge) for edge in matching)
    pressure = len({edge_body_midpoint(edge) for edge in matching})
    if strategy == "coverage_targeted_inter_edges":
        return (-new_count, total_length, -pressure, tuple(matching))
    return (total_length, -pressure, -new_count, tuple(matching))


def quotient_profile(groups: Sequence[Sequence[int]], inter_edges: Sequence[Sequence[int]]) -> list[int]:
    return profile_sat.sorted_quotient_profile(groups, inter_edges)


def group_bbox_area(group: Sequence[int]) -> int:
    xs = [GRID_COORDS[node][0] for node in group]
    ys = [GRID_COORDS[node][1] for node in group]
    return (max(xs) - min(xs)) * (max(ys) - min(ys))


def group_is_line(group: Sequence[int]) -> bool:
    xs = {GRID_COORDS[node][0] for node in group}
    ys = {GRID_COORDS[node][1] for node in group}
    return len(xs) == 1 or len(ys) == 1


def group_center_pressure(group: Sequence[int]) -> int:
    xs = [GRID_COORDS[node][0] for node in group]
    ys = [GRID_COORDS[node][1] for node in group]
    return abs(sum(xs) // len(xs) - 15) + abs(sum(ys) // len(ys) - 15) + group_bbox_area(group)


def edge_length(edge: Sequence[int]) -> int:
    a, b = normalize_edge(edge)
    return abs(GRID_COORDS[a][0] - GRID_COORDS[b][0]) + abs(GRID_COORDS[a][1] - GRID_COORDS[b][1])


def edge_body_midpoint(edge: Edge) -> tuple[int, int]:
    a, b = normalize_edge(edge)
    return ((GRID_COORDS[a][0] + GRID_COORDS[b][0]) // 2, (GRID_COORDS[a][1] + GRID_COORDS[b][1]) // 2)


def edge_body_midpoint_pressure(edge: Edge) -> int:
    x, y = edge_body_midpoint(edge)
    return abs(x - 15) + abs(y - 15)


def normalize_edge(edge: Sequence[int]) -> Edge:
    left, right = int(edge[0]), int(edge[1])
    return (left, right) if left <= right else (right, left)


def _append_jsonl(handle: Any, record: Mapping[str, Any]) -> None:
    handle.write(json.dumps(record, sort_keys=True) + "\n")
    handle.flush()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate macro-skeleton-guided 30-edge layer candidates.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--max-candidates", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--route-feasible", action="store_true")
    parser.add_argument("--max-skeletons-per-edge", type=int, default=20)
    parser.add_argument("--complete-existing-scan", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.complete_existing_scan:
        complete_existing_macro_scan(max_skeletons_per_edge=args.max_skeletons_per_edge)
    run_macro_guided_generation(
        output_dir=args.output_dir,
        seed=args.seed,
        max_candidates=args.max_candidates if args.max_candidates is not None else (300 if args.quick else 1000),
        quick=args.quick,
        route_feasible=bool(args.route_feasible or args.quick),
        max_skeletons_per_edge=args.max_skeletons_per_edge,
    )


if __name__ == "__main__":
    main()
