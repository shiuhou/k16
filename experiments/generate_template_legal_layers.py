from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.calibrate_known_good_layers import analyze_known_good_features  # noqa: E402
from k16_router.cpsat_router import solve_layer_with_escalation  # noqa: E402
from k16_router.layer_benchmarks import build_layer_from_groups, verify_4k4_plus_6_structure  # noqa: E402
from k16_router.planarity import check_layer_planarity  # noqa: E402
from k16_router.problem import GRID_COORDS, K16_EDGE_LIST  # noqa: E402
from k16_router.route_generation import CandidateRouteConfig  # noqa: E402
from k16_router.terminal import build_terminal_boxes  # noqa: E402

Edge = tuple[int, int]
Group = tuple[int, int, int, int]

KNOWN_GOOD_FEATURES = {
    "same_row_edge_count": 12,
    "same_col_edge_count": 10,
    "long_same_row_edge_count": 0,
    "long_same_col_edge_count": 0,
    "total_manhattan_length": 380,
    "group_bounding_box_area": 400,
    "inter_edge_total_length": 60,
}

CONFIG_PRESETS: dict[str, dict[str, float | int]] = {
    "quick": {"max_routes_per_edge": 50, "grid_margin": 30, "time_limit": 5},
    "medium": {"max_routes_per_edge": 200, "grid_margin": 30, "time_limit": 15},
    "strong": {"max_routes_per_edge": 300, "grid_margin": 45, "time_limit": 30},
}


def read_known_good_layers(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def generate_template_candidates(
    known_good_layers: Sequence[Mapping[str, Any]],
    *,
    max_candidates: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    candidates: list[dict[str, Any]] = []
    seen: set[tuple[Edge, ...]] = set()

    for seed_layer in known_good_layers:
        _add_candidate(candidates, seen, _candidate_from_seed(seed_layer, radius=0, mutation_steps=[]), allow_duplicate=True)

    for seed_layer in known_good_layers:
        if len(candidates) >= max_candidates:
            break
        for candidate in _degree_preserving_inter_edge_swap_candidates(seed_layer, radius=1, rng=rng):
            _add_candidate(candidates, seen, candidate)
            if len(candidates) >= max_candidates:
                break

    for seed_layer in known_good_layers:
        if len(candidates) >= max_candidates:
            break
        for candidate in _same_group_pair_endpoint_disjoint_swap_candidates(seed_layer, rng=rng):
            _add_candidate(candidates, seen, candidate)
            if len(candidates) >= max_candidates:
                break

    for seed_layer in known_good_layers:
        if len(candidates) >= max_candidates:
            break
        for candidate in _group_preserving_swap_candidates(seed_layer, rng=rng):
            _add_candidate(candidates, seen, candidate)
            if len(candidates) >= max_candidates:
                break

    for seed_layer in known_good_layers:
        if len(candidates) >= max_candidates:
            break
        for candidate in _degree_preserving_two_inter_edge_swap_candidates(seed_layer, rng=rng):
            _add_candidate(candidates, seen, candidate)
            if len(candidates) >= max_candidates:
                break

    candidates.sort(key=lambda candidate: (candidate["difficulty_score"], candidate["radius"], candidate["candidate_id"]))
    for candidate_id, candidate in enumerate(candidates):
        candidate["candidate_id"] = candidate_id
    return candidates[:max_candidates]


def run_template_legal_layer_generation(
    *,
    known_good_file: str | Path = ROOT / "outputs" / "legal_layer_pool" / "calibration" / "known_good_layers.jsonl",
    output_dir: str | Path = ROOT / "outputs" / "legal_layer_pool" / "template",
    seed: int = 0,
    max_candidates: int = 200,
    max_routed_layers: int = 100,
    time_limit_per_layer: float | None = None,
    config_name: str = "medium",
    resume: bool = False,
) -> dict[str, Any]:
    output_path = Path(output_dir)
    legal_dir = output_path / "legal_layers"
    output_path.mkdir(parents=True, exist_ok=True)
    legal_dir.mkdir(parents=True, exist_ok=True)
    if not resume:
        _clear_output_files(output_path)
        legal_dir.mkdir(parents=True, exist_ok=True)

    config = build_solver_config(config_name, time_limit_per_layer=time_limit_per_layer)
    candidates = generate_template_candidates(read_known_good_layers(known_good_file), max_candidates=max_candidates, seed=seed)
    trials_path = output_path / "layer_pool_trials.jsonl"
    existing_keys = _existing_candidate_keys(trials_path) if resume else set()
    records: list[dict[str, Any]] = _read_jsonl(trials_path) if resume else []
    legal_layer_ids: list[int] = [int(record["layer_id"]) for record in records if record.get("verify_is_legal")]

    routed_now = 0
    with trials_path.open("a" if resume else "w", encoding="utf-8") as output:
        for candidate in candidates:
            if routed_now >= max_routed_layers:
                break
            candidate_key = tuple(_normalize_edge(edge) for edge in candidate["edge_list"])
            if candidate_key in existing_keys:
                continue
            record, result = _evaluate_candidate(candidate, config)
            records.append(record)
            routed_now += 1
            output.write(json.dumps(record, sort_keys=True) + "\n")
            output.flush()
            if record["verify_is_legal"]:
                legal_layer_ids.append(int(record["layer_id"]))
                _save_legal_layer(legal_dir, record, result, config)

    summary = _summary(
        output_path=output_path,
        known_good_file=known_good_file,
        seed=seed,
        max_candidates=max_candidates,
        max_routed_layers=max_routed_layers,
        config=config,
        generated_candidate_count=len(candidates),
        records=records,
        legal_layer_ids=legal_layer_ids,
    )
    (output_path / "layer_pool_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_solver_config(config_name: str, *, time_limit_per_layer: float | None = None) -> CandidateRouteConfig:
    if config_name not in CONFIG_PRESETS:
        raise ValueError(f"unknown template config: {config_name}")
    preset = CONFIG_PRESETS[config_name]
    return CandidateRouteConfig(
        config_name=f"Stage 6C.2 template {config_name}",
        max_routes_per_edge=int(preset["max_routes_per_edge"]),
        grid_margin=int(preset["grid_margin"]),
        outer_margin_levels=3,
        port_slack=0,
        force_port_pair_enumeration=True,
        time_limit_seconds=float(time_limit_per_layer if time_limit_per_layer is not None else preset["time_limit"]),
        num_workers=8,
        run_optimization_after_feasible=False,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate template-mutated strict legal layer pool.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-candidates", type=int, default=None)
    parser.add_argument("--max-routed-layers", type=int, default=None)
    parser.add_argument("--time-limit-per-layer", type=float, default=None)
    parser.add_argument("--config", choices=sorted(CONFIG_PRESETS), default=None)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "legal_layer_pool" / "template")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--known-good-file", type=Path, default=ROOT / "outputs" / "legal_layer_pool" / "calibration" / "known_good_layers.jsonl")
    return parser.parse_args(argv)


def main(args: argparse.Namespace | None = None) -> dict[str, Any]:
    parsed = args or parse_args()
    quick = bool(parsed.quick)
    summary = run_template_legal_layer_generation(
        known_good_file=parsed.known_good_file,
        output_dir=parsed.output_dir,
        seed=parsed.seed,
        max_candidates=parsed.max_candidates if parsed.max_candidates is not None else (200 if quick else 1000),
        max_routed_layers=parsed.max_routed_layers if parsed.max_routed_layers is not None else (100 if quick else 500),
        time_limit_per_layer=parsed.time_limit_per_layer if parsed.time_limit_per_layer is not None else (15 if quick else None),
        config_name=parsed.config or ("medium" if quick else "strong"),
        resume=parsed.resume,
    )
    print(json.dumps(summary, indent=2))
    return summary


def _candidate_from_seed(seed_layer: Mapping[str, Any], *, radius: int, mutation_steps: list[str]) -> dict[str, Any]:
    groups = [tuple(int(node) for node in group) for group in seed_layer["groups"]]
    inter_edges = [_normalize_edge(edge) for edge in seed_layer["inter_edges"]]
    return _build_candidate(
        source_transform=str(seed_layer.get("transform", "unknown")),
        radius=radius,
        mutation_steps=mutation_steps,
        groups=groups,
        inter_edges=inter_edges,
    )


def _inter_edge_swap_candidates(seed_layer: Mapping[str, Any], *, radius: int, rng: random.Random) -> list[dict[str, Any]]:
    base = _candidate_from_seed(seed_layer, radius=0, mutation_steps=[])
    groups = [tuple(group) for group in base["groups"]]
    base_inter_edges = [_normalize_edge(edge) for edge in base["inter_edges"]]
    candidate_edges = _short_valid_inter_edges(groups)
    candidates: list[dict[str, Any]] = []
    for remove_index, removed in enumerate(base_inter_edges):
        for replacement in candidate_edges:
            if replacement in base_inter_edges:
                continue
            inter_edges = list(base_inter_edges)
            inter_edges[remove_index] = replacement
            inter_edges = sorted(set(inter_edges))
            if len(inter_edges) != 6:
                continue
            if sum(_edge_length(edge) for edge in inter_edges) > 90:
                continue
            candidates.append(
                _build_candidate(
                    source_transform=base["source_transform"],
                    radius=radius,
                    mutation_steps=[f"replace_inter_edge:{removed}->{replacement}"],
                    groups=groups,
                    inter_edges=inter_edges,
                )
            )
    rng.shuffle(candidates)
    return sorted(candidates, key=lambda candidate: candidate["difficulty_score"])[:6]


def _degree_preserving_inter_edge_swap_candidates(seed_layer: Mapping[str, Any], *, radius: int, rng: random.Random) -> list[dict[str, Any]]:
    base = _candidate_from_seed(seed_layer, radius=0, mutation_steps=[])
    groups = [tuple(group) for group in base["groups"]]
    base_inter_edges = [_normalize_edge(edge) for edge in base["inter_edges"]]
    candidates: list[dict[str, Any]] = []
    for removed in base_inter_edges:
        for replacement in _same_group_pair_replacements(groups, base_inter_edges, removed):
            candidate = _build_candidate(
                source_transform=base["source_transform"],
                radius=radius,
                mutation_steps=[f"degree_preserving_inter_edge_swap:{removed}->{replacement}"],
                groups=groups,
                inter_edges=_replace_edge(base_inter_edges, removed, replacement),
            )
            if _fast_structural_check(candidate)["valid"]:
                candidates.append(candidate)
    rng.shuffle(candidates)
    return sorted(candidates, key=lambda candidate: candidate["difficulty_score"])[:10]


def _same_group_pair_endpoint_disjoint_swap_candidates(seed_layer: Mapping[str, Any], *, rng: random.Random) -> list[dict[str, Any]]:
    base = _candidate_from_seed(seed_layer, radius=0, mutation_steps=[])
    groups = [tuple(group) for group in base["groups"]]
    base_inter_edges = [_normalize_edge(edge) for edge in base["inter_edges"]]
    candidates: list[dict[str, Any]] = []
    for removed in base_inter_edges:
        for replacement in _same_group_pair_replacements(groups, base_inter_edges, removed):
            candidate = _build_candidate(
                source_transform=base["source_transform"],
                radius=1,
                mutation_steps=[f"same_group_pair_endpoint_disjoint_swap:{removed}->{replacement}"],
                groups=groups,
                inter_edges=_replace_edge(base_inter_edges, removed, replacement),
            )
            if _fast_structural_check(candidate)["valid"]:
                candidates.append(candidate)
    rng.shuffle(candidates)
    return sorted(candidates, key=lambda candidate: candidate["difficulty_score"])[:10]


def _two_inter_edge_swap_candidates(seed_layer: Mapping[str, Any], *, rng: random.Random) -> list[dict[str, Any]]:
    radius_one = _inter_edge_swap_candidates(seed_layer, radius=1, rng=rng)
    candidates: list[dict[str, Any]] = []
    for candidate in radius_one[:3]:
        pseudo_seed = {
            "transform": candidate["source_transform"],
            "groups": candidate["groups"],
            "inter_edges": candidate["inter_edges"],
        }
        for second in _inter_edge_swap_candidates(pseudo_seed, radius=2, rng=rng)[:2]:
            if len(second["mutation_steps"]) >= 1:
                second["mutation_steps"] = [*candidate["mutation_steps"], *second["mutation_steps"]]
            candidates.append(second)
    return sorted(candidates, key=lambda candidate: candidate["difficulty_score"])[:4]


def _degree_preserving_two_inter_edge_swap_candidates(seed_layer: Mapping[str, Any], *, rng: random.Random) -> list[dict[str, Any]]:
    radius_one = _degree_preserving_inter_edge_swap_candidates(seed_layer, radius=1, rng=rng)
    candidates: list[dict[str, Any]] = []
    seen: set[tuple[Edge, ...]] = set()
    for candidate in radius_one[:6]:
        pseudo_seed = {
            "transform": candidate["source_transform"],
            "groups": candidate["groups"],
            "inter_edges": candidate["inter_edges"],
        }
        for second in _degree_preserving_inter_edge_swap_candidates(pseudo_seed, radius=2, rng=rng):
            second["mutation_steps"] = [*candidate["mutation_steps"], *second["mutation_steps"]]
            key = tuple(_normalize_edge(edge) for edge in second["edge_list"])
            if key in seen:
                continue
            seen.add(key)
            if _fast_structural_check(second)["valid"]:
                candidates.append(second)
    rng.shuffle(candidates)
    return sorted(candidates, key=lambda candidate: candidate["difficulty_score"])[:8]


def _group_preserving_swap_candidates(seed_layer: Mapping[str, Any], *, rng: random.Random) -> list[dict[str, Any]]:
    base = _candidate_from_seed(seed_layer, radius=0, mutation_steps=[])
    groups = [list(group) for group in base["groups"]]
    candidates: list[dict[str, Any]] = []
    for left_index, right_index in combinations(range(len(groups)), 2):
        for left_node in groups[left_index]:
            for right_node in groups[right_index]:
                mutated = [list(group) for group in groups]
                mutated[left_index][mutated[left_index].index(left_node)] = right_node
                mutated[right_index][mutated[right_index].index(right_node)] = left_node
                mutated_groups = [tuple(sorted(group)) for group in mutated]
                if sum(_group_bbox_area(group) for group in mutated_groups) > 600:
                    continue
                inter_edges = _shortest_inter_edges(mutated_groups)
                candidate = _build_candidate(
                    source_transform=base["source_transform"],
                    radius=1,
                    mutation_steps=[f"swap_group_nodes:{left_node}<->{right_node}"],
                    groups=mutated_groups,
                    inter_edges=inter_edges,
                )
                if candidate["feature_summary"]["group_bounding_box_area"] <= 600:
                    candidates.append(candidate)
    rng.shuffle(candidates)
    return sorted(candidates, key=lambda candidate: candidate["difficulty_score"])[:6]


def _build_candidate(
    *,
    source_transform: str,
    radius: int,
    mutation_steps: list[str],
    groups: Sequence[Sequence[int]],
    inter_edges: Sequence[Sequence[int]],
    candidate_source_type: str | None = None,
    mutation_type: str | None = None,
    group_partition_id: str | None = None,
    inter_edge_matching_id: str | None = None,
    require_quotient_k4: bool = False,
) -> dict[str, Any]:
    normalized_groups = [tuple(sorted(int(node) for node in group)) for group in groups]
    normalized_inter_edges = sorted({_normalize_edge(edge) for edge in inter_edges})
    edge_list = build_layer_from_groups(normalized_groups, normalized_inter_edges)
    feature_summary = analyze_known_good_features(edge_list, normalized_groups, normalized_inter_edges)
    difficulty_score = _difficulty_score(feature_summary)
    return {
        "candidate_id": -1,
        "layer_id": -1,
        "source_transform": source_transform,
        "radius": radius,
        "mutation_steps": list(mutation_steps),
        "candidate_source_type": candidate_source_type or ("seed" if radius == 0 else "template_mutation"),
        "mutation_type": mutation_type or _mutation_type_from_steps(radius, mutation_steps),
        "group_partition_id": group_partition_id or _group_partition_id(normalized_groups),
        "inter_edge_matching_id": inter_edge_matching_id or _inter_edge_matching_id(normalized_inter_edges),
        "require_quotient_k4": require_quotient_k4,
        "groups": [list(group) for group in normalized_groups],
        "inter_edges": [_edge_to_json(edge) for edge in normalized_inter_edges],
        "edge_list": [_edge_to_json(edge) for edge in edge_list],
        "feature_summary": feature_summary,
        "difficulty_score": difficulty_score,
        "structure": verify_4k4_plus_6_structure(edge_list, normalized_groups, normalized_inter_edges),
    }


def _evaluate_candidate(candidate: Mapping[str, Any], config: CandidateRouteConfig) -> tuple[dict[str, Any], Mapping[str, Any] | None]:
    edge_list = [_normalize_edge(edge) for edge in candidate["edge_list"]]
    structural_checks = _fast_structural_check(candidate)
    if not structural_checks["valid"]:
        record = {
            "layer_id": candidate["candidate_id"],
            "source_transform": candidate["source_transform"],
            "radius": candidate["radius"],
            "mutation_steps": candidate["mutation_steps"],
            "groups": candidate["groups"],
            "inter_edges": candidate["inter_edges"],
            "edge_list": candidate["edge_list"],
            "feature_summary": candidate["feature_summary"],
            "difficulty_score": candidate["difficulty_score"],
            "structure": candidate["structure"],
            "structural_checks": structural_checks,
            "planarity": {"is_planar": None, "skipped": True, "reason": "fast_structural_reject"},
            "cpsat_status": "STRUCTURAL_REJECT",
            "verify_is_legal": False,
            "failure_type": f"STRUCTURAL_REJECT: {structural_checks['primary_reject_reason']}",
            "solve_time": 0.0,
            "selected_route_count": 0,
        }
        return record, None
    planarity = check_layer_planarity(edge_list, nodes=range(len(GRID_COORDS)))
    result: Mapping[str, Any] | None = None
    cpsat_status = "SKIPPED_NON_PLANAR"
    verify_is_legal = False
    failure_type = "TYPE P: abstract_nonplanar_layer"
    selected_route_count = 0
    solve_time = 0.0
    if planarity.get("is_planar"):
        started_at = perf_counter()
        result = solve_layer_with_escalation(edge_list, GRID_COORDS, [config])
        solve_time = perf_counter() - started_at
        cpsat_status = str(result.get("status"))
        verify_is_legal = bool(result.get("verify_report", {}).get("is_legal"))
        selected_route_count = int(result.get("selected_route_count", 0))
        failure_type = _failure_type_for_result(result)
    record = {
        "layer_id": candidate["candidate_id"],
        "source_transform": candidate["source_transform"],
        "radius": candidate["radius"],
        "mutation_steps": candidate["mutation_steps"],
        "groups": candidate["groups"],
        "inter_edges": candidate["inter_edges"],
        "edge_list": candidate["edge_list"],
        "feature_summary": candidate["feature_summary"],
        "difficulty_score": candidate["difficulty_score"],
        "structure": candidate["structure"],
        "structural_checks": structural_checks,
        "planarity": planarity,
        "cpsat_status": cpsat_status,
        "verify_is_legal": verify_is_legal,
        "failure_type": failure_type,
        "solve_time": solve_time,
        "selected_route_count": selected_route_count,
    }
    return record, result


def _save_legal_layer(
    legal_dir: Path,
    record: Mapping[str, Any],
    result: Mapping[str, Any] | None,
    config: CandidateRouteConfig,
) -> None:
    if result is None or not result.get("verify_report", {}).get("is_legal"):
        return
    layer_id = int(record["layer_id"])
    solution = {
        "layer_id": layer_id,
        "source_transform": record["source_transform"],
        "radius": record["radius"],
        "mutation_steps": record["mutation_steps"],
        "groups": record["groups"],
        "inter_edges": record["inter_edges"],
        "edge_list": record["edge_list"],
        "feature_summary": record["feature_summary"],
        "difficulty_score": record["difficulty_score"],
        "status": result.get("status"),
        "selected_route_count": result.get("selected_route_count", 0),
        "selected_routes": result.get("selected_routes", []),
        "selected_route_scores": result.get("selected_route_scores", {}),
        "selected_resource_summary": result.get("selected_resource_summary", {}),
        "verify_report": result.get("verify_report", {}),
        "is_legal": result.get("verify_report", {}).get("is_legal", False),
    }
    (legal_dir / f"layer_{layer_id}.json").write_text(json.dumps(solution, indent=2), encoding="utf-8")
    _plot_legal_layer(result, record["edge_list"], config, legal_dir / f"layer_{layer_id}.png")


def _plot_legal_layer(
    result: Mapping[str, Any],
    edge_list: Sequence[Sequence[int]],
    config: CandidateRouteConfig,
    output_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    from k16_router.visualize import plot_candidate_routes_debug

    selected_route_options = {
        tuple(selected["edge"]): [selected["route_option"]]
        for selected in result.get("selected_route_options", [])
    }
    terminal_boxes = build_terminal_boxes(GRID_COORDS, [_normalize_edge(edge) for edge in edge_list], config)
    figure = plot_candidate_routes_debug(
        selected_route_options,
        terminal_boxes,
        GRID_COORDS,
        output_path=output_path,
        title=f"Template Legal Layer {output_path.stem}",
    )
    if figure is not None:
        plt.close(figure)


def _summary(
    *,
    output_path: Path,
    known_good_file: str | Path,
    seed: int,
    max_candidates: int,
    max_routed_layers: int,
    config: CandidateRouteConfig,
    generated_candidate_count: int,
    records: Sequence[Mapping[str, Any]],
    legal_layer_ids: Sequence[int],
) -> dict[str, Any]:
    failure_histogram = Counter(str(record.get("failure_type")) for record in records if record.get("failure_type"))
    difficulty_histogram = Counter(_difficulty_bucket(int(record.get("difficulty_score", 0))) for record in records)
    structural_counts = _structural_count_summary(records)
    legal_records = [record for record in records if record.get("verify_is_legal")]
    seed_legal_count = sum(1 for record in legal_records if int(record.get("radius", 0)) == 0)
    mutated_legal_count = sum(1 for record in legal_records if int(record.get("radius", 0)) > 0)
    coverage = _edge_coverage(legal_records)
    baseline_coverage = _edge_coverage(_known_good_baseline_records(known_good_file))
    unique_legal_edge_count = _covered_edge_count(coverage)
    known_good_unique_edge_count = _covered_edge_count(baseline_coverage)
    newly_covered_edges = sorted(set(_covered_edges(coverage)) - set(_covered_edges(baseline_coverage)))
    mutation_records = [record for record in records if int(record.get("radius", 0)) > 0]
    return {
        "output_dir": str(output_path),
        "known_good_file": str(known_good_file),
        "seed": seed,
        "max_candidates": max_candidates,
        "max_routed_layers": max_routed_layers,
        "generated_candidate_count": generated_candidate_count,
        "tested_layer_count": len(records),
        "legal_layer_count": len(legal_layer_ids),
        "legal_layer_ids": list(legal_layer_ids),
        "seed_legal_count": seed_legal_count,
        "mutated_legal_count": mutated_legal_count,
        "unique_legal_layer_count": len({_edge_set_hash(record.get("edge_list", [])) for record in legal_records}),
        "unique_legal_edge_count": unique_legal_edge_count,
        "known_good_unique_edge_count": known_good_unique_edge_count,
        "legal_edge_coverage_ratio": unique_legal_edge_count / len(K16_EDGE_LIST),
        "newly_covered_edge_count_total": max(0, unique_legal_edge_count - known_good_unique_edge_count),
        "newly_covered_edge_count_vs_known_good": len(newly_covered_edges),
        "newly_covered_edges_vs_known_good": newly_covered_edges,
        "known_good_uncovered_edge_count": len(baseline_coverage["uncovered_edges"]),
        "exact_cover_possible_by_coverage": unique_legal_edge_count == len(K16_EDGE_LIST) and len(legal_records) >= 4,
        "exact_cover_attempt_count": 0,
        "found_full_solution": False,
        "coverage_stalled": mutated_legal_count == 0,
        "coverage_stall_reason": "no_mutated_legal_layers" if mutated_legal_count == 0 else None,
        "best_mutation_type_by_new_coverage": _best_mutation_type_by_legal_count(mutation_records),
        "best_mutation_type_by_legal_rate": _best_mutation_type_by_legal_count(mutation_records),
        "best_group_partition_by_new_coverage": _best_group_partition_by_legal_count(mutation_records),
        "config": {
            "config_name": config.config_name,
            "max_routes_per_edge": config.max_routes_per_edge,
            "grid_margin": config.grid_margin,
            "time_limit_seconds": config.time_limit_seconds,
        },
        "failure_type_histogram": dict(sorted(failure_histogram.items())),
        "difficulty_score_histogram": dict(sorted(difficulty_histogram.items())),
        **structural_counts,
        "edge_coverage_by_legal_pool": coverage["counts"],
        "uncovered_edges": coverage["uncovered_edges"],
        "overrepresented_edges": coverage["overrepresented_edges"],
    }


def _edge_coverage(legal_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    for record in legal_records:
        for edge in record.get("edge_list", []):
            normalized = _normalize_edge(edge)
            counts[_edge_key(normalized)] += 1
    all_edge_keys = [_edge_key(edge) for edge in K16_EDGE_LIST]
    uncovered = [edge for edge in all_edge_keys if counts.get(edge, 0) == 0]
    overrepresented = [
        {"edge": edge, "count": count}
        for edge, count in sorted(counts.items())
        if count > 1
    ]
    return {
        "counts": {edge: counts.get(edge, 0) for edge in all_edge_keys},
        "uncovered_edges": uncovered,
        "overrepresented_edges": overrepresented,
    }


def _known_good_baseline_records(known_good_file: str | Path) -> list[dict[str, Any]]:
    path = Path(known_good_file)
    if not path.exists():
        return []
    return [
        {"edge_list": record.get("edge_list", [])}
        for record in read_known_good_layers(path)
        if record.get("verify_is_legal", True)
    ]


def _covered_edges(coverage: Mapping[str, Any]) -> list[str]:
    counts = coverage.get("counts", {})
    return [str(edge) for edge, count in counts.items() if int(count) > 0]


def _covered_edge_count(coverage: Mapping[str, Any]) -> int:
    return len(_covered_edges(coverage))


def _edge_set_hash(edge_list: Sequence[Sequence[int]]) -> str:
    return "|".join(_edge_key(_normalize_edge(edge)) for edge in sorted(_normalize_edge(edge) for edge in edge_list))


def _best_mutation_type_by_legal_count(records: Sequence[Mapping[str, Any]]) -> str | None:
    counts = Counter(str(record.get("mutation_type") or _mutation_type_from_steps(int(record.get("radius", 0)), record.get("mutation_steps", []))) for record in records if record.get("verify_is_legal"))
    return counts.most_common(1)[0][0] if counts else None


def _best_group_partition_by_legal_count(records: Sequence[Mapping[str, Any]]) -> str | None:
    counts = Counter(str(record.get("group_partition_id")) for record in records if record.get("verify_is_legal"))
    return counts.most_common(1)[0][0] if counts else None


def _short_valid_inter_edges(groups: Sequence[Sequence[int]]) -> list[Edge]:
    group_by_node = {int(node): index for index, group in enumerate(groups) for node in group}
    return sorted(
        (
            _normalize_edge(edge)
            for edge in combinations(range(16), 2)
            if group_by_node[edge[0]] != group_by_node[edge[1]]
            and _edge_length(edge) in {10, 20}
        ),
        key=lambda edge: (_edge_length(edge), edge),
    )


def _same_group_pair_replacements(
    groups: Sequence[Sequence[int]],
    base_inter_edges: Sequence[Sequence[int]],
    removed: Sequence[int],
) -> list[Edge]:
    group_by_node = _group_by_node(groups)
    removed_edge = _normalize_edge(removed)
    removed_pair = _group_pair_for_edge(removed_edge, group_by_node)
    used_nodes = {
        node
        for edge in base_inter_edges
        for node in _normalize_edge(edge)
        if _normalize_edge(edge) != removed_edge
    }
    candidates: list[Edge] = []
    for edge in combinations(range(16), 2):
        replacement = _normalize_edge(edge)
        if replacement == removed_edge:
            continue
        if _group_pair_for_edge(replacement, group_by_node) != removed_pair:
            continue
        if replacement[0] in used_nodes or replacement[1] in used_nodes:
            continue
        if _edge_length(replacement) not in {10, 20}:
            continue
        candidates.append(replacement)
    return sorted(candidates, key=lambda edge: (_edge_length(edge), edge))


def _group_by_node(groups: Sequence[Sequence[int]]) -> dict[int, int]:
    return {int(node): group_index for group_index, group in enumerate(groups) for node in group}


def _group_pair_for_edge(edge: Sequence[int], group_by_node: Mapping[int, int]) -> tuple[int, int]:
    left_group = int(group_by_node[int(edge[0])])
    right_group = int(group_by_node[int(edge[1])])
    return (left_group, right_group) if left_group <= right_group else (right_group, left_group)


def _replace_edge(edges: Sequence[Sequence[int]], removed: Sequence[int], replacement: Sequence[int]) -> list[Edge]:
    removed_edge = _normalize_edge(removed)
    replacement_edge = _normalize_edge(replacement)
    return sorted(replacement_edge if _normalize_edge(edge) == removed_edge else _normalize_edge(edge) for edge in edges)


def _fast_structural_check(candidate: Mapping[str, Any]) -> dict[str, Any]:
    groups = [tuple(int(node) for node in group) for group in candidate.get("groups", [])]
    inter_edges = [_normalize_edge(edge) for edge in candidate.get("inter_edges", [])]
    feature_summary = candidate.get("feature_summary", {})
    group_by_node = _group_by_node(groups)
    inter_degree_counter = Counter(node for edge in inter_edges for node in edge)
    quotient_counts = Counter(_group_pair_for_edge(edge, group_by_node) for edge in inter_edges)
    expected_pairs = {tuple(pair) for pair in combinations(range(4), 2)}
    degree_sequence = sorted((int(value) for value in feature_summary.get("degree_sequence", [])), reverse=True)
    histogram = feature_summary.get("edge_length_histogram", {})
    reject_reasons: list[str] = []

    structure_valid = bool(candidate.get("structure", {}).get("valid"))
    if not structure_valid:
        reject_reasons.append("structure_invalid")

    degree_sequence_valid = degree_sequence == [4] * 12 + [3] * 4
    if not degree_sequence_valid:
        reject_reasons.append("degree_sequence_violation")

    inter_degree_valid = len(inter_edges) == 6 and all(count <= 1 for count in inter_degree_counter.values()) and sum(inter_degree_counter.values()) == 12
    if not inter_degree_valid:
        reject_reasons.append("inter_degree_violation")

    quotient_profile = sorted(quotient_counts.get(pair, 0) for pair in expected_pairs)
    require_quotient_k4 = bool(candidate.get("require_quotient_k4"))
    quotient_graph_valid = quotient_profile == [1, 1, 1, 1, 1, 1] if require_quotient_k4 else quotient_profile in ([1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 2, 2])
    if not quotient_graph_valid:
        reject_reasons.append("quotient_graph_violation")

    inter_edge_total = int(feature_summary.get("inter_edge_total_length", 0))
    group_bbox_area = int(feature_summary.get("group_bounding_box_area", 0))
    if require_quotient_k4:
        edge_length_histogram_valid = (
            int(histogram.get("40", 0)) == 0
            and int(histogram.get("30", 0)) <= 4
            and inter_edge_total <= 100
            and group_bbox_area <= 600
        )
    else:
        edge_length_histogram_valid = (
            int(histogram.get("30", 0)) == 0
            and abs(int(histogram.get("10", 0)) - 22) + abs(int(histogram.get("20", 0)) - 8) <= 2
            and inter_edge_total <= 70
            and group_bbox_area <= 600
        )
    return {
        "valid": not reject_reasons,
        "primary_reject_reason": reject_reasons[0] if reject_reasons else None,
        "reject_reasons": reject_reasons,
        "structure_valid": structure_valid,
        "degree_sequence_valid": degree_sequence_valid,
        "inter_degree_valid": inter_degree_valid,
        "quotient_graph_valid": quotient_graph_valid,
        "require_quotient_k4": require_quotient_k4,
        "edge_length_histogram_valid": edge_length_histogram_valid,
        "degree_sequence": degree_sequence,
        "inter_degree_by_node": {str(node): inter_degree_counter.get(node, 0) for node in range(16)},
        "quotient_pair_counts": {f"{pair[0]}-{pair[1]}": quotient_counts.get(pair, 0) for pair in sorted(expected_pairs)},
        "quotient_pair_count_profile": quotient_profile,
        "inter_edge_total_length": inter_edge_total,
        "group_bounding_box_area": group_bbox_area,
    }


def _structural_count_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    structural_rejects = [record for record in records if record.get("cpsat_status") == "STRUCTURAL_REJECT"]
    degree_preserving = [
        record
        for record in records
        if record.get("structural_checks", {}).get("valid")
        and int(record.get("radius", 0)) > 0
    ]
    return {
        "structural_reject_count": len(structural_rejects),
        "inter_degree_violation_count": sum(
            1 for record in structural_rejects if not record.get("structural_checks", {}).get("inter_degree_valid", True)
        ),
        "quotient_graph_violation_count": sum(
            1 for record in structural_rejects if not record.get("structural_checks", {}).get("quotient_graph_valid", True)
        ),
        "degree_sequence_violation_count": sum(
            1 for record in structural_rejects if not record.get("structural_checks", {}).get("degree_sequence_valid", True)
        ),
        "degree_preserving_candidate_count": len(degree_preserving),
        "degree_preserving_legal_count": sum(1 for record in degree_preserving if record.get("verify_is_legal")),
    }


def generate_compact_group_partition_candidates(
    *,
    max_compact_partitions: int = 50,
    max_matchings_per_partition: int = 30,
    seed: int = 0,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    partitions = _compact_group_partitions(max_compact_partitions=max_compact_partitions, rng=rng)
    candidates: list[dict[str, Any]] = []
    seen: set[tuple[Edge, ...]] = set()
    for partition_index, groups in enumerate(partitions):
        matchings = _balanced_inter_edge_matchings(groups, max_matchings=max_matchings_per_partition, rng=rng)
        for matching_index, inter_edges in enumerate(matchings):
            candidate = _build_candidate(
                source_transform="compact_group_partition_diversity",
                radius=1,
                mutation_steps=[f"compact_group_partition_diversity:{partition_index}:{matching_index}"],
                groups=groups,
                inter_edges=inter_edges,
                candidate_source_type="compact_group_partition_diversity",
                mutation_type="compact_group_partition_diversity",
                group_partition_id=f"compact_{partition_index}",
                inter_edge_matching_id=f"compact_{partition_index}_matching_{matching_index}",
                require_quotient_k4=True,
            )
            if not _fast_structural_check(candidate)["valid"]:
                continue
            key = tuple(_normalize_edge(edge) for edge in candidate["edge_list"])
            if key in seen:
                continue
            seen.add(key)
            candidates.append(candidate)
    candidates.sort(key=lambda candidate: (candidate["difficulty_score"], candidate["group_partition_id"], candidate["inter_edge_matching_id"]))
    for candidate_id, candidate in enumerate(candidates):
        candidate["candidate_id"] = 200_000 + candidate_id
    return candidates


def _compact_group_partitions(*, max_compact_partitions: int, rng: random.Random) -> list[list[Group]]:
    compact_groups = [
        tuple(nodes)
        for nodes in combinations(range(16), 4)
        if _group_bbox_area(nodes) <= 600
        and not _is_single_row_or_col(nodes)
    ]
    compact_groups.sort(key=lambda group: (_group_bbox_area(group), _group_internal_length(group), group))
    partitions: list[list[Group]] = []
    seen: set[tuple[Group, ...]] = set()

    def backtrack(start: int, selected: list[Group], used_nodes: set[int]) -> None:
        if len(partitions) >= max_compact_partitions:
            return
        if len(selected) == 4:
            if len(used_nodes) != 16:
                return
            partition = tuple(sorted(tuple(sorted(group)) for group in selected))
            if partition in seen:
                return
            seen.add(partition)
            partitions.append([tuple(group) for group in partition])
            return
        for index in range(start, len(compact_groups)):
            group = compact_groups[index]
            if used_nodes & set(group):
                continue
            if _partial_partition_is_row_or_col_heavy([*selected, group]):
                continue
            backtrack(index + 1, [*selected, group], used_nodes | set(group))

    backtrack(0, [], set())
    rng.shuffle(partitions)
    partitions.sort(key=lambda partition: (sum(_group_bbox_area(group) for group in partition), _partition_internal_length(partition), partition))
    return partitions[:max_compact_partitions]


def _balanced_inter_edge_matchings(
    groups: Sequence[Sequence[int]],
    *,
    max_matchings: int,
    rng: random.Random,
) -> list[list[Edge]]:
    group_pairs = list(combinations(range(4), 2))
    options_by_pair: dict[tuple[int, int], list[Edge]] = {}
    for left_group, right_group in group_pairs:
        options = [
            _normalize_edge((left_node, right_node))
            for left_node in groups[left_group]
            for right_node in groups[right_group]
            if _edge_length((left_node, right_node)) in {10, 20, 30}
        ]
        options.sort(key=lambda edge: (_edge_length(edge), edge))
        options_by_pair[(left_group, right_group)] = options
    ordered_pairs = sorted(group_pairs, key=lambda pair: len(options_by_pair[pair]))
    matchings: list[list[Edge]] = []
    seen: set[tuple[Edge, ...]] = set()

    def backtrack(pair_index: int, selected: list[Edge], used_nodes: set[int]) -> None:
        if len(matchings) >= max_matchings:
            return
        if pair_index == len(ordered_pairs):
            inter_edges = sorted(selected)
            if sum(_edge_length(edge) for edge in inter_edges) > 100:
                return
            key = tuple(inter_edges)
            if key in seen:
                return
            seen.add(key)
            matchings.append(inter_edges)
            return
        pair = ordered_pairs[pair_index]
        options = list(options_by_pair[pair])
        rng.shuffle(options)
        options.sort(key=lambda edge: (_edge_length(edge), edge))
        for edge in options:
            if edge[0] in used_nodes or edge[1] in used_nodes:
                continue
            backtrack(pair_index + 1, [*selected, edge], used_nodes | set(edge))

    backtrack(0, [], set())
    matchings.sort(key=lambda matching: (sum(_edge_length(edge) for edge in matching), matching))
    return matchings[:max_matchings]


def _mutation_type_from_steps(radius: int, mutation_steps: Sequence[str]) -> str:
    if radius == 0:
        return "radius_0_baseline"
    for step in mutation_steps:
        prefix = str(step).split(":", 1)[0]
        if prefix:
            return prefix
    return f"radius_{radius}_mutation"


def _group_partition_id(groups: Sequence[Sequence[int]]) -> str:
    return "|".join(",".join(str(node) for node in group) for group in sorted(tuple(sorted(group)) for group in groups))


def _inter_edge_matching_id(inter_edges: Sequence[Sequence[int]]) -> str:
    return "|".join(f"{edge[0]}-{edge[1]}" for edge in sorted(_normalize_edge(edge) for edge in inter_edges))


def _is_single_row_or_col(nodes: Sequence[int]) -> bool:
    coords = [GRID_COORDS[int(node)] for node in nodes]
    return len({coord[0] for coord in coords}) == 1 or len({coord[1] for coord in coords}) == 1


def _partial_partition_is_row_or_col_heavy(groups: Sequence[Sequence[int]]) -> bool:
    return sum(1 for group in groups if _is_single_row_or_col(group)) > 0


def _group_internal_length(group: Sequence[int]) -> int:
    return sum(_edge_length(edge) for edge in combinations(group, 2))


def _partition_internal_length(partition: Sequence[Sequence[int]]) -> int:
    return sum(_group_internal_length(group) for group in partition)


def _shortest_inter_edges(groups: Sequence[Sequence[int]]) -> list[Edge]:
    candidates = _short_valid_inter_edges(groups)
    selected: list[Edge] = []
    degree_counter: Counter[int] = Counter()
    for edge in candidates:
        if len(selected) == 6:
            break
        if degree_counter[edge[0]] >= 2 or degree_counter[edge[1]] >= 2:
            continue
        selected.append(edge)
        degree_counter[edge[0]] += 1
        degree_counter[edge[1]] += 1
    for edge in candidates:
        if len(selected) == 6:
            break
        if edge not in selected:
            selected.append(edge)
    return sorted(selected)


def _difficulty_score(feature_summary: Mapping[str, Any]) -> int:
    score = 0
    score += max(0, int(feature_summary.get("total_manhattan_length", 0)) - KNOWN_GOOD_FEATURES["total_manhattan_length"])
    score += 2 * max(0, int(feature_summary.get("group_bounding_box_area", 0)) - KNOWN_GOOD_FEATURES["group_bounding_box_area"])
    score += 3 * max(0, int(feature_summary.get("inter_edge_total_length", 0)) - KNOWN_GOOD_FEATURES["inter_edge_total_length"])
    score += 20 * int(feature_summary.get("long_same_row_edge_count", 0))
    score += 20 * int(feature_summary.get("long_same_col_edge_count", 0))
    score += _estimated_vertex_pressure(feature_summary)
    score += _feature_distance(feature_summary)
    histogram = feature_summary.get("edge_length_histogram", {})
    score += 30 * int(histogram.get("30", 0))
    return int(score)


def _feature_distance(feature_summary: Mapping[str, Any]) -> int:
    distance = 0
    for key, target in KNOWN_GOOD_FEATURES.items():
        distance += abs(int(feature_summary.get(key, 0)) - int(target))
    histogram = feature_summary.get("edge_length_histogram", {})
    distance += 5 * abs(int(histogram.get("10", 0)) - 22)
    distance += 5 * abs(int(histogram.get("20", 0)) - 8)
    return distance


def _estimated_vertex_pressure(feature_summary: Mapping[str, Any]) -> int:
    return 5 * (
        int(feature_summary.get("same_row_edge_count", 0))
        + int(feature_summary.get("same_col_edge_count", 0))
    )


def _difficulty_bucket(score: int) -> str:
    lower = (score // 100) * 100
    return f"{lower}-{lower + 99}"


def _add_candidate(
    candidates: list[dict[str, Any]],
    seen: set[tuple[Edge, ...]],
    candidate: dict[str, Any],
    *,
    allow_duplicate: bool = False,
) -> None:
    if not candidate["structure"]["valid"]:
        return
    key = tuple(_normalize_edge(edge) for edge in candidate["edge_list"])
    if not allow_duplicate and key in seen:
        return
    seen.add(key)
    candidate["candidate_id"] = len(candidates)
    candidates.append(candidate)


def _existing_candidate_keys(trials_path: Path) -> set[tuple[Edge, ...]]:
    return {
        tuple(_normalize_edge(edge) for edge in record.get("edge_list", []))
        for record in _read_jsonl(trials_path)
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _clear_output_files(output_path: Path) -> None:
    for filename in ["layer_pool_summary.json", "layer_pool_trials.jsonl"]:
        path = output_path / filename
        if path.exists():
            path.unlink()
    legal_dir = output_path / "legal_layers"
    if legal_dir.exists():
        for child in legal_dir.iterdir():
            if child.is_file():
                child.unlink()


def _failure_type_for_result(result: Mapping[str, Any]) -> str | None:
    if result.get("status") in {"OPTIMAL", "FEASIBLE"} and result.get("verify_report", {}).get("is_legal"):
        return None
    if result.get("status") in {"OPTIMAL", "FEASIBLE"}:
        return "VERIFY_ILLEGAL"
    failure_report = result.get("failure_report") or {}
    if isinstance(failure_report, Mapping) and failure_report.get("failure_type"):
        return str(failure_report["failure_type"])
    return str(result.get("status", "UNKNOWN_FAILURE"))


def _group_bbox_area(group: Sequence[int]) -> int:
    coords = [GRID_COORDS[int(node)] for node in group]
    xs = [coord[0] for coord in coords]
    ys = [coord[1] for coord in coords]
    return (max(xs) - min(xs)) * (max(ys) - min(ys))


def _edge_length(edge: Sequence[int]) -> int:
    dx, dy = _edge_dx_dy(_normalize_edge(edge))
    return dx + dy


def _edge_dx_dy(edge: Edge) -> tuple[int, int]:
    left_coord = GRID_COORDS[edge[0]]
    right_coord = GRID_COORDS[edge[1]]
    return abs(left_coord[0] - right_coord[0]), abs(left_coord[1] - right_coord[1])


def _normalize_edge(edge: Sequence[int]) -> Edge:
    left, right = int(edge[0]), int(edge[1])
    return (left, right) if left <= right else (right, left)


def _edge_to_json(edge: Sequence[int]) -> list[int]:
    left, right = _normalize_edge(edge)
    return [left, right]


def _edge_key(edge: Edge) -> str:
    return f"({edge[0]},{edge[1]})"


if __name__ == "__main__":
    main()
