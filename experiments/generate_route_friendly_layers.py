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

from k16_router.cpsat_router import solve_layer_with_escalation  # noqa: E402
from k16_router.layer_benchmarks import LOCAL_2X2_K4_GROUPS, LOCAL_INTER_EDGES, build_layer_from_groups, verify_4k4_plus_6_structure  # noqa: E402
from k16_router.planarity import check_layer_planarity  # noqa: E402
from k16_router.problem import GRID_COORDS  # noqa: E402
from k16_router.route_generation import CandidateRouteConfig  # noqa: E402
from k16_router.terminal import build_terminal_boxes  # noqa: E402

Edge = tuple[int, int]
Group = tuple[int, int, int, int]

CONFIG_PRESETS: dict[str, dict[str, float | int]] = {
    "quick": {"max_routes_per_edge": 20, "grid_margin": 15, "time_limit": 5},
    "medium": {"max_routes_per_edge": 50, "grid_margin": 30, "time_limit": 15},
    "strong": {"max_routes_per_edge": 80, "grid_margin": 45, "time_limit": 30},
}


def generate_route_friendly_layer(layer_id: int, seed: int = 0) -> dict[str, Any]:
    """Generate one compact 4*K4 + 6 inter-edge single-layer candidate."""
    rng = random.Random(int(seed) + int(layer_id) * 1009)
    groups = _route_friendly_groups(layer_id, rng)
    inter_edges = _route_friendly_inter_edges(groups, layer_id, rng)
    edge_list = build_layer_from_groups(groups, inter_edges)
    features = analyze_layer_features(edge_list, groups, inter_edges)
    structure = verify_4k4_plus_6_structure(edge_list, groups, inter_edges)
    return {
        "layer_id": int(layer_id),
        "groups": [list(group) for group in groups],
        "inter_edges": [_edge_to_json(edge) for edge in inter_edges],
        "edge_list": [_edge_to_json(edge) for edge in edge_list],
        "features": features,
        "structure": structure,
    }


def run_route_friendly_layer_generation(
    *,
    output_dir: str | Path,
    max_layers: int,
    seed: int = 0,
    config_name: str = "quick",
) -> dict[str, Any]:
    output_path = Path(output_dir)
    legal_dir = output_path / "legal_layers"
    output_path.mkdir(parents=True, exist_ok=True)
    legal_dir.mkdir(parents=True, exist_ok=True)
    _clear_output_files(output_path)
    legal_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_path / "layer_pool_summary.json"
    trials_path = output_path / "layer_pool_trials.jsonl"
    config = build_solver_config(config_name)
    trial_records: list[dict[str, Any]] = []
    legal_layer_ids: list[int] = []

    seen_layers: set[tuple[Edge, ...]] = set()
    attempts = 0
    layer_id = 0
    with trials_path.open("w", encoding="utf-8") as trial_file:
        while len(trial_records) < max_layers and attempts < max_layers * 5:
            candidate = generate_route_friendly_layer(layer_id=layer_id, seed=seed)
            layer_id += 1
            attempts += 1
            edge_key = tuple(_normalize_edge(edge) for edge in candidate["edge_list"])
            if edge_key in seen_layers:
                continue
            seen_layers.add(edge_key)
            record, result = _evaluate_candidate(candidate, config)
            trial_records.append(record)
            trial_file.write(json.dumps(record, sort_keys=True) + "\n")
            trial_file.flush()
            if record["verify_is_legal"]:
                legal_layer_ids.append(int(record["layer_id"]))
                _save_legal_layer(legal_dir, record, result, config)

    summary = _summary(
        output_path=output_path,
        seed=seed,
        max_layers=max_layers,
        config=config,
        generated_attempt_count=attempts,
        records=trial_records,
        legal_layer_ids=legal_layer_ids,
    )
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_solver_config(config_name: str) -> CandidateRouteConfig:
    if config_name not in CONFIG_PRESETS:
        raise ValueError(f"unknown route-friendly config: {config_name}")
    preset = CONFIG_PRESETS[config_name]
    return CandidateRouteConfig(
        config_name=f"Stage 6C {config_name}",
        max_routes_per_edge=int(preset["max_routes_per_edge"]),
        grid_margin=int(preset["grid_margin"]),
        outer_margin_levels=3,
        port_slack=0,
        force_port_pair_enumeration=True,
        time_limit_seconds=float(preset["time_limit"]),
        num_workers=8,
        run_optimization_after_feasible=False,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate route-friendly single-layer legal pool candidates.")
    parser.add_argument("--quick", action="store_true", help="Run bounded route-friendly layer generation.")
    parser.add_argument("--max-layers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config", choices=sorted(CONFIG_PRESETS), default=None)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "legal_layer_pool")
    return parser.parse_args(argv)


def main(args: argparse.Namespace | None = None) -> dict[str, Any]:
    parsed = args or parse_args()
    quick = bool(parsed.quick)
    max_layers = parsed.max_layers if parsed.max_layers is not None else (20 if quick else 100)
    config_name = parsed.config or "medium"
    summary = run_route_friendly_layer_generation(
        output_dir=parsed.output_dir,
        max_layers=max_layers,
        seed=parsed.seed,
        config_name=config_name,
    )
    print(json.dumps(summary, indent=2))
    return summary


def analyze_layer_features(
    edge_list: Sequence[Sequence[int]],
    groups: Sequence[Sequence[int]],
    inter_edges: Sequence[Sequence[int]],
) -> dict[str, Any]:
    normalized_edges = sorted(_normalize_edge(edge) for edge in edge_list)
    normalized_inter_edges = sorted(_normalize_edge(edge) for edge in inter_edges)
    degree_counter: Counter[int] = Counter()
    same_row_edge_count = 0
    same_col_edge_count = 0
    long_same_row_edge_count = 0
    long_same_col_edge_count = 0
    total_manhattan_length = 0
    for left, right in normalized_edges:
        degree_counter[left] += 1
        degree_counter[right] += 1
        dx, dy = _edge_dx_dy((left, right))
        length = dx + dy
        total_manhattan_length += length
        if dy == 0:
            same_row_edge_count += 1
            if dx >= 20:
                long_same_row_edge_count += 1
        if dx == 0:
            same_col_edge_count += 1
            if dy >= 20:
                long_same_col_edge_count += 1
    group_areas = [_group_bbox_area(group) for group in groups]
    hotspot = _estimated_grid_vertex_hotspot(normalized_edges)
    return {
        "same_row_edge_count": same_row_edge_count,
        "same_col_edge_count": same_col_edge_count,
        "long_same_row_edge_count": long_same_row_edge_count,
        "long_same_col_edge_count": long_same_col_edge_count,
        "max_degree": max((degree_counter[node] for node in range(16)), default=0),
        "total_manhattan_length": total_manhattan_length,
        "group_bounding_box_area": sum(group_areas),
        "group_bounding_box_areas": group_areas,
        "inter_edge_total_length": sum(_edge_length(edge) for edge in normalized_inter_edges),
        "estimated_grid_vertex_hotspot_score": hotspot["score"],
        "estimated_grid_vertex_hotspot_max_usage": hotspot["max_usage"],
    }


def _evaluate_candidate(candidate: Mapping[str, Any], config: CandidateRouteConfig) -> tuple[dict[str, Any], Mapping[str, Any] | None]:
    edge_list = [_normalize_edge(edge) for edge in candidate["edge_list"]]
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
        "layer_id": candidate["layer_id"],
        "groups": candidate["groups"],
        "inter_edges": candidate["inter_edges"],
        "edge_list": candidate["edge_list"],
        "feature_summary": candidate["features"],
        "planarity": planarity,
        "cpsat_status": cpsat_status,
        "verify_is_legal": verify_is_legal,
        "failure_type": failure_type,
        "solve_time": solve_time,
        "selected_route_count": selected_route_count,
    }
    return record, result


def _route_friendly_groups(layer_id: int, rng: random.Random) -> list[Group]:
    if layer_id == 0:
        return [tuple(group) for group in LOCAL_2X2_K4_GROUPS]
    variants = [
        [(0, 1, 4, 5), (2, 3, 6, 7), (8, 9, 12, 13), (10, 11, 14, 15)],
        [(0, 1, 4, 8), (2, 3, 6, 10), (5, 9, 12, 13), (7, 11, 14, 15)],
        [(0, 4, 5, 8), (1, 2, 3, 6), (9, 12, 13, 14), (7, 10, 11, 15)],
        [(0, 1, 5, 6), (2, 3, 7, 11), (4, 8, 9, 13), (10, 12, 14, 15)],
    ]
    groups = [tuple(sorted(group)) for group in variants[layer_id % len(variants)]]
    if layer_id >= len(variants):
        groups = _locally_swap_groups(groups, rng)
    return sorted(groups)


def _route_friendly_inter_edges(groups: Sequence[Group], layer_id: int, rng: random.Random) -> list[Edge]:
    if layer_id == 0 and [tuple(group) for group in groups] == [tuple(group) for group in LOCAL_2X2_K4_GROUPS]:
        return [_normalize_edge(edge) for edge in LOCAL_INTER_EDGES]
    group_index_by_node = {node: index for index, group in enumerate(groups) for node in group}
    candidates = [
        edge
        for edge in combinations(range(16), 2)
        if group_index_by_node[edge[0]] != group_index_by_node[edge[1]]
    ]
    rng.shuffle(candidates)
    candidates.sort(key=lambda edge: (_inter_edge_score(edge), rng.random()))
    selected: list[Edge] = []
    degree_counter: Counter[int] = Counter()
    for edge in candidates:
        if len(selected) == 6:
            break
        if degree_counter[edge[0]] >= 2 or degree_counter[edge[1]] >= 2:
            continue
        if _would_add_too_many_long_axis_edges(selected, edge):
            continue
        selected.append(_normalize_edge(edge))
        degree_counter[edge[0]] += 1
        degree_counter[edge[1]] += 1
    for edge in candidates:
        if len(selected) == 6:
            break
        normalized = _normalize_edge(edge)
        if normalized not in selected:
            selected.append(normalized)
    return sorted(selected)


def _locally_swap_groups(groups: Sequence[Group], rng: random.Random) -> list[Group]:
    mutated = [list(group) for group in groups]
    for _ in range(rng.randint(0, 1)):
        left_index, right_index = rng.sample(range(len(mutated)), 2)
        best_pair: tuple[int, int] | None = None
        best_score = None
        for left_node in mutated[left_index]:
            for right_node in mutated[right_index]:
                trial = [list(group) for group in mutated]
                trial[left_index][trial[left_index].index(left_node)] = right_node
                trial[right_index][trial[right_index].index(right_node)] = left_node
                score = sum(_group_bbox_area(group) for group in trial)
                if best_score is None or score < best_score:
                    best_score = score
                    best_pair = (left_node, right_node)
        if best_pair is not None:
            left_node, right_node = best_pair
            mutated[left_index][mutated[left_index].index(left_node)] = right_node
            mutated[right_index][mutated[right_index].index(right_node)] = left_node
    return [tuple(sorted(group)) for group in mutated]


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
        "groups": record["groups"],
        "inter_edges": record["inter_edges"],
        "edge_list": record["edge_list"],
        "feature_summary": record["feature_summary"],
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
    from k16_router.visualize import plot_candidate_routes_debug

    selected_route_options = {
        tuple(selected["edge"]): [selected["route_option"]]
        for selected in result.get("selected_route_options", [])
    }
    terminal_boxes = build_terminal_boxes(GRID_COORDS, [_normalize_edge(edge) for edge in edge_list], config)
    plot_candidate_routes_debug(
        selected_route_options,
        terminal_boxes,
        GRID_COORDS,
        output_path=output_path,
        title=f"Route-Friendly Legal Layer {output_path.stem}",
    )


def _summary(
    *,
    output_path: Path,
    seed: int,
    max_layers: int,
    config: CandidateRouteConfig,
    generated_attempt_count: int,
    records: Sequence[Mapping[str, Any]],
    legal_layer_ids: Sequence[int],
) -> dict[str, Any]:
    status_counts = Counter(str(record.get("cpsat_status")) for record in records)
    failure_counts = Counter(str(record.get("failure_type")) for record in records if record.get("failure_type"))
    return {
        "output_dir": str(output_path),
        "seed": seed,
        "max_layers": max_layers,
        "generated_attempt_count": generated_attempt_count,
        "tested_layer_count": len(records),
        "planarity_skipped_count": sum(1 for record in records if not record.get("planarity", {}).get("is_planar")),
        "legal_layer_count": len(legal_layer_ids),
        "legal_layer_ids": list(legal_layer_ids),
        "config": {
            "config_name": config.config_name,
            "max_routes_per_edge": config.max_routes_per_edge,
            "grid_margin": config.grid_margin,
            "time_limit_seconds": config.time_limit_seconds,
        },
        "cpsat_status_counts": dict(sorted(status_counts.items())),
        "failure_type_counts": dict(sorted(failure_counts.items())),
    }


def _failure_type_for_result(result: Mapping[str, Any]) -> str | None:
    if result.get("status") in {"OPTIMAL", "FEASIBLE"} and result.get("verify_report", {}).get("is_legal"):
        return None
    if result.get("status") in {"OPTIMAL", "FEASIBLE"}:
        return "VERIFY_ILLEGAL"
    failure_report = result.get("failure_report") or {}
    if isinstance(failure_report, Mapping) and failure_report.get("failure_type"):
        return str(failure_report["failure_type"])
    return str(result.get("status", "UNKNOWN_FAILURE"))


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


def _inter_edge_score(edge: Edge) -> tuple[int, int, int]:
    dx, dy = _edge_dx_dy(edge)
    length = dx + dy
    axis_long_penalty = 20 if (dx == 0 or dy == 0) and length >= 20 else 0
    diagonal_penalty = 5 if dx and dy else 0
    return (length + axis_long_penalty + diagonal_penalty, axis_long_penalty, diagonal_penalty)


def _estimated_grid_vertex_hotspot(edges: Sequence[Edge]) -> dict[str, int]:
    usage: Counter[tuple[int, int]] = Counter()
    for edge in edges:
        polyline = _least_crowded_l_shape(edge, usage)
        for vertex in _sample_polyline_vertices(polyline):
            usage[vertex] += 1
    score = sum((count - 1) * (count - 1) for count in usage.values() if count > 1)
    return {"score": score, "max_usage": max(usage.values(), default=0)}


def _least_crowded_l_shape(edge: Edge, usage: Counter[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    start = GRID_COORDS[edge[0]]
    end = GRID_COORDS[edge[1]]
    candidates = (
        (start, (end[0], start[1]), end),
        (start, (start[0], end[1]), end),
    )
    return min(candidates, key=lambda polyline: sum(usage[vertex] for vertex in _sample_polyline_vertices(polyline)))


def _sample_polyline_vertices(polyline: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    vertices: list[tuple[int, int]] = []
    for start, end in zip(polyline, polyline[1:]):
        if start == end:
            continue
        if start[0] == end[0]:
            step = 10 if end[1] > start[1] else -10
            for y in range(start[1], end[1] + step, step):
                vertices.append((start[0], y))
        elif start[1] == end[1]:
            step = 10 if end[0] > start[0] else -10
            for x in range(start[0], end[0] + step, step):
                vertices.append((x, start[1]))
    return vertices


def _would_add_too_many_long_axis_edges(selected: Sequence[Edge], edge: Edge) -> bool:
    axis_long_count = 0
    for candidate in [*selected, _normalize_edge(edge)]:
        dx, dy = _edge_dx_dy(candidate)
        if (dx == 0 or dy == 0) and dx + dy >= 20:
            axis_long_count += 1
    return axis_long_count > 2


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


if __name__ == "__main__":
    main()
