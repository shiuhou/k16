from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k16_router.cpsat_router import solve_layer_with_escalation  # noqa: E402
from k16_router.problem import GRID_COORDS  # noqa: E402
from k16_router.route_generation import CandidateRouteConfig  # noqa: E402
from k16_router.terminal import build_terminal_boxes  # noqa: E402

Edge = tuple[int, int]

CONFIG_PRESETS: dict[str, dict[str, float | int]] = {
    "quick": {"max_routes_per_edge": 20, "grid_margin": 15, "time_limit": 5},
    "medium": {"max_routes_per_edge": 50, "grid_margin": 30, "time_limit": 15},
    "strong": {"max_routes_per_edge": 80, "grid_margin": 45, "time_limit": 30},
}


def read_trials(path: str | Path) -> list[dict[str, Any]]:
    trials_path = Path(path)
    return [
        json.loads(line)
        for line in trials_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def extract_planar_layers(trials: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    layers: list[dict[str, Any]] = []
    for trial in trials:
        layer_edges = trial.get("layer_edges", [])
        planarity_status = trial.get("planarity_status", [])
        layer_groups = trial.get("layer_groups", [])
        for layer_index, edges_json in enumerate(layer_edges):
            status = planarity_status[layer_index] if layer_index < len(planarity_status) else {}
            if not status.get("is_planar"):
                continue
            edges = sorted(_normalize_edge(edge) for edge in edges_json)
            groups = layer_groups[layer_index] if layer_index < len(layer_groups) else []
            layers.append(
                {
                    "source_decomposition_id": trial.get("decomposition_id"),
                    "source_seed": trial.get("seed"),
                    "source_layer_index": layer_index,
                    "edges": edges,
                    "edge_key": _layer_key(edges),
                    "planarity_status": dict(status),
                    "groups": groups,
                }
            )
    return layers


def unique_planar_layers(planar_layers: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[Edge, ...]] = set()
    unique: list[dict[str, Any]] = []
    for layer in planar_layers:
        key = tuple(layer["edge_key"])
        if key in seen:
            continue
        seen.add(key)
        item = dict(layer)
        item["layer_id"] = len(unique)
        unique.append(item)
    return unique


def run_layer_reroute(
    *,
    trials_file: str | Path,
    output_dir: str | Path,
    sample_size: int | None = None,
    seed: int = 0,
    config_name: str = "quick",
    time_limit: float | None = None,
    max_routes_per_edge: int | None = None,
    grid_margin: int | None = None,
) -> dict[str, Any]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    legal_dir = output_path / "legal_layers"
    legal_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_path / "layer_reroute_summary.json"
    trials_path = output_path / "layer_reroute_trials.jsonl"

    _clear_output_files(output_path)
    legal_dir.mkdir(parents=True, exist_ok=True)

    trials = read_trials(trials_file)
    planar_layers = extract_planar_layers(trials)
    unique_layers = unique_planar_layers(planar_layers)
    selected_layers = _sample_layers(unique_layers, sample_size=sample_size, seed=seed)
    config = build_reroute_config(
        config_name,
        time_limit=time_limit,
        max_routes_per_edge=max_routes_per_edge,
        grid_margin=grid_margin,
    )

    records: list[dict[str, Any]] = []
    legal_layer_ids: list[int] = []
    with trials_path.open("w", encoding="utf-8") as output:
        for layer in selected_layers:
            record, result = _reroute_one_layer(layer, config)
            records.append(record)
            output.write(json.dumps(record, sort_keys=True) + "\n")
            output.flush()
            if record["verify_is_legal"]:
                legal_layer_ids.append(int(record["layer_id"]))
                _save_legal_layer_solution(legal_dir, record, result, config, is_first=len(legal_layer_ids) == 1)

    summary = _summary(
        trials_file=trials_file,
        output_dir=output_path,
        config=config,
        seed=seed,
        sample_size=sample_size,
        extracted_count=len(planar_layers),
        unique_count=len(unique_layers),
        records=records,
        legal_layer_ids=legal_layer_ids,
    )
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_reroute_config(
    config_name: str,
    *,
    time_limit: float | None = None,
    max_routes_per_edge: int | None = None,
    grid_margin: int | None = None,
) -> CandidateRouteConfig:
    if config_name not in CONFIG_PRESETS:
        raise ValueError(f"unknown reroute config: {config_name}")
    preset = CONFIG_PRESETS[config_name]
    return CandidateRouteConfig(
        config_name=f"Stage 6B {config_name}",
        max_routes_per_edge=int(max_routes_per_edge if max_routes_per_edge is not None else preset["max_routes_per_edge"]),
        grid_margin=int(grid_margin if grid_margin is not None else preset["grid_margin"]),
        outer_margin_levels=3,
        port_slack=0,
        force_port_pair_enumeration=True,
        time_limit_seconds=float(time_limit if time_limit is not None else preset["time_limit"]),
        num_workers=8,
        run_optimization_after_feasible=False,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reroute unique planar layers extracted from decomposition trial JSONL.")
    parser.add_argument("--trials-file", type=Path, default=ROOT / "outputs" / "decomposition_search" / "pilot_seed0" / "decomposition_trials.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "decomposition_search" / "pilot_seed0_layer_reroute")
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config", choices=sorted(CONFIG_PRESETS), default="quick")
    parser.add_argument("--time-limit", type=float, default=None)
    parser.add_argument("--max-routes-per-edge", type=int, default=None)
    parser.add_argument("--grid-margin", type=int, default=None)
    return parser.parse_args(argv)


def main(args: argparse.Namespace | None = None) -> dict[str, Any]:
    parsed = args or parse_args()
    summary = run_layer_reroute(
        trials_file=parsed.trials_file,
        output_dir=parsed.output_dir,
        sample_size=parsed.sample_size,
        seed=parsed.seed,
        config_name=parsed.config,
        time_limit=parsed.time_limit,
        max_routes_per_edge=parsed.max_routes_per_edge,
        grid_margin=parsed.grid_margin,
    )
    print(json.dumps(summary, indent=2))
    return summary


def _reroute_one_layer(layer: Mapping[str, Any], config: CandidateRouteConfig) -> tuple[dict[str, Any], Mapping[str, Any]]:
    edges = list(layer["edges"])
    started_at = perf_counter()
    result = solve_layer_with_escalation(edges, GRID_COORDS, [config])
    elapsed = perf_counter() - started_at
    verify_is_legal = bool(result.get("verify_report", {}).get("is_legal"))
    record = {
        "layer_id": int(layer["layer_id"]),
        "source_decomposition_id": layer.get("source_decomposition_id"),
        "source_layer_index": layer.get("source_layer_index"),
        "edges": [_edge_to_json(edge) for edge in edges],
        "cpsat_status": result.get("status"),
        "verify_is_legal": verify_is_legal,
        "failure_type": _failure_type_for_result(result),
        "solve_time": elapsed,
        "selected_route_count": int(result.get("selected_route_count", 0)),
        "features": analyze_layer_features(edges, layer.get("groups")),
    }
    return record, result


def analyze_layer_features(edges: Sequence[Edge], groups: object | None = None) -> dict[str, Any]:
    normalized_edges = sorted(_normalize_edge(edge) for edge in edges)
    degree_counter: Counter[int] = Counter()
    length_histogram: Counter[int] = Counter()
    same_row_edge_count = 0
    same_col_edge_count = 0
    long_same_row_edge_count = 0
    long_same_col_edge_count = 0
    for left, right in normalized_edges:
        degree_counter[left] += 1
        degree_counter[right] += 1
        left_coord = GRID_COORDS[left]
        right_coord = GRID_COORDS[right]
        dx = abs(left_coord[0] - right_coord[0])
        dy = abs(left_coord[1] - right_coord[1])
        length = dx + dy
        length_histogram[length] += 1
        if dy == 0:
            same_row_edge_count += 1
            if dx >= 20:
                long_same_row_edge_count += 1
        if dx == 0:
            same_col_edge_count += 1
            if dy >= 20:
                long_same_col_edge_count += 1
    degrees = [degree_counter[node] for node in range(len(GRID_COORDS))]
    return {
        "max_degree": max(degrees, default=0),
        "degree_sequence": sorted(degrees, reverse=True),
        "same_row_edge_count": same_row_edge_count,
        "same_col_edge_count": same_col_edge_count,
        "long_same_row_edge_count": long_same_row_edge_count,
        "long_same_col_edge_count": long_same_col_edge_count,
        "edge_length_histogram": {str(length): count for length, count in sorted(length_histogram.items())},
        "k4_group_shape_summary": _k4_group_shape_summary(groups),
    }


def _k4_group_shape_summary(groups: object | None) -> list[dict[str, Any]]:
    if not isinstance(groups, list):
        return []
    summary: list[dict[str, Any]] = []
    for group in groups:
        if not isinstance(group, list) or not group:
            summary.append({"nodes": [], "width": 0, "height": 0, "shape": "EMPTY"})
            continue
        nodes = [int(node) for node in group]
        coords = [GRID_COORDS[node] for node in nodes]
        xs = [coord[0] for coord in coords]
        ys = [coord[1] for coord in coords]
        width = max(xs) - min(xs)
        height = max(ys) - min(ys)
        if height == 0:
            shape = "SAME_ROW"
        elif width == 0:
            shape = "SAME_COL"
        elif width == height:
            shape = "SQUARE_OR_DIAGONAL"
        else:
            shape = "RECTANGULAR_OR_MIXED"
        summary.append({"nodes": nodes, "width": width, "height": height, "shape": shape})
    return summary


def _save_legal_layer_solution(
    legal_dir: Path,
    record: Mapping[str, Any],
    result: Mapping[str, Any],
    config: CandidateRouteConfig,
    *,
    is_first: bool,
) -> None:
    layer_id = int(record["layer_id"])
    solution = {
        "layer_id": layer_id,
        "source_decomposition_id": record.get("source_decomposition_id"),
        "source_layer_index": record.get("source_layer_index"),
        "edges": record["edges"],
        "status": result.get("status"),
        "selected_route_count": result.get("selected_route_count", 0),
        "selected_routes": result.get("selected_routes", []),
        "selected_route_scores": result.get("selected_route_scores", {}),
        "selected_resource_summary": result.get("selected_resource_summary", {}),
        "verify_report": result.get("verify_report", {}),
        "is_legal": result.get("verify_report", {}).get("is_legal", False),
    }
    layer_solution_path = legal_dir / f"layer_{layer_id}_solution.json"
    layer_solution_path.write_text(json.dumps(solution, indent=2), encoding="utf-8")
    if is_first:
        (legal_dir / "legal_layer_solution.json").write_text(json.dumps(solution, indent=2), encoding="utf-8")

    _plot_legal_layer_solution(result, record["edges"], config, legal_dir / f"layer_{layer_id}.png")
    if is_first:
        _plot_legal_layer_solution(result, record["edges"], config, legal_dir / "legal_layer.png")


def _plot_legal_layer_solution(
    result: Mapping[str, Any],
    layer_edges: Sequence[Sequence[int]],
    config: CandidateRouteConfig,
    output_path: Path,
) -> None:
    from k16_router.visualize import plot_candidate_routes_debug

    selected_route_options = {
        tuple(selected["edge"]): [selected["route_option"]]
        for selected in result.get("selected_route_options", [])
    }
    edges = [_normalize_edge(edge) for edge in layer_edges]
    terminal_boxes = build_terminal_boxes(GRID_COORDS, edges, config)
    plot_candidate_routes_debug(
        selected_route_options,
        terminal_boxes,
        GRID_COORDS,
        output_path=output_path,
        title=f"Legal Rerouted Layer {output_path.stem}",
    )


def _sample_layers(layers: Sequence[Mapping[str, Any]], *, sample_size: int | None, seed: int) -> list[dict[str, Any]]:
    copied = [dict(layer) for layer in layers]
    if sample_size is None or sample_size >= len(copied):
        return copied
    rng = random.Random(seed)
    return [dict(layer) for layer in rng.sample(copied, sample_size)]


def _summary(
    *,
    trials_file: str | Path,
    output_dir: Path,
    config: CandidateRouteConfig,
    seed: int,
    sample_size: int | None,
    extracted_count: int,
    unique_count: int,
    records: Sequence[Mapping[str, Any]],
    legal_layer_ids: Sequence[int],
) -> dict[str, Any]:
    status_counts = Counter(str(record.get("cpsat_status")) for record in records)
    failure_counts = Counter(str(record.get("failure_type")) for record in records if record.get("failure_type"))
    return {
        "trials_file": str(trials_file),
        "output_dir": str(output_dir),
        "seed": seed,
        "sample_size": sample_size,
        "config": {
            "config_name": config.config_name,
            "max_routes_per_edge": config.max_routes_per_edge,
            "grid_margin": config.grid_margin,
            "time_limit_seconds": config.time_limit_seconds,
        },
        "extracted_planar_layer_count": extracted_count,
        "unique_planar_layer_count": unique_count,
        "routed_layer_count": len(records),
        "legal_layer_count": len(legal_layer_ids),
        "legal_layer_ids": list(legal_layer_ids),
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
    for filename in ["layer_reroute_summary.json", "layer_reroute_trials.jsonl"]:
        path = output_path / filename
        if path.exists():
            path.unlink()
    legal_dir = output_path / "legal_layers"
    if legal_dir.exists():
        for child in legal_dir.iterdir():
            if child.is_file():
                child.unlink()


def _layer_key(edges: Sequence[Edge]) -> tuple[Edge, ...]:
    return tuple(sorted(_normalize_edge(edge) for edge in edges))


def _normalize_edge(edge: Sequence[int]) -> Edge:
    left, right = int(edge[0]), int(edge[1])
    return (left, right) if left <= right else (right, left)


def _edge_to_json(edge: Sequence[int]) -> list[int]:
    left, right = _normalize_edge(edge)
    return [left, right]


if __name__ == "__main__":
    main()
