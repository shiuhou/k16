from __future__ import annotations

import argparse
import json
import random
import sys
from itertools import combinations
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k16_router.cpsat_router import solve_layer_with_escalation  # noqa: E402
from k16_router.layer_benchmarks import build_layer_from_groups, verify_4k4_plus_6_structure  # noqa: E402
from k16_router.planarity import check_layer_planarity  # noqa: E402
from k16_router.problem import GRID_COORDS, K16_EDGE_LIST  # noqa: E402
from k16_router.route_generation import CandidateRouteConfig  # noqa: E402
from k16_router.terminal import build_terminal_boxes  # noqa: E402
from k16_router.visualize import plot_candidate_routes_debug  # noqa: E402

Edge = tuple[int, int]
Group = tuple[int, int, int, int]


def generate_decomposition(seed: int, decomposition_id: int) -> dict[str, Any]:
    """Generate one reproducible 4-layer K16 decomposition candidate."""
    rng = random.Random(_trial_seed(seed, decomposition_id))
    node_permutation = list(range(16))
    rng.shuffle(node_permutation)
    base_partitions = _affine_spread_partitions()
    omitted_partition_index = rng.randrange(len(base_partitions))
    selected_partitions = [
        partition
        for index, partition in enumerate(base_partitions)
        if index != omitted_partition_index
    ]

    layers: list[dict[str, Any]] = []
    intra_edges: set[Edge] = set()
    mapped_partitions: list[list[Group]] = []
    for partition in selected_partitions:
        mapped_groups = [
            tuple(sorted(node_permutation[node] for node in group))
            for group in partition
        ]
        mapped_groups = sorted(mapped_groups)
        mapped_partitions.append(mapped_groups)
        intra_edges.update(_k4_edges_for_groups(mapped_groups))

    remaining_edges = sorted(set(K16_EDGE_LIST) - intra_edges)
    rng.shuffle(remaining_edges)
    inter_edge_chunks = [
        sorted(remaining_edges[index * 6 : (index + 1) * 6])
        for index in range(4)
    ]

    for layer_index, groups in enumerate(mapped_partitions):
        inter_edges = inter_edge_chunks[layer_index]
        layer_edges = build_layer_from_groups(groups, inter_edges)
        layers.append(
            {
                "layer_index": layer_index,
                "groups": [list(group) for group in groups],
                "inter_edges": [_edge_to_json(edge) for edge in inter_edges],
                "edges": [_edge_to_json(edge) for edge in layer_edges],
            }
        )

    return {
        "decomposition_id": int(decomposition_id),
        "seed": _trial_seed(seed, decomposition_id),
        "omitted_partition_index": omitted_partition_index,
        "layers": layers,
    }


def run_decomposition_search(
    *,
    output_dir: str | Path,
    max_decompositions: int,
    seed: int,
    per_layer_time_limit: float,
    max_routes_per_edge: int,
    grid_margin: int,
    resume: bool = False,
) -> dict[str, Any]:
    """Run the Stage 6A planarity-filtered decomposition search."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    trials_path = output_path / "decomposition_trials.jsonl"
    summary_path = output_path / "run_summary.json"
    best_failure_path = output_path / "best_failure_summary.json"

    if not resume:
        _clear_previous_outputs(output_path)

    start_id = _next_decomposition_id(trials_path) if resume else 0
    config = _single_layer_quick_config(
        per_layer_time_limit=per_layer_time_limit,
        max_routes_per_edge=max_routes_per_edge,
        grid_margin=grid_margin,
    )

    trial_records: list[dict[str, Any]] = []
    best_failure: dict[str, Any] | None = None
    successful_trial: dict[str, Any] | None = None
    successful_results: list[Mapping[str, Any]] | None = None

    with trials_path.open("a" if resume else "w", encoding="utf-8") as trial_file:
        for decomposition_id in range(start_id, start_id + max_decompositions):
            decomposition = generate_decomposition(seed=seed, decomposition_id=decomposition_id)
            trial, layer_results = _run_trial(decomposition, config)
            trial_records.append(trial)
            trial_file.write(json.dumps(trial, sort_keys=True) + "\n")
            trial_file.flush()
            best_failure = _choose_better_failure(best_failure, trial)

            if trial["total_success"]:
                successful_trial = trial
                successful_results = layer_results
                _write_solution_artifacts(output_path, decomposition, layer_results, config)
                break

    all_trial_records = _read_jsonl(trials_path)
    summary = _build_run_summary(
        all_trial_records,
        seed=seed,
        max_decompositions=max_decompositions,
        per_layer_time_limit=per_layer_time_limit,
        max_routes_per_edge=max_routes_per_edge,
        grid_margin=grid_margin,
        successful_trial=successful_trial,
    )
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    best_failure_path.write_text(
        json.dumps(best_failure or _empty_failure_summary(), indent=2),
        encoding="utf-8",
    )
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 6A planarity-filtered K16 decomposition search.")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--quick", action="store_true", help="Run bounded smoke search.")
    mode_group.add_argument("--full", action="store_true", help="Run larger local search.")
    parser.add_argument("--max-decompositions", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--per-layer-time-limit", type=float, default=None)
    parser.add_argument("--max-routes-per-edge", type=int, default=None)
    parser.add_argument("--grid-margin", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "decomposition_search")
    return parser.parse_args(argv)


def main(args: argparse.Namespace | None = None) -> dict[str, Any]:
    parsed = args or parse_args()
    settings = _settings_from_args(parsed)
    summary = run_decomposition_search(**settings)
    print(json.dumps(summary, indent=2))
    return summary


def _run_trial(
    decomposition: Mapping[str, Any],
    config: CandidateRouteConfig,
) -> tuple[dict[str, Any], list[Mapping[str, Any]]]:
    layer_groups = [layer["groups"] for layer in decomposition["layers"]]
    layer_edges_json = [layer["edges"] for layer in decomposition["layers"]]
    layer_edges = [[_normalize_edge(edge) for edge in layer["edges"]] for layer in decomposition["layers"]]
    structure_reports = [
        verify_4k4_plus_6_structure(edges, groups, decomposition["layers"][index]["inter_edges"])
        for index, (edges, groups) in enumerate(zip(layer_edges, layer_groups))
    ]
    planarity_status = [
        check_layer_planarity(edges, nodes=range(len(GRID_COORDS)))
        for edges in layer_edges
    ]
    all_planar = all(status.get("is_planar") for status in planarity_status)

    cpsat_status = ["SKIPPED_NON_PLANAR"] * 4
    failure_type = [
        "TYPE P: abstract_nonplanar_layer"
        if not status.get("is_planar")
        else "SKIPPED_DUE_TO_NONPLANAR_DECOMPOSITION"
        for status in planarity_status
    ]
    verify_is_legal: list[bool | None] = [None] * 4
    solve_time: list[float] = [0.0] * 4
    selected_route_count: list[int] = [0] * 4
    layer_results: list[Mapping[str, Any]] = []

    if all_planar:
        cpsat_status = []
        failure_type = []
        verify_is_legal = []
        solve_time = []
        selected_route_count = []
        for edges in layer_edges:
            started_at = perf_counter()
            result = solve_layer_with_escalation(edges, GRID_COORDS, [config])
            elapsed = perf_counter() - started_at
            layer_results.append(result)
            cpsat_status.append(str(result.get("status")))
            failure_type.append(_failure_type_for_result(result))
            verify_is_legal.append(bool(result.get("verify_report", {}).get("is_legal")))
            solve_time.append(float(_solve_time_for_result(result, elapsed)))
            selected_route_count.append(int(result.get("selected_route_count", 0)))

    total_success = bool(
        all_planar
        and len(layer_results) == 4
        and all(status in {"OPTIMAL", "FEASIBLE"} for status in cpsat_status)
        and all(verify_is_legal)
    )
    trial = {
        "decomposition_id": decomposition["decomposition_id"],
        "seed": decomposition["seed"],
        "layer_groups": layer_groups,
        "layer_edges": layer_edges_json,
        "structure_valid": all(report["valid"] for report in structure_reports),
        "structure_reports": structure_reports,
        "planarity_status": planarity_status,
        "cpsat_status": cpsat_status,
        "failure_type": failure_type,
        "verify_is_legal": verify_is_legal,
        "solve_time": solve_time,
        "selected_route_count": selected_route_count,
        "total_success": total_success,
    }
    return trial, layer_results


def _settings_from_args(args: argparse.Namespace) -> dict[str, Any]:
    quick = bool(args.quick or not args.full)
    return {
        "output_dir": args.output_dir,
        "max_decompositions": args.max_decompositions if args.max_decompositions is not None else (10 if quick else 250),
        "seed": args.seed,
        "resume": args.resume,
        "per_layer_time_limit": args.per_layer_time_limit if args.per_layer_time_limit is not None else (5 if quick else 20),
        "max_routes_per_edge": args.max_routes_per_edge if args.max_routes_per_edge is not None else (20 if quick else 50),
        "grid_margin": args.grid_margin if args.grid_margin is not None else (15 if quick else 20),
    }


def _single_layer_quick_config(
    *,
    per_layer_time_limit: float,
    max_routes_per_edge: int,
    grid_margin: int,
) -> CandidateRouteConfig:
    return CandidateRouteConfig(
        config_name="Stage 6A quick single-layer",
        max_routes_per_edge=max_routes_per_edge,
        grid_margin=grid_margin,
        outer_margin_levels=3,
        port_slack=0,
        force_port_pair_enumeration=True,
        time_limit_seconds=per_layer_time_limit,
        num_workers=8,
        run_optimization_after_feasible=False,
    )


def _write_solution_artifacts(
    output_path: Path,
    decomposition: Mapping[str, Any],
    layer_results: Sequence[Mapping[str, Any]],
    config: CandidateRouteConfig,
) -> None:
    solution = {
        "decomposition_id": decomposition["decomposition_id"],
        "seed": decomposition["seed"],
        "layer_count": len(layer_results),
        "layers": [
            {
                "layer_index": index,
                "groups": decomposition["layers"][index]["groups"],
                "edges": decomposition["layers"][index]["edges"],
                "status": result.get("status"),
                "selected_route_count": result.get("selected_route_count", 0),
                "verify_report": result.get("verify_report", {}),
                "is_legal": result.get("verify_report", {}).get("is_legal", False),
                "selected_routes": result.get("selected_routes", []),
            }
            for index, result in enumerate(layer_results)
        ],
    }
    (output_path / "solution.json").write_text(json.dumps(solution, indent=2), encoding="utf-8")
    for layer_index, result in enumerate(layer_results):
        _plot_layer_solution(result, decomposition["layers"][layer_index]["edges"], config, output_path / f"layer_{layer_index}.png")


def _plot_layer_solution(
    result: Mapping[str, Any],
    layer_edges: Sequence[Sequence[int]],
    config: CandidateRouteConfig,
    output_path: Path,
) -> None:
    selected_route_options = {
        tuple(selected["edge"]): [selected["route_option"]]
        for selected in result.get("selected_route_options", [])
    }
    terminal_boxes = build_terminal_boxes(GRID_COORDS, [_normalize_edge(edge) for edge in layer_edges], config)
    plot_candidate_routes_debug(
        selected_route_options,
        terminal_boxes,
        GRID_COORDS,
        output_path=output_path,
        title=f"Decomposition Layer {output_path.stem.split('_')[-1]}",
    )


def _build_run_summary(
    trial_records: Sequence[Mapping[str, Any]],
    *,
    seed: int,
    max_decompositions: int,
    per_layer_time_limit: float,
    max_routes_per_edge: int,
    grid_margin: int,
    successful_trial: Mapping[str, Any] | None,
) -> dict[str, Any]:
    return {
        "seed": seed,
        "max_decompositions": max_decompositions,
        "trial_count": len(trial_records),
        "per_layer_time_limit": per_layer_time_limit,
        "max_routes_per_edge": max_routes_per_edge,
        "grid_margin": grid_margin,
        "planarity_skipped_count": sum(1 for trial in trial_records if any(not status.get("is_planar") for status in trial["planarity_status"])),
        "all_planar_count": sum(1 for trial in trial_records if all(status.get("is_planar") for status in trial["planarity_status"])),
        "found_solution": successful_trial is not None,
        "successful_decomposition_id": successful_trial.get("decomposition_id") if successful_trial else None,
    }


def _choose_better_failure(current: Mapping[str, Any] | None, trial: Mapping[str, Any]) -> dict[str, Any]:
    candidate = {
        "decomposition_id": trial["decomposition_id"],
        "seed": trial["seed"],
        "planar_layer_count": sum(1 for status in trial["planarity_status"] if status.get("is_planar")),
        "legal_layer_count": sum(1 for legal in trial["verify_is_legal"] if legal is True),
        "cpsat_status": trial["cpsat_status"],
        "failure_type": trial["failure_type"],
        "verify_is_legal": trial["verify_is_legal"],
    }
    if current is None:
        return candidate
    current_score = (int(current["planar_layer_count"]), int(current["legal_layer_count"]))
    candidate_score = (candidate["planar_layer_count"], candidate["legal_layer_count"])
    return candidate if candidate_score > current_score else dict(current)


def _empty_failure_summary() -> dict[str, Any]:
    return {
        "decomposition_id": None,
        "seed": None,
        "planar_layer_count": 0,
        "legal_layer_count": 0,
        "cpsat_status": [],
        "failure_type": [],
        "verify_is_legal": [],
    }


def _clear_previous_outputs(output_path: Path) -> None:
    for filename in [
        "run_summary.json",
        "decomposition_trials.jsonl",
        "best_failure_summary.json",
        "solution.json",
        "layer_0.png",
        "layer_1.png",
        "layer_2.png",
        "layer_3.png",
    ]:
        path = output_path / filename
        if path.exists():
            path.unlink()


def _next_decomposition_id(trials_path: Path) -> int:
    if not trials_path.exists():
        return 0
    lines = [line for line in trials_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        return 0
    last = json.loads(lines[-1])
    return int(last["decomposition_id"]) + 1


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _solve_time_for_result(result: Mapping[str, Any], fallback: float) -> float:
    attempts = result.get("attempts") or []
    if attempts:
        return sum(float(attempt.get("solve_time", 0.0)) for attempt in attempts)
    return fallback


def _failure_type_for_result(result: Mapping[str, Any]) -> str | None:
    if result.get("status") in {"OPTIMAL", "FEASIBLE"} and result.get("verify_report", {}).get("is_legal"):
        return None
    failure_report = result.get("failure_report") or {}
    if isinstance(failure_report, Mapping) and failure_report.get("failure_type"):
        return str(failure_report["failure_type"])
    if result.get("status") in {"OPTIMAL", "FEASIBLE"}:
        return "VERIFY_ILLEGAL"
    return str(result.get("status", "UNKNOWN_FAILURE"))


def _trial_seed(seed: int, decomposition_id: int) -> int:
    return int(seed) + int(decomposition_id) * 1_000_003


def _affine_spread_partitions() -> list[list[Group]]:
    subspaces = [_vertical_subspace()]
    subspaces.extend(_graph_subspace(matrix) for matrix in _f4_multiplication_matrices())
    return [_coset_partition(subspace) for subspace in subspaces]


def _vertical_subspace() -> tuple[int, ...]:
    return tuple(_vector(0, y) for y in range(4))


def _graph_subspace(matrix: tuple[tuple[int, int], tuple[int, int]]) -> tuple[int, ...]:
    return tuple(_vector(x, _matrix_times_vector(matrix, x)) for x in range(4))


def _f4_multiplication_matrices() -> tuple[tuple[tuple[int, int], tuple[int, int]], ...]:
    return (
        ((0, 0), (0, 0)),
        ((1, 0), (0, 1)),
        ((0, 1), (1, 1)),
        ((1, 1), (1, 0)),
    )


def _matrix_times_vector(matrix: tuple[tuple[int, int], tuple[int, int]], vector: int) -> int:
    x0 = vector & 1
    x1 = (vector >> 1) & 1
    y0 = (matrix[0][0] & x0) ^ (matrix[0][1] & x1)
    y1 = (matrix[1][0] & x0) ^ (matrix[1][1] & x1)
    return y0 | (y1 << 1)


def _vector(x: int, y: int) -> int:
    return int(x) | (int(y) << 2)


def _coset_partition(subspace: Sequence[int]) -> list[Group]:
    seen: set[int] = set()
    groups: list[Group] = []
    for root in range(16):
        if root in seen:
            continue
        group = tuple(sorted(root ^ element for element in subspace))
        seen.update(group)
        groups.append(group)
    return sorted(groups)


def _k4_edges_for_groups(groups: Sequence[Sequence[int]]) -> set[Edge]:
    return {
        _normalize_edge(edge)
        for group in groups
        for edge in combinations(group, 2)
    }


def _normalize_edge(edge: Sequence[int]) -> Edge:
    left, right = int(edge[0]), int(edge[1])
    return (left, right) if left <= right else (right, left)


def _edge_to_json(edge: Sequence[int]) -> list[int]:
    normalized = _normalize_edge(edge)
    return [normalized[0], normalized[1]]


if __name__ == "__main__":
    main()
