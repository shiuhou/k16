from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k16_router.cpsat_router import solve_layer_with_escalation  # noqa: E402
from k16_router.layer_benchmarks import (  # noqa: E402
    LOCAL_2X2_K4_GROUPS,
    LOCAL_30_EDGE_BENCHMARK,
    LOCAL_INTER_EDGES,
    build_layer_from_groups,
    verify_4k4_plus_6_structure,
)
from k16_router.planarity import check_layer_planarity  # noqa: E402
from k16_router.problem import GRID_COORDS  # noqa: E402
from k16_router.route_generation import CandidateRouteConfig  # noqa: E402
from k16_router.terminal import build_terminal_boxes  # noqa: E402

Edge = tuple[int, int]
Group = tuple[int, int, int, int]
NodeTransform = Callable[[int, int], tuple[int, int]]

D4_TRANSFORMS: dict[str, NodeTransform] = {
    "LOCAL_30_EDGE_BENCHMARK": lambda row, col: (row, col),
    "rotate_90": lambda row, col: (col, 3 - row),
    "rotate_180": lambda row, col: (3 - row, 3 - col),
    "rotate_270": lambda row, col: (3 - col, row),
    "reflect_x": lambda row, col: (3 - row, col),
    "reflect_y": lambda row, col: (row, 3 - col),
    "reflect_diag": lambda row, col: (col, row),
    "reflect_anti_diag": lambda row, col: (3 - col, 3 - row),
}


def build_calibration_config() -> CandidateRouteConfig:
    return CandidateRouteConfig(
        config_name="Stage 6C.1 known-good calibration",
        max_routes_per_edge=200,
        grid_margin=30,
        outer_margin_levels=3,
        port_slack=0,
        force_port_pair_enumeration=True,
        time_limit_seconds=90,
        num_workers=8,
        run_optimization_after_feasible=False,
    )


def build_known_good_candidates() -> list[dict[str, Any]]:
    return [
        build_transformed_local_layer(transform_name, transform)
        for transform_name, transform in D4_TRANSFORMS.items()
    ]


def build_transformed_local_layer(transform_name: str, transform: NodeTransform) -> dict[str, Any]:
    node_map = _d4_node_map(transform)
    groups = [
        tuple(sorted(node_map[node] for node in group))
        for group in LOCAL_2X2_K4_GROUPS
    ]
    inter_edges = [
        _normalize_edge((node_map[left], node_map[right]))
        for left, right in LOCAL_INTER_EDGES
    ]
    edge_list = build_layer_from_groups(groups, inter_edges)
    return {
        "layer_id": len(list(D4_TRANSFORMS)).__int__(),  # overwritten by caller when recording
        "transform": transform_name,
        "node_map": {str(node): mapped for node, mapped in node_map.items()},
        "groups": [list(group) for group in sorted(groups)],
        "inter_edges": [_edge_to_json(edge) for edge in sorted(inter_edges)],
        "edge_list": [_edge_to_json(edge) for edge in edge_list],
        "feature_summary": analyze_known_good_features(edge_list, groups, inter_edges),
        "structure": verify_4k4_plus_6_structure(edge_list, groups, inter_edges),
        "transform_mapping_valid": _is_valid_node_permutation(node_map),
    }


def run_known_good_calibration(
    *,
    output_dir: str | Path = ROOT / "outputs" / "legal_layer_pool" / "calibration",
    generated_trials_file: str | Path = ROOT / "outputs" / "legal_layer_pool" / "layer_pool_trials.jsonl",
    config: CandidateRouteConfig | None = None,
) -> dict[str, Any]:
    output_path = Path(output_dir)
    legal_dir = output_path / "legal_layers"
    output_path.mkdir(parents=True, exist_ok=True)
    legal_dir.mkdir(parents=True, exist_ok=True)
    _clear_output_files(output_path)
    legal_dir.mkdir(parents=True, exist_ok=True)

    cfg = config or build_calibration_config()
    records: list[dict[str, Any]] = []
    legal_layer_ids: list[int] = []
    layers_path = output_path / "known_good_layers.jsonl"
    with layers_path.open("w", encoding="utf-8") as output:
        for layer_id, candidate in enumerate(build_known_good_candidates()):
            candidate["layer_id"] = layer_id
            record, result = _evaluate_known_good_candidate(candidate, cfg)
            records.append(record)
            output.write(json.dumps(record, sort_keys=True) + "\n")
            output.flush()
            if record["verify_is_legal"]:
                legal_layer_ids.append(layer_id)
                _save_legal_layer(legal_dir, record, result, cfg)

    generated_failed_summary = summarize_generated_failed_features(generated_trials_file)
    (output_path / "generated_failed_feature_summary.json").write_text(
        json.dumps(generated_failed_summary, indent=2),
        encoding="utf-8",
    )
    summary = _summary(
        output_path=output_path,
        generated_trials_file=generated_trials_file,
        config=cfg,
        records=records,
        legal_layer_ids=legal_layer_ids,
    )
    (output_path / "known_good_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def summarize_generated_failed_features(generated_trials_file: str | Path) -> dict[str, Any]:
    path = Path(generated_trials_file)
    if not path.exists():
        return {
            "source_file": str(path),
            "exists": False,
            "layer_count": 0,
            "layers": [],
            "feature_ranges": {},
        }
    layers: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("verify_is_legal"):
            continue
        layers.append(
            {
                "layer_id": record.get("layer_id"),
                "cpsat_status": record.get("cpsat_status"),
                "failure_type": record.get("failure_type"),
                "feature_summary": analyze_known_good_features(
                    record.get("edge_list", []),
                    record.get("groups", []),
                    record.get("inter_edges", []),
                ),
            }
        )
    return {
        "source_file": str(path),
        "exists": True,
        "layer_count": len(layers),
        "failure_type_counts": dict(sorted(Counter(layer.get("failure_type") for layer in layers).items())),
        "feature_ranges": _feature_ranges([layer["feature_summary"] for layer in layers]),
        "layers": layers,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate known-good LOCAL_30_EDGE_BENCHMARK D4 variants.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "legal_layer_pool" / "calibration")
    parser.add_argument("--generated-trials-file", type=Path, default=ROOT / "outputs" / "legal_layer_pool" / "layer_pool_trials.jsonl")
    return parser.parse_args(argv)


def main(args: argparse.Namespace | None = None) -> dict[str, Any]:
    parsed = args or parse_args()
    summary = run_known_good_calibration(
        output_dir=parsed.output_dir,
        generated_trials_file=parsed.generated_trials_file,
    )
    print(json.dumps(summary, indent=2))
    return summary


def analyze_known_good_features(
    edge_list: Sequence[Sequence[int]],
    groups: Sequence[Sequence[int]],
    inter_edges: Sequence[Sequence[int]],
) -> dict[str, Any]:
    normalized_edges = sorted(_normalize_edge(edge) for edge in edge_list)
    normalized_inter_edges = sorted(_normalize_edge(edge) for edge in inter_edges)
    degree_counter: Counter[int] = Counter()
    length_histogram: Counter[int] = Counter()
    same_row_edge_count = 0
    same_col_edge_count = 0
    long_same_row_edge_count = 0
    long_same_col_edge_count = 0
    total_manhattan_length = 0
    for edge in normalized_edges:
        left, right = edge
        degree_counter[left] += 1
        degree_counter[right] += 1
        dx, dy = _edge_dx_dy(edge)
        length = dx + dy
        total_manhattan_length += length
        length_histogram[length] += 1
        if dy == 0:
            same_row_edge_count += 1
            if dx >= 20:
                long_same_row_edge_count += 1
        if dx == 0:
            same_col_edge_count += 1
            if dy >= 20:
                long_same_col_edge_count += 1
    group_areas = [_group_bbox_area(group) for group in groups]
    return {
        "degree_sequence": sorted((degree_counter[node] for node in range(16)), reverse=True),
        "same_row_edge_count": same_row_edge_count,
        "same_col_edge_count": same_col_edge_count,
        "long_same_row_edge_count": long_same_row_edge_count,
        "long_same_col_edge_count": long_same_col_edge_count,
        "total_manhattan_length": total_manhattan_length,
        "edge_length_histogram": {str(length): count for length, count in sorted(length_histogram.items())},
        "group_bounding_box_area": sum(group_areas),
        "group_bounding_box_areas": group_areas,
        "inter_edge_total_length": sum(_edge_length(edge) for edge in normalized_inter_edges),
    }


def _evaluate_known_good_candidate(
    candidate: Mapping[str, Any],
    config: CandidateRouteConfig,
) -> tuple[dict[str, Any], Mapping[str, Any] | None]:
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
    transform_failure_reason = None
    if not candidate.get("transform_mapping_valid"):
        transform_failure_reason = "coordinate_mapping_issue"
    elif not verify_is_legal:
        transform_failure_reason = "routing_or_timeout_failure"
    record = {
        "layer_id": candidate["layer_id"],
        "transform": candidate["transform"],
        "node_map": candidate["node_map"],
        "groups": candidate["groups"],
        "inter_edges": candidate["inter_edges"],
        "edge_list": candidate["edge_list"],
        "edge_count": len(edge_list),
        "feature_summary": candidate["feature_summary"],
        "structure": candidate["structure"],
        "transform_mapping_valid": candidate["transform_mapping_valid"],
        "transform_failure_reason": transform_failure_reason,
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
        "transform": record["transform"],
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
        title=f"Known-Good Calibration {output_path.stem}",
    )
    if figure is not None:
        plt.close(figure)


def _summary(
    *,
    output_path: Path,
    generated_trials_file: str | Path,
    config: CandidateRouteConfig,
    records: Sequence[Mapping[str, Any]],
    legal_layer_ids: Sequence[int],
) -> dict[str, Any]:
    status_counts = Counter(str(record.get("cpsat_status")) for record in records)
    failure_counts = Counter(str(record.get("failure_type")) for record in records if record.get("failure_type"))
    return {
        "output_dir": str(output_path),
        "generated_trials_file": str(generated_trials_file),
        "candidate_count": len(records),
        "legal_layer_count": len(legal_layer_ids),
        "legal_layer_ids": list(legal_layer_ids),
        "all_mapping_valid": all(record.get("transform_mapping_valid") for record in records),
        "all_transforms_strict_legal": len(legal_layer_ids) == len(records),
        "config": {
            "config_name": config.config_name,
            "max_routes_per_edge": config.max_routes_per_edge,
            "grid_margin": config.grid_margin,
            "outer_margin_levels": config.outer_margin_levels,
            "time_limit_seconds": config.time_limit_seconds,
        },
        "cpsat_status_counts": dict(sorted(status_counts.items())),
        "failure_type_counts": dict(sorted(failure_counts.items())),
        "transform_status": {
            record["transform"]: {
                "edge_count": record["edge_count"],
                "cpsat_status": record["cpsat_status"],
                "verify_is_legal": record["verify_is_legal"],
                "transform_mapping_valid": record["transform_mapping_valid"],
                "transform_failure_reason": record["transform_failure_reason"],
            }
            for record in records
        },
    }


def _feature_ranges(features: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    numeric_keys = [
        "same_row_edge_count",
        "same_col_edge_count",
        "long_same_row_edge_count",
        "long_same_col_edge_count",
        "total_manhattan_length",
        "group_bounding_box_area",
        "inter_edge_total_length",
    ]
    ranges: dict[str, dict[str, int]] = {}
    for key in numeric_keys:
        values = [int(feature.get(key, 0)) for feature in features]
        ranges[key] = {"min": min(values, default=0), "max": max(values, default=0)}
    return ranges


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
    for filename in ["known_good_summary.json", "known_good_layers.jsonl", "generated_failed_feature_summary.json"]:
        path = output_path / filename
        if path.exists():
            path.unlink()
    legal_dir = output_path / "legal_layers"
    if legal_dir.exists():
        for child in legal_dir.iterdir():
            if child.is_file():
                child.unlink()


def _d4_node_map(transform: NodeTransform) -> dict[int, int]:
    return {
        _node_index(row, col): _node_index(*transform(row, col))
        for row in range(4)
        for col in range(4)
    }


def _is_valid_node_permutation(node_map: Mapping[int, int]) -> bool:
    return set(node_map) == set(range(16)) and set(node_map.values()) == set(range(16))


def _node_index(row: int, col: int) -> int:
    return int(row) * 4 + int(col)


def _normalize_edge(edge: Sequence[int]) -> Edge:
    left, right = int(edge[0]), int(edge[1])
    return (left, right) if left <= right else (right, left)


def _edge_to_json(edge: Sequence[int]) -> list[int]:
    left, right = _normalize_edge(edge)
    return [left, right]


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


if __name__ == "__main__":
    main()
