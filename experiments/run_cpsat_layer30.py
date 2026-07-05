from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k16_router.cpsat_router import solve_layer_with_escalation  # noqa: E402
from k16_router.layer_benchmarks import get_local_30_edge_benchmark  # noqa: E402
from k16_router.problem import GRID_COORDS  # noqa: E402
from k16_router.resources import build_resource_map  # noqa: E402
from k16_router.route_generation import CandidateRouteConfig, RouteOption, generate_route_options_for_layer  # noqa: E402
from k16_router.terminal import build_terminal_boxes  # noqa: E402
from k16_router.visualize import plot_candidate_routes_debug, plot_resource_heatmaps  # noqa: E402

Edge = Tuple[int, int]


def main() -> None:
    output_dir = ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    layer_edges = get_local_30_edge_benchmark()
    configs = _escalation_configs()
    result = solve_layer_with_escalation(layer_edges, GRID_COORDS, configs)

    attempts_path = output_dir / "layer30_attempts.json"
    attempts_path.write_text(json.dumps(result["attempts"], indent=2), encoding="utf-8")

    if result["status"] in {"OPTIMAL", "FEASIBLE"}:
        solution_path = output_dir / "layer30_solution.json"
        image_path = output_dir / "layer30_solution.png"
        heatmap_path = output_dir / "layer30_solution_resource_heatmap.png"
        solution = _json_safe_solution(result)
        solution_path.write_text(json.dumps(solution, indent=2), encoding="utf-8")

        selected_route_options = {
            tuple(selected["edge"]): [selected["route_option"]]
            for selected in result["selected_route_options"]
        }
        plot_candidate_routes_debug(
            selected_route_options,
            _terminal_boxes_for_attempt(layer_edges, configs[result["attempt_index"]]),
            GRID_COORDS,
            output_path=image_path,
            title="CP-SAT Selected Routes",
        )
        resource_map = build_resource_map(
            [
                {"edge": selected["edge"], "polyline": selected["route_option"].resource_polyline}
                for selected in result["selected_route_options"]
            ],
            track_step=configs[result["attempt_index"]].track_step,
        )
        plot_resource_heatmaps(resource_map, edge_output_path=heatmap_path)

        print(json.dumps(_run_summary(result), indent=2))
        print(f"attempts: {attempts_path}")
        print(f"solution: {solution_path}")
        print(f"solution image: {image_path}")
        print(f"solution resource heatmap: {heatmap_path}")
        return

    failure_path = output_dir / "layer30_failure_report.json"
    pressure_path = output_dir / "layer30_candidate_pressure_heatmap.png"
    failure = result["failure_report"]
    failure_path.write_text(json.dumps(failure, indent=2), encoding="utf-8")
    _plot_candidate_pressure_heatmap(layer_edges, configs[-1], pressure_path)

    print(json.dumps(_run_summary(result), indent=2))
    print(f"attempts: {attempts_path}")
    print(f"failure report: {failure_path}")
    print(f"candidate pressure heatmap: {pressure_path}")


def _escalation_configs() -> list[CandidateRouteConfig]:
    return [
        CandidateRouteConfig(
            max_routes_per_edge=50,
            grid_margin=15,
            outer_margin_levels=3,
            time_limit_seconds=30,
            num_workers=8,
            feasibility_only=True,
            enforce_grid_edge_capacity=True,
            enforce_grid_vertex_capacity=True,
            enforce_port_capacity=True,
        ),
        CandidateRouteConfig(
            max_routes_per_edge=100,
            grid_margin=20,
            outer_margin_levels=4,
            time_limit_seconds=60,
            num_workers=8,
            feasibility_only=True,
            enforce_grid_edge_capacity=True,
            enforce_grid_vertex_capacity=True,
            enforce_port_capacity=True,
        ),
        CandidateRouteConfig(
            max_routes_per_edge=200,
            grid_margin=30,
            outer_margin_levels=5,
            time_limit_seconds=90,
            num_workers=8,
            feasibility_only=True,
            enforce_grid_edge_capacity=True,
            enforce_grid_vertex_capacity=True,
            enforce_port_capacity=True,
        ),
    ]


def _terminal_boxes_for_attempt(layer_edges: Sequence[Edge], config: CandidateRouteConfig) -> Mapping[int, Any]:
    return build_terminal_boxes(GRID_COORDS, layer_edges, config)


def _run_summary(result: Mapping[str, Any]) -> Dict[str, Any]:
    attempts = result.get("attempts", [])
    summary: Dict[str, Any] = {
        "attempt_statuses": [attempt["status"] for attempt in attempts],
        "final_status": result["status"],
        "solve_time": attempts[-1]["solve_time"] if attempts else 0.0,
    }
    if result.get("selected_route_count"):
        summary["selected_route_count"] = result["selected_route_count"]
    return summary


def _json_safe_solution(result: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "status": result["status"],
        "objective_value": result["objective_value"],
        "selected_route_count": result["selected_route_count"],
        "selected_routes": result["selected_routes"],
        "selected_route_scores": result["selected_route_scores"],
        "selected_resource_summary": result["selected_resource_summary"],
        "verify_report": result["verify_report"],
        "is_legal": result["is_legal"],
        "attempts": result["attempts"],
    }


def _plot_candidate_pressure_heatmap(
    layer_edges: Sequence[Edge],
    config: CandidateRouteConfig,
    output_path: Path,
) -> None:
    import matplotlib.pyplot as plt
    from collections import Counter

    terminal_boxes = build_terminal_boxes(GRID_COORDS, layer_edges, config)
    route_options = generate_route_options_for_layer(layer_edges, GRID_COORDS, terminal_boxes, config)
    edge_pressure: Counter[tuple[tuple[int, int], tuple[int, int]]] = Counter()
    for options in route_options.values():
        for option in options:
            edge_pressure.update(option.grid_edges)

    figure, axis = plt.subplots(figsize=(7, 7))
    max_usage = max(edge_pressure.values(), default=1)
    for grid_edge, usage in edge_pressure.items():
        xs = [grid_edge[0][0], grid_edge[1][0]]
        ys = [grid_edge[0][1], grid_edge[1][1]]
        axis.plot(xs, ys, color="red", alpha=0.2 + 0.6 * usage / max_usage, linewidth=0.6 + 3 * usage / max_usage)
    axis.scatter([point[0] for point in GRID_COORDS], [point[1] for point in GRID_COORDS], color="black", s=24)
    axis.set_title("Layer30 Candidate Resource Pressure")
    axis.set_aspect("equal", adjustable="box")
    axis.grid(True, linewidth=0.5, alpha=0.4)
    figure.savefig(output_path, bbox_inches="tight")


if __name__ == "__main__":
    main()
