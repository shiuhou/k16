from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from collections import Counter
from typing import Any, Mapping, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k16_router.cpsat_router import solve_layer_with_escalation, solve_route_options  # noqa: E402
from k16_router.layer_benchmarks import LayerBenchmark, get_all_layer30_benchmarks  # noqa: E402
from k16_router.planarity import check_layer_planarity  # noqa: E402
from k16_router.problem import GRID_COORDS  # noqa: E402
from k16_router.route_generation import CandidateRouteConfig, RouteOption, generate_route_options_for_layer  # noqa: E402
from k16_router.row_k4_diagnostics import build_row_k4_diagnostics  # noqa: E402
from k16_router.terminal import build_terminal_boxes  # noqa: E402
from k16_router.visualize import plot_candidate_routes_debug  # noqa: E402

Edge = Tuple[int, int]


def run_cpsat_benchmarks(
    benchmarks: Sequence[LayerBenchmark] | None = None,
    output_root: str | Path | None = None,
    attempt_configs: Sequence[CandidateRouteConfig] | None = None,
) -> list[dict[str, object]]:
    output_dir = Path(output_root) if output_root is not None else ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    benchmark_list = list(benchmarks or get_all_layer30_benchmarks())
    configs = list(attempt_configs or _default_batch_configs())

    summary: list[dict[str, object]] = []
    planarity_summary: list[dict[str, object]] = []
    for benchmark in benchmark_list:
        benchmark_dir = output_dir / "benchmarks" / benchmark.name
        benchmark_dir.mkdir(parents=True, exist_ok=True)
        _clear_benchmark_outputs(benchmark_dir)
        layer_edges = benchmark.layer_edges()
        planarity_status = check_layer_planarity(layer_edges, nodes=range(len(GRID_COORDS)))
        planarity_summary.append({"benchmark_name": benchmark.name, **planarity_status})
        (benchmark_dir / "abstract_planarity_status.json").write_text(json.dumps(planarity_status, indent=2), encoding="utf-8")
        if not planarity_status["is_planar"]:
            result = _nonplanar_result(layer_edges, planarity_status)
            (benchmark_dir / "attempts.json").write_text("[]", encoding="utf-8")
            (benchmark_dir / "failure_report.json").write_text(json.dumps(result["failure_report"], indent=2), encoding="utf-8")
            summary.append(_summary_row(benchmark, result, None))
            continue

        result = solve_layer_with_escalation(layer_edges, GRID_COORDS, configs)
        result["abstract_planarity_status"] = planarity_status
        (benchmark_dir / "attempts.json").write_text(json.dumps(result["attempts"], indent=2), encoding="utf-8")

        optimized_result: Mapping[str, Any] | None = None
        if result["status"] in {"OPTIMAL", "FEASIBLE"}:
            solution = _json_safe_solution(result)
            (benchmark_dir / "solution.json").write_text(json.dumps(solution, indent=2), encoding="utf-8")
            winning_config = configs[result["attempt_index"]]
            terminal_boxes = build_terminal_boxes(GRID_COORDS, layer_edges, winning_config)
            _plot_selected_solution(result, terminal_boxes, benchmark_dir / "solution.png")

            if winning_config.run_optimization_after_feasible:
                optimized_result = _run_optimization(layer_edges, winning_config, benchmark_dir)
        else:
            failure = result["failure_report"]
            if benchmark.name == "ROW_K4_STRESS" and result.get("_route_options_by_edge") and result.get("_terminal_boxes"):
                row_k4_diagnostics = build_row_k4_diagnostics(
                    layer_edges,
                    GRID_COORDS,
                    result["_terminal_boxes"],
                    result["_route_options_by_edge"],
                    configs[-1],
                    planarity_status,
                    include_grid_flow_oracle=False,
                    include_hotspot_candidates=False,
                )
                (benchmark_dir / "row_k4_cpsat_diagnostics.json").write_text(
                    json.dumps(row_k4_diagnostics, indent=2),
                    encoding="utf-8",
                )
                failure.update(row_k4_diagnostics["failure_report"])
            (benchmark_dir / "failure_report.json").write_text(json.dumps(failure, indent=2), encoding="utf-8")
            (benchmark_dir / "resource_relaxation_status.json").write_text(
                json.dumps(failure.get("resource_relaxation_status", {}), indent=2),
                encoding="utf-8",
            )
            (benchmark_dir / "candidate_diversity_report.json").write_text(
                json.dumps(failure.get("candidate_diversity_report", {}), indent=2),
                encoding="utf-8",
            )
            (benchmark_dir / "mandatory_resource_report.json").write_text(
                json.dumps(failure.get("mandatory_resource_report", {}), indent=2),
                encoding="utf-8",
            )
            port_feasibility = {
                "benchmark_name": benchmark.name,
                "port_feasibility_by_node": failure.get("port_feasibility_by_node", {}),
                "bottleneck_nodes": failure.get("port_bottleneck_nodes", []),
            }
            (benchmark_dir / "port_feasibility_report.json").write_text(json.dumps(port_feasibility, indent=2), encoding="utf-8")
            route_options = result.get("_route_options_by_edge", {})
            terminal_boxes = result.get("_terminal_boxes", {})
            _plot_resource_heatmap(route_options, "body", benchmark_dir / "resource_heatmap_body_grid_edges.png")
            _plot_resource_heatmap(route_options, "terminal", benchmark_dir / "resource_heatmap_terminal_edges.png")
            _plot_mandatory_resource_conflicts(failure.get("mandatory_resource_report", {}), benchmark_dir / "mandatory_resource_conflicts.png")
            _plot_port_coverage_by_node(port_feasibility, benchmark_dir / "port_coverage_by_node.png")
            _plot_candidate_diversity_loss(failure.get("candidate_diversity_report", {}), benchmark_dir / "candidate_diversity_loss.png")
            _plot_candidate_pressure(layer_edges, configs[-1], benchmark_dir / "candidate_pressure_heatmap.png")

        summary.append(_summary_row(benchmark, result, optimized_result))

    summary_path = output_dir / "benchmark_cpsat_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "benchmark_planarity_summary.json").write_text(json.dumps(planarity_summary, indent=2), encoding="utf-8")
    return summary


def _default_batch_configs() -> list[CandidateRouteConfig]:
    return [
        CandidateRouteConfig(
            config_name="Config A",
            max_routes_per_edge=100,
            grid_margin=15,
            outer_margin_levels=3,
            time_limit_seconds=5,
            port_slack=0,
            force_port_pair_enumeration=True,
            run_optimization_after_feasible=False,
        ),
        CandidateRouteConfig(
            config_name="Config B",
            max_routes_per_edge=50,
            grid_margin=20,
            outer_margin_levels=4,
            time_limit_seconds=5,
            port_slack=2,
            force_port_pair_enumeration=True,
            run_optimization_after_feasible=False,
        ),
        CandidateRouteConfig(
            config_name="Config C",
            max_routes_per_edge=50,
            grid_margin=25,
            outer_margin_levels=5,
            time_limit_seconds=5,
            port_slack=4,
            force_port_pair_enumeration=True,
            run_optimization_after_feasible=False,
        ),
        CandidateRouteConfig(
            config_name="Config D",
            max_routes_per_edge=50,
            grid_margin=30,
            outer_margin_levels=6,
            time_limit_seconds=5,
            port_slack=6,
            force_port_pair_enumeration=True,
            run_optimization_after_feasible=False,
        ),
    ]


def _clear_benchmark_outputs(benchmark_dir: Path) -> None:
    for filename in (
        "solution.json",
        "solution.png",
        "solution_optimized.json",
        "solution_optimized.png",
        "failure_report.json",
        "port_feasibility_report.json",
        "abstract_planarity_status.json",
        "resource_relaxation_status.json",
        "candidate_diversity_report.json",
        "mandatory_resource_report.json",
        "resource_heatmap_body_grid_edges.png",
        "resource_heatmap_terminal_edges.png",
        "mandatory_resource_conflicts.png",
        "port_coverage_by_node.png",
        "candidate_diversity_loss.png",
        "candidate_pressure_heatmap.png",
        "row_k4_cpsat_diagnostics.json",
        "row_k4_candidate_routes_debug.png",
        "row_k4_hotspot_candidates_debug.png",
        "attempts.json",
    ):
        (benchmark_dir / filename).unlink(missing_ok=True)


def _run_optimization(
    layer_edges: Sequence[Edge],
    winning_config: CandidateRouteConfig,
    benchmark_dir: Path,
) -> Mapping[str, Any] | None:
    optimized_config = replace(
        winning_config,
        feasibility_only=False,
        length_weight=1,
        bend_weight=5,
        outside_weight=3,
        score_weight=1,
    )
    terminal_boxes = build_terminal_boxes(GRID_COORDS, layer_edges, optimized_config)
    route_options = generate_route_options_for_layer(layer_edges, GRID_COORDS, terminal_boxes, optimized_config)
    optimized = solve_route_options(layer_edges, route_options, optimized_config, terminal_boxes=terminal_boxes, coords=GRID_COORDS)
    if optimized["status"] in {"OPTIMAL", "FEASIBLE"} and optimized["verify_report"]["is_legal"]:
        (benchmark_dir / "solution_optimized.json").write_text(json.dumps(_json_safe_solution(optimized), indent=2), encoding="utf-8")
        _plot_selected_solution(optimized, terminal_boxes, benchmark_dir / "solution_optimized.png")
        return optimized
    return None


def _summary_row(
    benchmark: LayerBenchmark,
    result: Mapping[str, Any],
    optimized_result: Mapping[str, Any] | None,
) -> dict[str, object]:
    attempts = result.get("attempts", [])
    last_attempt = attempts[-1] if attempts else {}
    row: dict[str, object] = {
        "benchmark_name": benchmark.name,
        "final_status": result["status"],
        "attempt_statuses": [attempt["status"] for attempt in attempts],
        "solve_time": last_attempt.get("solve_time", 0.0),
        "selected_route_count": result.get("selected_route_count", 0),
        "verify_is_legal": result.get("verify_report", {}).get("is_legal", False),
        "failure_type": result.get("failure_report", {}).get("failure_type"),
        "primary_failure_type": result.get("failure_report", {}).get("primary_failure_type"),
        "secondary_failure_types": result.get("failure_report", {}).get("secondary_failure_types", []),
        "abstract_planarity_status": result.get("abstract_planarity_status", result.get("failure_report", {}).get("abstract_planarity_status")),
        "suggested_next_actions": result.get("failure_report", {}).get("suggested_next_actions", []),
    }
    if result["status"] in {"OPTIMAL", "FEASIBLE"}:
        resource_summary = result["selected_resource_summary"]
        row.update(
            {
                "total_length": resource_summary["total_length"],
                "total_bend_count": resource_summary["total_bend_count"],
                "total_outside_penalty": resource_summary["total_outside_penalty"],
                "total_score": resource_summary["total_score"],
                "feasibility_score": resource_summary["total_score"],
            }
        )
        if optimized_result is not None:
            row["optimized_score"] = optimized_result["selected_resource_summary"]["total_score"]
    return row


def _nonplanar_result(layer_edges: Sequence[Edge], planarity_status: Mapping[str, Any]) -> dict[str, Any]:
    failure_report = {
        "status": "NON_PLANAR",
        "failure_type": "TYPE P: abstract_nonplanar_layer",
        "primary_failure_type": "TYPE P: abstract_nonplanar_layer",
        "secondary_failure_types": [],
        "abstract_planarity_status": planarity_status,
        "zero_route_edges": [],
        "suggested_next_actions": [
            "Do not route this layer as a single no-crossing layer; split or decompose edges before routing."
        ],
    }
    return {
        "status": "NON_PLANAR",
        "selected_route_count": 0,
        "selected_routes": [],
        "selected_route_scores": {},
        "selected_resource_summary": {},
        "verify_report": {"is_legal": False, "violations": [{"type": "abstract_nonplanar_layer"}]},
        "is_legal": False,
        "attempts": [],
        "failure_report": failure_report,
        "abstract_planarity_status": planarity_status,
        "layer_edges": [list(edge) for edge in layer_edges],
    }


def _json_safe_solution(result: Mapping[str, Any]) -> dict[str, object]:
    return {
        "status": result["status"],
        "objective_value": result["objective_value"],
        "selected_route_count": result["selected_route_count"],
        "selected_routes": result["selected_routes"],
        "selected_route_scores": result["selected_route_scores"],
        "selected_resource_summary": result["selected_resource_summary"],
        "verify_report": result["verify_report"],
        "is_legal": result["is_legal"],
        "attempts": result.get("attempts", []),
    }


def _plot_selected_solution(
    result: Mapping[str, Any],
    terminal_boxes: Mapping[int, Any],
    output_path: Path,
) -> None:
    selected_route_options = {
        tuple(selected["edge"]): [selected["route_option"]]
        for selected in result["selected_route_options"]
    }
    plot_candidate_routes_debug(
        selected_route_options,
        terminal_boxes,
        GRID_COORDS,
        output_path=output_path,
        title="CP-SAT Selected Routes",
    )


def _plot_candidate_pressure(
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
    axis.set_title("Benchmark Candidate Resource Pressure")
    axis.set_aspect("equal", adjustable="box")
    axis.grid(True, linewidth=0.5, alpha=0.4)
    figure.savefig(output_path, bbox_inches="tight")


def _plot_resource_heatmap(
    route_options_by_edge: Mapping[Edge, Sequence[RouteOption]],
    resource_class: str,
    output_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    usage: Counter[tuple[tuple[int, int], tuple[int, int]]] = Counter()
    for options in route_options_by_edge.values():
        for option in options:
            if resource_class == "body":
                usage.update(option.body_grid_edges)
            else:
                usage.update(option.terminal_stub_edges)
                usage.update(option.terminal_adjacent_edges)

    figure, axis = plt.subplots(figsize=(7, 7))
    max_usage = max(usage.values(), default=1)
    color = "tab:blue" if resource_class == "body" else "tab:orange"
    for grid_edge, count in usage.items():
        xs = [grid_edge[0][0], grid_edge[1][0]]
        ys = [grid_edge[0][1], grid_edge[1][1]]
        axis.plot(xs, ys, color=color, alpha=0.2 + 0.7 * count / max_usage, linewidth=0.6 + 3.5 * count / max_usage)
    axis.scatter([point[0] for point in GRID_COORDS], [point[1] for point in GRID_COORDS], color="black", s=24)
    axis.set_title(f"{resource_class.title()} Grid Edge Candidate Pressure")
    axis.set_aspect("equal", adjustable="box")
    axis.grid(True, linewidth=0.5, alpha=0.4)
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)


def _plot_mandatory_resource_conflicts(report: Mapping[str, Any], output_path: Path) -> None:
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 7))
    axis.scatter([point[0] for point in GRID_COORDS], [point[1] for point in GRID_COORDS], color="black", s=24)
    for item in report.get("shared_mandatory_resources", []):
        resource_type, resource = item.get("resource", [None, None])
        if resource_type != "grid_edge" or not resource:
            continue
        start, end = resource
        axis.plot([start[0], end[0]], [start[1], end[1]], color="crimson", linewidth=4, alpha=0.75)
    axis.set_title("Shared Mandatory Resource Conflicts")
    axis.set_aspect("equal", adjustable="box")
    axis.grid(True, linewidth=0.5, alpha=0.4)
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)


def _plot_port_coverage_by_node(report: Mapping[str, Any], output_path: Path) -> None:
    import matplotlib.pyplot as plt

    by_node = report.get("port_feasibility_by_node", {})
    figure, axis = plt.subplots(figsize=(8, 5))
    nodes = sorted((int(node), data) for node, data in by_node.items() if data.get("degree", 0) > 0)
    labels = [str(node) for node, _data in nodes]
    degrees = [data.get("degree", 0) for _node, data in nodes]
    matching = [data.get("max_matching_size", 0) for _node, data in nodes]
    candidates = [data.get("candidate_port_count", 0) for _node, data in nodes]
    x_positions = range(len(labels))
    axis.bar([x - 0.25 for x in x_positions], degrees, width=0.25, label="degree")
    axis.bar(x_positions, candidates, width=0.25, label="candidate ports")
    axis.bar([x + 0.25 for x in x_positions], matching, width=0.25, label="matching")
    axis.set_xticks(list(x_positions), labels)
    axis.set_title("Port Coverage By Node")
    axis.legend()
    axis.grid(True, axis="y", linewidth=0.5, alpha=0.4)
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)


def _plot_candidate_diversity_loss(report: Mapping[str, Any], output_path: Path) -> None:
    import matplotlib.pyplot as plt

    losses = report.get("diversity_loss_edges", [])
    figure, axis = plt.subplots(figsize=(9, 5))
    labels = [str(item.get("edge")) for item in losses]
    raw = [max(item.get("raw_start_port_count", 0), item.get("raw_end_port_count", 0)) for item in losses]
    final = [max(item.get("final_start_port_count", 0), item.get("final_end_port_count", 0)) for item in losses]
    x_positions = range(len(labels))
    axis.bar([x - 0.2 for x in x_positions], raw, width=0.4, label="raw")
    axis.bar([x + 0.2 for x in x_positions], final, width=0.4, label="final")
    axis.set_xticks(list(x_positions), labels, rotation=70)
    axis.set_title("Candidate Port Diversity Loss")
    axis.legend()
    axis.grid(True, axis="y", linewidth=0.5, alpha=0.4)
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    summary = run_cpsat_benchmarks()
    print(json.dumps(summary, indent=2))
    print(f"summary: {ROOT / 'outputs' / 'benchmark_cpsat_summary.json'}")


if __name__ == "__main__":
    main()
