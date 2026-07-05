from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k16_router.layer_benchmarks import LayerBenchmark, get_all_layer30_benchmarks  # noqa: E402
from k16_router.planarity import check_layer_planarity  # noqa: E402
from k16_router.problem import GRID_COORDS  # noqa: E402
from k16_router.route_generation import (  # noqa: E402
    CandidateRouteConfig,
    generate_route_candidate_report,
    generate_route_options_for_layer,
)
from k16_router.terminal import build_terminal_boxes  # noqa: E402
from k16_router.visualize import plot_candidate_routes_debug, plot_terminal_boxes_ports  # noqa: E402


def run_candidate_benchmarks(
    benchmarks: Sequence[LayerBenchmark] | None = None,
    output_root: str | Path | None = None,
    config: CandidateRouteConfig | None = None,
) -> list[dict[str, object]]:
    output_dir = Path(output_root) if output_root is not None else ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    benchmark_list = list(benchmarks or get_all_layer30_benchmarks())
    cfg = config or CandidateRouteConfig(
        grid_margin=15,
        outer_margin_levels=3,
        max_routes_per_edge=50,
        force_port_pair_enumeration=True,
    )

    summary: list[dict[str, object]] = []
    planarity_summary: list[dict[str, object]] = []
    for benchmark in benchmark_list:
        benchmark_dir = output_dir / "benchmarks" / benchmark.name
        benchmark_dir.mkdir(parents=True, exist_ok=True)
        layer_edges = benchmark.layer_edges()
        planarity_status = check_layer_planarity(layer_edges, nodes=range(len(GRID_COORDS)))
        planarity_summary.append({"benchmark_name": benchmark.name, **planarity_status})
        (benchmark_dir / "abstract_planarity_status.json").write_text(json.dumps(planarity_status, indent=2), encoding="utf-8")
        if not planarity_status["is_planar"]:
            report = _nonplanar_candidate_report(planarity_status)
            (benchmark_dir / "candidate_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            (benchmark_dir / "candidate_diversity_report.json").write_text(json.dumps({"edges": [], "diversity_loss_edges": []}, indent=2), encoding="utf-8")
            summary.append(_summary_row(benchmark, report))
            continue

        terminal_boxes = build_terminal_boxes(GRID_COORDS, layer_edges, cfg)
        candidate_diversity_report: dict[str, object] = {}
        route_options = generate_route_options_for_layer(
            layer_edges,
            GRID_COORDS,
            terminal_boxes,
            cfg,
            candidate_diagnostics=candidate_diversity_report,
        )
        report = generate_route_candidate_report(layer_edges, route_options, terminal_boxes)
        report["abstract_planarity_status"] = planarity_status

        (benchmark_dir / "candidate_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (benchmark_dir / "candidate_diversity_report.json").write_text(json.dumps(candidate_diversity_report, indent=2), encoding="utf-8")
        plot_terminal_boxes_ports(terminal_boxes, GRID_COORDS, output_path=benchmark_dir / "terminal_boxes_ports.png")
        plot_candidate_routes_debug(route_options, terminal_boxes, GRID_COORDS, output_path=benchmark_dir / "candidate_top_routes.png")
        summary.append(_summary_row(benchmark, report))

    summary_path = output_dir / "benchmark_candidate_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "benchmark_planarity_summary.json").write_text(json.dumps(planarity_summary, indent=2), encoding="utf-8")
    return summary


def _summary_row(benchmark: LayerBenchmark, report: dict[str, object]) -> dict[str, object]:
    if report.get("skipped_candidate_generation"):
        return {
            "benchmark_name": benchmark.name,
            "abstract_planarity_status": report["abstract_planarity_status"],
            "skipped_candidate_generation": True,
            "zero_route_edges": [],
            "route_option_count_min": 0,
            "route_option_count_median": 0,
            "route_option_count_max": 0,
            "max_port_saturation_ratio": 0.0,
            "high_degree_nodes": [],
            "top_candidate_resource_edges": [],
            "top_candidate_resource_vertices": [],
        }
    counts = list(report["route_option_counts"].values())
    saturation = report["port_saturation_ratio"]
    return {
        "benchmark_name": benchmark.name,
        "abstract_planarity_status": report.get("abstract_planarity_status"),
        "zero_route_edges": report["zero_route_edges"],
        "route_option_count_min": min(counts) if counts else 0,
        "route_option_count_median": statistics.median(counts) if counts else 0,
        "route_option_count_max": max(counts) if counts else 0,
        "max_port_saturation_ratio": max(saturation.values(), default=0.0),
        "high_degree_nodes": [
            {
                "node": int(node),
                "degree": report["node_degrees"][node],
                "port_count": report["node_port_counts"][node],
                "port_saturation_ratio": saturation[node],
            }
            for node in sorted(report["node_degrees"], key=int)
            if report["node_degrees"][node] > 3
        ],
        "top_candidate_resource_edges": report["top_candidate_resource_edges"],
        "top_candidate_resource_vertices": report["top_candidate_resource_vertices"],
    }


def _nonplanar_candidate_report(planarity_status: dict[str, object]) -> dict[str, object]:
    return {
        "abstract_planarity_status": planarity_status,
        "skipped_candidate_generation": True,
        "route_option_counts": {},
        "min_route_option_edges": [],
        "zero_route_edges": [],
        "node_degrees": {},
        "node_port_counts": {},
        "port_saturation_ratio": {},
        "endpoint_port_coverage": {},
        "endpoint_port_coverage_by_edge": {},
        "top_candidate_resource_edges": [],
        "top_candidate_resource_vertices": [],
    }


def main() -> None:
    summary = run_candidate_benchmarks()
    print(json.dumps(summary, indent=2))
    print(f"summary: {ROOT / 'outputs' / 'benchmark_candidate_summary.json'}")


if __name__ == "__main__":
    main()
