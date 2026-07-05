from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k16_router.layer_benchmarks import get_local_30_edge_benchmark  # noqa: E402
from k16_router.problem import GRID_COORDS  # noqa: E402
from k16_router.route_generation import (  # noqa: E402
    CandidateRouteConfig,
    generate_route_candidate_report,
    generate_route_options_for_layer,
)
from k16_router.terminal import build_terminal_boxes  # noqa: E402
from k16_router.visualize import plot_candidate_routes_debug, plot_terminal_boxes_ports  # noqa: E402


def main() -> None:
    output_dir = ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    layer_edges = get_local_30_edge_benchmark()
    config = CandidateRouteConfig(
        grid_margin=15,
        outer_margin_levels=3,
        max_routes_per_edge=50,
        time_limit_seconds=30,
    )
    terminal_boxes = build_terminal_boxes(GRID_COORDS, layer_edges, config)
    route_options = generate_route_options_for_layer(layer_edges, GRID_COORDS, terminal_boxes, config)
    report = generate_route_candidate_report(layer_edges, route_options, terminal_boxes)

    report_path = output_dir / "layer30_candidate_report.json"
    terminal_debug_path = output_dir / "layer30_terminal_boxes_ports.png"
    top_routes_path = output_dir / "layer30_candidate_top_routes.png"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    plot_terminal_boxes_ports(terminal_boxes, GRID_COORDS, output_path=terminal_debug_path)
    plot_candidate_routes_debug(route_options, terminal_boxes, GRID_COORDS, output_path=top_routes_path)

    print(json.dumps(_summary(report), indent=2))
    print(f"report: {report_path}")
    print(f"terminal boxes and ports: {terminal_debug_path}")
    print(f"candidate top routes: {top_routes_path}")


def _summary(report: dict[str, object]) -> dict[str, object]:
    counts = list(report["route_option_counts"].values())
    port_saturation = report["port_saturation_ratio"]
    return {
        "zero_route_edges": report["zero_route_edges"],
        "min_route_option_edges": report["min_route_option_edges"],
        "max_port_saturation_ratio": max(port_saturation.values(), default=0.0),
        "route_option_counts": {
            "min": min(counts) if counts else 0,
            "median": statistics.median(counts) if counts else 0,
            "max": max(counts) if counts else 0,
        },
    }


if __name__ == "__main__":
    main()
