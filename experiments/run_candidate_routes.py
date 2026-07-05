from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_mvp import MVP_EDGES  # noqa: E402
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

    config = CandidateRouteConfig()
    terminal_boxes = build_terminal_boxes(GRID_COORDS, MVP_EDGES, config)
    route_options = generate_route_options_for_layer(MVP_EDGES, GRID_COORDS, terminal_boxes, config)
    report = generate_route_candidate_report(MVP_EDGES, route_options, terminal_boxes)

    report_path = output_dir / "route_candidates_report.json"
    terminal_debug_path = output_dir / "terminal_boxes_ports.png"
    routes_debug_path = output_dir / "candidate_routes_debug.png"

    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    plot_terminal_boxes_ports(terminal_boxes, GRID_COORDS, output_path=terminal_debug_path)
    plot_candidate_routes_debug(route_options, terminal_boxes, GRID_COORDS, output_path=routes_debug_path)

    print(json.dumps(report, indent=2))
    print(f"report: {report_path}")
    print(f"terminal boxes and ports: {terminal_debug_path}")
    print(f"candidate routes debug: {routes_debug_path}")


if __name__ == "__main__":
    main()
