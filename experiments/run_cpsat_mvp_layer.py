from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_mvp import MVP_EDGES  # noqa: E402
from k16_router.cpsat_router import solve_route_options  # noqa: E402
from k16_router.problem import GRID_COORDS  # noqa: E402
from k16_router.route_generation import CandidateRouteConfig, generate_route_options_for_layer  # noqa: E402
from k16_router.terminal import build_terminal_boxes  # noqa: E402
from k16_router.visualize import plot_candidate_routes_debug  # noqa: E402


def main() -> None:
    output_dir = ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    config = CandidateRouteConfig()
    terminal_boxes = build_terminal_boxes(GRID_COORDS, MVP_EDGES, config)
    route_options = generate_route_options_for_layer(MVP_EDGES, GRID_COORDS, terminal_boxes, config)
    result = solve_route_options(MVP_EDGES, route_options, config, terminal_boxes=terminal_boxes, coords=GRID_COORDS)

    if result["status"] in {"OPTIMAL", "FEASIBLE"}:
        solution_path = output_dir / "cpsat_mvp_solution.json"
        image_path = output_dir / "cpsat_mvp_solution.png"
        selected_route_options = {
            tuple(selected["edge"]): [selected["route_option"]]
            for selected in result["selected_route_options"]
        }
        solution = _json_safe_solution(result)
        solution_path.write_text(json.dumps(solution, indent=2), encoding="utf-8")
        plot_candidate_routes_debug(
            selected_route_options,
            terminal_boxes,
            GRID_COORDS,
            output_path=image_path,
            title="CP-SAT Selected Routes",
        )

        print(json.dumps(solution, indent=2))
        print(f"solution: {solution_path}")
        print(f"solution image: {image_path}")
        return

    failure_path = output_dir / "cpsat_mvp_failure_report.json"
    failure = result["failure_report"]
    failure_path.write_text(json.dumps(failure, indent=2), encoding="utf-8")
    print(json.dumps(failure, indent=2))
    print(f"failure report: {failure_path}")


def _json_safe_solution(result: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "status": result["status"],
        "objective_value": result["objective_value"],
        "selected_route_count": result["selected_route_count"],
        "selected_routes": result["selected_routes"],
        "selected_route_scores": result["selected_route_scores"],
        "selected_resource_summary": result["selected_resource_summary"],
        "verify_report": result["verify_report"],
        "is_legal": result["is_legal"],
    }


if __name__ == "__main__":
    main()
