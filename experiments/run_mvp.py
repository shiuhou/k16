from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k16_router.route_grid_aware import generate_grid_aware_routes  # noqa: E402
from k16_router.resources import build_resource_map  # noqa: E402
from k16_router.verifier import generate_conflict_report  # noqa: E402
from k16_router.visualize import plot_layer_solution, plot_resource_heatmaps  # noqa: E402

MVP_EDGES = [
    (0, 1), (2, 3),
    (4, 5), (6, 7),
    (8, 9), (10, 11),
    (12, 13), (14, 15),
    (0, 5), (1, 4), (1, 3),
]


def main() -> None:
    output_dir = ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    routes = generate_grid_aware_routes(MVP_EDGES)
    report = generate_conflict_report(routes, track_step=10)
    resource_map = build_resource_map(routes, track_step=10)

    image_path = output_dir / "mvp.png"
    report_path = output_dir / "mvp_report.json"
    edge_heatmap_path = output_dir / "mvp_grid_edge_heatmap.png"
    vertex_heatmap_path = output_dir / "mvp_grid_vertex_heatmap.png"
    plot_layer_solution(routes, conflict_report=report, output_path=image_path)
    plot_resource_heatmaps(
        resource_map,
        edge_output_path=edge_heatmap_path,
        vertex_output_path=vertex_heatmap_path,
    )
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"image: {image_path}")
    print(f"grid edge heatmap: {edge_heatmap_path}")
    print(f"grid vertex heatmap: {vertex_heatmap_path}")
    print(f"report: {report_path}")


if __name__ == "__main__":
    main()
