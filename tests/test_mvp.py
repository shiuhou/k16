from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from k16_router.geometry import (
    polyline_to_grid_edges,
    polyline_to_grid_vertices,
    route_to_polyline_L_shape,
)
from k16_router.problem import GRID_COORDS
from k16_router.route_simple import generate_simple_routes
from k16_router.verifier import (
    detect_edge_overlap,
    detect_vertex_conflict,
    generate_conflict_report,
    route_passes_through_illegal_terminal,
)
from k16_router.visualize import plot_layer_solution


def test_route_to_polyline_l_shape_uses_horizontal_first_corner():
    assert route_to_polyline_L_shape((0, 0), (20, 10)) == (
        (0, 0),
        (20, 0),
        (20, 10),
    )


def test_route_to_polyline_l_shape_collapses_straight_segment():
    assert route_to_polyline_L_shape((0, 0), (30, 0)) == ((0, 0), (30, 0))


def test_polyline_resource_wrappers_return_grid_edges_and_vertices():
    polyline = ((0, 0), (20, 0), (20, 10))

    assert polyline_to_grid_edges(polyline, track_step=10) == {
        ((0, 0), (10, 0)),
        ((10, 0), (20, 0)),
        ((20, 0), (20, 10)),
    }
    assert polyline_to_grid_vertices(polyline, track_step=10) == {
        (0, 0),
        (10, 0),
        (20, 0),
        (20, 10),
    }


def test_polyline_grid_edges_are_atomic_and_direction_independent():
    assert polyline_to_grid_edges(((10, 0), (30, 0)), track_step=10) == {
        ((10, 0), (20, 0)),
        ((20, 0), (30, 0)),
    }
    assert polyline_to_grid_edges(((30, 0), (10, 0)), track_step=10) == {
        ((10, 0), (20, 0)),
        ((20, 0), (30, 0)),
    }
    assert polyline_to_grid_edges(((10, 0), (13, 0)), track_step=1) == {
        ((10, 0), (11, 0)),
        ((11, 0), (12, 0)),
        ((12, 0), (13, 0)),
    }


def test_generate_simple_routes_returns_one_l_shape_per_edge():
    routes = generate_simple_routes([(0, 5), (1, 6)])

    assert [(route["edge"], route["polyline"]) for route in routes] == [
        ((0, 5), ((0, 0), (10, 0), (10, 10))),
        ((1, 6), ((10, 0), (20, 0), (20, 10))),
    ]
    assert all("grid_edges" in route for route in routes)
    assert all("grid_vertices" in route for route in routes)
    assert all("direction_segments" in route for route in routes)


def test_verifier_detects_edge_overlap_and_vertex_conflict():
    routes = [
        {"edge": (0, 3), "polyline": ((0, 0), (30, 0))},
        {"edge": (1, 2), "polyline": ((10, 0), (20, 0))},
        {"edge": (5, 13), "polyline": ((10, -10), (10, 30))},
    ]

    edge_overlaps = detect_edge_overlap(routes, track_step=10)
    vertex_conflicts = detect_vertex_conflict(routes, track_step=10)

    assert edge_overlaps == [
        {
            "type": "edge_overlap",
            "route_indices": [0, 1],
            "edges": [[0, 3], [1, 2]],
            "shared_grid_edges": [[[10, 0], [20, 0]]],
        }
    ]
    assert vertex_conflicts == [
        {
            "type": "vertex_conflict",
            "route_indices": [0, 2],
            "edges": [[0, 3], [5, 13]],
            "shared_vertices": [[10, 0]],
        },
        {
            "type": "vertex_conflict",
            "route_indices": [1, 2],
            "edges": [[1, 2], [5, 13]],
            "shared_vertices": [[10, 0]],
        }
    ]


def test_verifier_detects_partial_overlap_from_shared_atomic_grid_edge():
    routes = [
        {"edge": (1, 3), "polyline": ((10, 0), (30, 0))},
        {"edge": (2, 3), "polyline": ((20, 0), (30, 0))},
    ]

    assert detect_edge_overlap(routes, track_step=10) == [
        {
            "type": "edge_overlap",
            "route_indices": [0, 1],
            "edges": [[1, 3], [2, 3]],
            "shared_grid_edges": [[[20, 0], [30, 0]]],
        }
    ]


def test_route_passes_through_illegal_terminal_detects_fixed_nodes_on_segments():
    coords = GRID_COORDS

    assert route_passes_through_illegal_terminal(
        ((0, 0), (0, -10), (10, -10), (10, 10)),
        (0, 5),
        coords,
    ) == [1]
    assert route_passes_through_illegal_terminal(
        ((10, 0), (30, 0)),
        (1, 3),
        coords,
    ) == [2]
    assert route_passes_through_illegal_terminal(
        ((0, 0), (10, 0)),
        (0, 1),
        coords,
    ) == []


def test_generate_conflict_report_marks_conflict_edges():
    routes = generate_simple_routes([(0, 5), (1, 4), (1, 3)], terminals=GRID_COORDS)

    report = generate_conflict_report(routes, track_step=10)

    assert report["route_count"] == 3
    assert report["has_conflicts"] is True
    assert report["summary"]["edge_overlap_count"] == 1
    assert report["summary"]["vertex_conflict_count"] == 1
    assert report["summary"]["illegal_terminal_pass_through_count"] == 3
    assert report["summary"]["atomic_grid_edge_overlap_count"] == 1
    assert sorted(report["conflict_edges"]) == [[0, 5], [1, 3], [1, 4]]


def test_visualization_colors_conflicts_and_writes_png(tmp_path: Path):
    routes = generate_simple_routes([(0, 5), (1, 4), (8, 9)], terminals=GRID_COORDS)
    report = generate_conflict_report(routes, track_step=10)
    output_path = tmp_path / "mvp.png"

    figure = plot_layer_solution(routes, conflict_report=report, output_path=output_path)

    assert figure is not None
    assert output_path.exists()
    assert output_path.stat().st_size > 0


def test_run_mvp_script_generates_png_and_json():
    image_path = Path("outputs/mvp.png")
    report_path = Path("outputs/mvp_report.json")
    image_path.unlink(missing_ok=True)
    report_path.unlink(missing_ok=True)

    completed = subprocess.run(
        [sys.executable, "experiments/run_mvp.py"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert image_path.exists()
    assert image_path.stat().st_size > 0
    assert report_path.exists()
    report = json.loads(report_path.read_text())
    assert report["route_count"] >= 10
    assert "conflicts" in completed.stdout
