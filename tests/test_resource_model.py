from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from k16_router.geometry import polyline_to_direction_segments
from k16_router.resources import build_resource_map
from k16_router.route_simple import generate_simple_routes
from k16_router.problem import GRID_COORDS
from k16_router.verifier import generate_conflict_report, validate_route_endpoints
from k16_router.visualize import plot_resource_heatmaps


def test_simple_routes_explicitly_include_resources_and_direction_segments():
    routes = generate_simple_routes([(0, 5)], track_step=10)

    assert routes == [
        {
            "edge": (0, 5),
            "polyline": ((0, 0), (10, 0), (10, 10)),
            "grid_edges": {
                ((0, 0), (10, 0)),
                ((10, 0), (10, 10)),
            },
            "grid_vertices": {
                (0, 0),
                (10, 0),
                (10, 10),
            },
            "direction_segments": [
                {"start": (0, 0), "end": (10, 0), "direction": "E", "length": 10},
                {"start": (10, 0), "end": (10, 10), "direction": "N", "length": 10},
            ],
        }
    ]


def test_polyline_to_direction_segments_reports_direction_and_length():
    assert polyline_to_direction_segments(((20, 10), (0, 10), (0, 0))) == [
        {"start": (20, 10), "end": (0, 10), "direction": "W", "length": 20},
        {"start": (0, 10), "end": (0, 0), "direction": "S", "length": 10},
    ]


def test_resource_map_counts_grid_edge_and_vertex_usage():
    routes = generate_simple_routes([(0, 5), (1, 4), (8, 9)], track_step=10)

    resource_map = build_resource_map(routes)

    assert resource_map.grid_edge_usage[((0, 0), (10, 0))] == [0, 1]
    assert resource_map.grid_vertex_usage[(10, 0)] == [0, 1]
    assert resource_map.top_congested_edges(limit=1) == [
        {"grid_edge": [[0, 0], [10, 0]], "usage_count": 2, "route_indices": [0, 1]}
    ]
    assert resource_map.top_congested_vertices(limit=1) == [
        {"grid_vertex": [10, 0], "usage_count": 2, "route_indices": [0, 1]}
    ]


def test_overlapping_l_shapes_detect_grid_edge_conflict():
    routes = generate_simple_routes([(0, 5), (1, 4)], track_step=10)

    report = generate_conflict_report(routes, track_step=10)

    assert report["conflict_summary"]["grid_edge_conflict_count"] == 1
    assert report["conflict_summary"]["vertex_conflict_count"] == 0
    assert report["conflict_summary"]["total_conflicts"] == 1
    assert report["conflicts"][0]["type"] == "grid_edge_conflict"


def test_crossing_detection_reports_non_endpoint_vertex_conflict():
    routes = [
        {
            "edge": (0, 3),
            "polyline": ((0, 0), (30, 0)),
            "grid_edges": set(),
            "grid_vertices": set(),
            "direction_segments": [],
        },
        {
            "edge": (5, 13),
            "polyline": ((10, -10), (10, 30)),
            "grid_edges": set(),
            "grid_vertices": set(),
            "direction_segments": [],
        },
    ]

    report = generate_conflict_report(routes, track_step=10)

    assert report["conflict_summary"]["grid_edge_conflict_count"] == 0
    assert report["conflict_summary"]["vertex_conflict_count"] == 1
    assert report["conflicts"][0]["type"] == "vertex_conflict"
    assert report["conflicts"][0]["shared_vertices"] == [[10, 0]]


def test_shared_endpoint_is_allowed_for_vertex_conflict():
    routes = generate_simple_routes([(0, 1), (1, 2)], track_step=10)

    report = generate_conflict_report(routes, track_step=10)

    assert report["has_conflicts"] is False
    assert report["conflict_summary"]["total_conflicts"] == 0


def test_route_specific_shared_endpoint_is_allowed_only_for_common_edge_endpoint():
    routes = [
        {"edge": (0, 1), "polyline": ((0, 0), (10, 0))},
        {"edge": (0, 4), "polyline": ((0, 0), (0, 10))},
    ]

    report = generate_conflict_report(routes, track_step=10)

    assert report["conflict_summary"]["vertex_conflict_count"] == 0


def test_shared_grid_edge_from_common_endpoint_is_still_a_conflict():
    routes = [
        {"edge": (0, 1), "polyline": ((0, 0), (10, 0))},
        {"edge": (0, 4), "polyline": ((0, 0), (10, 0), (10, 10), (0, 10))},
    ]

    report = generate_conflict_report(routes, track_step=10)

    assert report["conflict_summary"]["grid_edge_conflict_count"] == 1
    assert report["conflict_summary"]["atomic_grid_edge_overlap_count"] == 1


def test_other_route_endpoint_does_not_allow_terminal_pass_through():
    routes = [
        {"edge": (0, 5), "polyline": ((0, 0), (0, -10), (10, -10), (10, 10))},
        {"edge": (1, 3), "polyline": ((10, 0), (30, 0))},
    ]

    report = generate_conflict_report(routes, track_step=10)

    assert report["conflict_summary"]["vertex_conflict_count"] == 1
    assert report["conflicts"][0]["type"] == "vertex_conflict"
    assert report["conflicts"][0]["shared_vertices"] == [[10, 0]]
    assert report["illegal_terminal_pass_through_count"] == 2
    assert report["illegal_terminal_pass_through_routes"] == [
        {
            "type": "illegal_terminal_pass_through",
            "route_index": 0,
            "edge": [0, 5],
            "illegal_node": 1,
            "illegal_coord": [10, 0],
            "segment_where_it_occurs": [[10, -10], [10, 10]],
        },
        {
            "type": "illegal_terminal_pass_through",
            "route_index": 1,
            "edge": [1, 3],
            "illegal_node": 2,
            "illegal_coord": [20, 0],
            "segment_where_it_occurs": [[10, 0], [30, 0]],
        },
    ]


def test_self_endpoint_reentry_is_reported_separately():
    routes = [
        {"edge": (0, 1), "polyline": ((0, 0), (0, 10), (0, 0), (10, 0))},
    ]

    report = generate_conflict_report(routes, track_step=10)

    assert report["illegal_self_endpoint_reentry_count"] == 1
    assert report["illegal_self_endpoint_reentry_routes"] == [
        {
            "type": "illegal_self_endpoint_reentry",
            "route_index": 0,
            "edge": [0, 1],
            "illegal_node": 0,
            "illegal_coord": [0, 0],
            "segment_where_it_occurs": [[0, 10], [0, 0]],
        }
    ]


def test_validate_route_endpoints_accepts_forward_route():
    assert validate_route_endpoints((0, 1), ((0, 0), (10, 0)), GRID_COORDS) == {
        "valid": True
    }


def test_validate_route_endpoints_accepts_reverse_route():
    assert validate_route_endpoints((0, 1), ((10, 0), (0, 0)), GRID_COORDS) == {
        "valid": True
    }


def test_validate_route_endpoints_rejects_same_endpoint_reentry_case():
    assert validate_route_endpoints(
        (0, 1),
        ((0, 0), (0, -10), (10, -10), (10, 0), (0, 0)),
        GRID_COORDS,
    ) == {
        "valid": False,
        "type": "route_endpoint_mismatch",
        "edge": [0, 1],
        "expected_endpoints": [[0, 0], [10, 0]],
        "actual_endpoints": [[0, 0], [0, 0]],
    }


def test_validate_route_endpoints_rejects_wrong_other_endpoint():
    assert validate_route_endpoints((0, 1), ((0, 0), (20, 0)), GRID_COORDS) == {
        "valid": False,
        "type": "route_endpoint_mismatch",
        "edge": [0, 1],
        "expected_endpoints": [[0, 0], [10, 0]],
        "actual_endpoints": [[0, 0], [20, 0]],
    }


def test_validate_route_endpoints_rejects_degenerate_same_start_and_end():
    assert validate_route_endpoints((0, 1), ((0, 0), (0, 0)), GRID_COORDS) == {
        "valid": False,
        "type": "route_endpoint_mismatch",
        "edge": [0, 1],
        "expected_endpoints": [[0, 0], [10, 0]],
        "actual_endpoints": [[0, 0], [0, 0]],
    }


def test_validate_route_endpoints_rejects_self_loop_edge():
    assert validate_route_endpoints((0, 0), ((0, 0), (0, 0)), GRID_COORDS) == {
        "valid": False,
        "type": "route_endpoint_mismatch",
        "edge": [0, 0],
        "expected_endpoints": [[0, 0], [0, 0]],
        "actual_endpoints": [[0, 0], [0, 0]],
    }


def test_report_includes_endpoint_mismatch_and_invalid_route_count():
    routes = [
        {"edge": (0, 1), "polyline": ((0, 0), (0, -10), (10, -10), (10, 0), (0, 0))},
    ]

    report = generate_conflict_report(routes, track_step=10)

    assert report["route_endpoint_mismatch_count"] == 1
    assert report["route_endpoint_mismatch_routes"] == [
        {
            "valid": False,
            "type": "route_endpoint_mismatch",
            "route_index": 0,
            "edge": [0, 1],
            "expected_endpoints": [[0, 0], [10, 0]],
            "actual_endpoints": [[0, 0], [0, 0]],
        }
    ]
    assert report["invalid_route_count"] == 1
    assert report["is_legal"] is False


def test_heatmap_outputs_are_not_empty(tmp_path: Path):
    routes = generate_simple_routes([(0, 5), (1, 4), (1, 3)], track_step=10)
    resource_map = build_resource_map(routes)
    edge_heatmap_path = tmp_path / "grid_edge_heatmap.png"
    vertex_heatmap_path = tmp_path / "grid_vertex_heatmap.png"

    figures = plot_resource_heatmaps(
        resource_map,
        edge_output_path=edge_heatmap_path,
        vertex_output_path=vertex_heatmap_path,
    )

    assert figures["grid_edge_heatmap"] is not None
    assert figures["grid_vertex_heatmap"] is not None
    assert edge_heatmap_path.exists()
    assert edge_heatmap_path.stat().st_size > 0
    assert vertex_heatmap_path.exists()
    assert vertex_heatmap_path.stat().st_size > 0
