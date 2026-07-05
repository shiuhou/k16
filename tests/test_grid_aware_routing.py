from __future__ import annotations

from experiments.run_mvp import MVP_EDGES
from k16_router.resources import build_occupancy_table
from k16_router.route_grid_aware import generate_grid_aware_routes, generate_l_shape_variants
from k16_router.route_simple import generate_simple_routes
from k16_router.verifier import generate_conflict_report


def test_occupancy_table_counts_grid_resources():
    routes = generate_simple_routes([(0, 5), (1, 4)], track_step=10)

    occupancy = build_occupancy_table(routes, track_step=10)

    assert occupancy.grid_edge_usage_count[((0, 0), (10, 0))] == 2
    assert occupancy.grid_vertex_usage_count[(10, 0)] == 2


def test_l_shape_variants_include_horizontal_vertical_and_detour():
    variants = generate_l_shape_variants((0, 0), (10, 10), track_step=10)

    assert variants[0] == ((0, 0), (10, 0), (10, 10))
    assert variants[1] == ((0, 0), (0, 10), (10, 10))
    assert len(variants) == 3
    assert len(set(variants)) == 3


def test_route_passing_through_other_route_endpoint_is_reported():
    routes = [
        {"edge": (0, 1), "polyline": ((0, 0), (10, 0))},
        {"edge": (0, 5), "polyline": ((0, 0), (0, -10), (10, -10), (10, 10))},
    ]

    report = generate_conflict_report(routes, track_step=10)

    assert report["has_conflicts"] is True
    assert report["conflict_summary"]["vertex_conflict_count"] == 1
    assert report["illegal_terminal_pass_through_routes"] == [
        {
            "type": "illegal_terminal_pass_through",
            "route_index": 1,
            "edge": [0, 5],
            "illegal_node": 1,
            "illegal_coord": [10, 0],
            "segment_where_it_occurs": [[10, -10], [10, 10]],
        }
    ]


def test_grid_aware_routes_report_current_mvp_geometry_honestly():
    routes = generate_grid_aware_routes(MVP_EDGES, track_step=10)
    report = generate_conflict_report(routes, track_step=10)

    conflict_summary = report["conflict_summary"]
    assert conflict_summary["grid_edge_conflict_count"] == 3
    assert conflict_summary["vertex_conflict_count"] == 1
    assert conflict_summary["atomic_grid_edge_overlap_count"] == 3
    assert report["illegal_terminal_pass_through_count"] == 3
    assert report["illegal_self_endpoint_reentry_count"] == 0


def test_grid_aware_routing_is_deterministic():
    first = generate_grid_aware_routes(MVP_EDGES, track_step=10)
    second = generate_grid_aware_routes(MVP_EDGES, track_step=10)

    assert [route["polyline"] for route in first] == [route["polyline"] for route in second]
