from __future__ import annotations

from k16_router.layer_benchmarks import (
    LOCAL_2X2_K4_GROUPS,
    LOCAL_INTER_EDGES,
    build_k4_edges,
    get_local_30_edge_benchmark,
    verify_4k4_plus_6_structure,
)
from k16_router.problem import GRID_COORDS
from k16_router.route_generation import (
    CandidateRouteConfig,
    generate_route_candidate_report,
    generate_route_options_for_layer,
)
from k16_router.terminal import build_terminal_boxes


def test_local_30_edge_benchmark_has_30_edges():
    assert len(get_local_30_edge_benchmark()) == 30


def test_local_30_edge_benchmark_has_4_disjoint_k4_groups():
    groups = LOCAL_2X2_K4_GROUPS
    all_nodes = [node for group in groups for node in group]

    assert len(groups) == 4
    assert all(len(group) == 4 for group in groups)
    assert len(all_nodes) == len(set(all_nodes)) == 16


def test_local_30_edge_benchmark_has_24_k4_edges():
    intra_edges = {
        edge
        for group in LOCAL_2X2_K4_GROUPS
        for edge in build_k4_edges(group)
    }

    assert len(intra_edges) == 24


def test_local_30_edge_benchmark_has_6_inter_edges():
    assert len(LOCAL_INTER_EDGES) == 6


def test_no_duplicate_edges_in_layer30():
    layer_edges = get_local_30_edge_benchmark()

    assert len(layer_edges) == len(set(layer_edges))
    assert verify_4k4_plus_6_structure(layer_edges, LOCAL_2X2_K4_GROUPS, LOCAL_INTER_EDGES)["valid"] is True


def test_candidate_generation_layer30_no_zero_route_edges():
    config = CandidateRouteConfig(grid_margin=15, outer_margin_levels=3, max_routes_per_edge=50)
    layer_edges = get_local_30_edge_benchmark()
    terminal_boxes = build_terminal_boxes(GRID_COORDS, layer_edges, config)
    route_options = generate_route_options_for_layer(layer_edges, GRID_COORDS, terminal_boxes, config)
    report = generate_route_candidate_report(layer_edges, route_options, terminal_boxes)

    assert report["zero_route_edges"] == []
    assert min(report["route_option_counts"].values()) >= 10


def test_layer30_port_saturation_not_exceed_one():
    config = CandidateRouteConfig(grid_margin=15, outer_margin_levels=3, max_routes_per_edge=50)
    layer_edges = get_local_30_edge_benchmark()
    terminal_boxes = build_terminal_boxes(GRID_COORDS, layer_edges, config)
    route_options = generate_route_options_for_layer(layer_edges, GRID_COORDS, terminal_boxes, config)
    report = generate_route_candidate_report(layer_edges, route_options, terminal_boxes)

    assert max(report["port_saturation_ratio"].values()) <= 1.0
