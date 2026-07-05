from __future__ import annotations

from experiments.run_mvp import MVP_EDGES
from k16_router.geometry import polyline_to_resources
from k16_router.problem import GRID_COORDS
from k16_router.route_generation import (
    CandidateRouteConfig,
    balanced_prune_route_options,
    build_candidate_diversity_report,
    generate_route_candidate_report,
    generate_route_options_for_layer,
)
from k16_router.terminal import (
    build_terminal_boxes,
    compute_node_degrees,
    get_ports_for_node,
    point_inside_terminal_box,
)


def test_terminal_boxes_allocate_ports_for_node_degree():
    config = CandidateRouteConfig()
    degrees = compute_node_degrees(MVP_EDGES)
    boxes = build_terminal_boxes(GRID_COORDS, MVP_EDGES, config)

    for node, degree in degrees.items():
        assert len(get_ports_for_node(boxes, node)) >= degree


def test_terminal_port_ids_are_globally_unique():
    boxes = build_terminal_boxes(GRID_COORDS, MVP_EDGES, CandidateRouteConfig())
    port_ids = [port.port_id for box in boxes.values() for port in box.ports]

    assert len(port_ids) == len(set(port_ids))


def test_ports_are_on_terminal_box_boundary_and_stubs_are_outside():
    boxes = build_terminal_boxes(GRID_COORDS, MVP_EDGES, CandidateRouteConfig())

    for box in boxes.values():
        x_min, y_min, x_max, y_max = box.bbox
        for port in box.ports:
            x, y = port.coord
            assert x_min <= x <= x_max
            assert y_min <= y <= y_max
            assert x in {x_min, x_max} or y in {y_min, y_max}
            assert port.stub_start == port.coord
            assert not point_inside_terminal_box(port.stub_end, box)


def test_high_degree_node_increases_ports_per_side():
    layer_edges = [(0, node) for node in range(1, 7)]
    boxes = build_terminal_boxes(GRID_COORDS, layer_edges, CandidateRouteConfig())

    assert len(get_ports_for_node(boxes, 0)) >= 6
    assert len(get_ports_for_node(boxes, 0)) > 4


def test_route_option_endpoint_uses_stub_end_not_node_center():
    boxes = build_terminal_boxes(GRID_COORDS, MVP_EDGES, CandidateRouteConfig())
    options = generate_route_options_for_layer(MVP_EDGES, GRID_COORDS, boxes, CandidateRouteConfig())
    option = options[(0, 1)][0]

    assert option.polyline[0] == option.start_port.stub_end
    assert option.polyline[-1] == option.end_port.stub_end
    assert option.polyline[0] != GRID_COORDS[0]
    assert option.polyline[-1] != GRID_COORDS[1]


def test_edge_1_3_does_not_generate_node_2_centerline_route():
    boxes = build_terminal_boxes(GRID_COORDS, MVP_EDGES, CandidateRouteConfig())
    options = generate_route_options_for_layer(MVP_EDGES, GRID_COORDS, boxes, CandidateRouteConfig())

    assert options[(1, 3)]
    assert all((20, 0) not in option.polyline for option in options[(1, 3)])


def test_edge_0_5_does_not_generate_node_4_centerline_route():
    boxes = build_terminal_boxes(GRID_COORDS, MVP_EDGES, CandidateRouteConfig())
    options = generate_route_options_for_layer(MVP_EDGES, GRID_COORDS, boxes, CandidateRouteConfig())

    assert options[(0, 5)]
    assert all((0, 10) not in option.polyline for option in options[(0, 5)])


def test_every_mvp_edge_has_at_least_two_legal_route_options():
    boxes = build_terminal_boxes(GRID_COORDS, MVP_EDGES, CandidateRouteConfig())
    options = generate_route_options_for_layer(MVP_EDGES, GRID_COORDS, boxes, CandidateRouteConfig())

    assert all(len(options[edge]) >= 2 for edge in MVP_EDGES)


def test_route_options_have_no_duplicate_polylines_per_edge():
    boxes = build_terminal_boxes(GRID_COORDS, MVP_EDGES, CandidateRouteConfig())
    options = generate_route_options_for_layer(MVP_EDGES, GRID_COORDS, boxes, CandidateRouteConfig())

    for edge_options in options.values():
        polylines = [option.polyline for option in edge_options]
        assert len(polylines) == len(set(polylines))


def test_route_options_are_resourceizable():
    boxes = build_terminal_boxes(GRID_COORDS, MVP_EDGES, CandidateRouteConfig())
    options = generate_route_options_for_layer(MVP_EDGES, GRID_COORDS, boxes, CandidateRouteConfig())

    for edge_options in options.values():
        for option in edge_options:
            resources = polyline_to_resources(option.resource_polyline, track_step=1)
            assert resources["grid_edges"]
            assert option.grid_edges == resources["grid_edges"]


def test_route_option_splits_terminal_and_body_grid_edges():
    config = CandidateRouteConfig(max_routes_per_edge=50)
    boxes = build_terminal_boxes(GRID_COORDS, MVP_EDGES, config)
    options = generate_route_options_for_layer(MVP_EDGES, GRID_COORDS, boxes, config)
    option = options[(0, 1)][0]
    start_stub_edges = polyline_to_resources((option.start_port.coord, option.start_port.stub_end), track_step=1)["grid_edges"]

    assert start_stub_edges <= option.terminal_stub_edges
    assert option.body_grid_edges
    assert option.grid_edges == option.terminal_stub_edges | option.terminal_adjacent_edges | option.body_grid_edges
    assert not (option.terminal_stub_edges & option.terminal_adjacent_edges)
    assert not (option.terminal_stub_edges & option.body_grid_edges)
    assert not (option.terminal_adjacent_edges & option.body_grid_edges)


def test_route_candidate_report_has_no_zero_route_edges_and_ports_not_saturated():
    config = CandidateRouteConfig()
    boxes = build_terminal_boxes(GRID_COORDS, MVP_EDGES, config)
    options = generate_route_options_for_layer(MVP_EDGES, GRID_COORDS, boxes, config)
    report = generate_route_candidate_report(MVP_EDGES, options, boxes)

    assert report["zero_route_edges"] == []
    assert max(report["port_saturation_ratio"].values()) <= 1.0


def test_route_candidate_report_includes_endpoint_port_coverage():
    config = CandidateRouteConfig(max_routes_per_edge=50)
    boxes = build_terminal_boxes(GRID_COORDS, MVP_EDGES, config)
    options = generate_route_options_for_layer(MVP_EDGES, GRID_COORDS, boxes, config)
    report = generate_route_candidate_report(MVP_EDGES, options, boxes)

    coverage = report["endpoint_port_coverage"]
    assert coverage
    for edge in MVP_EDGES:
        edge_coverage = coverage[f"({edge[0]},{edge[1]})"]
        for endpoint_key in ("u", "v"):
            endpoint = edge_coverage[endpoint_key]
            assert endpoint["available_ports"]
            assert endpoint["covered_ports"]
            assert len(endpoint["covered_ports"]) >= min(len(endpoint["available_ports"]), 4)
            assert 0 < endpoint["coverage_ratio"] <= 1.0


def test_balanced_pruning_preserves_start_port_coverage():
    config = CandidateRouteConfig(max_routes_per_edge=8, required_endpoint_port_coverage=6)
    ports = []
    for index in range(8):
        ports.append(
            type("P", (), {
                "port_id": f"n0_E{index}",
                "node": 0,
                "side": "E",
                "coord": (1, index),
                "stub_end": (2, index),
            })()
        )
    end_port = type("P", (), {"port_id": "n1_W0", "node": 1, "side": "W", "coord": (9, 0), "stub_end": (8, 0)})()
    raw = []
    for index, port in enumerate(ports):
        raw.append(
            type("R", (), {
                "edge": (0, 1),
                "start_port": port,
                "end_port": end_port,
                "resource_polyline": ((2, index), (8, index)),
                "polyline": ((2, index), (8, index)),
                "score": index,
                "length": 10 + index,
                "bend_count": 0,
                "route_family": "Z_X",
            })()
        )

    pruned = balanced_prune_route_options(
        raw,
        max_routes_per_edge=8,
        edge=(0, 1),
        terminal_boxes={},
        config=config,
        node_degrees={0: 8, 1: 1},
        available_ports_by_node={0: [port.port_id for port in ports], 1: [end_port.port_id]},
    )

    assert len({option.start_port.port_id for option in pruned}) >= 6


def test_candidate_diversity_report_marks_pruning_collapse():
    config = CandidateRouteConfig(required_endpoint_port_coverage=4)
    raw = {
        (0, 1): [
            type("R", (), {
                "start_port": type("P", (), {"port_id": f"n0_E{index}", "node": 0})(),
                "end_port": type("P", (), {"port_id": "n1_W0", "node": 1})(),
                "route_family": "Z_X",
            })()
            for index in range(6)
        ]
    }
    final = {(0, 1): raw[(0, 1)][:1]}

    report = build_candidate_diversity_report(
        [(0, 1)],
        raw,
        final,
        terminal_boxes={},
        config=config,
        node_degrees={0: 6, 1: 1},
        available_ports_by_node={0: [f"n0_E{index}" for index in range(6)], 1: ["n1_W0"]},
    )

    assert report["diversity_loss_edges"][0]["loss_type"] == "PRUNING_COLLAPSE"
