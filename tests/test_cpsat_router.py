from __future__ import annotations

from experiments.run_mvp import MVP_EDGES
from k16_router.cpsat_router import (
    analyze_port_feasibility,
    analyze_mandatory_resources,
    collect_port_capacity_resource_keys,
    explain_failure_basic,
    solve_route_options,
    verify_selected_route_options,
)
from k16_router.problem import GRID_COORDS
from k16_router.route_generation import (
    CandidateRouteConfig,
    RouteOption,
    generate_route_options_for_layer,
)
from k16_router.terminal import Port, TerminalBox, build_terminal_boxes


def _port(port_id: str, node: int) -> Port:
    return Port(
        port_id=port_id,
        node=node,
        side="E",
        coord=(node * 10 + 1, 0),
        stub_start=(node * 10 + 1, 0),
        stub_end=(node * 10 + 2, 0),
    )


def _option(
    edge: tuple[int, int],
    route_index: int,
    grid_edges: set[tuple[tuple[int, int], tuple[int, int]]],
    grid_vertices: set[tuple[int, int]],
    used_ports: tuple[str, str] | None = None,
    score: int = 1,
    start_port: Port | None = None,
    end_port: Port | None = None,
    terminal_stub_edges: set[tuple[tuple[int, int], tuple[int, int]]] | None = None,
    terminal_adjacent_edges: set[tuple[tuple[int, int], tuple[int, int]]] | None = None,
    body_grid_edges: set[tuple[tuple[int, int], tuple[int, int]]] | None = None,
) -> RouteOption:
    start_port = start_port or _port(f"s{edge[0]}_{route_index}", edge[0])
    end_port = end_port or _port(f"e{edge[1]}_{route_index}", edge[1])
    if used_ports is None:
        used_ports = (start_port.port_id, end_port.port_id)
    return RouteOption(
        edge=edge,
        start_port=start_port,
        end_port=end_port,
        polyline=((edge[0] * 10 + 2, route_index), (edge[1] * 10 + 2, route_index)),
        grid_edges=grid_edges,
        grid_vertices=grid_vertices,
        used_ports=used_ports,
        length=10 + score,
        bend_count=0,
        outside_penalty=0,
        score=score,
        legality_report={"valid": True},
        resource_polyline=((edge[0] * 10 + 1, route_index), (edge[1] * 10 + 1, route_index)),
        terminal_stub_edges=terminal_stub_edges or set(),
        terminal_adjacent_edges=terminal_adjacent_edges or set(),
        body_grid_edges=body_grid_edges or set(),
    )


def test_cpsat_selects_exactly_one_route_per_edge():
    route_options = {
        (0, 1): [
            _option((0, 1), 0, {((0, 0), (1, 0))}, {(0, 0), (1, 0)}),
            _option((0, 1), 1, {((0, 1), (1, 1))}, {(0, 1), (1, 1)}),
        ],
        (2, 3): [
            _option((2, 3), 0, {((2, 0), (3, 0))}, {(2, 0), (3, 0)}),
            _option((2, 3), 1, {((2, 1), (3, 1))}, {(2, 1), (3, 1)}),
        ],
    }

    result = solve_route_options(list(route_options), route_options, CandidateRouteConfig())

    assert result["status"] in {"OPTIMAL", "FEASIBLE"}
    assert result["selected_route_count"] == 2
    assert sorted(route["edge"] for route in result["selected_routes"]) == [[0, 1], [2, 3]]


def test_grid_edge_capacity_prevents_selecting_overlapping_candidates():
    shared = {((0, 0), (1, 0))}
    route_options = {
        (0, 1): [
            _option((0, 1), 0, shared, {(0, 0), (1, 0)}, score=1),
            _option((0, 1), 1, {((0, 1), (1, 1))}, {(0, 1), (1, 1)}, score=100),
        ],
        (2, 3): [
            _option((2, 3), 0, shared, {(0, 0), (1, 0)}, score=1),
            _option((2, 3), 1, {((2, 1), (3, 1))}, {(2, 1), (3, 1)}, score=100),
        ],
    }

    result = solve_route_options(
        list(route_options),
        route_options,
        CandidateRouteConfig(feasibility_only=False),
    )

    selected = {(tuple(route["edge"]), route["route_index"]) for route in result["selected_routes"]}
    assert not {((0, 1), 0), ((2, 3), 0)} <= selected


def test_grid_vertex_capacity_prevents_selecting_crossing_candidates():
    route_options = {
        (0, 1): [
            _option((0, 1), 0, {((0, 0), (1, 0))}, {(5, 5)}, score=1),
            _option((0, 1), 1, {((0, 1), (1, 1))}, {(0, 1), (1, 1)}, score=100),
        ],
        (2, 3): [
            _option((2, 3), 0, {((2, 0), (3, 0))}, {(5, 5)}, score=1),
            _option((2, 3), 1, {((2, 1), (3, 1))}, {(2, 1), (3, 1)}, score=100),
        ],
    }

    result = solve_route_options(
        list(route_options),
        route_options,
        CandidateRouteConfig(feasibility_only=False),
    )

    selected = {(tuple(route["edge"]), route["route_index"]) for route in result["selected_routes"]}
    assert not {((0, 1), 0), ((2, 3), 0)} <= selected


def test_port_capacity_prevents_port_reuse():
    shared_ports = ("node0_E0", "node1_W0")
    route_options = {
        (0, 1): [
            _option((0, 1), 0, {((0, 0), (1, 0))}, {(0, 0), (1, 0)}, used_ports=shared_ports, score=1),
            _option((0, 1), 1, {((0, 1), (1, 1))}, {(0, 1), (1, 1)}, score=100),
        ],
        (0, 2): [
            _option((0, 2), 0, {((2, 0), (3, 0))}, {(2, 0), (3, 0)}, used_ports=shared_ports, score=1),
            _option((0, 2), 1, {((2, 1), (3, 1))}, {(2, 1), (3, 1)}, score=100),
        ],
    }

    result = solve_route_options(
        list(route_options),
        route_options,
        CandidateRouteConfig(feasibility_only=False),
    )

    selected = {(tuple(route["edge"]), route["route_index"]) for route in result["selected_routes"]}
    assert not {((0, 1), 0), ((0, 2), 0)} <= selected


def test_toy_layer_can_be_solved_and_verified():
    route_options = {
        (0, 1): [_option((0, 1), 0, {((0, 0), (1, 0))}, {(0, 0), (1, 0)})],
        (2, 3): [_option((2, 3), 0, {((2, 0), (3, 0))}, {(2, 0), (3, 0)})],
        (4, 5): [_option((4, 5), 0, {((4, 0), (5, 0))}, {(4, 0), (5, 0)})],
    }

    result = solve_route_options(list(route_options), route_options, CandidateRouteConfig())
    verify_report = verify_selected_route_options(result["selected_route_options"], None, GRID_COORDS, CandidateRouteConfig())

    assert result["status"] in {"OPTIMAL", "FEASIBLE"}
    assert verify_report["is_legal"] is True


def test_infeasible_shared_grid_edge_reports_bottleneck():
    shared = {((0, 0), (1, 0))}
    route_options = {
        (0, 1): [_option((0, 1), 0, shared, {(0, 0), (1, 0)})],
        (2, 3): [_option((2, 3), 0, shared, {(2, 0), (3, 0)})],
    }

    result = solve_route_options(list(route_options), route_options, CandidateRouteConfig())

    assert result["status"] == "INFEASIBLE"
    assert result["failure_report"]["relaxation_status"]["with_ports"] in {"OPTIMAL", "FEASIBLE"}
    assert result["failure_report"]["relaxation_status"]["with_grid_edges"] == "INFEASIBLE"
    assert result["failure_report"]["primary_failure_type"].startswith("TYPE C")
    assert result["failure_report"]["candidate_resource_pressure"]["top_grid_edges"][0]["usage_count"] == 2


def test_mandatory_resource_analysis_detects_shared_all_candidate_grid_edge():
    shared = {((0, 0), (1, 0))}
    route_options = {
        (0, 1): [
            _option((0, 1), 0, shared | {((1, 0), (2, 0))}, {(0, 0)}, body_grid_edges=shared),
            _option((0, 1), 1, shared | {((1, 1), (2, 1))}, {(0, 1)}, body_grid_edges=shared),
        ],
        (2, 3): [
            _option((2, 3), 0, shared | {((2, 0), (3, 0))}, {(2, 0)}, body_grid_edges=shared),
            _option((2, 3), 1, shared | {((2, 1), (3, 1))}, {(2, 1)}, body_grid_edges=shared),
        ],
    }

    report = analyze_mandatory_resources(route_options)

    assert report["shared_mandatory_resources"]
    assert report["shared_mandatory_resources"][0]["mandatory_for_edges"] == [[0, 1], [2, 3]]


def test_mandatory_resource_analysis_ignores_partial_candidate_overlap():
    shared = {((0, 0), (1, 0))}
    route_options = {
        (0, 1): [
            _option((0, 1), 0, shared, {(0, 0)}),
            _option((0, 1), 1, {((1, 1), (2, 1))}, {(0, 1)}),
        ],
        (2, 3): [
            _option((2, 3), 0, shared, {(2, 0)}),
            _option((2, 3), 1, {((2, 1), (3, 1))}, {(2, 1)}),
        ],
    }

    report = analyze_mandatory_resources(route_options)

    assert report["shared_mandatory_resources"] == []


def test_fine_grained_relaxation_identifies_terminal_stub_bottleneck():
    shared_stub = {((0, 0), (1, 0))}
    route_options = {
        (0, 1): [_option((0, 1), 0, shared_stub | {((10, 0), (11, 0))}, {(0, 0)}, terminal_stub_edges=shared_stub, body_grid_edges={((10, 0), (11, 0))})],
        (2, 3): [_option((2, 3), 0, shared_stub | {((20, 0), (21, 0))}, {(2, 0)}, terminal_stub_edges=shared_stub, body_grid_edges={((20, 0), (21, 0))})],
    }

    result = solve_route_options(list(route_options), route_options, CandidateRouteConfig())
    report = result["failure_report"]

    assert report["resource_relaxation_status"]["terminal_stub_edges_only"] == "INFEASIBLE"
    assert report["resource_relaxation_status"]["body_grid_edges_only"] in {"OPTIMAL", "FEASIBLE"}
    assert report["primary_failure_type"] == "TYPE C1: terminal_stub_edge_bottleneck"


def test_zero_route_edges_short_circuit_failure_report():
    result = solve_route_options([(0, 1)], {(0, 1): []}, CandidateRouteConfig())

    assert result["status"] == "NO_CANDIDATES"
    assert result["failure_report"]["zero_route_edges"] == [[0, 1]]


def test_mvp_edges_can_enter_cpsat_or_report_diagnostics():
    config = CandidateRouteConfig(time_limit_seconds=5, num_workers=2)
    terminal_boxes = build_terminal_boxes(GRID_COORDS, MVP_EDGES, config)
    route_options = generate_route_options_for_layer(MVP_EDGES, GRID_COORDS, terminal_boxes, config)

    result = solve_route_options(MVP_EDGES, route_options, config, terminal_boxes=terminal_boxes, coords=GRID_COORDS)

    if result["status"] in {"OPTIMAL", "FEASIBLE"}:
        assert result["selected_route_count"] == len(MVP_EDGES)
        assert result["verify_report"]["is_legal"] is True
    else:
        assert "relaxation_status" in result["failure_report"]
        assert result["failure_report"]["candidate_resource_pressure"]["top_grid_edges"]
        assert result["failure_report"]["candidate_resource_pressure"]["top_grid_vertices"]
        assert result["failure_report"]["candidate_resource_pressure"]["top_ports"]


def test_port_feasibility_detects_single_port_bottleneck():
    node0_ports = [_port(f"n0_{side}0", 0) for side in ("N", "E", "S")]
    terminal_boxes = {
        0: TerminalBox(node=0, center=(0, 0), ports=node0_ports),
        1: TerminalBox(node=1, center=(10, 0), ports=[_port("n1_W0", 1)]),
        2: TerminalBox(node=2, center=(20, 0), ports=[_port("n2_W0", 2)]),
        3: TerminalBox(node=3, center=(30, 0), ports=[_port("n3_W0", 3)]),
    }
    edges = [(0, 1), (0, 2), (0, 3)]
    route_options = {
        edge: [
            _option(
                edge,
                index,
                {((index, 0), (index + 1, 0))},
                {(index, 0), (index + 1, 0)},
                start_port=node0_ports[0],
                end_port=_port(f"n{edge[1]}_W0", edge[1]),
            )
        ]
        for index, edge in enumerate(edges)
    }

    report = analyze_port_feasibility(edges, route_options, terminal_boxes)
    node0 = report["by_node"]["0"]

    assert node0["degree"] == 3
    assert node0["port_count"] == 3
    assert node0["candidate_port_count"] == 1
    assert node0["max_matching_size"] == 1
    assert node0["port_feasible"] is False


def test_port_feasibility_accepts_perfect_port_matching():
    node0_ports = [_port(f"n0_{side}0", 0) for side in ("N", "E", "S")]
    terminal_boxes = {
        0: TerminalBox(node=0, center=(0, 0), ports=node0_ports),
        1: TerminalBox(node=1, center=(10, 0), ports=[_port("n1_W0", 1)]),
        2: TerminalBox(node=2, center=(20, 0), ports=[_port("n2_W0", 2)]),
        3: TerminalBox(node=3, center=(30, 0), ports=[_port("n3_W0", 3)]),
    }
    edges = [(0, 1), (0, 2), (0, 3)]
    route_options = {
        edge: [
            _option(
                edge,
                index,
                {((index, 0), (index + 1, 0))},
                {(index, 0), (index + 1, 0)},
                start_port=node0_ports[index],
                end_port=_port(f"n{edge[1]}_W0", edge[1]),
            )
        ]
        for index, edge in enumerate(edges)
    }

    report = analyze_port_feasibility(edges, route_options, terminal_boxes)
    node0 = report["by_node"]["0"]

    assert node0["candidate_port_count"] == 3
    assert node0["max_matching_size"] == 3
    assert node0["port_feasible"] is True


def test_route_options_and_port_capacity_keys_use_string_port_ids():
    config = CandidateRouteConfig(max_routes_per_edge=10)
    terminal_boxes = build_terminal_boxes(GRID_COORDS, MVP_EDGES, config)
    route_options = generate_route_options_for_layer(MVP_EDGES, GRID_COORDS, terminal_boxes, config)

    for options in route_options.values():
        for option in options:
            assert option.used_ports == (option.start_port.port_id, option.end_port.port_id)
            assert all(isinstance(port, str) for port in option.used_ports)

    keys = collect_port_capacity_resource_keys(route_options)

    assert keys
    assert all(isinstance(key, str) for key in keys)
    assert all(key.startswith("n") for key in keys)
