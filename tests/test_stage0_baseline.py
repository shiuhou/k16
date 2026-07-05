from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from k16_router.geometry import validate_polyline
from k16_router.problem import GRID_COORDS, K16_EDGE_LIST
from k16_router.route_generation import generate_candidate_paths, generate_layer_candidates
from k16_router.verifier import routes_conflict
from k16_router.visualize import plot_layer_solution


def test_stage0_grid_nodes_match_documented_4x4_layout():
    assert GRID_COORDS == [
        (0, 0), (10, 0), (20, 0), (30, 0),
        (0, 10), (10, 10), (20, 10), (30, 10),
        (0, 20), (10, 20), (20, 20), (30, 20),
        (0, 30), (10, 30), (20, 30), (30, 30),
    ]
    assert len(K16_EDGE_LIST) == 120
    assert len(set(K16_EDGE_LIST)) == 120


def test_stage0_l_shape_candidates_are_manhattan_only():
    candidates = generate_candidate_paths((0, 0), (20, 10))

    assert candidates == [
        ((0, 0), (20, 0), (20, 10)),
        ((0, 0), (0, 10), (20, 10)),
    ]
    assert all(validate_polyline(candidate) for candidate in candidates)


def test_stage0_direct_route_is_degenerate_l_shape():
    candidates = generate_candidate_paths((0, 0), (30, 0))

    assert candidates == [((0, 0), (30, 0))]
    assert validate_polyline(candidates[0]) is True


def test_stage0_naive_routes_eight_edges_without_conflicts():
    toy_edges = [
        (0, 1), (2, 3),
        (4, 5), (6, 7),
        (8, 9), (10, 11),
        (12, 13), (14, 15),
    ]

    routes = generate_layer_candidates(toy_edges, GRID_COORDS)

    assert len(routes) == 8
    assert [edge for edge, _polyline in routes] == toy_edges
    assert all(validate_polyline(polyline) for _edge, polyline in routes)

    for index, (_edge_a, route_a) in enumerate(routes):
        for _edge_b, route_b in routes[index + 1:]:
            assert routes_conflict(route_a, route_b, allowed_shared_points=set()) is False


def test_stage0_visualization_writes_png(tmp_path: Path):
    toy_edges = [(0, 1), (4, 5), (8, 9), (12, 13), (2, 3)]
    routes = generate_layer_candidates(toy_edges, GRID_COORDS)
    output_path = tmp_path / "stage0_baseline.png"

    figure = plot_layer_solution(routes, output_path=output_path)

    assert figure is not None
    assert output_path.exists()
    assert output_path.stat().st_size > 0
