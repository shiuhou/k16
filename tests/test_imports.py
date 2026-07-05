from k16_router.problem import GRID_COORDS, K16_EDGE_LIST, RouterConfig
from k16_router.geometry import manhattan_distance
from k16_router.terminal import TerminalBox, Port
from k16_router.route_generation import generate_candidate_paths
from k16_router.cpsat_router import solve_single_layer
from k16_router.verifier import verify_layer_solution
from k16_router.visualize import plot_layer_solution


def test_core_interfaces_are_available():
    assert len(GRID_COORDS) == 16
    assert len(K16_EDGE_LIST) == 120

    config = RouterConfig()
    assert config.grid_size == 4
    assert config.layers == 4

    assert manhattan_distance((0, 0), (1, 2)) == 3

    box = TerminalBox(name="t0", center=(0, 0), size=1.0)
    assert box.name == "t0"

    port = Port(name="p0", terminal="t0", position=(0, 0))
    assert port.terminal == "t0"

    paths = generate_candidate_paths((0, 0), (1, 1))
    assert isinstance(paths, list)

    solution = solve_single_layer([], config=config)
    assert solution is not None

    verified = verify_layer_solution([], config=config)
    assert verified is False

    assert plot_layer_solution([], config=config) is None
