from k16_router.geometry import polyline_to_resources, validate_polyline
from k16_router.verifier import routes_conflict


def test_l_shape_is_resourceized():
    polyline = [(0, 0), (0, 5), (10, 5)]
    resources = polyline_to_resources(polyline, track_step=1)

    assert validate_polyline(polyline) is True
    assert (0, 0) in resources["grid_vertices"]
    assert (0, 5) in resources["grid_vertices"]
    assert (10, 5) in resources["grid_vertices"]
    assert ((0, 0), (0, 1)) in resources["grid_edges"]
    assert ((0, 4), (0, 5)) in resources["grid_edges"]


def test_horizontal_overlap_is_detected():
    route_a = [(0, 0), (4, 0)]
    route_b = [(2, 0), (6, 0)]

    assert routes_conflict(route_a, route_b, allowed_shared_points=set()) is True


def test_vertical_crossing_is_detected():
    route_a = [(0, 0), (0, 4)]
    route_b = [(0, 2), (4, 2)]

    assert routes_conflict(route_a, route_b, allowed_shared_points=set()) is True


def test_shared_real_endpoints_are_allowed():
    route_a = [(0, 0), (0, 3)]
    route_b = [(0, 3), (2, 3)]

    assert routes_conflict(route_a, route_b, allowed_shared_points={(0, 3)}) is False


def test_non_endpoint_touch_is_forbidden():
    route_a = [(0, 0), (0, 4)]
    route_b = [(0, 2), (3, 2)]

    assert routes_conflict(route_a, route_b, allowed_shared_points=set()) is True
