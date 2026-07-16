from __future__ import annotations

from types import SimpleNamespace

from k16_router import route_generation as rg


def _route(
    edge=(0, 1),
    *,
    body_vertices=frozenset(),
    terminal_adjacent_vertices=frozenset(),
    body_entry_vertex=None,
    body_channel_id="",
    family="L_HORIZONTAL_FIRST",
    score=10,
):
    return SimpleNamespace(
        edge=edge,
        body_vertices=set(body_vertices),
        terminal_adjacent_vertices=set(terminal_adjacent_vertices),
        terminal_stub_vertices=set(),
        body_entry_vertex=body_entry_vertex,
        body_exit_vertex=None,
        body_channel_id=body_channel_id,
        body_channel_family=family if family.startswith("BODY_CHANNEL_") else "",
        body_corridor_id=body_channel_id,
        route_family=family,
        score=score,
        length=score,
        bend_count=0,
        polyline=((0, 0), (score, 0)),
        resource_polyline=((0, 0), (score, 0)),
        start_port=SimpleNamespace(port_id=f"s{edge[0]}", node=edge[0]),
        end_port=SimpleNamespace(port_id=f"e{edge[1]}", node=edge[1]),
        start_escape_lane=0,
        end_escape_lane=0,
        terminal_escape_depth=0,
    )


def test_body_pressure_score_counts_hotspots():
    option = _route(
        body_vertices={(1, 1), (2, 1), (3, 1)},
        body_entry_vertex=(1, 1),
        body_channel_id="lane_a",
    )

    score = rg.compute_body_pressure_score(
        option,
        hotspot_vertices={(2, 1)},
        funnel_hotspots={(1, 1)},
        body_channel_hotspots={"lane_a"},
    )

    assert score["body_vertex_count"] == 3
    assert score["body_hotspot_hit_count"] == 1
    assert score["terminal_to_body_funnel_hotspot_hit_count"] == 1
    assert score["body_channel_hotspot_hit_count"] == 1
    assert score["total_body_pressure_score"] > score["body_vertex_pressure_score"]


def test_pairwise_body_conflict_score_counts_shared_body_vertices():
    routes = {
        (0, 1): [_route((0, 1), body_vertices={(1, 1), (2, 1)}, body_entry_vertex=(1, 1), body_channel_id="lane_a")],
        (2, 3): [_route((2, 3), body_vertices={(2, 1), (3, 1)}, body_entry_vertex=(1, 1), body_channel_id="lane_a")],
    }

    annotated = rg.annotate_conflict_aware_scores(routes, rg.CandidateRouteConfig(enable_conflict_aware_pruning=True))
    option = annotated[(0, 1)][0]

    assert option.pairwise_body_conflict_degree >= 1
    assert option.pairwise_funnel_conflict_degree >= 1
    assert option.pairwise_channel_conflict_degree >= 1


def test_conflict_aware_pruning_keeps_low_conflict_candidates():
    noisy = _route(body_vertices={(1, 1), (2, 1), (3, 1)}, body_entry_vertex=(1, 1), score=1)
    quiet = _route(body_vertices={(20, 20)}, body_entry_vertex=(20, 20), score=100)
    annotated = rg.annotate_conflict_aware_scores(
        {
            (0, 1): [noisy, quiet],
            (2, 3): [_route((2, 3), body_vertices={(1, 1), (2, 1), (3, 1)}, body_entry_vertex=(1, 1), score=1)],
        },
        rg.CandidateRouteConfig(enable_conflict_aware_pruning=True),
    )

    selected = rg.conflict_aware_prune_route_options(
        annotated[(0, 1)],
        max_routes_per_edge=1,
        config=rg.CandidateRouteConfig(enable_conflict_aware_pruning=True),
    )

    assert selected[0].body_vertices == {(20, 20)}


def test_conflict_aware_pruning_does_not_drop_all_candidates_for_any_edge():
    options = [
        _route(body_vertices={(1, 1)}, score=5),
        _route(body_vertices={(2, 2)}, score=6),
    ]

    selected = rg.conflict_aware_prune_route_options(
        options,
        max_routes_per_edge=1,
        config=rg.CandidateRouteConfig(enable_conflict_aware_pruning=True),
    )

    assert len(selected) == 1


def test_structural_routing_parser_supports_conflict_aware_pruning():
    from experiments import route_planar_structural_candidates as routing

    args = routing.parse_args(["--quick", "--conflict-aware-pruning", "--sample-size", "1"])

    assert args.conflict_aware_pruning is True
