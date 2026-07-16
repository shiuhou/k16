from __future__ import annotations

from experiments.reroute_planar_layers_from_trials import _reroute_one_layer, build_reroute_config
from k16_router.layer_benchmarks import LOCAL_2X2_K4_GROUPS, LOCAL_30_EDGE_BENCHMARK


def test_reroute_path_solves_known_routable_local_30_edge_benchmark():
    config = build_reroute_config(
        "strong",
        time_limit=90,
        max_routes_per_edge=200,
        grid_margin=30,
    )
    layer = {
        "layer_id": 0,
        "source_decomposition_id": "LOCAL_30_EDGE_BENCHMARK",
        "source_layer_index": 0,
        "edges": LOCAL_30_EDGE_BENCHMARK.layer_edges(),
        "groups": [list(group) for group in LOCAL_2X2_K4_GROUPS],
    }

    record, _result = _reroute_one_layer(layer, config)

    assert record["cpsat_status"] == "OPTIMAL"
    assert record["selected_route_count"] == 30
    assert record["verify_is_legal"] is True
