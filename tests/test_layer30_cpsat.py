from __future__ import annotations

from k16_router.cpsat_router import solve_layer_with_escalation
from k16_router.layer_benchmarks import get_local_30_edge_benchmark
from k16_router.problem import GRID_COORDS
from k16_router.route_generation import CandidateRouteConfig


def test_cpsat_layer30_toy_or_local_can_run_with_time_limit():
    layer_edges = get_local_30_edge_benchmark()
    attempts = [
        CandidateRouteConfig(
            grid_margin=15,
            outer_margin_levels=3,
            max_routes_per_edge=50,
            time_limit_seconds=5,
            num_workers=2,
        )
    ]

    result = solve_layer_with_escalation(layer_edges, GRID_COORDS, attempts)

    assert result["attempts"]
    if result["status"] in {"OPTIMAL", "FEASIBLE"}:
        assert result["selected_route_count"] == 30
        assert result["verify_report"]["is_legal"] is True
    else:
        failure_report = result["failure_report"]
        assert "relaxation_status" in failure_report
        assert "suggested_next_actions" in failure_report
