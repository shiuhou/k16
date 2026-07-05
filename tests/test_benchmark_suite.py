from __future__ import annotations

import json
from pathlib import Path

from experiments.run_candidate_routes_benchmarks import run_candidate_benchmarks
from experiments.run_cpsat_benchmarks import _default_batch_configs, run_cpsat_benchmarks
from k16_router.layer_benchmarks import (
    HIGH_DEGREE_PORT_STRESS,
    LOCAL_30_EDGE_BENCHMARK,
    get_all_layer30_benchmarks,
    verify_4k4_plus_6_structure,
)
from k16_router.problem import GRID_COORDS
from k16_router.route_generation import CandidateRouteConfig
from k16_router.terminal import build_terminal_boxes, compute_node_degrees, get_ports_for_node


def test_all_benchmarks_satisfy_4k4_plus_6_structure():
    for benchmark in get_all_layer30_benchmarks():
        layer_edges = benchmark.layer_edges()
        report = verify_4k4_plus_6_structure(layer_edges, benchmark.groups, benchmark.inter_edges)
        assert report["valid"] is True, benchmark.name


def test_all_benchmarks_have_30_unique_edges():
    for benchmark in get_all_layer30_benchmarks():
        layer_edges = benchmark.layer_edges()
        assert len(layer_edges) == 30
        assert len(layer_edges) == len(set(layer_edges))


def test_high_degree_port_stress_has_node_5_degree_at_least_9():
    degrees = compute_node_degrees(HIGH_DEGREE_PORT_STRESS.layer_edges())

    assert degrees[5] >= 9


def test_port_generator_gives_high_degree_node_enough_ports():
    config = CandidateRouteConfig(port_slack=2)
    layer_edges = HIGH_DEGREE_PORT_STRESS.layer_edges()
    boxes = build_terminal_boxes(GRID_COORDS, layer_edges, config)
    degrees = compute_node_degrees(layer_edges)

    assert len(get_ports_for_node(boxes, 5)) >= degrees[5] + 2


def test_batch_candidate_runner_can_run_local_benchmark(tmp_path: Path):
    summary = run_candidate_benchmarks([LOCAL_30_EDGE_BENCHMARK], tmp_path)

    assert summary[0]["benchmark_name"] == "LOCAL_30_EDGE_BENCHMARK"
    assert summary[0]["zero_route_edges"] == []
    assert (tmp_path / "benchmark_candidate_summary.json").exists()
    assert (tmp_path / "benchmarks" / "LOCAL_30_EDGE_BENCHMARK" / "candidate_report.json").exists()


def test_cpsat_runner_can_solve_or_diagnose_local_benchmark(tmp_path: Path):
    config = CandidateRouteConfig(
        max_routes_per_edge=50,
        grid_margin=15,
        outer_margin_levels=3,
        time_limit_seconds=5,
        num_workers=2,
        run_optimization_after_feasible=False,
    )

    summary = run_cpsat_benchmarks([LOCAL_30_EDGE_BENCHMARK], tmp_path, attempt_configs=[config])

    assert summary[0]["benchmark_name"] == "LOCAL_30_EDGE_BENCHMARK"
    assert (tmp_path / "benchmark_cpsat_summary.json").exists()
    if summary[0]["final_status"] in {"OPTIMAL", "FEASIBLE"}:
        solution = json.loads((tmp_path / "benchmarks" / "LOCAL_30_EDGE_BENCHMARK" / "solution.json").read_text())
        assert solution["verify_report"]["is_legal"] is True
    else:
        failure = json.loads((tmp_path / "benchmarks" / "LOCAL_30_EDGE_BENCHMARK" / "failure_report.json").read_text())
        assert "relaxation_status" in failure
        assert "suggested_next_actions" in failure


def test_default_batch_escalation_has_config_a_b_c_d():
    configs = _default_batch_configs()

    assert len(configs) >= 4
    assert [getattr(config, "config_name") for config in configs[:4]] == [
        "Config A",
        "Config B",
        "Config C",
        "Config D",
    ]
    for config in configs[:4]:
        assert config.max_routes_per_edge > 0
        assert config.grid_margin > 0
        assert config.outer_margin_levels > 0
        assert config.port_slack >= 0


def test_infeasible_runner_writes_all_attempt_configs(tmp_path: Path, monkeypatch):
    configs = _default_batch_configs()

    attempts = [
        {
            "attempt_index": index,
            "config_name": getattr(config, "config_name"),
            "config": {
                "max_routes_per_edge": config.max_routes_per_edge,
                "grid_margin": config.grid_margin,
                "outer_margin_levels": config.outer_margin_levels,
                "port_slack": config.port_slack,
            },
            "status": "INFEASIBLE",
            "solve_time": 0.0,
        }
        for index, config in enumerate(configs)
    ]

    def fake_solve_layer_with_escalation(layer_edges, coords, attempt_configs):
        return {
            "status": "INFEASIBLE",
            "selected_route_count": 0,
            "selected_routes": [],
            "verify_report": {"is_legal": False},
            "is_legal": False,
            "attempts": attempts,
            "failure_report": {
                "failure_type": "TYPE B2: insufficient_candidate_port_coverage",
                "suggested_next_actions": ["preserve more port-pair diversity during pruning"],
            },
        }

    monkeypatch.setattr(
        "experiments.run_cpsat_benchmarks.solve_layer_with_escalation",
        fake_solve_layer_with_escalation,
    )
    monkeypatch.setattr("experiments.run_cpsat_benchmarks._plot_candidate_pressure", lambda *args, **kwargs: None)

    summary = run_cpsat_benchmarks([LOCAL_30_EDGE_BENCHMARK], tmp_path, attempt_configs=configs)
    saved_attempts = json.loads((tmp_path / "benchmarks" / "LOCAL_30_EDGE_BENCHMARK" / "attempts.json").read_text())

    assert summary[0]["attempt_statuses"] == ["INFEASIBLE"] * len(configs)
    assert len(saved_attempts) >= 4
    assert [attempt["config_name"] for attempt in saved_attempts[:4]] == ["Config A", "Config B", "Config C", "Config D"]
    for attempt in saved_attempts[:4]:
        assert {"max_routes_per_edge", "grid_margin", "outer_margin_levels", "port_slack"} <= set(attempt["config"])


def test_optimization_mode_does_not_overwrite_feasibility_solution(tmp_path: Path):
    config = CandidateRouteConfig(
        max_routes_per_edge=50,
        grid_margin=15,
        outer_margin_levels=3,
        time_limit_seconds=5,
        num_workers=2,
        run_optimization_after_feasible=True,
    )

    summary = run_cpsat_benchmarks([LOCAL_30_EDGE_BENCHMARK], tmp_path, attempt_configs=[config])
    benchmark_dir = tmp_path / "benchmarks" / "LOCAL_30_EDGE_BENCHMARK"

    if summary[0]["final_status"] in {"OPTIMAL", "FEASIBLE"}:
        assert (benchmark_dir / "solution.json").exists()
        feasibility_solution = json.loads((benchmark_dir / "solution.json").read_text())
        assert feasibility_solution["verify_report"]["is_legal"] is True
        if (benchmark_dir / "solution_optimized.json").exists():
            optimized_solution = json.loads((benchmark_dir / "solution_optimized.json").read_text())
            assert optimized_solution["verify_report"]["is_legal"] is True
