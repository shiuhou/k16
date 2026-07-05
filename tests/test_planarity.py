from __future__ import annotations

from itertools import combinations

from experiments.run_candidate_routes_benchmarks import run_candidate_benchmarks
from experiments.run_cpsat_benchmarks import run_cpsat_benchmarks
from k16_router.layer_benchmarks import LOCAL_30_EDGE_BENCHMARK
from k16_router.planarity import check_layer_planarity
from k16_router.route_generation import CandidateRouteConfig


def test_k4_is_planar():
    edges = list(combinations(range(4), 2))

    report = check_layer_planarity(edges, nodes=range(4))

    assert report["is_planar"] is True
    assert report["failure_type"] is None
    assert report["obstruction_edges"] == []


def test_k5_is_non_planar():
    edges = list(combinations(range(5), 2))

    report = check_layer_planarity(edges, nodes=range(5))

    assert report["is_planar"] is False
    assert report["failure_type"] == "TYPE P: abstract_nonplanar_layer"
    assert report["obstruction_edges"]
    assert set(report["obstruction_nodes"]) == set(range(5))


def test_k33_is_non_planar():
    left = [0, 1, 2]
    right = [3, 4, 5]
    edges = [(u, v) for u in left for v in right]

    report = check_layer_planarity(edges, nodes=range(6))

    assert report["is_planar"] is False
    assert report["failure_type"] == "TYPE P: abstract_nonplanar_layer"
    assert len(report["obstruction_edges"]) >= 9


def test_local_30_edge_benchmark_is_planar():
    report = check_layer_planarity(LOCAL_30_EDGE_BENCHMARK.layer_edges(), nodes=range(16))

    assert report["is_planar"] is True


def test_cpsat_runner_skips_nonplanar_layer(tmp_path):
    class NonPlanarBenchmark:
        name = "K33_NONPLANAR"

        def layer_edges(self):
            return [(u, v) for u in [0, 1, 2] for v in [3, 4, 5]]

    summary = run_cpsat_benchmarks([NonPlanarBenchmark()], tmp_path, attempt_configs=[CandidateRouteConfig()])
    benchmark_dir = tmp_path / "benchmarks" / "K33_NONPLANAR"

    assert summary[0]["final_status"] == "NON_PLANAR"
    assert summary[0]["failure_type"] == "TYPE P: abstract_nonplanar_layer"
    assert summary[0]["attempt_statuses"] == []
    assert summary[0]["abstract_planarity_status"]["is_planar"] is False
    assert (benchmark_dir / "failure_report.json").exists()


def test_cpsat_runner_reports_planarity_for_planar_layer(tmp_path):
    config = CandidateRouteConfig(time_limit_seconds=1, num_workers=2)

    summary = run_cpsat_benchmarks([LOCAL_30_EDGE_BENCHMARK], tmp_path, attempt_configs=[config])

    assert "abstract_planarity_status" in summary[0]
    assert summary[0]["abstract_planarity_status"]["is_planar"] is True


def test_candidate_runner_reports_planarity_for_planar_layer(tmp_path):
    config = CandidateRouteConfig(max_routes_per_edge=2, force_port_pair_enumeration=False)

    summary = run_candidate_benchmarks([LOCAL_30_EDGE_BENCHMARK], tmp_path, config=config)

    assert "abstract_planarity_status" in summary[0]
    assert summary[0]["abstract_planarity_status"]["is_planar"] is True
