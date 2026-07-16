from __future__ import annotations

import json

from experiments import generate_template_legal_layers as template
from k16_router.layer_benchmarks import verify_4k4_plus_6_structure


def test_known_good_seed_layers_can_be_read():
    layers = template.read_known_good_layers("outputs/legal_layer_pool/calibration/known_good_layers.jsonl")

    assert len(layers) == 8
    assert all(layer["verify_is_legal"] is True for layer in layers)


def test_radius_zero_candidates_are_strict_legal():
    layers = template.read_known_good_layers("outputs/legal_layer_pool/calibration/known_good_layers.jsonl")
    candidates = [
        candidate
        for candidate in template.generate_template_candidates(layers, max_candidates=8, seed=0)
        if candidate["radius"] == 0
    ]
    config = template.build_solver_config("medium", time_limit_per_layer=15)

    assert len(candidates) == 8
    for candidate in candidates:
        record, _result = template._evaluate_candidate(candidate, config)
        assert record["cpsat_status"] == "OPTIMAL"
        assert record["selected_route_count"] == 30
        assert record["verify_is_legal"] is True


def test_mutated_candidates_still_satisfy_4k4_plus_6_structure():
    layers = template.read_known_good_layers("outputs/legal_layer_pool/calibration/known_good_layers.jsonl")
    candidates = template.generate_template_candidates(layers, max_candidates=40, seed=0)
    mutated = [candidate for candidate in candidates if candidate["radius"] > 0]

    assert mutated
    for candidate in mutated:
        report = verify_4k4_plus_6_structure(candidate["edge_list"], candidate["groups"], candidate["inter_edges"])
        assert len(candidate["edge_list"]) == 30
        assert report["valid"] is True


def test_degree_preserving_mutations_keep_inter_degree_balance():
    layers = template.read_known_good_layers("outputs/legal_layer_pool/calibration/known_good_layers.jsonl")
    candidates = template.generate_template_candidates(layers, max_candidates=80, seed=0)
    degree_preserving = [
        candidate
        for candidate in candidates
        if any(
            str(step).startswith(("degree_preserving_inter_edge_swap", "same_group_pair_endpoint_disjoint_swap"))
            for step in candidate["mutation_steps"]
        )
    ]

    assert degree_preserving
    for candidate in degree_preserving:
        checks = template._fast_structural_check(candidate)
        assert checks["valid"] is True
        assert checks["degree_sequence"] == [4] * 12 + [3] * 4
        assert all(count <= 1 for count in checks["inter_degree_by_node"].values())
        assert checks["quotient_pair_count_profile"] in ([1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 2, 2])


def test_compact_partition_candidates_use_k4_quotient_graph():
    candidates = template.generate_compact_group_partition_candidates(
        max_compact_partitions=3,
        max_matchings_per_partition=2,
        seed=0,
    )

    assert candidates
    for candidate in candidates:
        checks = template._fast_structural_check(candidate)
        assert checks["valid"] is True
        assert checks["require_quotient_k4"] is True
        assert checks["quotient_pair_count_profile"] == [1, 1, 1, 1, 1, 1]
        assert all(count <= 1 for count in checks["inter_degree_by_node"].values())


def test_coverage_metrics_and_duplicate_edge_hash_are_stable():
    layers = template.read_known_good_layers("outputs/legal_layer_pool/calibration/known_good_layers.jsonl")
    candidates = template.generate_template_candidates(layers, max_candidates=8, seed=0)
    first = candidates[0]
    second = dict(first)
    second["edge_list"] = list(reversed(first["edge_list"]))
    coverage = template._edge_coverage([{"edge_list": first["edge_list"]}])

    assert template._edge_set_hash(first["edge_list"]) == template._edge_set_hash(second["edge_list"])
    assert len([edge for edge, count in coverage["counts"].items() if count > 0]) == 30
    assert len(coverage["uncovered_edges"]) == 90


def test_legal_layer_must_have_strict_verifier_pass(monkeypatch, tmp_path):
    def fake_solve(layer_edges, coords, attempt_configs):
        return {
            "status": "OPTIMAL",
            "selected_route_count": len(layer_edges),
            "selected_routes": [],
            "selected_route_options": [],
            "selected_route_scores": {},
            "selected_resource_summary": {},
            "verify_report": {"is_legal": True, "violation_count": 0},
            "is_legal": True,
            "attempts": [{"solve_time": 0.01}],
        }

    monkeypatch.setattr(template, "solve_layer_with_escalation", fake_solve)
    monkeypatch.setattr(template, "_plot_legal_layer", lambda *args, **kwargs: None)

    summary = template.run_template_legal_layer_generation(
        output_dir=tmp_path,
        max_candidates=8,
        max_routed_layers=1,
        config_name="medium",
        time_limit_per_layer=15,
    )
    solution = json.loads((tmp_path / "legal_layers" / "layer_0.json").read_text())

    assert summary["legal_layer_count"] == 1
    assert summary["seed_legal_count"] == 1
    assert summary["mutated_legal_count"] == 0
    assert summary["unique_legal_layer_count"] == 1
    assert summary["structural_reject_count"] == 0
    assert "degree_preserving_candidate_count" in summary
    assert solution["verify_report"]["is_legal"] is True


def test_quick_mode_can_run_with_fake_solver(monkeypatch, tmp_path):
    def fake_solve(layer_edges, coords, attempt_configs):
        return {
            "status": "INFEASIBLE",
            "selected_route_count": 0,
            "selected_routes": [],
            "selected_route_options": [],
            "verify_report": {"is_legal": False},
            "is_legal": False,
            "attempts": [{"solve_time": 0.01}],
            "failure_report": {"failure_type": "TYPE D: grid_vertex_bottleneck"},
        }

    monkeypatch.setattr(template, "solve_layer_with_escalation", fake_solve)

    args = template.parse_args(
        [
            "--quick",
            "--max-candidates",
            "12",
            "--max-routed-layers",
            "2",
            "--output-dir",
            str(tmp_path),
        ]
    )
    summary = template.main(args)

    assert summary["generated_candidate_count"] == 12
    assert summary["tested_layer_count"] == 2
    assert "structural_reject_count" in summary
    assert "degree_preserving_legal_count" in summary
    assert (tmp_path / "layer_pool_summary.json").exists()
    assert (tmp_path / "layer_pool_trials.jsonl").exists()
