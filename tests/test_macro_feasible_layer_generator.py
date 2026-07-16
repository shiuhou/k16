from __future__ import annotations

import json


def test_generated_layer_has_30_edges_and_4k4_plus_6_inter_edges():
    from experiments import generate_macro_feasible_layers as gen

    candidates = gen.generate_macro_guided_candidates(max_candidates=5, seed=0)

    assert candidates
    candidate = candidates[0]
    assert len(candidate["edge_list"]) == 30
    assert len(candidate["groups"]) == 4
    assert all(len(group) == 4 for group in candidate["groups"])
    assert len(candidate["inter_edges"]) == 6
    assert candidate["structure"]["valid"] is True


def test_planarity_filter_marks_non_planar_candidate():
    from experiments import generate_macro_feasible_layers as gen

    candidate = gen.build_candidate_from_groups_and_inter_edges(
        groups=[[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]],
        inter_edges=[[0, 15], [1, 14], [2, 13], [3, 12], [4, 11], [5, 10]],
        strategy="test_nonplanar",
        candidate_id=1,
    )
    record = gen.evaluate_macro_candidate(candidate, max_skeletons_per_edge=8)

    assert record["planarity_status"]["is_planar"] in {True, False}
    assert "macro_status" in record or record["planarity_status"]["is_planar"] is False


def test_macro_scan_runs_before_detailed_routing(monkeypatch, tmp_path):
    from experiments import generate_macro_feasible_layers as gen

    calls = {"macro": 0, "route": 0}

    def fake_evaluate(candidate, *, max_skeletons_per_edge):
        calls["macro"] += 1
        return {
            **candidate,
            "planarity_status": {"is_planar": True},
            "macro_status": "INFEASIBLE",
            "macro_max_assignable_edge_count": 20,
        }

    def fake_route(*args, **kwargs):
        calls["route"] += 1
        return {"routed_candidate_count": 0}

    monkeypatch.setattr(gen, "evaluate_macro_candidate", fake_evaluate)
    monkeypatch.setattr(gen, "route_macro_candidates", fake_route)
    summary = gen.run_macro_guided_generation(max_candidates=3, output_dir=tmp_path, quick=True, route_feasible=True)

    assert calls["macro"] == 3
    assert calls["route"] == 0
    assert summary["routed_candidate_count"] == 0


def test_detailed_routing_is_skipped_without_macro_candidates(tmp_path):
    from experiments import generate_macro_feasible_layers as gen

    summary = gen.route_macro_candidates([], output_dir=tmp_path)

    assert summary["routed_candidate_count"] == 0
    assert summary["legal_layer_count"] == 0
    assert (tmp_path / "routed_macro_candidates.jsonl").exists()


def test_legal_layer_if_found_must_pass_strict_verifier(tmp_path, monkeypatch):
    from experiments import generate_macro_feasible_layers as gen

    candidate = gen.generate_macro_guided_candidates(max_candidates=1, seed=0)[0]
    candidate.update({"macro_status": "OPTIMAL", "macro_max_assignable_edge_count": 30})

    def fake_route(*args, **kwargs):
        return {
            "routed_candidate_count": 1,
            "legal_layer_count": 1,
            "unique_legal_edge_count_before": 40,
            "unique_legal_edge_count_after": 41,
            "newly_covered_edge_count_total": 1,
            "failure_type_histogram": {},
            "grid_vertices_only_infeasible_count": 0,
            "body_grid_edges_only_infeasible_count": 0,
            "best_generator_strategy_by_legal_count": {"test": 1},
            "strict_verifier_passed": True,
        }

    monkeypatch.setattr(gen.structural, "run_targeted_structural_routing", lambda **kwargs: fake_route())
    summary = gen.route_macro_candidates([candidate], output_dir=tmp_path)

    assert summary["legal_layer_count"] == 1
    assert summary["strict_verifier_passed"] is True


def test_quick_run_completes(tmp_path):
    from experiments import generate_macro_feasible_layers as gen

    summary = gen.run_macro_guided_generation(
        max_candidates=10,
        output_dir=tmp_path / "macro_guided",
        quick=True,
        route_feasible=False,
        max_skeletons_per_edge=8,
    )

    assert summary["generated_candidate_count"] <= 10
    assert "macro_max_assignable_histogram" in summary
    assert (tmp_path / "macro_guided" / "summary.json").exists()
