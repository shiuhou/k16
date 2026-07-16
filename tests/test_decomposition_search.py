from __future__ import annotations

import json

from experiments import run_decomposition_search as search
from k16_router.layer_benchmarks import verify_4k4_plus_6_structure
from k16_router.problem import K16_EDGE_LIST


def test_decomposition_covers_120_edges():
    decomposition = search.generate_decomposition(seed=123, decomposition_id=0)

    all_edges = [tuple(edge) for layer in decomposition["layers"] for edge in layer["edges"]]

    assert len(all_edges) == 120
    assert set(all_edges) == set(K16_EDGE_LIST)


def test_decomposition_layers_have_30_edges_and_expected_shape():
    decomposition = search.generate_decomposition(seed=123, decomposition_id=0)

    for layer in decomposition["layers"]:
        report = verify_4k4_plus_6_structure(layer["edges"], layer["groups"], layer["inter_edges"])
        assert len(layer["edges"]) == 30
        assert report["valid"] is True


def test_decomposition_layers_have_no_duplicate_edges():
    decomposition = search.generate_decomposition(seed=123, decomposition_id=0)
    all_edges = [tuple(edge) for layer in decomposition["layers"] for edge in layer["edges"]]

    assert len(all_edges) == len(set(all_edges))


def test_nonplanar_decomposition_skips_cpsat(monkeypatch, tmp_path):
    def fake_planarity(layer_edges, nodes):
        return {"is_planar": False, "reason": "forced nonplanar"}

    def fail_if_called(*args, **kwargs):
        raise AssertionError("non-planar decomposition should skip CP-SAT routing")

    monkeypatch.setattr(search, "check_layer_planarity", fake_planarity)
    monkeypatch.setattr(search, "solve_layer_with_escalation", fail_if_called)

    summary = search.run_decomposition_search(
        output_dir=tmp_path,
        max_decompositions=1,
        seed=7,
        per_layer_time_limit=1,
        max_routes_per_edge=2,
        grid_margin=5,
    )

    trial = json.loads((tmp_path / "decomposition_trials.jsonl").read_text().splitlines()[0])
    assert summary["trial_count"] == 1
    assert summary["planarity_skipped_count"] == 1
    assert trial["cpsat_status"] == ["SKIPPED_NON_PLANAR"] * 4
    assert trial["total_success"] is False


def test_quick_mode_can_run_with_fake_solver(monkeypatch, tmp_path):
    def fake_planarity(layer_edges, nodes):
        return {"is_planar": True}

    def fake_solve(layer_edges, coords, attempt_configs):
        return {
            "status": "OPTIMAL",
            "selected_route_count": len(layer_edges),
            "selected_routes": [],
            "selected_route_options": [],
            "selected_route_scores": {},
            "selected_resource_summary": {},
            "verify_report": {"is_legal": True},
            "is_legal": True,
            "attempts": [{"solve_time": 0.01}],
        }

    monkeypatch.setattr(search, "check_layer_planarity", fake_planarity)
    monkeypatch.setattr(search, "solve_layer_with_escalation", fake_solve)
    monkeypatch.setattr(search, "_write_solution_artifacts", lambda *args, **kwargs: None)

    args = search.parse_args(["--quick", "--output-dir", str(tmp_path), "--max-decompositions", "1"])
    summary = search.main(args)

    assert summary["found_solution"] is True
    assert summary["successful_decomposition_id"] == 0
    saved = json.loads((tmp_path / "run_summary.json").read_text())
    assert saved["found_solution"] is True


def test_found_solution_requires_all_layers_verify_legal(monkeypatch, tmp_path):
    def fake_planarity(layer_edges, nodes):
        return {"is_planar": True}

    call_count = {"value": 0}

    def fake_solve(layer_edges, coords, attempt_configs):
        call_count["value"] += 1
        is_legal = call_count["value"] != 2
        return {
            "status": "OPTIMAL",
            "selected_route_count": len(layer_edges),
            "selected_routes": [],
            "selected_route_options": [],
            "selected_route_scores": {},
            "selected_resource_summary": {},
            "verify_report": {"is_legal": is_legal},
            "is_legal": is_legal,
            "attempts": [{"solve_time": 0.01}],
        }

    monkeypatch.setattr(search, "check_layer_planarity", fake_planarity)
    monkeypatch.setattr(search, "solve_layer_with_escalation", fake_solve)

    summary = search.run_decomposition_search(
        output_dir=tmp_path,
        max_decompositions=1,
        seed=7,
        per_layer_time_limit=1,
        max_routes_per_edge=2,
        grid_margin=5,
    )

    trial = json.loads((tmp_path / "decomposition_trials.jsonl").read_text().splitlines()[0])
    assert summary["found_solution"] is False
    assert trial["verify_is_legal"] == [True, False, True, True]
    assert trial["total_success"] is False
