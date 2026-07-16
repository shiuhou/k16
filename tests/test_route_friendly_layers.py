from __future__ import annotations

import json

from experiments import generate_route_friendly_layers as friendly
from k16_router.layer_benchmarks import verify_4k4_plus_6_structure


def test_generated_layer_has_30_edges():
    layer = friendly.generate_route_friendly_layer(layer_id=0, seed=0)

    assert len(layer["edge_list"]) == 30


def test_generated_layer_has_4_disjoint_k4_groups_and_6_inter_edges():
    layer = friendly.generate_route_friendly_layer(layer_id=0, seed=0)
    all_group_nodes = [node for group in layer["groups"] for node in group]
    report = verify_4k4_plus_6_structure(layer["edge_list"], layer["groups"], layer["inter_edges"])

    assert len(layer["groups"]) == 4
    assert all(len(group) == 4 for group in layer["groups"])
    assert len(all_group_nodes) == len(set(all_group_nodes)) == 16
    assert len(layer["inter_edges"]) == 6
    assert report["valid"] is True


def test_abstract_planarity_filter_skips_solver(monkeypatch, tmp_path):
    def fake_planarity(layer_edges, nodes):
        return {"is_planar": False, "failure_type": "TYPE P: abstract_nonplanar_layer"}

    def fail_if_called(*args, **kwargs):
        raise AssertionError("non-planar friendly layer should skip solver")

    monkeypatch.setattr(friendly, "check_layer_planarity", fake_planarity)
    monkeypatch.setattr(friendly, "solve_layer_with_escalation", fail_if_called)

    summary = friendly.run_route_friendly_layer_generation(output_dir=tmp_path, max_layers=1, seed=0, config_name="quick")
    trial = json.loads((tmp_path / "layer_pool_trials.jsonl").read_text().splitlines()[0])

    assert summary["planarity_skipped_count"] == 1
    assert trial["planarity"]["is_planar"] is False
    assert trial["cpsat_status"] == "SKIPPED_NON_PLANAR"


def test_legal_layer_must_have_strict_verify_report(monkeypatch, tmp_path):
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

    monkeypatch.setattr(friendly, "solve_layer_with_escalation", fake_solve)
    monkeypatch.setattr(friendly, "_plot_legal_layer", lambda *args, **kwargs: None)

    summary = friendly.run_route_friendly_layer_generation(output_dir=tmp_path, max_layers=1, seed=0, config_name="quick")
    solution = json.loads((tmp_path / "legal_layers" / "layer_0.json").read_text())

    assert summary["legal_layer_count"] == 1
    assert solution["verify_report"]["is_legal"] is True


def test_quick_can_run_with_fake_solver(monkeypatch, tmp_path):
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

    monkeypatch.setattr(friendly, "solve_layer_with_escalation", fake_solve)

    args = friendly.parse_args(["--quick", "--max-layers", "2", "--output-dir", str(tmp_path)])
    summary = friendly.main(args)

    assert summary["tested_layer_count"] == 2
    assert summary["config"]["config_name"] == "Stage 6C medium"
    assert (tmp_path / "layer_pool_summary.json").exists()
    assert (tmp_path / "layer_pool_trials.jsonl").exists()
