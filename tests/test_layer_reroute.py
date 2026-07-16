from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

from experiments import reroute_planar_layers_from_trials as reroute


def _write_trials(path: Path) -> None:
    all_edges = [list(edge) for edge in combinations(range(16), 2)]
    layer_a = all_edges[:30]
    layer_b = all_edges[30:60]
    trial_0 = {
        "decomposition_id": 0,
        "seed": 0,
        "layer_groups": [[[]], [[]], [[]], [[]]],
        "layer_edges": [layer_a, layer_b, layer_a, layer_b],
        "planarity_status": [{"is_planar": True}, {"is_planar": False}, {"is_planar": True}, {"is_planar": True}],
    }
    trial_1 = {
        "decomposition_id": 1,
        "seed": 1,
        "layer_groups": [[[]], [[]], [[]], [[]]],
        "layer_edges": [layer_a, layer_b, layer_a, layer_b],
        "planarity_status": [{"is_planar": False}, {"is_planar": True}, {"is_planar": False}, {"is_planar": False}],
    }
    path.write_text("\n".join(json.dumps(trial) for trial in [trial_0, trial_1]) + "\n", encoding="utf-8")


def test_extract_planar_layers_from_trials_file(tmp_path):
    trials_path = tmp_path / "trials.jsonl"
    _write_trials(trials_path)

    layers = reroute.extract_planar_layers(reroute.read_trials(trials_path))

    assert len(layers) == 4
    assert {layer["source_decomposition_id"] for layer in layers} == {0, 1}
    assert all(layer["planarity_status"]["is_planar"] is True for layer in layers)


def test_unique_planar_layer_dedupes_by_sorted_edge_list(tmp_path):
    trials_path = tmp_path / "trials.jsonl"
    _write_trials(trials_path)

    unique_layers = reroute.unique_planar_layers(reroute.extract_planar_layers(reroute.read_trials(trials_path)))

    assert len(unique_layers) == 2
    assert [layer["layer_id"] for layer in unique_layers] == [0, 1]


def test_quick_config_can_run_small_sample(monkeypatch, tmp_path):
    trials_path = tmp_path / "trials.jsonl"
    _write_trials(trials_path)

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

    monkeypatch.setattr(reroute, "solve_layer_with_escalation", fake_solve)

    summary = reroute.run_layer_reroute(
        trials_file=trials_path,
        output_dir=tmp_path / "out",
        sample_size=1,
        seed=123,
        config_name="quick",
    )

    assert summary["routed_layer_count"] == 1
    assert summary["legal_layer_count"] == 0


def test_outputs_summary_and_jsonl(monkeypatch, tmp_path):
    trials_path = tmp_path / "trials.jsonl"
    _write_trials(trials_path)

    def fake_solve(layer_edges, coords, attempt_configs):
        return {
            "status": "INFEASIBLE",
            "selected_route_count": 0,
            "selected_routes": [],
            "selected_route_options": [],
            "verify_report": {"is_legal": False},
            "is_legal": False,
            "attempts": [{"solve_time": 0.01}],
            "failure_report": {"failure_type": "TYPE MIXED"},
        }

    monkeypatch.setattr(reroute, "solve_layer_with_escalation", fake_solve)

    output_dir = tmp_path / "out"
    reroute.run_layer_reroute(trials_file=trials_path, output_dir=output_dir, sample_size=2, seed=123, config_name="quick")

    assert (output_dir / "layer_reroute_summary.json").exists()
    assert (output_dir / "layer_reroute_trials.jsonl").exists()
    assert len((output_dir / "layer_reroute_trials.jsonl").read_text().splitlines()) == 2


def test_legal_solution_saved_only_when_strict_verify_is_legal(monkeypatch, tmp_path):
    trials_path = tmp_path / "trials.jsonl"
    _write_trials(trials_path)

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

    monkeypatch.setattr(reroute, "solve_layer_with_escalation", fake_solve)
    monkeypatch.setattr(reroute, "_plot_legal_layer_solution", lambda *args, **kwargs: None)

    output_dir = tmp_path / "out"
    summary = reroute.run_layer_reroute(trials_file=trials_path, output_dir=output_dir, sample_size=1, seed=123, config_name="quick")

    solution = json.loads((output_dir / "legal_layers" / "legal_layer_solution.json").read_text())
    assert summary["legal_layer_count"] == 1
    assert solution["verify_report"]["is_legal"] is True
