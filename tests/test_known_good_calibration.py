from __future__ import annotations

import json

from experiments import calibrate_known_good_layers as calibration


def test_local_30_edge_benchmark_is_strict_legal_via_calibration_path():
    config = calibration.build_calibration_config()
    candidate = calibration.build_transformed_local_layer(
        "LOCAL_30_EDGE_BENCHMARK",
        calibration.D4_TRANSFORMS["LOCAL_30_EDGE_BENCHMARK"],
    )
    candidate["layer_id"] = 0

    record, _result = calibration._evaluate_known_good_candidate(candidate, config)

    assert record["cpsat_status"] == "OPTIMAL"
    assert record["selected_route_count"] == 30
    assert record["verify_is_legal"] is True


def test_d4_transforms_keep_30_edges_and_valid_mapping():
    for transform_name, transform in calibration.D4_TRANSFORMS.items():
        candidate = calibration.build_transformed_local_layer(transform_name, transform)

        assert candidate["transform_mapping_valid"] is True
        assert len(candidate["edge_list"]) == 30
        assert candidate["structure"]["valid"] is True


def test_d4_summary_marks_failed_transform(monkeypatch, tmp_path):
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

    monkeypatch.setattr(calibration, "solve_layer_with_escalation", fake_solve)

    summary = calibration.run_known_good_calibration(output_dir=tmp_path, generated_trials_file=tmp_path / "missing.jsonl")

    assert summary["candidate_count"] == 8
    assert summary["legal_layer_count"] == 0
    assert all(
        item["transform_failure_reason"] == "routing_or_timeout_failure"
        for item in summary["transform_status"].values()
    )


def test_calibration_writes_json_outputs(monkeypatch, tmp_path):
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

    monkeypatch.setattr(calibration, "solve_layer_with_escalation", fake_solve)
    monkeypatch.setattr(calibration, "_plot_legal_layer", lambda *args, **kwargs: None)

    calibration.run_known_good_calibration(output_dir=tmp_path, generated_trials_file=tmp_path / "missing.jsonl")

    assert (tmp_path / "known_good_summary.json").exists()
    assert (tmp_path / "known_good_layers.jsonl").exists()
    assert (tmp_path / "generated_failed_feature_summary.json").exists()
    summary = json.loads((tmp_path / "known_good_summary.json").read_text())
    assert summary["legal_layer_count"] == 8
