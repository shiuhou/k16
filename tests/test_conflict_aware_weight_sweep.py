from __future__ import annotations

import json
from pathlib import Path

from experiments import sweep_conflict_aware_weights as sweep


def _candidate(candidate_id: int):
    return {
        "candidate_id": candidate_id,
        "edge_list": [[0, 1], [0, 4], [1, 4]],
        "edge_set_hash": f"h{candidate_id}",
    }


def test_same_candidate_ids_are_used_across_configs(tmp_path, monkeypatch):
    candidates_file = tmp_path / "planar.jsonl"
    candidates_file.write_text("".join(json.dumps(_candidate(i)) + "\n" for i in range(5)), encoding="utf-8")

    seen: dict[str, list[int]] = {}

    def fake_run(**kwargs):
        rows = sweep.read_jsonl(kwargs["planar_candidates_file"])
        config_name = Path(kwargs["output_dir"]).name
        seen[config_name] = [int(row["candidate_id"]) for row in rows]
        out = Path(kwargs["output_dir"])
        out.mkdir(parents=True, exist_ok=True)
        summary = {
            "legal_layer_count": 0,
            "grid_vertices_only_infeasible_count": 0,
            "body_grid_edges_only_infeasible_count": 0,
            "average_max_routable_subset_count": 0,
            "average_body_pressure_score_after": 10,
            "average_pairwise_conflict_after": 10,
            "average_funnel_hotspot_after": 10,
            "failure_type_histogram": {},
            "unique_legal_edge_count_after": 40,
        }
        (out / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        (out / "routing_trials.jsonl").write_text(
            "".join(json.dumps({**row, "cpsat_status": "INFEASIBLE", "verify_is_legal": False}) + "\n" for row in rows),
            encoding="utf-8",
        )
        return summary

    monkeypatch.setattr(sweep.structural, "run_targeted_structural_routing", fake_run)

    summary = sweep.run_weight_sweep(
        planar_candidates_file=candidates_file,
        baseline_trials_file=tmp_path / "missing.jsonl",
        output_dir=tmp_path / "out",
        quick=True,
    )

    assert summary["tested_candidate_count"] == 5
    assert len({tuple(ids) for ids in seen.values()}) == 1


def test_aggressive_weights_reduce_selected_pool_pressure_on_synthetic_sample():
    records = [
        {"sweep_config": "baseline_current", "average_pairwise_conflict_after": 100.0},
        {"sweep_config": "balanced_aggressive_conflict_aware", "average_pairwise_conflict_after": 60.0},
    ]

    reductions = sweep.pressure_reduction_by_config(records, baseline_config="baseline_current")

    assert reductions["balanced_aggressive_conflict_aware"] == 0.4


def test_timeout_trials_are_not_counted_as_infeasible():
    records = [
        {"cpsat_status": "ROUTING_TIMEOUT", "routing_timeout": True, "failure_report": {"resource_relaxation_status": {"grid_vertices_only": "TIMEOUT"}}},
        {"cpsat_status": "INFEASIBLE", "failure_report": {"resource_relaxation_status": {"grid_vertices_only": "INFEASIBLE"}}},
    ]

    assert sweep.count_status(records, "grid_vertices_only", "INFEASIBLE") == 1
    assert sweep.count_timeouts(records) == 1


def test_summary_includes_conclusion():
    summary = sweep.build_sweep_summary(
        selected_candidate_ids=[1],
        config_summaries={
            "baseline_current": {"legal_layer_count": 0, "average_pairwise_conflict_after": 100, "average_funnel_hotspot_after": 100, "average_body_pressure_score_after": 100, "grid_vertices_only_infeasible_count": 1, "body_grid_edges_only_infeasible_count": 0, "average_max_routable_subset_count": 0, "failure_type_histogram": {}},
            "aggressive_pairwise_avoidance": {"legal_layer_count": 0, "average_pairwise_conflict_after": 70, "average_funnel_hotspot_after": 90, "average_body_pressure_score_after": 95, "grid_vertices_only_infeasible_count": 1, "body_grid_edges_only_infeasible_count": 0, "average_max_routable_subset_count": 0, "failure_type_histogram": {}},
        },
        config_trials=[],
        timeout_count=0,
    )

    assert summary["conclusion"] in {"CAW1: conflict_weights_help", "CAW3: conflict_weights_reduce_pressure_but_not_enough"}
    assert "recommended_next_action" in summary


def test_quick_run_completes_with_fake_runner(tmp_path, monkeypatch):
    candidates_file = tmp_path / "planar.jsonl"
    candidates_file.write_text("".join(json.dumps(_candidate(i)) + "\n" for i in range(5)), encoding="utf-8")

    def fake_run(**kwargs):
        out = Path(kwargs["output_dir"])
        out.mkdir(parents=True, exist_ok=True)
        summary = {
            "legal_layer_count": 0,
            "grid_vertices_only_infeasible_count": 0,
            "body_grid_edges_only_infeasible_count": 0,
            "average_max_routable_subset_count": 0,
            "average_body_pressure_score_after": 10,
            "average_pairwise_conflict_after": 10,
            "average_funnel_hotspot_after": 10,
            "failure_type_histogram": {},
            "unique_legal_edge_count_after": 40,
        }
        (out / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        (out / "routing_trials.jsonl").write_text("", encoding="utf-8")
        return summary

    monkeypatch.setattr(sweep.structural, "run_targeted_structural_routing", fake_run)

    summary = sweep.run_weight_sweep(planar_candidates_file=candidates_file, output_dir=tmp_path / "out", quick=True)

    assert summary["compared_config_count"] >= 6
    assert (tmp_path / "out" / "summary.json").exists()


def test_medium_best_config_only_selects_bounded_sample(tmp_path, monkeypatch):
    candidates_file = tmp_path / "planar.jsonl"
    candidates_file.write_text("".join(json.dumps(_candidate(i)) + "\n" for i in range(25)), encoding="utf-8")
    seen_counts = []

    def fake_run(**kwargs):
        rows = sweep.read_jsonl(kwargs["planar_candidates_file"])
        seen_counts.append(len(rows))
        out = Path(kwargs["output_dir"])
        out.mkdir(parents=True, exist_ok=True)
        summary = {
            "legal_layer_count": 0,
            "grid_vertices_only_infeasible_count": 0,
            "body_grid_edges_only_infeasible_count": 0,
            "average_max_routable_subset_count": 0,
            "average_body_pressure_score_after": 10,
            "average_pairwise_conflict_after": 10,
            "average_funnel_hotspot_after": 10,
            "failure_type_histogram": {},
            "unique_legal_edge_count_before": 40,
            "unique_legal_edge_count_after": 40,
        }
        (out / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        (out / "routing_trials.jsonl").write_text("", encoding="utf-8")
        return summary

    monkeypatch.setattr(sweep.structural, "run_targeted_structural_routing", fake_run)
    monkeypatch.setattr(sweep.structural, "load_legal_pool", lambda paths: [])

    summary = sweep.run_weight_sweep(
        planar_candidates_file=candidates_file,
        output_dir=tmp_path / "out",
        medium=True,
        best_config_only=True,
    )

    assert summary["tested_candidate_count"] == 20
    assert summary["compared_config_count"] == 2
    assert set(summary["legal_layer_count_by_config"]) == {"baseline_current", "balanced_aggressive_conflict_aware"}
    assert seen_counts == [20, 20]


def test_medium_parser_accepts_best_config_only_and_time_limit():
    args = sweep.parse_args(["--medium", "--best-config-only", "--sample-size", "20", "--time-limit-per-layer", "30"])

    assert args.medium is True
    assert args.best_config_only is True
    assert args.sample_size == 20
    assert args.time_limit_per_layer == 30
