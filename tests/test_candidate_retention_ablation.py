from __future__ import annotations

import json
from pathlib import Path

from experiments import diagnose_candidate_retention_ablation as diag


def _write_jsonl(path: Path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _candidate(candidate_id: int, **overrides):
    row = {
        "candidate_id": candidate_id,
        "edge_set_hash": f"h{candidate_id}",
        "edge_list": [[0, 1], [0, 4], [1, 4]],
        "failure_type": "TYPE D: grid_vertex_bottleneck",
        "candidate_diversity_report": {
            "edges": [
                {
                    "edge": [0, 1],
                    "raw_candidate_count": 100,
                    "final_candidate_count": 20,
                    "raw_body_entry_pattern_count": 40,
                    "final_body_entry_pattern_count": 4,
                    "raw_terminal_pattern_count": 20,
                    "final_terminal_pattern_count": 2,
                    "final_body_entry_family_counts": {"BODY_ENTRY_LANE_N1": 4},
                    "final_terminal_pattern_family_counts": {"TERMINAL_PATTERN_CLOCKWISE": 2},
                }
            ]
        },
    }
    row.update(overrides)
    return row


def test_reads_fixed_structural_candidates_for_fair_quick_sample(tmp_path):
    terminal = tmp_path / "terminal.jsonl"
    body = tmp_path / "body.jsonl"
    planar = tmp_path / "planar.jsonl"
    _write_jsonl(terminal, [_candidate(1)])
    _write_jsonl(body, [])
    _write_jsonl(planar, [_candidate(index) for index in range(1, 8)])

    selected = diag.select_comparison_candidates(terminal, body, planar, quick=True)

    assert selected["sample_mismatch"] is False
    assert selected["expected_candidate_count"] == 5
    assert selected["comparable_candidate_count"] == 5
    assert selected["uncomparable_candidate_count"] == 0
    assert selected["selected_candidate_ids"] == [1, 2, 3, 4, 5]
    assert selected["sample_source"] == "planar_structural_candidates_fixed_sample"


def test_builds_pruning_configs():
    configs = diag.build_pruning_configs(quick=True)
    names = [config["name"] for config in configs]

    assert names == [
        "baseline_current",
        "preserve_body_entry_patterns",
        "preserve_terminal_and_body_patterns",
        "high_retention",
        "diagnostic_no_aggressive_pruning",
    ]
    assert configs[-1]["max_routes_per_edge"] >= configs[0]["max_routes_per_edge"]


def test_diagnostic_small_uses_two_candidates_and_three_configs():
    configs = diag.build_pruning_configs(quick=False, diagnostic_small=True)
    assert [config["name"] for config in configs] == [
        "baseline_current",
        "preserve_terminal_and_body_patterns",
        "diagnostic_no_aggressive_pruning",
    ]
    assert all(config["candidate_generation_time_limit"] == 60.0 for config in configs)


def test_retention_stats_compute_ratios_and_missing_edges():
    stats = diag.compute_retention_stats(
        _candidate(1)["candidate_diversity_report"],
        candidate_id=1,
        edge_set_hash="h1",
        config_name="baseline_current",
    )

    assert stats["body_entry_retention_ratio"] == 0.1
    assert stats["terminal_pattern_retention_ratio"] == 0.1
    assert stats["edges_without_body_entry_pattern"] == []
    assert stats["route_family_counts"]["BODY_ENTRY_LANE_N1"] == 4


def test_compare_configs_classifies_improvement():
    records = [
        {"candidate_id": 1, "config_name": "baseline_current", "max_routable_subset_count": 20, "verify_is_legal": False, "resource_relaxation_status": {"grid_vertices_only": "INFEASIBLE"}, "retention_stats": {"body_entry_retention_ratio": 0.1}},
        {"candidate_id": 1, "config_name": "high_retention", "max_routable_subset_count": 25, "verify_is_legal": False, "resource_relaxation_status": {"grid_vertices_only": "INFEASIBLE"}, "retention_stats": {"body_entry_retention_ratio": 0.5}},
    ]
    summary = diag.summarize_ablation(records, output_dir=Path("out"), sample_info={"selected_candidate_ids": [1]})

    assert summary["best_config_by_max_subset"] == "high_retention"
    assert summary["candidate_level_improvement_count"] == 1
    assert summary["main_bottleneck_conclusion"] == "PA1: pruning_retention_bottleneck"


def test_timeout_trial_is_invalid_and_does_not_drive_pa_conclusion():
    records = [
        diag.timeout_trial_record(
            _candidate(1),
            {"name": "baseline_current", "max_routes_per_edge": 16},
            timeout_seconds=5.0,
            timeout_type="CANDIDATE_GENERATION_TIMEOUT",
        )
    ]
    summary = diag.summarize_ablation(records, output_dir=Path("out"), sample_info={"selected_candidate_ids": [1]})

    assert records[0]["trial_status"] == "CANDIDATE_GENERATION_TIMEOUT"
    assert records[0]["diagnostic_valid"] is False
    assert summary["valid_diagnostic_trial_count_by_config"]["baseline_current"] == 0
    assert summary["conclusion_blocked_by_timeout"] is True
    assert summary["main_bottleneck_conclusion"] == "INSUFFICIENT_VALID_DIAGNOSTIC_RESULTS_DUE_TO_TIMEOUT"


def test_retention_only_fallback_preserves_stats_but_is_invalid():
    partial = {
        "retention_stats": diag.compute_retention_stats(
            _candidate(1)["candidate_diversity_report"],
            candidate_id=1,
            edge_set_hash="h1",
            config_name="baseline_current",
        ),
        "timing": {"candidate_generation_seconds": 1.25},
    }
    record = diag.timeout_trial_record(
        _candidate(1),
        {"name": "baseline_current", "max_routes_per_edge": 16},
        timeout_seconds=10.0,
        timeout_type="CPSAT_SOLVE_TIMEOUT",
        partial_record=partial,
    )

    assert record["trial_status"] == "COMPLETED_DIAGNOSTIC_ONLY"
    assert record["invalid_reason"] == "CPSAT_SOLVE_TIMEOUT"
    assert record["diagnostic_valid"] is False
    assert record["retention_stats"]["final_candidate_count"] == 20
    assert record["candidate_generation_seconds"] == 1.25


def test_cache_path_can_be_created(tmp_path):
    config = {"name": "baseline_current", "max_routes_per_edge": 16}
    path = diag.cache_path_for_trial(tmp_path, _candidate(1), config)
    assert path.parent.exists()
    assert path.name.endswith(".json")


def test_quick_outputs_summary_with_fake_trial_runner(monkeypatch, tmp_path):
    terminal = tmp_path / "terminal.jsonl"
    body = tmp_path / "body.jsonl"
    planar = tmp_path / "planar.jsonl"
    _write_jsonl(terminal, [])
    _write_jsonl(body, [])
    _write_jsonl(planar, [_candidate(index) for index in range(1, 6)])

    def fake_run(candidate, config, quick):
        report = _candidate(candidate["candidate_id"])["candidate_diversity_report"]
        stats = diag.compute_retention_stats(report, candidate_id=candidate["candidate_id"], edge_set_hash=candidate["edge_set_hash"], config_name=config["name"])
        return {
            "candidate_id": candidate["candidate_id"],
            "edge_set_hash": candidate["edge_set_hash"],
            "config_name": config["name"],
            "verify_is_legal": False,
            "status": "INFEASIBLE",
            "max_routable_subset_count": 21 if config["name"] == "baseline_current" else 23,
            "resource_relaxation_status": {"grid_vertices_only": "INFEASIBLE", "full_model": "INFEASIBLE"},
            "retention_stats": stats,
        }

    monkeypatch.setattr(diag, "run_candidate_config_trial", fake_run)
    summary = diag.run_retention_ablation(
        terminal_trials_file=terminal,
        body_entry_trials_file=body,
        planar_candidates_file=planar,
        output_dir=tmp_path / "out",
        quick=True,
    )

    assert summary["tested_candidate_count"] == 5
    assert summary["expected_candidate_count"] == 5
    assert summary["compared_config_count"] == 5
    assert (tmp_path / "out" / "summary.json").exists()
    assert (tmp_path / "out" / "config_trials.jsonl").exists()
    assert (tmp_path / "out" / "cache").exists()


def test_quick_default_runs_five_fixed_candidates_with_fake_runner(monkeypatch, tmp_path):
    terminal = tmp_path / "terminal.jsonl"
    body = tmp_path / "body.jsonl"
    planar = tmp_path / "planar.jsonl"
    _write_jsonl(terminal, [])
    _write_jsonl(body, [])
    _write_jsonl(planar, [_candidate(index) for index in range(1, 7)])

    def fake_run(candidate, config, quick):
        report = _candidate(candidate["candidate_id"])["candidate_diversity_report"]
        stats = diag.compute_retention_stats(
            report,
            candidate_id=candidate["candidate_id"],
            edge_set_hash=candidate["edge_set_hash"],
            config_name=config["name"],
        )
        return {
            "candidate_id": candidate["candidate_id"],
            "edge_set_hash": candidate["edge_set_hash"],
            "config_name": config["name"],
            "verify_is_legal": False,
            "status": "INFEASIBLE",
            "max_routable_subset_count": 20,
            "resource_relaxation_status": {"grid_vertices_only": "INFEASIBLE", "full_model": "INFEASIBLE"},
            "retention_stats": stats,
        }

    monkeypatch.setattr(diag, "run_candidate_config_trial", fake_run)
    summary = diag.run_retention_ablation(
        terminal_trials_file=terminal,
        body_entry_trials_file=body,
        planar_candidates_file=planar,
        output_dir=tmp_path / "out2",
        quick=True,
    )

    assert summary["tested_candidate_count"] == 5
    assert summary["expected_candidate_count"] == 5
    assert summary["comparable_candidate_count"] == 5
    assert summary["sample_mismatch"] is False
    assert sum(1 for _ in (tmp_path / "out2" / "config_trials.jsonl").read_text().splitlines()) == 25
