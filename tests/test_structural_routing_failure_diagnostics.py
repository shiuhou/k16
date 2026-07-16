from __future__ import annotations

import json
from pathlib import Path

from experiments import diagnose_structural_routing_failures as diag


def _write_jsonl(path: Path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _failed_candidate(candidate_id: int, **overrides):
    row = {
        "candidate_id": candidate_id,
        "edge_set_hash": f"h{candidate_id}",
        "edge_list": [[0, 1], [0, 4], [0, 5], [1, 2], [1, 4], [1, 5], [2, 3], [2, 6], [2, 7], [3, 6], [3, 7], [4, 5], [4, 8], [5, 6], [6, 7], [7, 11], [8, 9], [8, 12], [8, 13], [9, 10], [9, 12], [9, 13], [10, 11], [10, 14], [10, 15], [11, 14], [11, 15], [12, 13], [13, 14], [14, 15]],
        "groups": [[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]],
        "inter_edges": [[1, 2], [4, 8], [5, 6], [7, 11], [9, 10], [13, 14]],
        "feature_summary": {
            "edge_length_histogram": {"10": 22, "20": 8},
            "same_row_edge_count": 12,
            "same_col_edge_count": 10,
            "long_same_row_edge_count": 0,
            "long_same_col_edge_count": 0,
            "total_manhattan_length": 380,
            "inter_edge_total_length": 60,
        },
        "estimated_vertex_pressure": 110 - candidate_id,
        "total_manhattan_length": 380 + candidate_id,
        "inter_edge_total_length": 60,
        "newly_covered_edges": ["(0,3)"] if candidate_id % 2 else ["(0,9)", "(5,8)"],
        "newly_covered_edge_count": 1 if candidate_id % 2 else 2,
        "uncovered_edges_hit_count": 1 if candidate_id % 2 else 2,
        "priority_metrics": {"rare_uncovered_score": 1.0 / (candidate_id + 1)},
        "failure_type": "TYPE D: grid_vertex_bottleneck",
        "cpsat_status": "INFEASIBLE",
        "profile_assignment_id": f"a{candidate_id % 3}",
        "group_partition_id": "p0",
        "inter_edge_matching_id": f"m{candidate_id}",
        "structural_checks": {"quotient_pair_count_profile": [0, 0, 1, 1, 2, 2]},
    }
    row.update(overrides)
    return row


def test_reads_stage6c8_failed_candidates():
    failed = diag.read_failed_candidates("outputs/legal_layer_pool/structural_routing/failed_layers.jsonl")

    assert failed
    assert failed[0]["failure_type"] == "TYPE D: grid_vertex_bottleneck"


def test_edge_length_coverage_gap_counts_all_current_and_uncovered_edges():
    legal = [{"edge_list": [[0, 1], [0, 4]]}]
    failed = [_failed_candidate(1, newly_covered_edges=["(0,3)", "(0,9)"])]
    gap = diag.coverage_gap_audit(legal, failed)

    assert gap["k16_all_edge_length_histogram"]
    assert gap["current_legal_pool_edge_length_histogram"]["10"] == 2
    assert gap["failed_candidate_new_edge_length_histogram"]


def test_selects_representative_sample_across_rules():
    candidates = [_failed_candidate(index) for index in range(10)]
    selected = diag.select_representative_failures(candidates, max_diagnosed=6)
    rule_names = {rule for candidate in selected for rule in candidate["diagnostic_selection_rules"]}

    assert len(selected) == 6
    assert "top_newly_covered" in rule_names
    assert "lowest_estimated_vertex_pressure" in rule_names


def test_quick_outputs_diagnosis_summary_with_fake_diagnostics(monkeypatch, tmp_path):
    failed_file = tmp_path / "failed.jsonl"
    trials_file = tmp_path / "trials.jsonl"
    legal_file = tmp_path / "legal.jsonl"
    planar_file = tmp_path / "planar.jsonl"
    failed_rows = [_failed_candidate(index) for index in range(4)]
    _write_jsonl(failed_file, failed_rows)
    _write_jsonl(trials_file, failed_rows)
    _write_jsonl(legal_file, [])
    _write_jsonl(planar_file, failed_rows)

    def fake_diagnose(candidate, *_args, **_kwargs):
        return {
            "candidate_id": candidate["candidate_id"],
            "edge_set_hash": candidate["edge_set_hash"],
            "diagnosis_type": "SR1: strict_vertex_rule_bottleneck_relaxed_feasible",
            "max_routable_subset_count": 29,
            "vertex_relaxation_status": {"crossing_only_vertex_rule": "OPTIMAL", "strict_vertex_capacity": "INFEASIBLE"},
            "resource_relaxation_status": {"full_model": "INFEASIBLE"},
            "strict_violation_type_counts": {"SHARED_NON_ENDPOINT_TOUCH": 3},
            "newly_covered_edge_length_histogram": {"20": 1},
        }

    monkeypatch.setattr(diag, "diagnose_candidate", fake_diagnose)
    summary = diag.run_failure_diagnostics(
        routing_trials_file=trials_file,
        failed_layers_file=failed_file,
        legal_layer_files=[legal_file],
        planar_candidates_file=planar_file,
        output_dir=tmp_path / "out",
        max_diagnosed_candidates=3,
        quick=True,
    )

    assert summary["diagnosed_candidate_count"] == 3
    assert summary["diagnosis_type_histogram"]["SR1: strict_vertex_rule_bottleneck_relaxed_feasible"] == 3
    assert summary["average_max_routable_subset_count"] == 29
    assert (tmp_path / "out" / "summary.json").exists()
    assert (tmp_path / "out" / "candidate_diagnostics.jsonl").exists()
