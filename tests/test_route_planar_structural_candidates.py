from __future__ import annotations

import json
from pathlib import Path

from experiments import route_planar_structural_candidates as routing


def _write_jsonl(path: Path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _candidate(**overrides):
    row = {
        "candidate_id": overrides.get("candidate_id", 0),
        "edge_set_hash": "base",
        "edge_list": [[0, 1], [0, 4], [0, 5], [1, 4], [1, 5], [4, 5]],
        "groups": [[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]],
        "inter_edges": [[1, 2], [4, 8], [5, 6], [7, 11], [9, 10], [13, 14]],
        "feature_summary": {
            "estimated_vertex_pressure": 80,
            "same_row_edge_count": 1,
            "same_col_edge_count": 1,
            "long_same_row_edge_count": 0,
            "long_same_col_edge_count": 0,
            "total_manhattan_length": 100,
            "inter_edge_total_length": 60,
        },
        "estimated_vertex_pressure": 80,
        "total_manhattan_length": 100,
        "inter_edge_total_length": 60,
        "long_same_row_edge_count": 0,
        "long_same_col_edge_count": 0,
        "profile_assignment_id": "a",
        "group_partition_id": "p",
        "inter_edge_matching_id": "m",
        "sorted_quotient_profile": [0, 0, 1, 1, 2, 2],
    }
    row.update(overrides)
    return row


def test_reads_planar_structural_candidates():
    candidates = routing.read_jsonl("outputs/legal_layer_pool/structural_coverage/planar_structural_candidates.jsonl")

    assert candidates
    assert "edge_set_hash" in candidates[0]
    assert candidates[0]["planarity_status"]["is_planar"] is True


def test_priority_prefers_new_coverage_and_low_pressure():
    legal_counts = routing.edge_counts([{"edge_list": [[0, 1]]}])
    rare_counts = {"(0,2)": 1, "(0,3)": 10}
    high_coverage = _candidate(edge_set_hash="a", edge_list=[[0, 1], [0, 2]], estimated_vertex_pressure=100)
    low_pressure = _candidate(edge_set_hash="b", edge_list=[[0, 1], [0, 3]], estimated_vertex_pressure=10)

    high_metrics = routing.candidate_priority_metrics(high_coverage, legal_counts, rare_counts)
    low_metrics = routing.candidate_priority_metrics(low_pressure, legal_counts, rare_counts)

    assert high_metrics["newly_covered_edge_count"] == 1
    assert high_metrics["rare_uncovered_score"] > low_metrics["rare_uncovered_score"]
    assert routing.priority_sort_key(high_metrics) < routing.priority_sort_key(low_metrics)


def test_duplicate_and_existing_legal_edge_sets_are_skipped():
    legal_hash = routing.edge_set_hash([[0, 1], [0, 2]])
    candidates = [
        _candidate(edge_set_hash=legal_hash, edge_list=[[0, 1], [0, 2]]),
        _candidate(candidate_id=1, edge_set_hash="dup", edge_list=[[0, 1], [0, 3]]),
        _candidate(candidate_id=2, edge_set_hash="dup", edge_list=[[0, 1], [0, 3]]),
    ]

    filtered = routing.filter_candidates(candidates, legal_edge_hashes={legal_hash}, failed_edge_hashes=set())

    assert [item["candidate_id"] for item in filtered] == [1]


def test_bucket_selection_uses_multiple_buckets():
    legal_counts = routing.edge_counts([])
    candidates = [
        _candidate(candidate_id=index, edge_set_hash=f"h{index}", edge_list=[[0, index % 15 + 1]], estimated_vertex_pressure=100 - index, total_manhattan_length=200 - index)
        for index in range(12)
    ]
    selected = routing.select_candidates_for_routing(candidates, legal_counts, sample_size=8, seed=0)
    bucket_names = {bucket for candidate in selected for bucket in candidate["selection_buckets"]}

    assert len(selected) == 8
    assert len(bucket_names) >= 3


def test_quick_mode_outputs_summary_with_fake_solver(monkeypatch, tmp_path):
    source_rows = routing.read_jsonl("outputs/legal_layer_pool/structural_coverage/planar_structural_candidates.jsonl")[:4]
    candidates_file = tmp_path / "planar.jsonl"
    legal_file = tmp_path / "legal.jsonl"
    _write_jsonl(candidates_file, source_rows)
    _write_jsonl(legal_file, [])

    def fake_solve(candidate, config):
        legal = int(candidate["candidate_id"]) % 2 == 0
        record = routing.routing_record_base(candidate, routing.candidate_priority_metrics(candidate, {}, {}))
        record.update(
            {
                "cpsat_status": "OPTIMAL" if legal else "INFEASIBLE",
                "verify_is_legal": legal,
                "failure_type": None if legal else "TYPE D: grid_vertex_bottleneck",
                "selected_route_count": 30 if legal else 0,
                "solve_time": 0.01,
                "strict_verifier_passed": legal,
            }
        )
        return record

    monkeypatch.setattr(routing, "solve_single_candidate", fake_solve)

    summary = routing.run_targeted_structural_routing(
        planar_candidates_file=candidates_file,
        legal_layer_files=[legal_file],
        output_dir=tmp_path / "out",
        sample_size=4,
        config_name="quick",
        seed=0,
    )

    assert summary["input_planar_candidate_count"] == 4
    assert summary["tested_layer_count"] == 4
    assert summary["legal_layer_count"] == 2
    assert summary["new_legal_layer_count"] == 2
    assert summary["unique_legal_edge_count_after"] >= summary["unique_legal_edge_count_before"]
    assert (tmp_path / "out" / "summary.json").exists()
    assert (tmp_path / "out" / "routing_trials.jsonl").exists()
