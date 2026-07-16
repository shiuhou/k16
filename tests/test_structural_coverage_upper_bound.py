from __future__ import annotations

import json

from experiments import analyze_structural_coverage_upper_bound as structural
from experiments import generate_template_legal_layers as template


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_extracts_partition_and_successful_quotient_profile():
    records = structural.load_successful_legal_records(
        known_good_file="outputs/legal_layer_pool/calibration/known_good_layers.jsonl",
        extra_legal_files=[],
    )
    partitions = structural.extract_group_partitions(records)
    profiles = structural.extract_sorted_quotient_profiles(records)

    assert partitions
    assert [0, 0, 1, 1, 2, 2] in profiles


def test_structural_candidate_keeps_degree_and_inter_degree_invariants():
    records = structural.load_successful_legal_records(
        known_good_file="outputs/legal_layer_pool/calibration/known_good_layers.jsonl",
        extra_legal_files=[],
    )
    partitions = structural.extract_group_partitions(records[:1])
    candidates = structural.generate_structural_candidates(
        partitions,
        sorted_profiles=[[0, 0, 1, 1, 2, 2]],
        max_candidates=8,
        max_matchings_per_assignment=50,
        seed=0,
    )

    assert candidates
    for candidate in candidates:
        checks = template._fast_structural_check(candidate)
        assert checks["valid"] is True
        assert checks["quotient_pair_count_profile"] == [0, 0, 1, 1, 2, 2]
        assert checks["degree_sequence"] == [4] * 12 + [3] * 4
        assert all(count <= 1 for count in checks["inter_degree_by_node"].values())
        assert len(candidate["edge_list"]) == 30
        assert len(candidate["inter_edges"]) == 6


def test_analysis_outputs_summary_without_running_cpsat(monkeypatch, tmp_path):
    layers = template.read_known_good_layers("outputs/legal_layer_pool/calibration/known_good_layers.jsonl")
    known_good = tmp_path / "known_good.jsonl"
    _write_jsonl(known_good, layers[:1])

    def forbidden_solver_call(*_args, **_kwargs):
        raise AssertionError("structural coverage audit must not run CP-SAT")

    monkeypatch.setattr(template, "_evaluate_candidate", forbidden_solver_call)

    summary = structural.run_structural_coverage_analysis(
        known_good_file=known_good,
        extra_legal_files=[],
        output_dir=tmp_path / "out",
        max_candidates=12,
        max_matchings_per_assignment=40,
        seed=0,
    )

    assert summary["structural_candidate_count"] >= summary["unique_structural_candidate_count"] > 0
    assert summary["current_legal_edge_count"] > 0
    assert "potential_new_edges_if_all_structural_worked" in summary
    assert (tmp_path / "out" / "summary.json").exists()
    assert (tmp_path / "out" / "structural_candidates.jsonl").exists()
    assert (tmp_path / "out" / "planar_structural_candidates.jsonl").exists()
