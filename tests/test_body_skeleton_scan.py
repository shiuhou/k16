from __future__ import annotations

import json
from pathlib import Path


def test_can_read_planar_structural_candidates():
    from experiments import scan_body_skeleton_feasibility as scan

    candidates = scan.read_jsonl("outputs/legal_layer_pool/structural_coverage/planar_structural_candidates.jsonl")

    assert candidates
    assert "edge_list" in candidates[0]


def test_macro_feasible_near_feasible_infeasible_classification():
    from experiments import scan_body_skeleton_feasibility as scan

    assert scan.classify_macro_result({"macro_status": "OPTIMAL", "macro_max_assignable_edge_count": 30}) == "macro_feasible"
    assert scan.classify_macro_result({"macro_status": "INFEASIBLE", "macro_max_assignable_edge_count": 28}) == "macro_near_feasible"
    assert scan.classify_macro_result({"macro_status": "INFEASIBLE", "macro_max_assignable_edge_count": 20}) == "macro_infeasible"


def test_relaxed_macro_variants_produce_distinct_statuses(monkeypatch):
    from experiments import scan_body_skeleton_feasibility as scan

    candidate = {"candidate_id": 1, "edge_list": [[0, 1], [2, 3]], "edge_set_hash": "h"}

    def fake_run_macro(
        candidate_record,
        *,
        max_skeletons_per_edge,
        actual_derived_templates=(),
        relax_funnel=False,
        relax_body_vertices=False,
        allow_outer_skeletons=False,
    ):
        status = "OPTIMAL" if relax_body_vertices else "INFEASIBLE"
        return {
            "macro_status": status,
            "macro_max_assignable_edge_count": 30 if status == "OPTIMAL" else 1,
            "unassigned_edges": [] if status == "OPTIMAL" else [[2, 3]],
        }

    monkeypatch.setattr(scan, "run_macro_scan_for_candidate", fake_run_macro)
    variants = scan.run_macro_relaxation_variants(candidate, max_skeletons_per_edge=20)

    assert variants["strict_macro"]["macro_status"] == "INFEASIBLE"
    assert variants["relax_body_vertex_capacity"]["macro_status"] == "OPTIMAL"


def test_detailed_routing_is_skipped_when_no_macro_feasible_candidates(tmp_path):
    from experiments import scan_body_skeleton_feasibility as scan

    trials = [
        {"candidate_id": 1, "edge_set_hash": "h1", "edge_list": [[0, 1]], "macro_status": "INFEASIBLE", "macro_max_assignable_edge_count": 20}
    ]
    summary = scan.maybe_route_macro_candidates(
        trials,
        output_dir=tmp_path,
        route_feasible=False,
    )

    assert summary["routed_candidate_count"] == 0
    assert summary["recommended_next_action"]
    assert (tmp_path / "routed_macro_candidates_summary.json").exists()


def test_summary_includes_macro_max_assignable_histogram(tmp_path):
    from experiments import scan_body_skeleton_feasibility as scan

    trials = [
        {"candidate_id": 1, "edge_set_hash": "h1", "edge_list": [[0, 1]], "macro_status": "INFEASIBLE", "macro_max_assignable_edge_count": 20},
        {"candidate_id": 2, "edge_set_hash": "h2", "edge_list": [[0, 2]], "macro_status": "OPTIMAL", "macro_max_assignable_edge_count": 30},
    ]
    summary = scan.build_scan_summary(
        input_candidate_count=2,
        trials=trials,
        current_legal_edges={"(0,1)"},
        relaxation_records=[],
    )

    assert summary["macro_max_assignable_histogram"] == {"20": 1, "30": 1}
    assert summary["macro_feasible_count"] == 1


def test_quick_run_completes_with_small_candidate_file(tmp_path):
    from experiments import scan_body_skeleton_feasibility as scan

    candidate_file = tmp_path / "candidates.jsonl"
    source = scan.read_jsonl("outputs/legal_layer_pool/structural_coverage/planar_structural_candidates.jsonl")[:2]
    candidate_file.write_text("".join(json.dumps(row) + "\n" for row in source), encoding="utf-8")

    summary = scan.run_scan(
        planar_candidates_file=candidate_file,
        output_dir=tmp_path / "out",
        quick=True,
        max_candidates=2,
        route_feasible=False,
        max_skeletons_per_edge=8,
    )

    assert summary["scanned_candidate_count"] == 2
    assert "macro_max_assignable_histogram" in summary
    assert (tmp_path / "out" / "summary.json").exists()
