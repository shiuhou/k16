from __future__ import annotations

import json

from experiments import audit_legal_layer_provenance as audit


EDGE_LIST = [[0, 1], [0, 4], [0, 5], [1, 2], [1, 4], [1, 5], [2, 3], [2, 6], [2, 7], [3, 6], [3, 7], [4, 5], [4, 8], [5, 6], [6, 7], [7, 11], [8, 9], [8, 12], [8, 13], [9, 10], [9, 12], [9, 13], [10, 11], [10, 14], [10, 15], [11, 14], [11, 15], [12, 13], [13, 14], [14, 15]]
GROUPS = [[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]]
INTER_EDGES = [[1, 2], [4, 8], [5, 6], [7, 11], [9, 10], [13, 14]]


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _record(**overrides):
    row = {
        "edge_list": EDGE_LIST,
        "groups": GROUPS,
        "inter_edges": INTER_EDGES,
        "verify_is_legal": True,
        "cpsat_status": "OPTIMAL",
        "selected_route_count": 30,
        "radius": 0,
        "mutation_type": "radius_0_baseline",
        "candidate_source_type": "seed",
        "feature_summary": {
            "degree_sequence": [4] * 12 + [3] * 4,
            "edge_length_histogram": {"10": 22, "20": 8},
            "group_bounding_box_area": 400,
            "inter_edge_total_length": 60,
        },
    }
    row.update(overrides)
    return row


def test_duplicate_edge_set_and_seed_mutated_are_identified(tmp_path):
    known = tmp_path / "known.jsonl"
    c63 = tmp_path / "c63.jsonl"
    c64 = tmp_path / "c64.jsonl"
    sat_candidates = tmp_path / "sat_candidates.jsonl"
    sat_legal = tmp_path / "sat_legal.jsonl"
    mutated = _record(radius=1, mutation_type="radius_1_degree_preserving_inter_edge_swap", candidate_source_type="template_mutation")
    _write_jsonl(known, [_record()])
    _write_jsonl(c63, [mutated])
    _write_jsonl(c64, [])
    _write_jsonl(sat_candidates, [])
    _write_jsonl(sat_legal, [_record(candidate_source_type="seed_known_good")])

    summary = audit.run_audit(
        known_good_file=known,
        c63_legal_file=c63,
        c64_legal_file=c64,
        saturation_candidates_file=sat_candidates,
        saturation_legal_file=sat_legal,
        output_dir=tmp_path / "out",
    )

    assert summary["known_good_legal_count"] == 1
    assert summary["c63_mutated_legal_count"] == 1
    assert summary["duplicate_legal_layer_count"] >= 2


def test_invalid_legal_metadata_is_marked(tmp_path):
    known = tmp_path / "known.jsonl"
    c63 = tmp_path / "c63.jsonl"
    empty = tmp_path / "empty.jsonl"
    _write_jsonl(known, [_record()])
    _write_jsonl(c63, [_record(cpsat_status="INFEASIBLE", candidate_source_type="template_mutation", radius=1)])
    _write_jsonl(empty, [])

    summary = audit.run_audit(
        known_good_file=known,
        c63_legal_file=c63,
        c64_legal_file=empty,
        saturation_candidates_file=empty,
        saturation_legal_file=empty,
        output_dir=tmp_path / "out",
    )

    assert summary["invalid_legal_layer_count"] == 1
    assert (tmp_path / "out" / "legal_layer_provenance_summary.json").exists()
    assert (tmp_path / "out" / "legal_layer_provenance_details.jsonl").exists()


def test_summary_outputs_missing_from_saturation_reason(tmp_path):
    known = tmp_path / "known.jsonl"
    c63 = tmp_path / "c63.jsonl"
    empty = tmp_path / "empty.jsonl"
    mutated_edges = [edge for edge in EDGE_LIST if edge != [7, 11]] + [[7, 15]]
    mutated = _record(
        edge_list=mutated_edges,
        inter_edges=[[1, 2], [4, 8], [5, 6], [7, 15], [9, 10], [13, 14]],
        candidate_source_type="template_mutation",
        mutation_type="radius_1_degree_preserving_inter_edge_swap",
        radius=1,
    )
    _write_jsonl(known, [_record()])
    _write_jsonl(c63, [mutated])
    _write_jsonl(empty, [])

    summary = audit.run_audit(
        known_good_file=known,
        c63_legal_file=c63,
        c64_legal_file=empty,
        saturation_candidates_file=empty,
        saturation_legal_file=empty,
        output_dir=tmp_path / "out",
    )

    assert summary["c63_genuinely_new_legal_layer_count"] == 1
    assert summary["c63_new_layers_missing_from_saturation_count"] == 1
    assert summary["main_discrepancy_reason"]
