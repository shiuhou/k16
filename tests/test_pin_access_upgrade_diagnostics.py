from __future__ import annotations

import json
from pathlib import Path

from experiments import diagnose_pin_access_upgrade_effect as diag


def _write_jsonl(path: Path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _candidate_report(raw_pin: int, final_pin: int, final_count: int = 20):
    return {
        "edges": [
            {
                "edge": [0, 1],
                "raw_candidate_count": 100,
                "final_candidate_count": final_count,
                "raw_start_port_count": 2,
                "raw_end_port_count": 2,
                "raw_port_pair_count": 4,
                "final_start_port_count": 2,
                "final_end_port_count": 2,
                "final_port_pair_count": 4,
                "raw_route_family_counts": {
                    "L_HORIZONTAL_FIRST": 20,
                    "PIN_ESCAPE_LANE_N1": raw_pin,
                },
                "final_route_family_counts": {
                    "L_HORIZONTAL_FIRST": final_count - final_pin,
                    "PIN_ESCAPE_LANE_N1": final_pin,
                },
            }
        ]
    }


def _trial(candidate_id: int, *, pin_raw: int = 0, pin_final: int = 0, max_subset: int = 20, **overrides):
    row = {
        "candidate_id": candidate_id,
        "edge_set_hash": f"h{candidate_id}",
        "edge_list": [[0, 1], [0, 4], [1, 4]],
        "failure_type": "TYPE D: grid_vertex_bottleneck",
        "cpsat_status": "INFEASIBLE",
        "verify_is_legal": False,
        "max_routable_subset_count": max_subset,
        "candidate_diversity_report": _candidate_report(pin_raw, pin_final),
        "newly_covered_edges": ["(0,2)"],
        "feature_summary": {
            "edge_length_histogram": {"10": 2, "20": 1},
            "long_same_row_edge_count": 0,
            "long_same_col_edge_count": 0,
        },
    }
    row.update(overrides)
    return row


def test_reads_before_after_trials(tmp_path):
    before_path = tmp_path / "before.jsonl"
    after_path = tmp_path / "after.jsonl"
    _write_jsonl(before_path, [_trial(1)])
    _write_jsonl(after_path, [_trial(1, pin_raw=10, pin_final=3)])

    before, after = diag.load_compared_trials(before_path, after_path)

    assert list(before) == ["h1"]
    assert list(after) == ["h1"]


def test_pin_family_retention_counts_raw_final_and_pruned():
    stats = diag.pin_family_retention(_candidate_report(raw_pin=12, final_pin=3))

    assert stats["raw_pin_family_count"] == 12
    assert stats["final_pin_family_count"] == 3
    assert stats["pin_family_pruned_count"] == 9
    assert stats["pin_family_retention_ratio"] == 0.25
    assert stats["edges_without_final_pin_family"] == []


def test_candidate_diff_tracks_max_subset_and_candidate_count_change():
    before = _trial(1, pin_raw=0, pin_final=0, max_subset=21)
    after = _trial(1, pin_raw=12, pin_final=4, max_subset=25)

    diff = diag.diff_candidate(before, after)

    assert diff["max_routable_subset_count_change"] == 4
    assert diff["route_candidate_count_before"]["median"] == 20
    assert diff["pin_family_retention"]["final_pin_family_count"] == 4
    assert diff["per_edge_candidate_count_change"]["(0,1)"] == 0


def test_classifies_terminal_and_body_bottleneck_subtypes():
    assert diag.classify_failure_subtype(
        {"terminal_stub_edges_only": "INFEASIBLE", "grid_vertices_only": "OPTIMAL"},
        {"strict_vertex_capacity": "INFEASIBLE"},
        {"final_pin_family_count": 5, "raw_pin_family_count": 10, "pin_family_retention_ratio": 0.5},
        {"TERMINAL_STUB_VERTEX": 2},
        {},
    ) == "D2: terminal_stub_still_bottleneck"

    assert diag.classify_failure_subtype(
        {"terminal_stub_edges_only": "OPTIMAL", "grid_vertices_only": "INFEASIBLE"},
        {"strict_vertex_capacity": "INFEASIBLE"},
        {"final_pin_family_count": 5, "raw_pin_family_count": 10, "pin_family_retention_ratio": 0.5},
        {"BODY_CHANNEL_HOTSPOT": 3},
        {},
    ) == "D4: body_grid_vertex_bottleneck"


def test_quick_outputs_summary_with_fake_relaxation(monkeypatch, tmp_path):
    before_path = tmp_path / "before.jsonl"
    before_failed = tmp_path / "before_failed.jsonl"
    after_path = tmp_path / "after.jsonl"
    after_failed = tmp_path / "after_failed.jsonl"
    planar = tmp_path / "planar.jsonl"
    _write_jsonl(before_path, [_trial(1, max_subset=22), _trial(2, max_subset=20)])
    _write_jsonl(before_failed, [_trial(1, max_subset=22), _trial(2, max_subset=20)])
    _write_jsonl(after_path, [_trial(1, pin_raw=10, pin_final=5, max_subset=24), _trial(2, pin_raw=10, pin_final=0, max_subset=20)])
    _write_jsonl(after_failed, [_trial(1, pin_raw=10, pin_final=5, max_subset=24), _trial(2, pin_raw=10, pin_final=0, max_subset=20)])
    _write_jsonl(planar, [])

    def fake_diagnose(candidate, *_args, **_kwargs):
        subtype = "D2: terminal_stub_still_bottleneck" if candidate["candidate_id"] == 1 else "D4: body_grid_vertex_bottleneck"
        return {
            "candidate_id": candidate["candidate_id"],
            "edge_set_hash": candidate["edge_set_hash"],
            "failure_subtype": subtype,
            "resource_relaxation_status": {"full_model": "INFEASIBLE"},
            "vertex_relaxation_status": {"strict_vertex_capacity": "INFEASIBLE"},
            "bottleneck_vertex_type_counts": {"TERMINAL_STUB_VERTEX": 1} if candidate["candidate_id"] == 1 else {"BODY_CHANNEL_HOTSPOT": 1},
        }

    monkeypatch.setattr(diag, "diagnose_after_candidate", fake_diagnose)

    summary = diag.run_pin_access_upgrade_diagnosis(
        before_trials_file=before_path,
        before_failed_layers_file=before_failed,
        after_trials_file=after_path,
        after_failed_layers_file=after_failed,
        planar_candidates_file=planar,
        output_dir=tmp_path / "out",
        quick=True,
        max_diagnosed_candidates=2,
    )

    assert summary["compared_candidate_count"] == 2
    assert summary["pin_family_retention_ratio"] == 0.25
    assert summary["average_max_subset_after"] > summary["average_max_subset_before"]
    assert summary["terminal_stub_bottleneck_count"] == 1
    assert summary["body_vertex_bottleneck_count"] == 1
    assert (tmp_path / "out" / "summary.json").exists()
    assert (tmp_path / "out" / "candidate_diff.jsonl").exists()
