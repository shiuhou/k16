from __future__ import annotations

import json
from pathlib import Path

from experiments import diagnose_body_channel_dispersion as diag
from experiments import route_planar_structural_candidates as routing


def _write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _record(candidate_id: int, *, status: str = "INFEASIBLE", timeout: bool = False):
    return {
        "candidate_id": candidate_id,
        "edge_set_hash": f"h{candidate_id}",
        "edge_list": [[0, 1], [0, 4], [1, 4]],
        "cpsat_status": "ROUTING_TIMEOUT" if timeout else status,
        "verify_is_legal": False,
        "routing_timeout": timeout,
        "failure_type": "DIAGNOSTIC_TIMEOUT: body_channel_candidate_timeout" if timeout else "TYPE D: grid_vertex_bottleneck",
        "max_routable_subset_count": 0,
        "body_channel_retention_ratio": 0.1,
        "body_channel_family_counts": {"BODY_CHANNEL_HORIZONTAL_LANE_UP_1": 2},
        "failure_report": {
            "resource_relaxation_status": {
                "grid_vertices_only": "TIMEOUT" if timeout else "INFEASIBLE",
                "body_grid_edges_only": "OPTIMAL",
            }
        },
        "body_channel_pressure_report": {
            "top_body_vertex_hotspots": [
                {"body_vertex": [4, 1], "usage_count": 10},
            ],
            "body_channel_conflict_pairs": [
                {"edge_a": [0, 1], "edge_b": [0, 4], "shared_count": 3, "shared_body_vertices": [[4, 1]]}
            ],
        },
        "body_entry_compatibility_report": {
            "top_body_entry_conflicts": [
                {"body_entry_vertex": [2, 0], "conflict_type": "TERMINAL_TO_BODY_FUNNEL_HOTSPOT"}
            ]
        },
    }


def test_fair_summary_counts_timeout_candidates_without_marking_infeasible():
    records = [_record(1), _record(2, timeout=True)]
    summary = routing.build_summary(
        output_dir=Path("out"),
        input_planar_candidate_count=2,
        selected_candidate_count=2,
        current_legal_records=[],
        new_legal_records=[],
        failed_records=[records[0]],
        trial_records=records,
        exact_cover_attempt_count=0,
        found_full_solution=False,
        config=routing.build_routing_config("quick", body_channel_dispersion=True),
        body_channel_dispersion_enabled=True,
    )

    assert summary["completed_candidate_count"] == 1
    assert summary["timeout_candidate_count"] == 1
    assert summary["failure_type_histogram"] == {"TYPE D: grid_vertex_bottleneck": 1}


def test_fair_diagnostics_compare_same_candidate_ids(tmp_path):
    terminal_dir = tmp_path / "terminal"
    body_entry_dir = tmp_path / "body_entry"
    body_channel_dir = tmp_path / "body_channel"
    output_dir = tmp_path / "diag"
    before_rows = [_record(i) for i in range(5)]
    after_rows = [_record(i) for i in range(5)]
    _write_jsonl(terminal_dir / "routing_trials.jsonl", before_rows)
    _write_jsonl(body_entry_dir / "routing_trials.jsonl", before_rows)
    _write_jsonl(body_channel_dir / "routing_trials.jsonl", after_rows)
    (terminal_dir / "summary.json").write_text(json.dumps({"legal_layer_count_after": 0, "unique_legal_edge_count_after": 40}), encoding="utf-8")
    (body_entry_dir / "summary.json").write_text(json.dumps({"legal_layer_count_after": 0, "unique_legal_edge_count_after": 40, "terminal_to_body_funnel_hotspot_count_after": 10}), encoding="utf-8")
    (body_channel_dir / "summary.json").write_text(json.dumps({"legal_layer_count_after": 0, "unique_legal_edge_count_after": 40, "terminal_to_body_funnel_hotspot_count_after": 4}), encoding="utf-8")

    summary = diag.run_body_channel_diagnostics(
        terminal_dir=terminal_dir,
        body_entry_dir=body_entry_dir,
        body_channel_dir=body_channel_dir,
        output_dir=output_dir,
        quick=True,
    )

    diff_rows = [json.loads(line) for line in (output_dir / "candidate_diff.jsonl").read_text().splitlines()]
    assert summary["compared_candidate_count"] == 5
    assert {row["candidate_id"] for row in diff_rows} == set(range(5))


def test_residual_hotspot_classification_produces_subtype():
    subtype = diag.classify_residual_hotspot(_record(1))

    assert subtype.startswith("RH")


def test_missing_before_comparison_still_outputs_same_after_candidate(tmp_path):
    body_channel_dir = tmp_path / "body_channel"
    output_dir = tmp_path / "diag"
    _write_jsonl(body_channel_dir / "routing_trials.jsonl", [_record(7)])
    (body_channel_dir / "summary.json").write_text(json.dumps({"legal_layer_count_after": 0, "unique_legal_edge_count_after": 40}), encoding="utf-8")

    summary = diag.run_body_channel_diagnostics(
        terminal_dir=tmp_path / "missing_terminal",
        body_entry_dir=tmp_path / "missing_body",
        body_channel_dir=body_channel_dir,
        output_dir=output_dir,
        quick=True,
    )

    row = json.loads((output_dir / "candidate_diff.jsonl").read_text().splitlines()[0])
    assert summary["compared_candidate_count"] == 1
    assert row["candidate_id"] == 7
    assert row["configs"]["terminal_pattern"]["cpsat_status"] == "MISSING_COMPARISON"
