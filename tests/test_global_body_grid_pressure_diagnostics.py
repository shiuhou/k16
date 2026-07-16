from __future__ import annotations

import json
from pathlib import Path

from experiments import diagnose_global_body_grid_pressure as diag


def _write_jsonl(path: Path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _trial(candidate_id: int, **overrides):
    row = {
        "candidate_id": candidate_id,
        "edge_set_hash": f"h{candidate_id}",
        "edge_list": [[0, 1], [0, 4], [1, 4]],
        "failure_type": "TYPE D: grid_vertex_bottleneck",
        "selected_route_count": 0,
        "verify_is_legal": False,
        "failure_report": {
            "resource_relaxation_status": {
                "exactly_one_only": "OPTIMAL",
                "ports_only": "OPTIMAL",
                "terminal_stub_edges_only": "OPTIMAL",
                "terminal_adjacent_edges_only": "OPTIMAL",
                "body_grid_edges_only": "INFEASIBLE",
                "grid_vertices_only": "INFEASIBLE",
                "full_model": "INFEASIBLE",
            },
            "candidate_resource_pressure": {
                "top_grid_vertices": [
                    {"grid_vertex": [15, 15], "usage_count": 9},
                    {"grid_vertex": [1, 0], "usage_count": 7},
                ],
                "top_grid_edges": [
                    {"grid_edge": [[10, 10], [11, 10]], "usage_count": 8}
                ],
            },
        },
        "candidate_diversity_report": {
            "edges": [
                {
                    "edge": [0, 1],
                    "final_terminal_escape_signatures": [
                        {
                            "incident_edge": [0, 1],
                            "terminal_node": 0,
                            "body_entry_vertex": [3, 1],
                            "body_entry_direction": "E",
                            "port_id": "n0_E0",
                        },
                        {
                            "incident_edge": [0, 4],
                            "terminal_node": 0,
                            "body_entry_vertex": [3, 1],
                            "body_entry_direction": "E",
                            "port_id": "n0_E0",
                        },
                    ],
                }
            ]
        },
        "terminal_stub_compatibility_report": {
            "local_stub_feasible_by_node": {0: True, 1: True},
            "deficient_nodes": [],
        },
    }
    row.update(overrides)
    return row


def test_reads_terminal_pattern_failed_trials(tmp_path):
    trials = tmp_path / "trials.jsonl"
    failed = tmp_path / "failed.jsonl"
    _write_jsonl(trials, [_trial(1)])
    _write_jsonl(failed, [_trial(1)])

    records = diag.load_failed_terminal_pattern_candidates(trials, failed)

    assert len(records) == 1
    assert records[0]["edge_set_hash"] == "h1"


def test_classifies_body_vertices_and_entry_funnels():
    record = _trial(1)
    vertex_records = diag.classify_body_vertex_pressure(record)
    funnel = diag.body_entry_funnel_analysis(record)

    assert vertex_records[0]["conflict_type"] in {"BODY_CHANNEL_HOTSPOT", "TERMINAL_TO_BODY_FUNNEL_HOTSPOT"}
    assert funnel["top_body_entry_vertices"][0]["body_entry_vertex"] == [3, 1]
    assert funnel["terminal_to_body_funnel_hotspots"]


def test_diagnose_candidate_outputs_required_matrices():
    record = _trial(1)
    diagnosed = diag.diagnose_candidate(record, quick=True)

    assert diagnosed["resource_relaxation_status"]["body_grid_edges_only"] == "INFEASIBLE"
    assert diagnosed["vertex_relaxation_status"]["strict_vertex_capacity"] == "INFEASIBLE"
    assert diagnosed["diagnosis_type"] == "GB1: body_grid_vertex_pressure"
    assert diagnosed["max_subset_diagnostics"]["status"] == "SKIPPED_QUICK"


def test_quick_outputs_global_body_summary(tmp_path):
    trials = tmp_path / "trials.jsonl"
    failed = tmp_path / "failed.jsonl"
    terminal_summary = tmp_path / "terminal_summary.json"
    planar = tmp_path / "planar.jsonl"
    _write_jsonl(trials, [_trial(1), _trial(2)])
    _write_jsonl(failed, [_trial(1), _trial(2)])
    terminal_summary.write_text(json.dumps({"average_local_stub_feasible_node_ratio_after": 1.0}), encoding="utf-8")
    _write_jsonl(planar, [])

    summary = diag.run_global_body_grid_pressure_diagnostics(
        routing_trials_file=trials,
        failed_layers_file=failed,
        terminal_pattern_summary_file=terminal_summary,
        planar_candidates_file=planar,
        output_dir=tmp_path / "out",
        quick=True,
    )

    assert summary["diagnosed_candidate_count"] == 2
    assert summary["terminal_stub_edges_only_optimal_count"] == 2
    assert summary["body_grid_edges_only_infeasible_count"] == 2
    assert summary["grid_vertices_only_infeasible_count"] == 2
    assert summary["main_bottleneck_conclusion"] == "GB1: body_grid_vertex_pressure"
    assert (tmp_path / "out" / "summary.json").exists()
    assert (tmp_path / "out" / "body_entry_funnels.jsonl").exists()
