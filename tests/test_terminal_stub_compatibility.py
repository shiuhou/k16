from __future__ import annotations

import json
from pathlib import Path

from experiments import route_planar_structural_candidates as routing
from k16_router.problem import GRID_COORDS
from k16_router.route_generation import CandidateRouteConfig, generate_route_options_for_layer
from k16_router.terminal import build_terminal_boxes
from k16_router.terminal_stub_compatibility import (
    analyze_terminal_stub_compatibility,
    extract_terminal_escape_signature,
    generate_terminal_escape_patterns,
)


def _write_jsonl(path: Path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_extracts_terminal_escape_signature_from_route_candidate():
    edges = [(0, 1)]
    config = CandidateRouteConfig(enable_pin_access_upgrade=True, max_routes_per_edge=40)
    boxes = build_terminal_boxes(GRID_COORDS, edges, config)
    options = generate_route_options_for_layer(edges, GRID_COORDS, boxes, config)
    option = options[(0, 1)][0]

    signature = extract_terminal_escape_signature(option, terminal_node=0)

    assert signature["terminal_node"] == 0
    assert signature["incident_edge"] == [0, 1]
    assert signature["port_id"].startswith("n0_")
    assert signature["terminal_stub_vertices"]
    assert "body_entry_vertex" in signature


def test_local_terminal_compatibility_detects_conflicting_stub_vertices():
    edges = [(0, 1), (0, 4)]
    config = CandidateRouteConfig(max_routes_per_edge=20)
    boxes = build_terminal_boxes(GRID_COORDS, edges, config)
    options = generate_route_options_for_layer(edges, GRID_COORDS, boxes, config)
    first = options[(0, 1)][0]
    second = options[(0, 4)][0]
    shared_stub = next(iter(first.terminal_stub_vertices))
    patched_options = {
        (0, 1): [first],
        (0, 4): [
            type(second)(
                **{
                    **second.__dict__,
                    "terminal_stub_vertices": set(second.terminal_stub_vertices) | {shared_stub},
                }
            )
        ],
    }

    report = analyze_terminal_stub_compatibility(edges, patched_options, boxes)

    assert report["local_stub_feasible_by_node"][0] is False
    assert report["max_matched_incident_edges_by_node"][0] == 1
    assert 0 in report["deficient_nodes"]


def test_degree4_terminal_generates_four_side_split_pattern():
    patterns = generate_terminal_escape_patterns(0, [(0, 1), (0, 4), (0, 5), (0, 2)], GRID_COORDS)

    assert any(pattern["pattern_type"] == "TERMINAL_PATTERN_DEGREE4_SPLIT_NESW" for pattern in patterns)
    assert any(len({assignment["port_side"] for assignment in pattern["assignments"].values()}) >= 4 for pattern in patterns)


def test_pattern_aware_pruning_preserves_different_terminal_pattern_ids():
    edges = [(0, 1), (0, 4), (0, 5), (0, 2)]
    config = CandidateRouteConfig(
        enable_pin_access_upgrade=True,
        enable_terminal_stub_pattern_generation=True,
        preserve_terminal_pattern_candidates_in_pruning=True,
        terminal_escape_pattern_count_per_node=8,
        max_routes_per_edge=16,
        force_port_pair_enumeration=True,
    )
    boxes = build_terminal_boxes(GRID_COORDS, edges, config)
    options = generate_route_options_for_layer(edges, GRID_COORDS, boxes, config)
    pattern_ids = {
        option.terminal_pattern_id
        for edge_options in options.values()
        for option in edge_options
        if option.terminal_pattern_id
    }

    assert len(pattern_ids) >= 2


def test_structural_routing_quick_terminal_pattern_summary_with_fake_solver(monkeypatch, tmp_path):
    source_rows = routing.read_jsonl("outputs/legal_layer_pool/structural_coverage/planar_structural_candidates.jsonl")[:3]
    candidates_file = tmp_path / "planar.jsonl"
    legal_file = tmp_path / "legal.jsonl"
    _write_jsonl(candidates_file, source_rows)
    _write_jsonl(legal_file, [])

    def fake_solve(candidate, config):
        assert config.enable_terminal_stub_pattern_generation is True
        record = routing.routing_record_base(candidate, routing.candidate_priority_metrics(candidate, {}, {}))
        record.update(
            {
                "cpsat_status": "INFEASIBLE",
                "verify_is_legal": False,
                "failure_type": "TYPE D: grid_vertex_bottleneck",
                "selected_route_count": 0,
                "solve_time": 0.01,
                "strict_verifier_passed": False,
                "terminal_stub_compatibility_report": {
                    "local_stub_feasible_by_node": {0: True, 1: False},
                    "deficient_nodes": [1],
                },
                "terminal_pattern_family_counts": {"TERMINAL_PATTERN_DEGREE4_SPLIT_NESW": 2},
                "terminal_pattern_retention_ratio": 0.5,
            }
        )
        return record

    monkeypatch.setattr(routing, "solve_single_candidate", fake_solve)
    summary = routing.run_targeted_structural_routing(
        planar_candidates_file=candidates_file,
        legal_layer_files=[legal_file],
        output_dir=tmp_path / "out",
        sample_size=3,
        config_name="quick",
        seed=0,
        pin_access_upgrade=True,
        terminal_stub_pattern_upgrade=True,
    )

    assert summary["terminal_stub_pattern_upgrade_enabled"] is True
    assert summary["local_stub_feasible_candidate_count"] == 0
    assert summary["local_stub_infeasible_candidate_count"] == 3
    assert summary["deficient_node_count"] == 3
    assert summary["terminal_pattern_family_counts"]["TERMINAL_PATTERN_DEGREE4_SPLIT_NESW"] == 6
    assert (tmp_path / "out" / "summary.json").exists()
