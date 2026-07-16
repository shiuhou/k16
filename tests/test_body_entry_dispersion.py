from __future__ import annotations

import json
from pathlib import Path

from experiments import route_planar_structural_candidates as routing
from k16_router.body_entry_compatibility import (
    analyze_body_entry_compatibility,
    extract_body_entry_signature,
    generate_body_entry_patterns,
)
from k16_router.problem import GRID_COORDS
from k16_router.route_generation import CandidateRouteConfig, generate_route_options_for_layer
from k16_router.terminal import build_terminal_boxes


def _write_jsonl(path: Path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_extracts_body_entry_signature_from_route_candidate():
    edges = [(0, 3)]
    config = CandidateRouteConfig(
        enable_pin_access_upgrade=True,
        enable_terminal_stub_pattern_generation=True,
        enable_body_entry_dispersion=True,
        max_routes_per_edge=80,
    )
    boxes = build_terminal_boxes(GRID_COORDS, edges, config)
    options = generate_route_options_for_layer(edges, GRID_COORDS, boxes, config)
    option = next(option for option in options[(0, 3)] if option.body_entry_pattern_id)

    signature = extract_body_entry_signature(option, terminal_node=0)

    assert signature["terminal_node"] == 0
    assert signature["incident_edge"] == [0, 3]
    assert signature["body_entry_vertex"] is not None
    assert signature["body_entry_corridor_id"]
    assert signature["terminal_to_body_funnel_vertices"]


def test_body_entry_compatibility_detects_entry_merge_conflict():
    edges = [(0, 1), (0, 4)]
    config = CandidateRouteConfig(enable_pin_access_upgrade=True, max_routes_per_edge=30)
    boxes = build_terminal_boxes(GRID_COORDS, edges, config)
    options = generate_route_options_for_layer(edges, GRID_COORDS, boxes, config)
    first = options[(0, 1)][0]
    second = options[(0, 4)][0]
    shared_entry = extract_body_entry_signature(first, 0)["body_entry_vertex"]
    patched_second = type(second)(
        **{
            **second.__dict__,
            "start_body_entry_signature": {
                **extract_body_entry_signature(second, 0),
                "body_entry_vertex": shared_entry,
                "body_entry_corridor_id": "forced_shared",
            },
        }
    )

    report = analyze_body_entry_compatibility(edges, {(0, 1): [first], (0, 4): [patched_second]}, boxes)

    assert report["local_body_entry_feasible_by_node"][0] is False
    assert 0 in report["deficient_body_entry_nodes"]
    assert report["top_body_entry_conflicts"]


def test_degree4_terminal_generates_multiple_body_entry_split_patterns():
    patterns = generate_body_entry_patterns(0, [(0, 1), (0, 4), (0, 5), (0, 2)], GRID_COORDS)
    pattern_types = {pattern["pattern_type"] for pattern in patterns}

    assert "BODY_ENTRY_PATTERN_CLOCKWISE_SPLIT" in pattern_types
    assert "BODY_ENTRY_PATTERN_STAGGERED_DEPTH_SPLIT" in pattern_types
    assert len(patterns) >= 3


def test_pruning_preserves_different_body_entry_pattern_ids():
    edges = [(0, 1), (0, 4), (0, 5), (0, 2)]
    config = CandidateRouteConfig(
        enable_pin_access_upgrade=True,
        enable_terminal_stub_pattern_generation=True,
        enable_body_entry_dispersion=True,
        preserve_body_entry_patterns_in_pruning=True,
        max_routes_per_edge=20,
        force_port_pair_enumeration=True,
    )
    boxes = build_terminal_boxes(GRID_COORDS, edges, config)
    options = generate_route_options_for_layer(edges, GRID_COORDS, boxes, config)
    pattern_ids = {
        option.body_entry_pattern_id
        for edge_options in options.values()
        for option in edge_options
        if option.body_entry_pattern_id
    }

    assert len(pattern_ids) >= 2


def test_structural_routing_quick_body_entry_summary_with_fake_solver(monkeypatch, tmp_path):
    source_rows = routing.read_jsonl("outputs/legal_layer_pool/structural_coverage/planar_structural_candidates.jsonl")[:3]
    candidates_file = tmp_path / "planar.jsonl"
    legal_file = tmp_path / "legal.jsonl"
    _write_jsonl(candidates_file, source_rows)
    _write_jsonl(legal_file, [])

    def fake_solve(candidate, config):
        assert config.enable_body_entry_dispersion is True
        record = routing.routing_record_base(candidate, routing.candidate_priority_metrics(candidate, {}, {}))
        record.update(
            {
                "cpsat_status": "INFEASIBLE",
                "verify_is_legal": False,
                "failure_type": "TYPE D: grid_vertex_bottleneck",
                "selected_route_count": 0,
                "solve_time": 0.01,
                "strict_verifier_passed": False,
                "body_entry_compatibility_report": {
                    "local_body_entry_feasible_by_node": {0: True, 1: False},
                    "deficient_body_entry_nodes": [1],
                    "top_body_entry_conflicts": [{"body_entry_vertex": [3, 2], "usage_count": 2}],
                },
                "body_entry_family_counts": {"BODY_ENTRY_LANE_N1": 2},
                "body_entry_pattern_retention_ratio": 0.5,
                "top_body_entry_vertices": [{"body_entry_vertex": [3, 2], "usage_count": 2}],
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
        body_entry_dispersion=True,
    )

    assert summary["body_entry_dispersion_enabled"] is True
    assert summary["local_body_entry_feasible_candidate_count"] == 0
    assert summary["local_body_entry_infeasible_candidate_count"] == 3
    assert summary["body_entry_family_counts"]["BODY_ENTRY_LANE_N1"] == 6
    assert summary["terminal_to_body_funnel_hotspot_count_after"] == 3
    assert (tmp_path / "out" / "summary.json").exists()
