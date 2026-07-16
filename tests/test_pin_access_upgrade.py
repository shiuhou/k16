from __future__ import annotations

import json
from pathlib import Path

from experiments import route_planar_structural_candidates as routing
from k16_router.problem import GRID_COORDS
from k16_router.route_generation import CandidateRouteConfig, generate_route_options_for_layer
from k16_router.terminal import build_terminal_boxes


def _write_jsonl(path: Path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_length20_and_length30_edges_generate_pin_access_families():
    edges = [(0, 2), (0, 3)]
    config = CandidateRouteConfig(
        enable_pin_access_upgrade=True,
        max_routes_per_edge=80,
        force_port_pair_enumeration=True,
        preserve_pin_access_families_in_pruning=True,
    )
    boxes = build_terminal_boxes(GRID_COORDS, edges, config)
    options = generate_route_options_for_layer(edges, GRID_COORDS, boxes, config)

    families_by_edge = {
        edge: {option.route_family for option in edge_options}
        for edge, edge_options in options.items()
    }

    assert any(family.startswith("PIN_ESCAPE_LANE") for family in families_by_edge[(0, 2)])
    assert "LENGTH20_TERMINAL_ESCAPE" in families_by_edge[(0, 2)]
    assert "LONG_EDGE_PIN_FANOUT" in families_by_edge[(0, 3)]
    assert "LENGTH30_TERMINAL_ESCAPE" in families_by_edge[(0, 3)]


def test_pin_access_routes_pass_legality_and_expose_terminal_vertex_metadata():
    edges = [(0, 3)]
    config = CandidateRouteConfig(
        enable_pin_access_upgrade=True,
        max_routes_per_edge=80,
        force_port_pair_enumeration=True,
    )
    boxes = build_terminal_boxes(GRID_COORDS, edges, config)
    options = generate_route_options_for_layer(edges, GRID_COORDS, boxes, config)
    pin_options = [
        option
        for option in options[(0, 3)]
        if option.route_family.startswith("PIN_")
        or option.route_family.startswith("LENGTH30")
        or option.route_family == "LONG_EDGE_PIN_FANOUT"
    ]

    assert pin_options
    assert all(option.legality_report["valid"] for option in pin_options)
    assert all(option.terminal_stub_vertices for option in pin_options)
    assert all(isinstance(option.terminal_adjacent_vertices, set) for option in pin_options)
    assert all(option.start_pin_side and option.end_pin_side for option in pin_options)


def test_balanced_pruning_preserves_pin_access_families_under_small_budget():
    edges = [(0, 3)]
    config = CandidateRouteConfig(
        enable_pin_access_upgrade=True,
        max_routes_per_edge=12,
        force_port_pair_enumeration=True,
        preserve_pin_access_families_in_pruning=True,
    )
    boxes = build_terminal_boxes(GRID_COORDS, edges, config)
    options = generate_route_options_for_layer(edges, GRID_COORDS, boxes, config)
    families = {option.route_family for option in options[(0, 3)]}

    assert len(options[(0, 3)]) <= 12
    assert any(family.startswith("PIN_") or family.startswith("LENGTH30") for family in families)


def test_structural_routing_quick_pin_access_upgrade_summary_with_fake_solver(monkeypatch, tmp_path):
    source_rows = routing.read_jsonl("outputs/legal_layer_pool/structural_coverage/planar_structural_candidates.jsonl")[:3]
    candidates_file = tmp_path / "planar.jsonl"
    legal_file = tmp_path / "legal.jsonl"
    _write_jsonl(candidates_file, source_rows)
    _write_jsonl(legal_file, [])

    def fake_solve(candidate, config):
        assert config.enable_pin_access_upgrade is True
        record = routing.routing_record_base(candidate, routing.candidate_priority_metrics(candidate, {}, {}))
        record.update(
            {
                "cpsat_status": "INFEASIBLE",
                "verify_is_legal": False,
                "failure_type": "TYPE D: grid_vertex_bottleneck",
                "selected_route_count": 0,
                "solve_time": 0.01,
                "strict_verifier_passed": False,
                "pin_escape_family_counts": {"PIN_ESCAPE_LANE_N1": 3},
                "terminal_escape_depth_histogram": {"1": 3},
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
    )

    assert summary["pin_access_upgrade_enabled"] is True
    assert summary["pin_escape_family_counts"]["PIN_ESCAPE_LANE_N1"] == 9
    assert summary["terminal_escape_depth_histogram"]["1"] == 9
    assert summary["pin_access_upgrade_touched_candidate_count"] == 3
    assert summary["pin_access_upgrade_touched_candidate_ratio"] == 1.0
    assert summary["legal_layer_count_before_upgrade"] == 0
    assert summary["legal_layer_count_after_upgrade"] == 0
