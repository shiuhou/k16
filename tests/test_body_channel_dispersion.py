from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments import route_planar_structural_candidates as structural
from k16_router.body_channel_compatibility import analyze_body_channel_pressure, extract_body_channel_signature
from k16_router.problem import GRID_COORDS
from k16_router.route_generation import CandidateRouteConfig, generate_route_options_for_edge
from k16_router.terminal import build_terminal_boxes


def test_extracts_body_channel_signature_from_route_candidate():
    config = CandidateRouteConfig(
        enable_body_channel_dispersion=True,
        preserve_body_channel_families_in_pruning=True,
        max_routes_per_edge=80,
    )
    edge = (0, 2)
    terminal_boxes = build_terminal_boxes(GRID_COORDS, [edge], config)
    options = generate_route_options_for_edge(edge, GRID_COORDS, terminal_boxes, config)
    channel_option = next(option for option in options if option.route_family.startswith("BODY_CHANNEL_"))

    signature = extract_body_channel_signature(channel_option)

    assert signature["body_channel_id"]
    assert signature["body_channel_family"].startswith("BODY_CHANNEL_")
    assert signature["body_vertices"]


def test_body_channel_route_family_generates_legal_candidate():
    config = CandidateRouteConfig(
        enable_body_channel_dispersion=True,
        preserve_body_channel_families_in_pruning=True,
        max_routes_per_edge=80,
    )
    edge = (0, 2)
    terminal_boxes = build_terminal_boxes(GRID_COORDS, [edge], config)
    options = generate_route_options_for_edge(edge, GRID_COORDS, terminal_boxes, config)
    channel_options = [option for option in options if option.route_family.startswith("BODY_CHANNEL_")]

    assert channel_options
    assert all(option.legality_report["valid"] for option in channel_options)


def test_body_channel_pressure_reports_hotspots_and_diversity():
    config = CandidateRouteConfig(
        enable_body_channel_dispersion=True,
        preserve_body_channel_families_in_pruning=True,
        max_routes_per_edge=80,
    )
    edge = (0, 2)
    terminal_boxes = build_terminal_boxes(GRID_COORDS, [edge], config)
    route_options = {edge: generate_route_options_for_edge(edge, GRID_COORDS, terminal_boxes, config)}

    report = analyze_body_channel_pressure([edge], route_options)

    assert report["body_channel_diversity_by_edge"]["(0,2)"]["body_channel_count"] > 0
    assert "top_body_vertex_hotspots" in report


def test_pruning_preserves_different_body_channel_ids():
    config = CandidateRouteConfig(
        enable_body_channel_dispersion=True,
        preserve_body_channel_families_in_pruning=True,
        max_routes_per_edge=12,
        min_body_channel_patterns_per_edge=3,
    )
    edge = (0, 2)
    terminal_boxes = build_terminal_boxes(GRID_COORDS, [edge], config)
    options = generate_route_options_for_edge(edge, GRID_COORDS, terminal_boxes, config)
    channel_ids = {option.body_channel_id for option in options if option.body_channel_id}

    assert len(channel_ids) >= 2


def test_structural_runner_supports_body_channel_flag_with_fake_solver(monkeypatch, tmp_path):
    source_rows = structural.read_jsonl("outputs/legal_layer_pool/structural_coverage/planar_structural_candidates.jsonl")[:1]
    candidates_file = tmp_path / "planar.jsonl"
    legal_file = tmp_path / "legal.jsonl"
    candidates_file.write_text("".join(json.dumps(row) + "\n" for row in source_rows), encoding="utf-8")
    legal_file.write_text("", encoding="utf-8")

    def fake_solve(candidate, config):
        record = structural.routing_record_base(candidate, structural.candidate_priority_metrics(candidate, {}, {}))
        record.update(
            {
                "cpsat_status": "INFEASIBLE",
                "verify_is_legal": False,
                "failure_type": "TYPE D: grid_vertex_bottleneck",
                "selected_route_count": 0,
                "solve_time": 0.01,
                "strict_verifier_passed": False,
                "body_channel_family_counts": {"BODY_CHANNEL_HORIZONTAL_LANE_UP_1": 2},
                "body_channel_retention_ratio": 0.5,
                "candidate_diversity_report": {"edges": []},
            }
        )
        return record

    monkeypatch.setattr(structural, "solve_single_candidate", fake_solve)
    args = argparse.Namespace(
        quick=True,
        config=None,
        sample_size=1,
        seed=0,
        output_dir=tmp_path / "out",
        resume=False,
        time_limit_per_layer=None,
        max_routes_per_edge=None,
        grid_margin=None,
        pin_access_upgrade=True,
        terminal_stub_pattern_upgrade=True,
        body_entry_dispersion=True,
        body_channel_dispersion=True,
        planar_candidates_file=candidates_file,
        legal_layer_files=[legal_file],
    )

    summary = structural.main(args)

    assert summary["body_channel_dispersion_enabled"] is True
    assert summary["body_channel_family_counts"]["BODY_CHANNEL_HORIZONTAL_LANE_UP_1"] == 2
    assert (tmp_path / "out" / "summary.json").exists()
