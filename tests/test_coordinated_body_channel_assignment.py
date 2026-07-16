from __future__ import annotations

import argparse
import json
from pathlib import Path

from k16_router import body_channel_assignment as bca
from k16_router import route_generation as rg
from k16_router.problem import GRID_COORDS


def test_body_lane_palette_can_be_created():
    palette = bca.build_body_channel_lane_palette(GRID_COORDS)

    assert palette
    assert any(lane.lane_type == "H_INNER" for lane in palette)
    assert any(lane.lane_type == "V_INNER" for lane in palette)
    assert all(lane.lane_id for lane in palette)


def test_edge_demand_classes_are_computed_correctly():
    features = bca.classify_layer_edge_demands([(0, 2), (0, 8), (0, 5), (0, 15)], GRID_COORDS)

    assert features[(0, 2)]["demand_class"] == "LENGTH20_ROW"
    assert features[(0, 8)]["demand_class"] == "LENGTH20_COL"
    assert features[(0, 5)]["demand_class"] == "SHORT_LOCAL"
    assert features[(0, 15)]["demand_class"] == "LENGTH30_DIAGONAL"


def test_lane_assignment_assigns_all_edges_and_avoids_synthetic_hotspot():
    edges = [(0, 2), (4, 6), (8, 10), (12, 14)] + [(0, 5), (1, 6), (2, 7), (8, 13), (9, 14), (10, 15)]
    palette = bca.build_body_channel_lane_palette(GRID_COORDS)
    features = bca.classify_layer_edge_demands(edges, GRID_COORDS)
    hotspot = next(lane for lane in palette if lane.axis == "horizontal")

    assignment = bca.assign_body_channels_for_layer(
        edges,
        palette,
        features,
        hotspots={"forbidden_hotspot_vertices": list(hotspot.protected_vertices)},
    )

    assert set(assignment["edge_to_lane_assignment"]) == {bca.edge_key(edge) for edge in edges}
    assert all(item["lane_id"] != hotspot.lane_id for item in assignment["edge_to_lane_assignment"].values())
    assert assignment["estimated_lane_conflict_score"] >= 0


def test_route_candidates_preserve_lane_assignment_metadata():
    config = rg.CandidateRouteConfig(
        enable_body_channel_dispersion=True,
        enable_coordinated_body_channel_assignment=True,
        max_routes_per_edge=30,
    )
    diagnostics = {}
    options = rg.generate_route_options_for_layer([(0, 2), (4, 6), (8, 10), (12, 14)], GRID_COORDS, config=config, candidate_diagnostics=diagnostics)

    coordinated = [
        option
        for edge_options in options.values()
        for option in edge_options
        if option.lane_assignment_id and option.body_channel_lane_id
    ]

    assert coordinated
    assert diagnostics["coordinated_body_channel"]["lane_assignment_id"]


def test_structural_runner_supports_coordinated_body_channel_flag_with_fake_solver(monkeypatch, tmp_path):
    from experiments import route_planar_structural_candidates as structural

    candidates_file = tmp_path / "planar.jsonl"
    legal_file = tmp_path / "legal.jsonl"
    source_rows = structural.read_jsonl("outputs/legal_layer_pool/structural_coverage/planar_structural_candidates.jsonl")[:1]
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
                "candidate_diversity_report": {
                    "coordinated_body_channel": {
                        "lane_assignment_id": "assignment_fake",
                        "estimated_lane_conflict_score": 1,
                        "estimated_funnel_conflict_score": 2,
                        "lane_usage_histogram": {"lane_a": 3},
                        "overloaded_lanes": [],
                    }
                },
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
        conflict_aware_pruning=False,
        coordinated_body_channel=True,
        planar_candidates_file=candidates_file,
        legal_layer_files=[legal_file],
    )

    summary = structural.main(args)

    assert summary["coordinated_body_channel_enabled"] is True
    assert summary["lane_assignment_count"] == 1


def test_diagnostics_summary_writes_required_fields(tmp_path):
    from experiments import diagnose_coordinated_body_channel as diag

    for name in ["baseline", "conflict", "coordinated"]:
        directory = tmp_path / name
        directory.mkdir()
        (directory / "routing_trials.jsonl").write_text(
            json.dumps(
                {
                    "candidate_id": 1,
                    "edge_set_hash": "h1",
                    "cpsat_status": "INFEASIBLE",
                    "verify_is_legal": False,
                    "failure_type": "TYPE D: grid_vertex_bottleneck",
                    "candidate_diversity_report": {
                        "average_final_pairwise_conflict": 10 if name != "coordinated" else 5,
                        "average_final_funnel_pressure": 8 if name != "coordinated" else 4,
                        "coordinated_body_channel": {"estimated_lane_conflict_score": 1},
                    },
                    "failure_report": {"resource_relaxation_status": {"grid_vertices_only": "INFEASIBLE", "body_grid_edges_only": "OPTIMAL"}},
                }
            )
            + "\n",
            encoding="utf-8",
        )
        (directory / "summary.json").write_text(json.dumps({"legal_layer_count_after": 0, "unique_legal_edge_count_after": 40}), encoding="utf-8")

    summary = diag.run_diagnostics(
        baseline_dir=tmp_path / "baseline",
        conflict_dir=tmp_path / "conflict",
        coordinated_dir=tmp_path / "coordinated",
        output_dir=tmp_path / "diag",
        quick=True,
    )

    assert summary["compared_candidate_count"] == 1
    assert summary["average_pairwise_conflict_after"] == 5
    assert "recommended_next_action" in summary
