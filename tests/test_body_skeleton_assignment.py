from __future__ import annotations

import argparse
import json

from k16_router.problem import GRID_COORDS


def test_macro_body_skeleton_can_be_generated_for_edge():
    from k16_router import body_skeleton_assignment as bsa

    skeletons = bsa.generate_body_skeletons_for_edge((0, 10), GRID_COORDS)

    assert skeletons
    assert skeletons[0].skeleton_id
    assert skeletons[0].edge == (0, 10)
    assert skeletons[0].body_vertices


def test_skeleton_body_vertices_exclude_terminal_local_vertices():
    from k16_router import body_skeleton_assignment as bsa

    skeleton = bsa.generate_body_skeletons_for_edge((0, 10), GRID_COORDS)[0]

    assert GRID_COORDS[0] not in skeleton.body_vertices
    assert GRID_COORDS[10] not in skeleton.body_vertices
    assert skeleton.body_entry_vertex in skeleton.body_vertices
    assert skeleton.body_exit_vertex in skeleton.body_vertices


def test_skeleton_assignment_assigns_all_edges_in_simple_feasible_layer():
    from k16_router import body_skeleton_assignment as bsa

    edges = [(0, 2), (4, 6), (8, 10), (12, 14)]
    skeletons_by_edge = bsa.generate_body_skeletons_for_layer(edges, GRID_COORDS, max_skeletons_per_edge=8)
    result = bsa.assign_body_skeletons_for_layer(edges, skeletons_by_edge, bsa.BodySkeletonAssignmentConfig())

    assert result["macro_status"] in {"OPTIMAL", "FEASIBLE"}
    assert len(result["selected_skeletons"]) == len(edges)
    assert result["body_vertex_conflict_count"] == 0


def test_skeleton_assignment_detects_synthetic_shared_body_vertex_conflict():
    from k16_router import body_skeleton_assignment as bsa

    shared = (5, 5)
    skeletons_by_edge = {
        (0, 1): [
            bsa.MacroBodySkeleton(
                skeleton_id="s0",
                edge=(0, 1),
                skeleton_family="DIRECT_BODY_SKELETON",
                body_entry_vertex=shared,
                body_exit_vertex=(6, 5),
                body_vertices=frozenset({shared, (6, 5)}),
                body_grid_edges=frozenset({((5, 5), (6, 5))}),
                funnel_vertices=frozenset({shared}),
                body_entry_corridor_id="c0",
                body_channel_lane_id="lane0",
                outer_lane_used=False,
                estimated_length=2,
                estimated_bend_count=0,
                estimated_pressure_score=1,
                compatible_route_family_hints=("DIRECT_BODY_SKELETON",),
            )
        ],
        (2, 3): [
            bsa.MacroBodySkeleton(
                skeleton_id="s1",
                edge=(2, 3),
                skeleton_family="DIRECT_BODY_SKELETON",
                body_entry_vertex=shared,
                body_exit_vertex=(5, 6),
                body_vertices=frozenset({shared, (5, 6)}),
                body_grid_edges=frozenset({((5, 5), (5, 6))}),
                funnel_vertices=frozenset({shared}),
                body_entry_corridor_id="c1",
                body_channel_lane_id="lane1",
                outer_lane_used=False,
                estimated_length=2,
                estimated_bend_count=0,
                estimated_pressure_score=1,
                compatible_route_family_hints=("DIRECT_BODY_SKELETON",),
            )
        ],
    }

    result = bsa.assign_body_skeletons_for_layer([(0, 1), (2, 3)], skeletons_by_edge, bsa.BodySkeletonAssignmentConfig())

    assert result["macro_status"] == "INFEASIBLE"
    assert result["macro_max_assignable_edge_count"] == 1
    assert result["unassigned_edges"]
    assert result["top_blocking_body_vertices"][0]["body_vertex"] == [5, 5]


def test_route_candidates_preserve_selected_skeleton_metadata():
    from k16_router import route_generation as rg

    config = rg.CandidateRouteConfig(
        enable_body_skeleton_assignment=True,
        preserve_body_skeleton_candidates_in_pruning=True,
        max_routes_per_edge=40,
    )
    diagnostics = {}
    options = rg.generate_route_options_for_layer([(0, 2), (4, 6), (8, 10), (12, 14)], GRID_COORDS, config=config, candidate_diagnostics=diagnostics)
    skeleton_options = [
        option
        for edge_options in options.values()
        for option in edge_options
        if getattr(option, "body_skeleton_id", "")
    ]

    assert skeleton_options
    assert diagnostics["body_skeleton_assignment"]["macro_status"] in {"OPTIMAL", "FEASIBLE", "INFEASIBLE"}


def test_structural_runner_supports_body_skeleton_assignment_flag_with_fake_solver(monkeypatch, tmp_path):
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
                    "body_skeleton_assignment": {
                        "macro_status": "OPTIMAL",
                        "macro_objective_score": 3,
                        "macro_max_assignable_edge_count": 30,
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
        body_skeleton_assignment=True,
        planar_candidates_file=candidates_file,
        legal_layer_files=[legal_file],
    )

    summary = structural.main(args)

    assert summary["body_skeleton_assignment_enabled"] is True
    assert summary["macro_feasible_count"] == 1


def test_body_skeleton_diagnostics_summary_writes_required_fields(tmp_path):
    from experiments import diagnose_body_skeleton_assignment as diag

    for name in ["baseline", "coordinated", "skeleton"]:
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
                        "average_final_pairwise_conflict": 12 if name != "skeleton" else 7,
                        "average_final_funnel_pressure": 8 if name != "skeleton" else 5,
                        "body_skeleton_assignment": {
                            "macro_status": "OPTIMAL",
                            "macro_objective_score": 2,
                            "macro_max_assignable_edge_count": 30,
                        },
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
        coordinated_dir=tmp_path / "coordinated",
        skeleton_dir=tmp_path / "skeleton",
        output_dir=tmp_path / "diag",
        quick=True,
    )

    assert summary["compared_candidate_count"] == 1
    assert summary["macro_feasible_count"] == 1
    assert "recommended_next_action" in summary
