from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

from k16_router.problem import GRID_COORDS


def _candidate(candidate_id: int, edge_set_hash: str = "h1"):
    return {
        "candidate_id": candidate_id,
        "edge_set_hash": edge_set_hash,
        "edge_list": [[0, 1], [0, 4]],
        "groups": [[0, 1, 4, 5]],
        "inter_edges": [[0, 1]],
        "feature_summary": {
            "total_manhattan_length": 20,
            "inter_edge_total_length": 10,
            "long_same_row_edge_count": 0,
            "long_same_col_edge_count": 0,
            "estimated_vertex_pressure": 1,
        },
        "macro_status": "OPTIMAL",
        "macro_objective_score": 7,
        "macro_max_assignable_edge_count": 30,
        "selected_skeletons": [{"edge": [0, 1], "skeleton_id": "actual_derived_a"}],
    }


def _selected_template_skeleton(edge=(0, 1), skeleton_id="actual_derived_a"):
    return {
        "edge": list(edge),
        "skeleton_id": skeleton_id,
        "skeleton_family": "ACTUAL_DERIVED_TEST",
        "skeleton_template_id": "actual_template",
        "body_channel_lane_id": "lane_0",
        "body_entry_vertex": [0, -3],
        "body_exit_vertex": [8, -3],
        "ordered_body_waypoints": [[0, -3], [4, -3], [8, -3]],
        "skeleton_polyline_points": [[0, -3], [4, -3], [8, -3]],
        "body_vertices": [[0, -3], [4, -3], [8, -3]],
        "body_grid_edges": [[[0, -3], [4, -3]], [[4, -3], [8, -3]]],
        "skeleton_source": "actual_derived",
    }


def test_can_read_macro_feasible_candidates(tmp_path):
    from experiments import route_actual_derived_macro_feasible_candidates as route_macro

    path = tmp_path / "macro.jsonl"
    path.write_text(json.dumps(_candidate(1)) + "\n", encoding="utf-8")

    rows = route_macro.read_jsonl(path)

    assert rows[0]["macro_status"] == "OPTIMAL"


def test_candidate_selection_returns_bounded_diverse_sample():
    from experiments import route_actual_derived_macro_feasible_candidates as route_macro

    rows = [_candidate(index, f"h{index}") for index in range(8)]

    selected = route_macro.select_macro_feasible_candidates(rows, {}, sample_size=3, seed=0)

    assert len(selected) == 3
    assert all(row["selection_buckets"] for row in selected)


def test_actual_derived_skeleton_palette_is_enabled_in_routing_config(tmp_path):
    from experiments import route_actual_derived_macro_feasible_candidates as route_macro

    config = route_macro.build_actual_derived_routing_config(
        time_limit_per_layer=1,
        max_routes_per_edge=12,
        template_file=tmp_path / "templates.jsonl",
    )

    assert config.enable_actual_derived_skeleton_palette is True
    assert config.actual_derived_template_file.endswith("templates.jsonl")
    assert config.enable_body_skeleton_assignment is True


def test_parser_accepts_explicit_skeleton_only_flag():
    from experiments import route_actual_derived_macro_feasible_candidates as route_macro

    parsed = route_macro.parse_args(["--skeleton-constrained-routing", "--skeleton-only"])

    assert parsed.skeleton_only is True


def test_skeleton_consistency_fields_are_emitted():
    from experiments import route_actual_derived_macro_feasible_candidates as route_macro

    trial = {
        "candidate_id": 1,
        "candidate_diversity_report": {
            "edges": [
                {"edge": [0, 1], "raw_body_skeleton_count": 4, "final_body_skeleton_count": 2, "final_body_skeleton_signatures": [{"body_skeleton_id": "actual_derived_a"}]},
                {"edge": [0, 4], "raw_body_skeleton_count": 2, "final_body_skeleton_count": 0, "final_body_skeleton_signatures": []},
            ]
        },
    }
    macro = {
        "macro_status": "OPTIMAL",
        "selected_skeletons": [
            {"edge": [0, 1], "skeleton_id": "actual_derived_a"},
            {"edge": [0, 4], "skeleton_id": "actual_derived_missing"},
        ],
    }

    consistency = route_macro.skeleton_consistency_record(trial, macro)

    assert consistency["body_skeleton_retention_ratio"] == 2 / 6
    assert consistency["edges_without_selected_skeleton_candidate"] == [[0, 4]]
    assert consistency["final_skeleton_candidate_count"] == 2
    assert consistency["edges_with_at_least_one_final_skeleton_candidate"] == 1
    assert consistency["edges_with_final_skeleton_candidate_deprecated"] is True


def test_skeleton_edge_realization_diagnostics_emit_failure_reason():
    from experiments import route_actual_derived_macro_feasible_candidates as route_macro

    trial = {
        "candidate_id": 1,
        "candidate_diversity_report": {
            "edges": [
                {
                    "edge": [0, 1],
                    "raw_selected_skeleton_candidate_count": 1,
                    "final_selected_skeleton_candidate_count": 1,
                    "selected_skeleton_candidate_failure_reason": "OK",
                },
                {
                    "edge": [0, 4],
                    "raw_selected_skeleton_candidate_count": 0,
                    "final_selected_skeleton_candidate_count": 0,
                    "selected_skeleton_candidate_failure_reason": "SELECTED_SKELETON_REALIZATION_FAILED_LEGALITY",
                },
            ]
        },
    }
    macro = {
        "candidate_id": 1,
        "edge_list": [[0, 1], [0, 4]],
        "selected_skeletons": [
            _selected_template_skeleton((0, 1), "actual_derived_a"),
            {"edge": [0, 4], "skeleton_id": "missing_geometry", "body_entry_vertex": [0, -3], "body_exit_vertex": [0, 8]},
        ],
    }

    rows = route_macro.skeleton_edge_realization_diagnostics(trial, macro)

    assert rows[0]["failure_reason"] == "OK"
    assert rows[0]["has_ordered_body_waypoints"] is True
    assert rows[1]["failure_reason"] == "SELECTED_SKELETON_MISSING_ORDERED_GEOMETRY"


def test_quick_run_completes_with_fake_solver(monkeypatch, tmp_path):
    from experiments import route_actual_derived_macro_feasible_candidates as route_macro

    macro_file = tmp_path / "macro.jsonl"
    candidates_file = tmp_path / "structural.jsonl"
    records = [_candidate(index, f"h{index}") for index in range(3)]
    macro_file.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    candidates_file.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")

    def fake_solve(candidate, config):
        return {
            **candidate,
            "cpsat_status": "INFEASIBLE",
            "verify_is_legal": False,
            "failure_type": "TYPE D: grid_vertex_bottleneck",
            "selected_route_count": 0,
            "candidate_diversity_report": {"edges": []},
            "failure_report": {"resource_relaxation_status": {"grid_vertices_only": "INFEASIBLE"}},
        }

    monkeypatch.setattr(route_macro.structural, "solve_single_candidate", fake_solve)
    summary = route_macro.main(
        argparse.Namespace(
            quick=True,
            macro_feasible_file=macro_file,
            planar_candidates_file=candidates_file,
            legal_layer_files=[],
            output_dir=tmp_path / "out",
            sample_size=2,
            seed=0,
            time_limit_per_layer=1.0,
            max_routes_per_edge=12,
            actual_derived_template_file=tmp_path / "templates.jsonl",
            skeleton_constrained_routing=False,
            compact=False,
            diagnostic_only=False,
        )
    )

    assert summary["selected_candidate_count"] == 2
    assert summary["tested_layer_count"] == 2
    assert (tmp_path / "out" / "skeleton_consistency.jsonl").exists()


def test_diagnostic_only_uses_macro_selected_skeleton_override(tmp_path):
    from experiments import route_actual_derived_macro_feasible_candidates as route_macro

    candidate = {
        **_candidate(1),
        "edge_list": [[0, 1]],
        "selected_skeletons": [_selected_template_skeleton()],
    }
    config = route_macro.build_actual_derived_routing_config(
        time_limit_per_layer=1,
        max_routes_per_edge=8,
        template_file=tmp_path / "templates.jsonl",
        skeleton_constrained_routing=True,
    )

    trial = route_macro._diagnostic_only_trial(candidate, config)
    consistency = route_macro.skeleton_consistency_record(trial, candidate)
    edge_rows = route_macro.skeleton_edge_realization_diagnostics(trial, candidate)

    assert trial["cpsat_status"] == "SKIPPED_DIAGNOSTIC_ONLY"
    assert consistency["edges_with_final_skeleton_candidate"] >= 1
    assert edge_rows[0]["failure_reason"] == "OK"


def test_skeleton_preparation_passes_normalized_selected_override(monkeypatch, tmp_path):
    from experiments import route_actual_derived_macro_feasible_candidates as route_macro

    candidate = {**_candidate(1), "edge_list": [[0, 1]], "selected_skeletons": [_selected_template_skeleton()]}
    config = route_macro.build_actual_derived_routing_config(
        time_limit_per_layer=1,
        max_routes_per_edge=8,
        template_file=tmp_path / "templates.jsonl",
        skeleton_constrained_routing=True,
    )

    def fake_generate(edges, coords, terminal_boxes, received_config, *, candidate_diagnostics=None, selected_body_skeleton_by_edge_override=None):
        assert edges == [(0, 1)]
        assert received_config is config
        assert set(selected_body_skeleton_by_edge_override) == {(0, 1)}
        assert selected_body_skeleton_by_edge_override[(0, 1)]["skeleton_id"] == "actual_derived_a"
        candidate_diagnostics["edges"] = [
            {
                "edge": [0, 1],
                "selected_skeleton_provided": True,
                "raw_selected_skeleton_candidate_count": 1,
                "final_selected_skeleton_candidate_count": 1,
                "selected_skeleton_candidate_failure_reason": "OK",
            }
        ]
        return {(0, 1): [SimpleNamespace(follows_selected_skeleton=True, body_skeleton_id="actual_derived_a", used_ports=(), resource_polyline=(), route_family="TEST")]}

    monkeypatch.setattr(route_macro, "generate_route_options_for_layer", fake_generate)

    preparation = route_macro.prepare_skeleton_constrained_route_options(candidate, GRID_COORDS, config)

    assert preparation.selected_skeleton_count == 1
    assert preparation.skeleton_consistency_ready is True
    assert preparation.selected_skeleton_ids_by_edge["(0,1)"] == "actual_derived_a"


def test_skeleton_trial_fails_fast_before_cpsat_when_preparation_is_incomplete(monkeypatch, tmp_path):
    from experiments import route_actual_derived_macro_feasible_candidates as route_macro

    candidate = {**_candidate(1), "edge_list": [[0, 1]], "selected_skeletons": [_selected_template_skeleton()]}
    config = route_macro.build_actual_derived_routing_config(
        time_limit_per_layer=1,
        max_routes_per_edge=8,
        template_file=tmp_path / "templates.jsonl",
        skeleton_constrained_routing=True,
    )

    def fake_generate(*args, candidate_diagnostics=None, **kwargs):
        candidate_diagnostics["edges"] = [
            {
                "edge": [0, 1],
                "selected_skeleton_provided": True,
                "raw_selected_skeleton_candidate_count": 0,
                "final_selected_skeleton_candidate_count": 0,
                "selected_skeleton_candidate_failure_reason": "SELECTED_SKELETON_REALIZATION_FAILED_LEGALITY",
            }
        ]
        return {(0, 1): []}

    def should_not_solve(*args, **kwargs):
        raise AssertionError("CP-SAT must not run when skeleton preparation is incomplete")

    monkeypatch.setattr(route_macro, "generate_route_options_for_layer", fake_generate)
    monkeypatch.setattr(route_macro, "solve_route_options", should_not_solve)

    trial = route_macro._run_skeleton_constrained_trial(candidate, config)

    assert trial["cpsat_status"] == "SKIPPED_SKELETON_CONSISTENCY_NOT_READY"
    assert trial["failure_type"] == "SKELETON_CANDIDATE_PREPARATION_INCOMPLETE"


def test_skeleton_trial_passes_only_selected_skeleton_candidates_to_cpsat(monkeypatch, tmp_path):
    from experiments import route_actual_derived_macro_feasible_candidates as route_macro

    candidate = {**_candidate(1), "edge_list": [[0, 1]], "selected_skeletons": [_selected_template_skeleton()]}
    config = route_macro.build_actual_derived_routing_config(
        time_limit_per_layer=1,
        max_routes_per_edge=8,
        template_file=tmp_path / "templates.jsonl",
        skeleton_constrained_routing=True,
    )
    selected = SimpleNamespace(
        follows_selected_skeleton=True,
        body_skeleton_id="actual_derived_a",
        used_ports=("n0_N0", "n1_S0"),
        resource_polyline=((0, 0), (0, -3), (8, -3), (8, 0)),
        route_family="TEMPLATE_GENERATED_SKELETON_FOLLOW",
    )
    generic = SimpleNamespace(
        follows_selected_skeleton=False,
        body_skeleton_id="",
        used_ports=("n0_N0", "n1_S0"),
        resource_polyline=((0, 0), (8, 0)),
        route_family="GENERIC",
    )

    def fake_generate(*args, candidate_diagnostics=None, **kwargs):
        candidate_diagnostics["edges"] = [{"edge": [0, 1], "selected_skeleton_provided": True, "raw_selected_skeleton_candidate_count": 1, "final_selected_skeleton_candidate_count": 1}]
        return {(0, 1): [selected, generic]}

    def fake_solve(edges, route_options, received_config, **kwargs):
        assert edges == [(0, 1)]
        assert received_config is config
        assert route_options[(0, 1)] == [selected]
        return {"status": "OPTIMAL", "verify_report": {"is_legal": True}, "selected_route_count": 1}

    monkeypatch.setattr(route_macro, "generate_route_options_for_layer", fake_generate)
    monkeypatch.setattr(route_macro, "solve_route_options", fake_solve)

    trial = route_macro._run_skeleton_constrained_trial(candidate, config)

    assert trial["cpsat_status"] == "OPTIMAL"
    assert trial["cp_sat_input_skeleton_candidate_count"] == 1
    assert trial["cp_sat_input_generic_candidate_count"] == 0


def test_diagnostic_only_writes_specific_skeleton_failure_details(tmp_path):
    from experiments import route_actual_derived_macro_feasible_candidates as route_macro

    bad_skeleton = {
        "edge": [0, 1],
        "skeleton_id": "bad_non_manhattan",
        "skeleton_family": "DIRECT_BODY_SKELETON",
        "body_entry_vertex": [0, -3],
        "body_exit_vertex": [4, -2],
        "skeleton_polyline_points": [[0, -3], [4, -2]],
        "body_vertices": [[0, -3], [4, -2]],
    }
    row = {
        **_candidate(1),
        "edge_list": [[0, 1]],
        "selected_skeletons": [bad_skeleton],
    }
    macro_file = tmp_path / "macro.jsonl"
    candidates_file = tmp_path / "structural.jsonl"
    macro_file.write_text(json.dumps(row) + "\n", encoding="utf-8")
    candidates_file.write_text(json.dumps(row) + "\n", encoding="utf-8")

    summary = route_macro.main(
        argparse.Namespace(
            quick=True,
            macro_feasible_file=macro_file,
            planar_candidates_file=candidates_file,
            legal_layer_files=[],
            output_dir=tmp_path / "out",
            sample_size=1,
            seed=0,
            time_limit_per_layer=1.0,
            max_routes_per_edge=12,
            actual_derived_template_file=tmp_path / "templates.jsonl",
            skeleton_constrained_routing=True,
            compact=True,
            diagnostic_only=True,
        )
    )

    detail_path = tmp_path / "out" / "skeleton_realization_failure_details.jsonl"
    rows = [json.loads(line) for line in detail_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    assert summary["failed_edge_count"] == 1
    assert rows
    assert rows[0]["failure_reason"] == "NON_MANHATTAN_SEGMENT"
    assert "verifier_reason" in rows[0]
