from __future__ import annotations

from types import SimpleNamespace


def _option(edge, option_id, *, core=(), connector=(), stub=(), adjacent=(), grid_edges=(), score=1):
    from k16_router.joint_skeleton_connector_assignment import JointRouteMacroOption

    core = frozenset(core)
    connector = frozenset(connector)
    return JointRouteMacroOption(
        edge=edge,
        joint_option_id=option_id,
        skeleton_id=f"s_{option_id}",
        skeleton_template_id="template",
        connector_option_id=f"c_{option_id}",
        skeleton_core_vertices=core,
        skeleton_core_edges=frozenset(grid_edges),
        terminal_stub_vertices=frozenset(stub),
        terminal_adjacent_vertices=frozenset(adjacent),
        entry_connector_vertices=connector,
        exit_connector_vertices=frozenset(),
        fixed_node_detour_vertices=frozenset(),
        funnel_vertices=frozenset(),
        full_macro_vertices=core | connector | frozenset(stub) | frozenset(adjacent),
        full_macro_edges=frozenset(grid_edges),
        envelope_policy="EXACT_CORE",
        estimated_length=10,
        estimated_bends=1,
        estimated_pressure_score=score,
        connector_length=2,
        connector_bend_count=1,
        skeleton_record={"skeleton_id": f"s_{option_id}"},
        route_option=SimpleNamespace(edge=edge),
    )


def test_joint_option_combines_skeleton_and_connector_resources():
    from k16_router.joint_skeleton_connector_assignment import build_joint_route_macro_option

    skeleton = {
        "skeleton_id": "s0",
        "skeleton_template_id": "t0",
        "body_vertices": [[2, 0], [3, 0]],
        "body_grid_edges": [[[2, 0], [3, 0]]],
        "funnel_vertices": [[2, 0]],
        "estimated_length": 1,
        "estimated_bend_count": 0,
        "estimated_pressure_score": 2,
    }
    route = SimpleNamespace(
        edge=(0, 1),
        grid_vertices={(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (10, 0)},
        grid_edges={((0, 0), (1, 0)), ((1, 0), (2, 0)), ((2, 0), (3, 0)), ((3, 0), (4, 0))},
        body_grid_edges={((1, 0), (2, 0)), ((2, 0), (3, 0)), ((3, 0), (4, 0))},
        terminal_stub_vertices={(1, 0)},
        terminal_adjacent_vertices=set(),
        terminal_stub_edges={((0, 0), (1, 0))},
        terminal_adjacent_edges=set(),
        length=10,
        bend_count=0,
        envelope_compliant=True,
        legality_report={"valid": True},
        resource_polyline=((0, 0), (10, 0)),
    )

    joint = build_joint_route_macro_option(
        (0, 1), skeleton, route, [(0, 0), (10, 0)], option_index=0, envelope_policy="EXACT_CORE"
    )

    assert joint.skeleton_core_vertices == frozenset({(2, 0), (3, 0)})
    assert (1, 0) in joint.terminal_stub_vertices
    assert joint.skeleton_id == "s0"
    assert joint.connector_option_id


def test_zero_connector_option_edge_is_reported():
    from k16_router.joint_skeleton_connector_assignment import summarize_joint_option_counts

    summary = summarize_joint_option_counts([(0, 1)], {(0, 1): []}, skeleton_counts={(0, 1): 2})

    assert summary[0]["joint_option_count"] == 0
    assert summary[0]["zero_joint_option_reason"] == "NO_ENVELOPE_COMPLIANT_CONNECTOR_OPTIONS"


def test_actual_direct_joint_options_require_replay_when_requested():
    from k16_router.joint_skeleton_connector_assignment import build_joint_options_from_selected_skeleton_routes

    skeleton = {
        "skeleton_id": "actual_s0",
        "body_vertices": [[2, 0]],
        "body_grid_edges": [],
        "funnel_vertices": [],
    }
    generic = SimpleNamespace(follows_selected_skeleton=True, actual_replay_exact=False, replay_from_source_route=False)

    options, stats = build_joint_options_from_selected_skeleton_routes(
        [(0, 1)],
        {(0, 1): skeleton},
        {(0, 1): [generic]},
        [(0, 0), (10, 0)],
        require_actual_replay=True,
    )

    assert options[(0, 1)] == []
    assert stats[0]["zero_joint_option_reason"] == "NO_ACTUAL_REPLAY_ROUTE_OPTIONS"


def test_actual_replay_is_recognized_from_route_family_when_flags_are_missing():
    from k16_router.joint_skeleton_connector_assignment import is_actual_replay_route_option

    option = SimpleNamespace(
        actual_replay_exact=False,
        replay_from_source_route=False,
        route_family="SKELETON_REALIZATION_ACTUAL_REPLAY__saved",
    )

    assert is_actual_replay_route_option(option) is True


def test_joint_cpsat_solves_synthetic_feasible_fixture():
    from k16_router.joint_skeleton_connector_assignment import assign_joint_skeleton_connectors_for_layer

    options = {
        (0, 1): [_option((0, 1), "a", core={(2, 0)}, connector={(1, 0)})],
        (2, 3): [_option((2, 3), "b", core={(8, 0)}, connector={(9, 0)})],
    }

    result = assign_joint_skeleton_connectors_for_layer([(0, 1), (2, 3)], options)

    assert result["joint_status"] in {"OPTIMAL", "FEASIBLE"}
    assert len(result["selected_joint_options"]) == 2


def test_connector_core_cross_zone_conflict_is_detected():
    from k16_router.joint_skeleton_connector_assignment import assign_joint_skeleton_connectors_for_layer

    options = {
        (0, 1): [_option((0, 1), "a", core={(5, 0)})],
        (2, 3): [_option((2, 3), "b", connector={(5, 0)})],
    }

    result = assign_joint_skeleton_connectors_for_layer([(0, 1), (2, 3)], options)

    assert result["joint_status"] == "INFEASIBLE"
    assert result["failure_type"] == "JSC3: connector_core_cross_zone_conflict"


def test_joint_max_assignable_model_reports_unassigned_edge():
    from k16_router.joint_skeleton_connector_assignment import diagnose_joint_max_assignable

    options = {
        (0, 1): [_option((0, 1), "a", connector={(5, 0)})],
        (2, 3): [_option((2, 3), "b", connector={(5, 0)})],
    }

    result = diagnose_joint_max_assignable([(0, 1), (2, 3)], options)

    assert result["joint_max_assignable_edge_count"] == 1
    assert len(result["unassigned_edges"]) == 1


def test_joint_infeasible_gates_detailed_solver():
    from k16_router.joint_skeleton_connector_assignment import run_joint_then_detailed

    calls = []
    options = {
        (0, 1): [_option((0, 1), "a", connector={(5, 0)})],
        (2, 3): [_option((2, 3), "b", connector={(5, 0)})],
    }

    result = run_joint_then_detailed(
        [(0, 1), (2, 3)], options, detailed_solver=lambda _: calls.append(True)
    )

    assert calls == []
    assert result["full_detailed_status"] == "SKIPPED_JOINT_INFEASIBLE"


def test_known_good_fixture_passes_joint_assignment():
    from k16_router.joint_skeleton_connector_assignment import assign_joint_skeleton_connectors_for_layer

    edges = [(0, 1), (2, 3), (4, 5)]
    options = {
        edge: [_option(edge, str(index), core={(index * 4 + 1, 1)}, connector={(index * 4 + 2, 1)})]
        for index, edge in enumerate(edges)
    }

    result = assign_joint_skeleton_connectors_for_layer(edges, options)

    assert result["joint_status"] in {"OPTIMAL", "FEASIBLE"}


def test_strict_verifier_remains_final_legal_judge():
    from k16_router.joint_skeleton_connector_assignment import run_joint_then_detailed

    option = _option((0, 1), "a", core={(2, 0)})

    result = run_joint_then_detailed(
        [(0, 1)],
        {(0, 1): [option]},
        detailed_solver=lambda _selected: {
            "status": "OPTIMAL",
            "verify_report": {"is_legal": False},
            "is_legal": False,
        },
    )

    assert result["full_detailed_status"] == "OPTIMAL"
    assert result["strict_verify_is_legal"] is False


def test_timeout_is_separate_from_infeasible():
    from k16_router.joint_skeleton_connector_assignment import joint_failure_type

    assert joint_failure_type("UNKNOWN", {}, []) == "JSC_TIMEOUT: joint_solver_timeout"
    assert joint_failure_type("INFEASIBLE", {}, []) != "JSC_TIMEOUT: joint_solver_timeout"


def test_summary_contains_required_fields():
    from experiments.diagnose_joint_skeleton_connector_assignment import build_summary

    summary = build_summary(
        option_stats=[], assignment_trials=[], max_diagnostics=[], detailed_trials=[], legal_layers=[]
    )

    required = {
        "diagnosed_candidate_count",
        "joint_option_candidate_count",
        "candidates_with_zero_joint_option_edges",
        "joint_feasible_count",
        "joint_infeasible_count",
        "joint_unknown_count",
        "average_joint_max_assignable_edge_count",
        "best_joint_max_assignable_edge_count",
        "full_detailed_tested_count",
        "full_detailed_feasible_count",
        "strict_legal_count",
        "failure_type_histogram",
        "top_blocking_zone_pairs",
        "main_bottleneck_conclusion",
        "recommended_next_action",
    }
    assert required <= summary.keys()


def test_calibration_fails_fast_when_template_file_is_missing(tmp_path):
    from experiments.calibrate_joint_skeleton_connector_assignment import run_calibration

    summary = run_calibration(
        known_good_file=tmp_path / "known_good.jsonl",
        template_file=tmp_path / "missing_v3.jsonl",
        output_dir=tmp_path / "calibration",
    )

    assert summary["failure_reason"] == "TEMPLATE_FILE_MISSING"
    assert summary["tested_known_good_layer_count"] == 0


def test_stage6d7_run_metadata_and_clean_output_are_auditable(tmp_path):
    from experiments.stage6d7_run_metadata import build_run_metadata, prepare_clean_output

    output = tmp_path / "out"
    output.mkdir()
    (output / "summary.json").write_text("stale", encoding="utf-8")
    (output / "unowned.txt").write_text("keep", encoding="utf-8")

    prepare_clean_output(output, ["summary.json"])
    metadata = build_run_metadata(
        root=tmp_path,
        template_file="templates.jsonl",
        calibration_layer_ids=range(8),
        code_path_version="test-version",
    )

    assert not (output / "summary.json").exists()
    assert (output / "unowned.txt").read_text(encoding="utf-8") == "keep"
    assert metadata["run_id"]
    assert metadata["run_started_at"]
    assert "git_worktree_dirty" in metadata
    assert metadata["calibration_layer_ids"] == [str(index) for index in range(8)]
    assert metadata["clean_output"] is True
    assert metadata["code_path_version"] == "test-version"


def test_bounded_candidate_selection_clamps_to_two_distinct_edge_sets():
    from experiments.diagnose_joint_skeleton_connector_assignment import _select_candidates

    rows = [
        {"candidate_id": 0, "edge_set_hash": "zero", "macro_objective_score": 50},
        {"candidate_id": 1, "edge_set_hash": "one", "macro_objective_score": 10},
        {"candidate_id": 2, "edge_set_hash": "two", "macro_objective_score": 5},
    ]

    selected = _select_candidates(rows, max_candidates=99)

    assert [row["candidate_id"] for row in selected] == [0, 2]
    assert len({row["edge_set_hash"] for row in selected}) == 2
    assert selected[0]["candidate_selection_reason"] == "candidate_0"


def test_calibration_gate_requires_complete_eight_layer_counts():
    from experiments.diagnose_joint_skeleton_connector_assignment import _calibration_gate_passes

    complete = {
        "calibration_passed": True,
        "tested_layer_count": 8,
        "layers_with_joint_options_count": 8,
        "joint_feasible_count": 8,
        "full_detailed_optimal_count": 8,
        "strict_legal_count": 8,
    }

    assert _calibration_gate_passes(complete) is True
    assert _calibration_gate_passes({**complete, "strict_legal_count": 7}) is False


def test_bounded_summary_classifies_joint_infeasible_as_jsc2():
    from experiments.diagnose_joint_skeleton_connector_assignment import build_summary

    summary = build_summary(
        option_stats=[{"candidate_id": 0, "joint_option_count": 80}],
        assignment_trials=[
            {
                "candidate_id": 0,
                "joint_status": "INFEASIBLE",
                "failure_type": "JSC3: connector_core_cross_zone_conflict",
            }
        ],
        max_diagnostics=[{"candidate_id": 0, "joint_max_assignable_edge_count": 26}],
        detailed_trials=[],
        legal_layers=[],
    )

    assert summary["main_bottleneck_conclusion"] == "JSC2: STRUCTURAL_CANDIDATE_JOINT_INFEASIBLE"
    assert summary["average_joint_max_assignable_edge_count"] == 26
    assert summary["full_detailed_optimal_count"] == 0
