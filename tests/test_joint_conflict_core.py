from __future__ import annotations

import json
from types import SimpleNamespace


def _option(
    edge,
    option_id,
    *,
    vertices=(),
    grid_edges=(),
    ports=(),
    skeleton_id=None,
    connector_id=None,
    stub=(),
    adjacent=(),
    entry=(),
    exit_vertices=(),
    core=(),
    funnel=(),
    detour=(),
    pressure=1,
):
    from k16_router.joint_skeleton_connector_assignment import JointRouteMacroOption

    return JointRouteMacroOption(
        edge=edge,
        joint_option_id=option_id,
        skeleton_id=skeleton_id or f"s_{option_id}",
        skeleton_template_id="template",
        connector_option_id=connector_id or f"c_{option_id}",
        skeleton_core_vertices=frozenset(core),
        skeleton_core_edges=frozenset(grid_edges),
        terminal_stub_vertices=frozenset(stub),
        terminal_adjacent_vertices=frozenset(adjacent),
        entry_connector_vertices=frozenset(entry),
        exit_connector_vertices=frozenset(exit_vertices),
        fixed_node_detour_vertices=frozenset(detour),
        funnel_vertices=frozenset(funnel),
        full_macro_vertices=frozenset(vertices),
        full_macro_edges=frozenset(grid_edges),
        envelope_policy="RADIUS_1_ENVELOPE",
        estimated_length=10,
        estimated_bends=1,
        estimated_pressure_score=pressure,
        connector_length=2,
        connector_bend_count=1,
        used_ports=tuple(ports),
        skeleton_record={"skeleton_id": skeleton_id or f"s_{option_id}"},
        route_option=SimpleNamespace(
            envelope_compliant=True,
            route_family="TEST",
        ),
    )


def _config():
    from k16_router.joint_conflict_core import ConflictCoreConfig

    return ConflictCoreConfig(time_limit_seconds=2, num_workers=1, max_witnesses=10)


def test_max_assignable_enumerates_multiple_distinct_witnesses():
    from k16_router.joint_conflict_core import enumerate_max_assignable_witnesses

    edges = [(0, 1), (2, 3)]
    options = {
        edges[0]: [_option(edges[0], "a", vertices={(5, 5)})],
        edges[1]: [_option(edges[1], "b", vertices={(5, 5)})],
    }

    result = enumerate_max_assignable_witnesses(edges, options, _config(), max_witnesses=10)

    assert result["maximum_assignable_edge_count"] == 1
    assert result["maximum_proven"] is True
    assert result["assignment_witness_count"] == 2
    assert len(result["distinct_unassigned_edge_sets"]) == 2
    assert all(witness["selected_joint_option_ids"] for witness in result["witnesses"])


def test_witnesses_cut_assigned_edge_sets_not_option_variants():
    from k16_router.joint_conflict_core import enumerate_max_assignable_witnesses

    left, right = (0, 1), (2, 3)
    options = {
        left: [
            _option(left, f"left_{index}", vertices={(5, 5)}, pressure=0)
            for index in range(20)
        ],
        right: [_option(right, "right", vertices={(5, 5)}, pressure=100)],
    }

    result = enumerate_max_assignable_witnesses(
        [left, right], options, _config(), max_witnesses=10
    )

    assert result["maximum_assignable_edge_count"] == 1
    assert result["assignment_witness_count"] == 2
    assert len(result["distinct_unassigned_edge_sets"]) == 2
    assert result["always_unassigned_edges"] == []


def test_always_and_frequent_unassigned_edges_are_summarized():
    from k16_router.joint_conflict_core import summarize_unassigned_witnesses

    witnesses = [
        {"unassigned_edges": [[0, 1], [2, 3]]},
        {"unassigned_edges": [[0, 1], [4, 5]]},
        {"unassigned_edges": [[0, 1], [2, 3]]},
    ]

    result = summarize_unassigned_witnesses(witnesses, [(0, 1), (2, 3), (4, 5)])

    assert result["always_unassigned_edges"] == [[0, 1]]
    assert result["frequently_unassigned_edges"][0]["edge"] == [2, 3]
    assert result["occasionally_unassigned_edges"][0]["edge"] == [4, 5]


def test_synthetic_infeasible_model_extracts_and_shrinks_core():
    from k16_router.joint_conflict_core import diagnose_joint_unsat_core

    edges = [(0, 1), (2, 3), (4, 5)]
    options = {
        edges[0]: [_option(edges[0], "a", vertices={(5, 5)})],
        edges[1]: [_option(edges[1], "b", vertices={(5, 5)})],
        edges[2]: [_option(edges[2], "c", vertices={(9, 9)})],
    }

    result = diagnose_joint_unsat_core(edges, options, _config())

    assert result["status"] == "INFEASIBLE"
    assert result["unsat_core_size"] == 2
    assert {tuple(edge) for edge in result["shrunk_unsat_core_edges"]} == {edges[0], edges[1]}
    assert result["diagnosis_timed_out"] is False


def test_edge_pair_conflict_ratio_and_resource_types_are_correct():
    from k16_router.joint_conflict_core import build_core_conflict_graph

    left, right = (0, 1), (2, 3)
    shared_edge = ((5, 5), (6, 5))
    options = {
        left: [
            _option(left, "a", vertices={(5, 5)}, grid_edges={shared_edge}),
            _option(left, "a2", vertices={(8, 8)}),
        ],
        right: [_option(right, "b", vertices={(5, 5)}, grid_edges={shared_edge})],
    }

    result = build_core_conflict_graph([left, right], options)
    pair = result["core_edge_pair_conflicts"][0]

    assert pair["conflict_ratio"] == 0.5
    assert pair["conflict_type_histogram"]["BODY_GRID_EDGE_CONFLICT"] == 1
    assert any(row["resource_type"] == "GRID_EDGE" for row in result["core_blocking_resources"])


def test_targeted_option_avoids_blocking_vertex_and_duplicates_are_rejected():
    from k16_router.joint_conflict_core import select_targeted_joint_options

    edge = (0, 1)
    baseline = _option(edge, "base", vertices={(5, 5)}, skeleton_id="same")
    duplicate = _option(edge, "duplicate", vertices={(5, 5)}, skeleton_id="same")
    avoiding = _option(edge, "avoiding", vertices={(6, 5)}, skeleton_id="new")

    result = select_targeted_joint_options(
        [edge],
        [edge],
        {edge: [baseline]},
        {edge: [duplicate, avoiding]},
        blocking_vertices=[(5, 5)],
        max_new_options_per_edge=40,
    )

    selected = [row for row in result["targeted_option_records"] if row["selected_for_guided_pool"]]
    assert result["targeted_options_duplicate"] == 1
    assert result["targeted_options_novel"] == 1
    assert selected[0]["joint_option_id"] == "avoiding"
    assert "BLOCKING_VERTEX_AVOIDANCE" in selected[0]["generated_for_core_reason"]
    assert selected[0]["new_body_vertex_pattern"] is False
    assert selected[0]["new_skeleton_connector_pair"] is True
    assert len(result["guided_options_by_edge"][edge]) == 2


def test_non_core_edges_are_not_expanded():
    from k16_router.joint_conflict_core import select_targeted_joint_options

    core, non_core = (0, 1), (2, 3)
    baseline = {
        core: [_option(core, "core_base", vertices={(1, 1)})],
        non_core: [_option(non_core, "non_core_base", vertices={(3, 3)})],
    }
    expanded = {
        core: [_option(core, "core_new", vertices={(2, 1)})],
        non_core: [_option(non_core, "must_not_add", vertices={(4, 3)})],
    }

    result = select_targeted_joint_options(
        [core, non_core], [core], baseline, expanded, blocking_vertices=[(1, 1)]
    )

    assert result["guided_options_by_edge"][non_core] == baseline[non_core]


def test_guided_option_can_improve_synthetic_max_assignable():
    from k16_router.joint_conflict_core import (
        enumerate_max_assignable_witnesses,
        select_targeted_joint_options,
    )

    left, right = (0, 1), (2, 3)
    baseline = {
        left: [_option(left, "left_base", vertices={(5, 5)})],
        right: [_option(right, "right_base", vertices={(5, 5)})],
    }
    expanded = {left: [_option(left, "left_new", vertices={(6, 5)}, skeleton_id="new")]}

    before = enumerate_max_assignable_witnesses([left, right], baseline, _config(), max_witnesses=1)
    guided = select_targeted_joint_options(
        [left, right], [left], baseline, expanded, blocking_vertices=[(5, 5)]
    )
    after = enumerate_max_assignable_witnesses(
        [left, right], guided["guided_options_by_edge"], _config(), max_witnesses=1
    )

    assert before["maximum_assignable_edge_count"] == 1
    assert after["maximum_assignable_edge_count"] == 2


def test_hall_like_diagnosis_finds_deficient_pair():
    from k16_router.joint_conflict_core import (
        build_core_conflict_graph,
        diagnose_hall_like_deficiencies,
    )

    left, right = (0, 1), (2, 3)
    options = {
        left: [_option(left, "a", vertices={(5, 5)}, core={(5, 5)})],
        right: [_option(right, "b", vertices={(5, 5)}, entry={(5, 5)})],
    }
    graph = build_core_conflict_graph([left, right], options)

    rows = diagnose_hall_like_deficiencies([left, right], options, graph, _config())

    assert rows[0]["deficit_score"] == 1
    assert rows[0]["suggested_missing_option_type"] == "ALTERNATE_CONNECTOR_SIDE"


def test_joint_infeasible_does_not_run_detailed_solver():
    from k16_router.joint_skeleton_connector_assignment import run_joint_then_detailed

    left, right = (0, 1), (2, 3)
    calls = []
    result = run_joint_then_detailed(
        [left, right],
        {
            left: [_option(left, "a", vertices={(5, 5)})],
            right: [_option(right, "b", vertices={(5, 5)})],
        },
        detailed_solver=lambda _selected: calls.append(True),
    )

    assert calls == []
    assert result["full_detailed_tested"] is False


def test_strict_verifier_result_remains_final_legal_judge():
    from k16_router.joint_skeleton_connector_assignment import run_joint_then_detailed

    edge = (0, 1)
    result = run_joint_then_detailed(
        [edge],
        {edge: [_option(edge, "a", vertices={(5, 5)})]},
        detailed_solver=lambda _selected: {
            "status": "OPTIMAL",
            "verify_report": {"is_legal": False},
        },
    )

    assert result["full_detailed_status"] == "OPTIMAL"
    assert result["strict_verify_is_legal"] is False


def test_top_level_is_legal_cannot_replace_strict_verify_report():
    from k16_router.joint_skeleton_connector_assignment import run_joint_then_detailed

    edge = (0, 1)
    result = run_joint_then_detailed(
        [edge],
        {edge: [_option(edge, "a", vertices={(5, 5)})]},
        detailed_solver=lambda _selected: {"status": "UNKNOWN", "is_legal": True},
    )

    assert result["strict_verifier_invoked"] is False
    assert result["strict_verify_is_legal"] is False


def test_feasible_detailed_result_with_strict_report_can_be_legal():
    from k16_router.joint_skeleton_connector_assignment import run_joint_then_detailed

    edge = (0, 1)
    result = run_joint_then_detailed(
        [edge],
        {edge: [_option(edge, "a", vertices={(5, 5)})]},
        detailed_solver=lambda _selected: {
            "status": "OPTIMAL",
            "verify_report": {"is_legal": True},
        },
    )

    assert result["strict_verifier_invoked"] is True
    assert result["strict_verify_is_legal"] is True


def test_core_shrink_timeout_is_not_reported_as_infeasible_removal():
    from k16_router.joint_conflict_core import shrink_infeasible_edge_core

    edges = [(0, 1), (2, 3)]
    core, timed_out = shrink_infeasible_edge_core(edges, lambda _subset: "UNKNOWN")

    assert core == edges
    assert timed_out is True


def test_cross_zone_stub_conflict_reports_both_specific_types():
    from k16_router.joint_conflict_core import joint_option_conflict_details

    left, right = (0, 1), (2, 3)
    result = joint_option_conflict_details(
        _option(left, "left", vertices={(5, 5)}, core={(5, 5)}),
        _option(right, "right", vertices={(5, 5)}, stub={(5, 5)}),
    )

    assert "CONNECTOR_CORE_CROSS_ZONE_CONFLICT" in result["conflict_types"]
    assert "TERMINAL_STUB_CONFLICT" in result["conflict_types"]


def test_unproven_maximum_is_not_labeled_infeasible():
    from experiments.diagnose_joint_conflict_core import _baseline_joint_status

    assert (
        _baseline_joint_status(
            {
                "status": "FEASIBLE",
                "maximum_assignable_edge_count": 26,
                "maximum_proven": False,
            },
            edge_count=30,
        )
        == "UNKNOWN_MAX_NOT_PROVEN"
    )


def test_duplicate_port_occurrence_does_not_self_conflict():
    from k16_router.joint_conflict_core import enumerate_max_assignable_witnesses

    edge = (0, 1)
    result = enumerate_max_assignable_witnesses(
        [edge],
        {edge: [_option(edge, "a", ports=("n0_N0", "n0_N0"))]},
        _config(),
        max_witnesses=1,
    )

    assert result["status"] == "OPTIMAL"
    assert result["maximum_assignable_edge_count"] == 1


def test_unproven_hall_lower_bound_is_not_reported_infeasible(monkeypatch):
    import k16_router.joint_conflict_core as conflict_core

    monkeypatch.setattr(
        conflict_core,
        "enumerate_max_assignable_witnesses",
        lambda *_args, **_kwargs: {
            "status": "FEASIBLE",
            "maximum_assignable_edge_count": 1,
            "maximum_proven": False,
        },
    )

    rows = conflict_core.diagnose_hall_like_deficiencies(
        [(0, 1), (2, 3)],
        {(0, 1): [], (2, 3): []},
        {"core_edge_pair_conflicts": []},
        _config(),
    )

    assert rows[0]["status"] == "UNPROVEN_MAXIMUM"
    assert rows[0]["deficit_score"] is None


def test_default_joint_generation_preserves_palette_order(monkeypatch):
    import k16_router.joint_skeleton_connector_assignment as joint_assignment

    edge = (0, 1)
    observed = []
    high_pressure = SimpleNamespace(
        skeleton_id="first",
        skeleton_source="actual_derived",
        body_vertices=frozenset({(5, 5)}),
        estimated_pressure_score=100,
        estimated_length=20,
    )
    low_pressure = SimpleNamespace(
        skeleton_id="second",
        skeleton_source="actual_derived",
        body_vertices=frozenset({(6, 5)}),
        estimated_pressure_score=1,
        estimated_length=10,
    )
    monkeypatch.setattr(
        joint_assignment.skeleton_assignment,
        "generate_body_skeletons_for_layer",
        lambda *_args, **_kwargs: {edge: [high_pressure, low_pressure]},
    )
    monkeypatch.setattr(
        joint_assignment,
        "make_template_generated_skeleton_route_options",
        lambda _edge, skeleton, *_args: observed.append(skeleton["skeleton_id"]) or [],
    )

    joint_assignment.generate_joint_options_for_layer(
        [edge],
        [(0, 0), (10, 0)],
        {},
        SimpleNamespace(),
        config=joint_assignment.JointAssignmentConfig(max_skeletons_per_edge=2),
    )

    assert observed == ["first", "second"]


def test_runner_calibration_gate_stops_before_candidate_solving(tmp_path):
    from experiments.diagnose_joint_conflict_core import run_diagnosis

    calibration = tmp_path / "calibration.json"
    baseline = tmp_path / "baseline.json"
    candidates = tmp_path / "candidates.jsonl"
    calibration.write_text(json.dumps({"calibration_passed": False}), encoding="utf-8")
    baseline.write_text("{}", encoding="utf-8")
    candidates.write_text("", encoding="utf-8")

    result = run_diagnosis(
        macro_feasible_file=candidates,
        calibration_summary_file=calibration,
        baseline_summary_file=baseline,
        output_dir=tmp_path / "out",
    )

    assert result["calibration_gate_passed"] is False
    assert result["diagnosed_candidate_count"] == 0
    assert result["full_detailed_tested_count"] == 0
    assert (tmp_path / "out" / "summary.json").exists()
    assert (tmp_path / "out" / "joint_conflict_graph_summary.json").exists()


def test_conclusion_prefers_partial_improvement_over_palette_failure():
    from experiments.diagnose_joint_conflict_core import (
        classify_core_guidance_conclusion,
    )

    conclusion, _action = classify_core_guidance_conclusion(
        strict_legal_count=0,
        joint_feasible_count=0,
        baseline_max_assignable={"0": 26},
        guided_max_assignable={"0": 28},
        baseline_maximum_proven={"0": True},
        targeted_options_novel=4,
        small_core_found=True,
    )

    assert conclusion == "JCORE4: CONFLICT_CORE_PARTIALLY_RELIEVED"


def test_checkpoint_requires_both_candidates_at_26():
    from experiments.diagnose_joint_conflict_core import _baseline_checkpoint_status

    checkpoint = _baseline_checkpoint_status(
        {
            "diagnosed_candidate_count": 2,
            "best_joint_max_assignable_edge_count": 26,
            "average_joint_max_assignable_edge_count": 25.5,
            "joint_option_candidate_count": 4800,
            "joint_timeout_count": 0,
            "joint_infeasible_count": 2,
            "candidates_with_zero_joint_option_edges": 0,
            "selected_candidate_hashes": ["hash_a", "hash_b"],
        },
        expected_candidate_hashes=["hash_a", "hash_b"],
    )

    assert checkpoint["confirmed"] is False


def test_checkpoint_rejects_changed_candidate_hashes():
    from experiments.diagnose_joint_conflict_core import _baseline_checkpoint_status

    checkpoint = _baseline_checkpoint_status(
        {
            "diagnosed_candidate_count": 2,
            "best_joint_max_assignable_edge_count": 26,
            "average_joint_max_assignable_edge_count": 26,
            "joint_option_candidate_count": 4800,
            "joint_timeout_count": 0,
            "joint_infeasible_count": 2,
            "candidates_with_zero_joint_option_edges": 0,
            "selected_candidate_hashes": ["old_a", "old_b"],
        },
        expected_candidate_hashes=["new_a", "new_b"],
    )

    assert checkpoint["confirmed"] is False
    assert checkpoint["candidate_hashes_match"] is False
    assert checkpoint["maximum_by_edge_set_hash"] == {}


def test_unproven_witness_omissions_do_not_define_analysis_core():
    from experiments.diagnose_joint_conflict_core import _analysis_core_edges

    result = _analysis_core_edges(
        {"shrunk_unsat_core_edges": [], "raw_unsat_core_edges": []},
        {
            "maximum_proven": False,
            "witnesses": [{"unassigned_edges": [[0, 1], [2, 3]]}],
        },
    )

    assert result == []


def test_unproven_incumbent_improvement_does_not_claim_jcore4():
    from experiments.diagnose_joint_conflict_core import (
        classify_core_guidance_conclusion,
    )

    conclusion, _action = classify_core_guidance_conclusion(
        strict_legal_count=0,
        joint_feasible_count=0,
        baseline_max_assignable={"0": 25},
        guided_max_assignable={"0": 28},
        baseline_maximum_proven={"0": False},
        targeted_options_novel=4,
        small_core_found=True,
    )

    assert conclusion == "JCORE3: TARGETED_OPTIONS_INSUFFICIENT"


def test_checkpoint_bound_only_applies_to_matching_edge_set_hash():
    from experiments.diagnose_joint_conflict_core import (
        classify_core_guidance_conclusion,
    )

    conclusion, _action = classify_core_guidance_conclusion(
        strict_legal_count=0,
        joint_feasible_count=0,
        baseline_max_assignable={"new_hash": 25},
        guided_max_assignable={"new_hash": 28},
        baseline_maximum_proven={"new_hash": False},
        baseline_checkpoint_bounds={"old_hash": 26},
        targeted_options_novel=4,
        small_core_found=True,
    )

    assert conclusion == "JCORE3: TARGETED_OPTIONS_INSUFFICIENT"
