from __future__ import annotations

from types import SimpleNamespace


def _skeleton(edge, skeleton_id, vertices, grid_edges=()):
    from k16_router.body_skeleton_assignment import MacroBodySkeleton

    body_vertices = frozenset(vertices)
    return MacroBodySkeleton(
        skeleton_id=skeleton_id,
        edge=edge,
        skeleton_family="TEST",
        body_entry_vertex=next(iter(body_vertices)),
        body_exit_vertex=next(reversed(sorted(body_vertices))),
        body_vertices=body_vertices,
        body_grid_edges=frozenset(grid_edges),
        funnel_vertices=frozenset(),
        body_entry_corridor_id="test",
        body_channel_lane_id="test",
        outer_lane_used=False,
        estimated_length=1,
        estimated_bend_count=0,
        estimated_pressure_score=1,
        compatible_route_family_hints=("TEST",),
    )


def _option(edge, vertices, *, stub=(), adjacent=(), body=()):
    return SimpleNamespace(
        edge=edge,
        grid_vertices=set(vertices),
        grid_edges=set(),
        body_vertices=set(body or vertices),
        body_grid_edges=set(),
        terminal_stub_vertices=set(stub),
        terminal_adjacent_vertices=set(adjacent),
        resource_polyline=tuple(vertices),
        follows_selected_skeleton=True,
        used_ports=(f"n{edge[0]}_N0", f"n{edge[1]}_S0"),
    )


def test_resource_fidelity_reports_extra_and_missing_macro_resources():
    from k16_router import macro_to_detailed as gap

    skeleton = _skeleton((0, 1), "s0", {(2, 0), (3, 0)})
    option = _option((0, 1), {(2, 0), (4, 0)}, body={(2, 0), (4, 0)})

    fidelity = gap.resource_fidelity(skeleton, option)

    assert fidelity["extra_body_vertices_outside_macro"] == [[4, 0]]
    assert fidelity["missing_macro_body_vertices"] == [[3, 0]]
    assert fidelity["body_vertex_jaccard"] == 1 / 3


def test_route_zone_partition_marks_skeleton_core_and_connector_vertices():
    from k16_router import macro_to_detailed as gap

    skeleton = _skeleton((0, 1), "s0", {(2, 0), (3, 0)})
    option = _option(
        (0, 1),
        {(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)},
        stub={(1, 0)},
        adjacent={(0, 0)},
        body={(2, 0), (3, 0), (4, 0)},
    )

    zones = gap.partition_route_vertices((0, 1), option, skeleton, [(0, 0), (10, 0)])

    assert zones["BODY_SKELETON_CORE"] == {(2, 0), (3, 0)}
    assert (4, 0) in zones["BODY_ENTRY_CONNECTOR"] | zones["BODY_EXIT_CONNECTOR"] | zones["UNCLASSIFIED_BODY"]
    assert (1, 0) in zones["TERMINAL_STUB"]


def test_core_only_model_accepts_nonoverlapping_selected_skeletons():
    from k16_router import macro_to_detailed as gap

    result = gap.solve_skeleton_core_only(
        {
            (0, 1): _skeleton((0, 1), "a", {(2, 0)}),
            (2, 3): _skeleton((2, 3), "b", {(4, 0)}),
        }
    )

    assert result["status"] in {"OPTIMAL", "FEASIBLE"}


def test_connector_extension_detects_shared_connector_vertex():
    from k16_router import macro_to_detailed as gap

    selected = {
        (0, 1): _skeleton((0, 1), "a", {(2, 0)}),
        (2, 3): _skeleton((2, 3), "b", {(8, 0)}),
    }
    options = {
        (0, 1): [_option((0, 1), {(2, 0), (5, 0)}, body={(2, 0), (5, 0)})],
        (2, 3): [_option((2, 3), {(8, 0), (5, 0)}, body={(8, 0), (5, 0)})],
    }

    result = gap.solve_connector_extension(selected, options, [(0, 0), (10, 0), (20, 0), (30, 0)])

    assert result["status"] == "INFEASIBLE"
    assert result["connector_extension_max_assignable_edge_count"] == 1


def test_alternative_macro_assignments_are_distinct():
    from k16_router import body_skeleton_assignment as assignment

    skeletons = {
        (0, 1): [
            _skeleton((0, 1), "a0", {(1, 1)}),
            _skeleton((0, 1), "a1", {(1, 2)}),
        ],
        (2, 3): [
            _skeleton((2, 3), "b0", {(3, 1)}),
            _skeleton((2, 3), "b1", {(3, 2)}),
        ],
    }

    alternatives = assignment.enumerate_alternative_body_skeleton_assignments(
        [(0, 1), (2, 3)],
        skeletons,
        max_alternative_macro_assignments=3,
    )

    assert len(alternatives) >= 2
    assert alternatives[0]["selected_skeleton_map_hash"] != alternatives[1]["selected_skeleton_map_hash"]


def test_exact_and_radius_one_envelopes_classify_body_vertices():
    from k16_router import macro_to_detailed as gap

    skeleton = _skeleton((0, 1), "s0", {(2, 0), (3, 0)})
    exact = gap.build_skeleton_envelope(skeleton, (0, 1), [(0, 0), (10, 0)], policy="EXACT_CORE")
    radius_one = gap.build_skeleton_envelope(skeleton, (0, 1), [(0, 0), (10, 0)], policy="RADIUS_1_ENVELOPE")

    assert (2, 1) not in exact["exact_core_vertices"]
    assert (2, 1) in radius_one["envelope_radius_1_vertices"]


def test_envelope_reports_outside_body_vertex_and_connector_signature():
    from k16_router import macro_to_detailed as gap

    skeleton = _skeleton((0, 1), "s0", {(2, 0), (3, 0)})
    option = _option((0, 1), {(2, 0), (3, 0), (6, 6)}, body={(2, 0), (3, 0), (6, 6)})
    envelope = gap.build_skeleton_envelope(skeleton, (0, 1), [(0, 0), (10, 0)], policy="EXACT_CORE")

    report = gap.evaluate_route_against_envelope((0, 1), option, skeleton, [(0, 0), (10, 0)], envelope)
    signature = gap.connector_option_signature((0, 1), option, skeleton, [(0, 0), (10, 0)], 0, envelope)

    assert report["envelope_compliant"] is False
    assert report["leakage_reason"] == "BODY_VERTEX_OUTSIDE_SKELETON_ENVELOPE"
    assert signature["envelope_compliant"] is False


def test_terminal_adjacent_grid_edge_is_not_body_envelope_leakage():
    from k16_router import macro_to_detailed as gap

    skeleton = _skeleton((0, 1), "s0", {(2, 0), (3, 0)}, {((2, 0), (3, 0))})
    option = _option(
        (0, 1),
        {(2, 0), (3, 0), (20, 20), (21, 20)},
        adjacent={(20, 20), (21, 20)},
        body={(2, 0), (3, 0)},
    )
    option.body_grid_edges = {((2, 0), (3, 0)), ((20, 20), (21, 20))}
    envelope = gap.build_skeleton_envelope(skeleton, (0, 1), [(0, 0), (10, 0)], policy="EXACT_CORE")

    report = gap.evaluate_route_against_envelope((0, 1), option, skeleton, [(0, 0), (10, 0)], envelope)

    assert report["envelope_compliant"] is True
    assert report["body_edges_outside_envelope"] == []


def test_top_k_result_reports_incomplete_skeleton_pool():
    from k16_router import body_skeleton_assignment as assignment

    result = assignment.enumerate_top_k_body_skeleton_assignments(
        [(0, 1), (2, 3)],
        {(0, 1): [_skeleton((0, 1), "a", {(1, 1)})]},
        max_assignments=8,
    )

    assert result["status"] == "SKELETON_POOL_INCOMPLETE"
    assert result["top_k_generated"] == 0


def test_selected_macro_skeleton_is_retained_when_rebuilding_pool():
    from k16_router import body_skeleton_assignment as assignment

    selected = _skeleton((0, 1), "selected", {(1, 1)})
    merged = assignment.include_selected_macro_skeletons_in_pool(
        {(0, 1): [_skeleton((0, 1), "generated", {(1, 2)})]},
        [selected.to_json()],
    )

    assert [skeleton.skeleton_id for skeleton in merged[(0, 1)]][0] == "selected"


def test_gap_runner_reports_missing_template_pool_without_silent_zero(tmp_path):
    from experiments import diagnose_macro_to_detailed_gap as diagnosis
    from experiments import route_actual_derived_macro_feasible_candidates as macro_routing

    candidate = {
        "candidate_id": 0,
        "edge_list": [[0, 1]],
        "selected_skeletons": [],
    }
    config = macro_routing.build_actual_derived_routing_config(
        time_limit_per_layer=1,
        max_routes_per_edge=8,
        template_file=tmp_path / "missing_templates.jsonl",
        skeleton_constrained_routing=True,
    )

    generation, alternatives, assignment_trials, legal_rows = diagnosis.test_alternative_assignments(
        candidate,
        config,
        max_assignments=8,
        connector_time_limit_seconds=1,
    )

    assert generation["alternative_assignment_generation_status"] == "SKELETON_POOL_NOT_LOADED"
    assert generation["top_k_requested"] == 8
    assert alternatives == assignment_trials == legal_rows == []


def test_gap_cli_propagates_top_k_budget():
    from experiments import diagnose_macro_to_detailed_gap as diagnosis

    parsed = diagnosis.parse_args(["--max-alternative-assignments", "7"])

    assert parsed.max_alternative_assignments == 7
