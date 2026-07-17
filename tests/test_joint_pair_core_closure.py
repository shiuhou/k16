from __future__ import annotations

import json
from itertools import combinations


def _option(
    edge,
    option_id,
    *,
    vertices=(),
    grid_edges=(),
    ports=(),
    pressure=0,
):
    from k16_router.joint_skeleton_connector_assignment import JointRouteMacroOption

    return JointRouteMacroOption(
        edge=edge,
        joint_option_id=option_id,
        skeleton_id=f"s_{option_id}",
        skeleton_template_id="test_template",
        connector_option_id=f"c_{option_id}",
        skeleton_core_vertices=frozenset(vertices),
        skeleton_core_edges=frozenset(grid_edges),
        terminal_stub_vertices=frozenset(),
        terminal_adjacent_vertices=frozenset(),
        entry_connector_vertices=frozenset(),
        exit_connector_vertices=frozenset(),
        fixed_node_detour_vertices=frozenset(),
        funnel_vertices=frozenset(),
        full_macro_vertices=frozenset(vertices),
        full_macro_edges=frozenset(grid_edges),
        envelope_policy="EXACT_CORE",
        estimated_length=10,
        estimated_bends=1,
        estimated_pressure_score=pressure,
        connector_length=1,
        connector_bend_count=0,
        used_ports=tuple(ports),
        skeleton_record={"skeleton_id": f"s_{option_id}"},
        route_option=None,
    )


def test_exact_pair_scan_covers_all_435_pairs():
    from k16_router.joint_pair_core_closure import scan_all_edge_pairs

    edges = [(index, index + 100) for index in range(30)]
    options = {
        edge: [_option(edge, f"o_{index}", vertices={(index, index)})]
        for index, edge in enumerate(edges)
    }

    rows = scan_all_edge_pairs(edges, options)

    assert len(rows) == 435
    assert all(row["compatible_option_pairs"] == 1 for row in rows)


def test_port_conflict_semantics_match_cp_sat_capacity():
    from k16_router.joint_conflict_core import (
        ConflictCoreConfig,
        check_joint_subset_feasibility,
        joint_option_conflict_details,
    )

    left, right = (0, 1), (2, 3)
    options = {
        left: [_option(left, "left", ports=("n0_N0",))],
        right: [_option(right, "right", ports=("n0_N0",))],
    }

    details = joint_option_conflict_details(options[left][0], options[right][0])
    status = check_joint_subset_feasibility(
        [left, right],
        options,
        ConflictCoreConfig(time_limit_seconds=1, num_workers=1),
    )

    assert details["conflicts"] is True
    assert details["shared_ports"] == ["n0_N0"]
    assert status == "INFEASIBLE"


def test_pure_port_conflict_is_classified_as_terminal_capacity():
    from k16_router.joint_skeleton_connector_assignment import joint_failure_type

    left, right = (0, 1), (2, 3)
    options = {
        left: [_option(left, "left", ports=("n0_N0",))],
        right: [_option(right, "right", ports=("n0_N0",))],
    }

    assert joint_failure_type("INFEASIBLE", options, [left, right]) == (
        "JSC2: terminal_connector_capacity_conflict"
    )


def test_zero_compatible_pair_is_confirmed_as_exact_two_edge_core():
    from k16_router.joint_conflict_core import ConflictCoreConfig
    from k16_router.joint_pair_core_closure import (
        confirm_pair_with_cp_sat,
        exact_edge_pair_compatibility,
    )

    left, right = (0, 1), (2, 3)
    options = {
        left: [_option(left, "left", vertices={(5, 5)})],
        right: [_option(right, "right", vertices={(5, 5)})],
    }
    row = exact_edge_pair_compatibility(left, right, options)

    confirmed = confirm_pair_with_cp_sat(
        row,
        options,
        ConflictCoreConfig(time_limit_seconds=1, num_workers=1),
    )

    assert row["zero_compatible"] is True
    assert confirmed["cp_sat_status"] == "INFEASIBLE"
    assert confirmed["exact_two_edge_core_confirmed"] is True
    assert confirmed["helper_solver_mismatch"] is False


def test_timed_out_pair_core_shrink_is_not_called_exact(monkeypatch):
    import k16_router.joint_pair_core_closure as closure

    left, right = (0, 1), (2, 3)
    row = {
        "edges": [list(left), list(right)],
        "compatible_option_pairs": 0,
        "zero_compatible": True,
    }
    monkeypatch.setattr(closure, "check_joint_subset_feasibility", lambda *_args: "INFEASIBLE")
    monkeypatch.setattr(
        closure,
        "diagnose_joint_unsat_core",
        lambda *_args, **_kwargs: {
            "status": "INFEASIBLE_CORE_SHRINK_TIMEOUT",
            "shrunk_unsat_core_edges": [list(left), list(right)],
            "raw_unsat_core_edges": [list(left), list(right)],
            "diagnosis_timed_out": True,
        },
    )

    result = closure.confirm_pair_with_cp_sat(row, {left: [], right: []})

    assert result["exact_two_edge_core_confirmed"] is False
    assert result["confirmation_complete"] is False


def test_max_solve_records_objective_bound_and_proof():
    from k16_router.joint_conflict_core import (
        ConflictCoreConfig,
        enumerate_max_assignable_witnesses,
    )

    edges = [(0, 1), (2, 3)]
    options = {
        edges[0]: [_option(edges[0], "left", vertices={(1, 1)})],
        edges[1]: [_option(edges[1], "right", vertices={(2, 2)})],
    }
    result = enumerate_max_assignable_witnesses(
        edges,
        options,
        ConflictCoreConfig(time_limit_seconds=1, num_workers=1),
        max_witnesses=1,
    )

    assert result["status"] == "OPTIMAL"
    assert result["objective_value"] == 2
    assert result["best_objective_bound"] == 2
    assert result["maximum_proven"] is True


def test_geometric_k4_diagonal_pairs_are_derived_not_hardcoded():
    from k16_router.joint_pair_core_closure import derive_geometric_diagonal_pairs
    from k16_router.problem import GRID_COORDS

    groups = [(0, 1, 4, 5), (2, 3, 6, 7), (8, 9, 12, 13), (10, 11, 14, 15)]
    edges = [pair for group in groups for pair in combinations(group, 2)]

    result = derive_geometric_diagonal_pairs(edges, GRID_COORDS)

    assert result == [
        ((0, 5), (1, 4)),
        ((2, 7), (3, 6)),
        ((8, 13), (9, 12)),
        ((10, 15), (11, 14)),
    ]


def test_checkpoint_round_trip_preserves_canonical_fingerprint(tmp_path):
    from k16_router.joint_pair_core_closure import (
        canonical_option_fingerprint,
        load_guided_pool_checkpoint,
        write_guided_pool_checkpoint,
    )

    edge = (0, 1)
    option = _option(
        edge,
        "checkpoint",
        vertices={(5, 5)},
        grid_edges={((5, 5), (6, 5))},
        ports=("n0_N0",),
    )
    path = tmp_path / "checkpoint.jsonl"
    write_guided_pool_checkpoint(
        path,
        candidate_id=7,
        edge_set_hash="hash",
        options_by_edge={edge: [option]},
        base_options_by_edge={edge: [option]},
        checkpoint_binding={
            "stage6d8_run_id": "run-8",
            "stage6d8_summary_sha256": "abc",
            "source_fingerprint_sha256": "def",
        },
    )

    loaded = load_guided_pool_checkpoint(path, candidate_id=7)

    assert canonical_option_fingerprint(loaded[edge][0]) == canonical_option_fingerprint(option)
    row = json.loads(path.read_text().splitlines()[0])
    assert row["checkpoint_binding"]["stage6d8_run_id"] == "run-8"
    assert row["checkpoint_binding"]["source_fingerprint_sha256"] == "def"


def test_checkpoint_round_trip_restores_route_option_for_detailed_gate(tmp_path):
    from dataclasses import replace

    from k16_router.joint_pair_core_closure import (
        load_guided_pool_checkpoint,
        write_guided_pool_checkpoint,
    )
    from k16_router.route_generation import RouteOption
    from k16_router.terminal import Port

    edge = (0, 1)
    start = Port(port_id="n0_E0", node=0, side="E", coord=(1, 0))
    end = Port(port_id="n1_W0", node=1, side="W", coord=(9, 0))
    route = RouteOption(
        edge=edge,
        start_port=start,
        end_port=end,
        polyline=((0, 0), (10, 0)),
        grid_edges={((0, 0), (1, 0))},
        grid_vertices={(1, 0)},
        used_ports=(start.port_id, end.port_id),
        length=10,
        bend_count=0,
        outside_penalty=0,
        score=10,
        legality_report={"valid": True},
        resource_polyline=((0, 0), (10, 0)),
        route_family="TEST_CHECKPOINT",
    )
    option = replace(_option(edge, "with_route", vertices={(1, 0)}), route_option=route)
    path = tmp_path / "route_checkpoint.jsonl"
    write_guided_pool_checkpoint(
        path,
        candidate_id=1,
        edge_set_hash="hash",
        options_by_edge={edge: [option]},
        base_options_by_edge={edge: [option]},
    )

    loaded = load_guided_pool_checkpoint(path, candidate_id=1)[edge][0]

    assert loaded.route_option is not None
    assert loaded.route_option.start_port.node == 0
    assert loaded.route_option.end_port.node == 1
    assert loaded.route_option.resource_polyline == ((0, 0), (10, 0))
    assert loaded.route_option.route_family == "TEST_CHECKPOINT"


def test_checkpoint_binding_mismatch_is_rejected(tmp_path):
    import pytest

    from k16_router.joint_pair_core_closure import (
        load_guided_pool_checkpoint,
        write_guided_pool_checkpoint,
    )

    edge = (0, 1)
    option = _option(edge, "bound")
    path = tmp_path / "bound.jsonl"
    write_guided_pool_checkpoint(
        path,
        candidate_id=1,
        edge_set_hash="hash",
        options_by_edge={edge: [option]},
        base_options_by_edge={edge: [option]},
        checkpoint_binding={"stage6d8_run_id": "run-a"},
    )

    with pytest.raises(ValueError, match="GUIDED_CHECKPOINT_BINDING_MISMATCH"):
        load_guided_pool_checkpoint(
            path,
            candidate_id=1,
            expected_checkpoint_binding={"stage6d8_run_id": "run-b"},
        )


def test_witness_conditioned_bundle_is_pair_and_background_compatible():
    from k16_router.joint_pair_core_closure import (
        PairCoreClosureConfig,
        canonical_option_fingerprint,
        generate_witness_conditioned_pair_bundles,
    )

    left, right, background_edge = (0, 1), (2, 3), (4, 5)
    left_option = _option(left, "left", vertices={(1, 1)})
    right_option = _option(right, "right", vertices={(2, 2)})
    background = _option(background_edge, "background", vertices={(9, 9)})
    pools = {left: [left_option], right: [right_option]}
    witness = {
        "witness_id": "anchor",
        "selected_edge_count": 2,
        "assigned_edges": [list(right), list(background_edge)],
        "selected_joint_option_ids": {
            "(2,3)": right_option.joint_option_id,
            "(4,5)": background.joint_option_id,
        },
        "selected_option_fingerprints": {
            "(2,3)": canonical_option_fingerprint(right_option),
            "(4,5)": canonical_option_fingerprint(background),
        },
    }

    result = generate_witness_conditioned_pair_bundles(
        (left, right),
        [witness],
        {left: [], right: [right_option], background_edge: [background]},
        PairCoreClosureConfig(max_pair_bundles_per_pair=4),
        option_provider=lambda edge, _avoid, _context: pools.get(edge, []),
    )

    assert result["pair_bundle_count"] >= 1
    assert all(row["pair_compatible"] for row in result["bundles"])
    assert all(row["background_compatible"] for row in result["bundles"])


def test_shared_cap_protects_witness_and_has_exact_accounting():
    from k16_router.joint_pair_core_closure import (
        canonical_option_fingerprint,
        curate_shared_guided_cap,
    )

    edge = (0, 1)
    base = _option(edge, "base", vertices={(0, 0)})
    old_protected = _option(edge, "old_protected", vertices={(1, 0)}, pressure=100)
    old_other = _option(edge, "old_other", vertices={(2, 0)}, pressure=100)
    new_a = _option(edge, "new_a", vertices={(3, 0)}, pressure=1)
    new_b = _option(edge, "new_b", vertices={(4, 0)}, pressure=1)

    result = curate_shared_guided_cap(
        [edge],
        {edge: [base]},
        {edge: [base, old_protected, old_other]},
        {edge: [new_a, new_b]},
        max_guided_options_per_edge=2,
        protected_fingerprints={canonical_option_fingerprint(old_protected)},
        stage6d9_priority={canonical_option_fingerprint(new_a): 10},
    )
    row = result["option_retention"][0]
    retained = {
        canonical_option_fingerprint(option)
        for option in result["curated_options_by_edge"][edge]
    }

    assert canonical_option_fingerprint(base) in retained
    assert canonical_option_fingerprint(old_protected) in retained
    assert canonical_option_fingerprint(new_a) in retained
    assert row["novel_before_cap"] == row["retained_after_cap"] + row["dropped_by_cap"]
    assert row["retained_after_cap"] == 2


def test_shared_guided_cap_cannot_be_configured_above_40():
    import pytest

    from k16_router.joint_pair_core_closure import curate_shared_guided_cap

    with pytest.raises(ValueError, match="SHARED_GUIDED_CAP_MUST_BE_0_TO_40"):
        curate_shared_guided_cap(
            [(0, 1)],
            {(0, 1): []},
            {(0, 1): []},
            {(0, 1): []},
            max_guided_options_per_edge=41,
        )


def test_stage6d8_and_stage6d9_additions_share_one_40_option_cap():
    from k16_router.joint_pair_core_closure import (
        canonical_option_fingerprint,
        curate_shared_guided_cap,
    )

    edge = (0, 1)
    base = _option(edge, "base")
    stage8_additions = [
        _option(edge, f"d8_{index}", vertices={(index + 1, 0)}, pressure=100)
        for index in range(30)
    ]
    stage9_additions = [
        _option(edge, f"d9_{index}", vertices={(index + 101, 0)}, pressure=1)
        for index in range(20)
    ]
    protected = canonical_option_fingerprint(stage8_additions[0])

    result = curate_shared_guided_cap(
        [edge],
        {edge: [base]},
        {edge: [base, *stage8_additions]},
        {edge: stage9_additions},
        max_guided_options_per_edge=40,
        protected_fingerprints={protected},
    )
    row = result["option_retention"][0]
    retained = result["curated_options_by_edge"][edge]

    assert len(retained) == 41
    assert row["novel_before_cap"] == 50
    assert row["retained_after_cap"] == 40
    assert row["dropped_by_cap"] == 10
    assert protected in {canonical_option_fingerprint(option) for option in retained}


def test_solve_fields_do_not_call_feasible_lower_bound_a_maximum():
    from k16_router.joint_pair_core_closure import solve_result_fields

    fields = solve_result_fields(
        {
            "status": "FEASIBLE",
            "objective_value": 27,
            "best_objective_bound": 30,
            "maximum_assignable_edge_count": 27,
            "maximum_proven": False,
        },
        edge_count=30,
    )

    assert fields["guided_maximum_proven"] is False
    assert fields["guided_timeout"] is True
    assert fields["guided_objective_value"] == 27
    assert fields["guided_best_objective_bound"] == 30


def test_missing_objective_bound_does_not_prove_feasible_lower_bound():
    from k16_router.joint_pair_core_closure import solve_result_fields

    fields = solve_result_fields(
        {
            "status": "FEASIBLE",
            "objective_value": 27,
            "maximum_assignable_edge_count": 27,
            "maximum_proven": False,
        },
        edge_count=30,
    )

    assert fields["guided_best_objective_bound"] is None
    assert fields["guided_maximum_proven"] is False
    assert fields["guided_timeout"] is True


def test_infeasible_detailed_pseudo_report_is_not_a_strict_verifier_invocation():
    from k16_router.joint_skeleton_connector_assignment import run_joint_then_detailed

    edge = (0, 1)
    result = run_joint_then_detailed(
        [edge],
        {edge: [_option(edge, "only", vertices={(1, 1)})]},
        detailed_solver=lambda _selected: {
            "status": "INFEASIBLE",
            "verify_report": {"is_legal": False, "violations": [{"type": "solver_status"}]},
        },
    )

    assert result["full_detailed_tested"] is True
    assert result["strict_verifier_invoked"] is False
    assert result["strict_verify_is_legal"] is False


def test_runner_cli_propagates_all_bounded_controls():
    from experiments.close_residual_joint_pair_cores import parse_args

    args = parse_args(
        [
            "--candidate-count", "2",
            "--max-edge-set-witnesses", "20",
            "--max-option-witnesses-per-edge-set", "2",
            "--max-anchor-witnesses-per-pair", "6",
            "--max-pair-bundles-per-pair", "80",
            "--max-guided-options-per-edge", "40",
            "--time-limit-seconds", "30",
            "--random-seed", "9",
        ]
    )

    assert args.max_edge_set_witnesses == 20
    assert args.max_option_witnesses_per_edge_set == 2
    assert args.max_anchor_witnesses_per_pair == 6
    assert args.max_pair_bundles_per_pair == 80
    assert args.max_guided_options_per_edge == 40
    assert args.random_seed == 9


def test_tiny_smoke_writes_required_artifacts(tmp_path):
    from experiments.close_residual_joint_pair_cores import (
        REQUIRED_OUTPUTS,
        run_pair_core_closure,
    )

    result = run_pair_core_closure(output_dir=tmp_path, smoke=True)

    assert result["run_complete"] is True
    assert result["compatible_option_pairs"] == 1
    assert all((tmp_path / name).exists() for name in REQUIRED_OUTPUTS)
    assert json.loads((tmp_path / "summary.json").read_text())["smoke"] is True


def test_guided_replay_regression_aborts_runner(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import experiments.close_residual_joint_pair_cores as runner

    d8 = tmp_path / "d8"
    d8.mkdir()
    macro = tmp_path / "macro.jsonl"
    template = tmp_path / "templates.jsonl"
    template.write_text("{}\n", encoding="utf-8")
    candidate = {
        "candidate_id": 0,
        "edge_set_hash": "edge-hash",
        "edge_list": [[0, 1]],
    }
    macro.write_text(json.dumps(candidate) + "\n", encoding="utf-8")
    (d8 / "summary.json").write_text('{"stage": "6D.8"}', encoding="utf-8")
    (d8 / "run_metadata.json").write_text(
        json.dumps(
            {
                "run_complete": True,
                "run_id": "d8-run",
                "macro_feasible_file": str(macro),
                "template_file": str(template),
                "max_core_options_per_edge": 40,
                "max_routes_per_edge": 20,
                "time_limit_seconds": 1,
            }
        ),
        encoding="utf-8",
    )
    (d8 / "guided_joint_trials.jsonl").write_text(
        json.dumps(
            {
                "candidate_id": 0,
                "edge_set_hash": "edge-hash",
                "guided_max_assignable": 1,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    for name in (
        "targeted_joint_options.jsonl",
        "core_edge_pair_conflicts.jsonl",
    ):
        (d8 / name).write_text("", encoding="utf-8")
    (d8 / "joint_conflict_graph_summary.json").write_text(
        '{"candidate_graphs": []}', encoding="utf-8"
    )
    monkeypatch.setattr(
        runner.macro_routing,
        "build_actual_derived_routing_config",
        lambda **_kwargs: SimpleNamespace(),
    )
    monkeypatch.setattr(runner, "build_terminal_boxes", lambda *_args: {})
    monkeypatch.setattr(
        runner,
        "generate_joint_options_for_layer",
        lambda *_args, **_kwargs: ({(0, 1): []}, []),
    )
    monkeypatch.setattr(
        runner,
        "_reconstruct_stage6d8_pool",
        lambda **_kwargs: {
            "guided_options_by_edge": {(0, 1): []},
            "fingerprint_match": True,
            "source": "TEST",
        },
    )
    monkeypatch.setattr(
        runner,
        "enumerate_guided_witnesses",
        lambda *_args, **_kwargs: {
            "status": "OPTIMAL",
            "objective_value": 0,
            "best_objective_bound": 0,
            "maximum_assignable_edge_count": 0,
            "maximum_proven": True,
            "witnesses": [],
        },
    )

    result = runner.run_pair_core_closure(
        stage6d8_dir=d8,
        candidate_count=1,
        output_dir=tmp_path / "out",
        time_limit_seconds=1,
    )

    assert result["run_complete"] is False
    assert result["main_bottleneck_conclusion"] == "GUIDED_REPLAY_REGRESSION"
    manifest = json.loads((tmp_path / "out" / "run_manifest.json").read_text())
    assert manifest["run_complete"] is False
