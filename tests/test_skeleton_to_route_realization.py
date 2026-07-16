from __future__ import annotations

import json
from types import SimpleNamespace

from k16_router.problem import GRID_COORDS


def test_stage6d4_experiment_scripts_import():
    import experiments.calibrate_skeleton_constrained_routing as calibration
    import experiments.diagnose_skeleton_to_route_realization as diagnostics
    import experiments.extract_actual_derived_skeleton_templates as templates
    import experiments.route_actual_derived_macro_feasible_candidates as route_macro

    assert calibration.verify_selected_route_options
    assert diagnostics.run_diagnostics
    assert templates.write_templates_from_actual_skeletons
    assert route_macro.build_actual_derived_routing_config


def test_calibration_edge_key_normalization():
    from experiments import calibrate_skeleton_constrained_routing as calibration

    assert calibration.normalize_edge_key((1, 0)) == (0, 1)
    assert calibration.normalize_edge_key([0, 5]) == (0, 5)
    assert calibration.normalize_edge_key("(7,2)") == (2, 7)


def test_actual_skeletons_cover_known_good_layers():
    from experiments import calibrate_skeleton_constrained_routing as calibration

    layers = calibration.read_jsonl(calibration.DEFAULT_KNOWN_GOOD)
    actual_skeletons = calibration.read_jsonl(calibration.DEFAULT_ACTUAL_SKELETONS)
    index = calibration.build_selected_skeleton_index(actual_skeletons)
    by_layer_and_edge = calibration.build_selected_skeletons_by_layer_and_edge(layers, index)

    selected_count = 0
    missing_count = 0
    for layer_index, layer in enumerate(layers):
        edges = [tuple(edge) for edge in layer["edge_list"]]
        selected, missing = calibration.select_actual_skeletons_for_layer(
            layer,
            layer_index,
            edges,
            index,
            actual_skeleton_file_empty=not actual_skeletons,
            template_file_empty=False,
        )
        selected_count += len(selected)
        missing_count += len(missing)

    assert len(layers) == 8
    assert selected_count == 240
    assert missing_count == 0
    assert sum(len(layer["selected"]) for layer in by_layer_and_edge.values()) == 240
    assert all(not layer["missing"] for layer in by_layer_and_edge.values())


def test_layer_specific_skeleton_wins_when_d4_layers_share_edge_set_hash():
    from experiments import calibrate_skeleton_constrained_routing as calibration

    shared_hash = "(0,1)"
    rows = [
        {"calibration_layer_id": 1, "edge_set_hash": shared_hash, "edge": [0, 1], "skeleton_id": "layer_1"},
        {"calibration_layer_id": 3, "edge_set_hash": shared_hash, "edge": [0, 1], "skeleton_id": "layer_3"},
    ]
    index = calibration.build_selected_skeleton_index(rows)
    layer = {"layer_id": 3, "edge_set_hash": shared_hash, "edge_list": [[0, 1]]}

    selected, missing = calibration.select_actual_skeletons_for_layer(
        layer,
        0,
        [(0, 1)],
        index,
        source_file="known_good.jsonl",
    )

    assert missing == {}
    assert selected[(0, 1)]["skeleton_id"] == "layer_3"


def test_calibration_verifier_gets_terminal_boxes_not_config(tmp_path, monkeypatch):
    from experiments import calibrate_skeleton_constrained_routing as calibration

    edge_hash = "(0,1)"
    known_file = tmp_path / "known.jsonl"
    known_file.write_text(
        json.dumps(
            {
                "layer_id": 0,
                "edge_set_hash": edge_hash,
                "edge_list": [[0, 1]],
                "verify_is_legal": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    actual_file = tmp_path / "actual.jsonl"
    actual_file.write_text(
        json.dumps(
            {
                "calibration_layer_id": 0,
                "edge_set_hash": edge_hash,
                "edge": [0, 1],
                "skeleton_id": "actual_test",
                "skeleton_template_id": "actual_template",
                "full_route_points_ordered": [[0, 1], [0, -3], [8, -3], [8, 0], [9, 0]],
                "start_port_id": "n0_N0",
                "end_port_id": "n1_W0",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    template_file = tmp_path / "templates.jsonl"
    template_file.write_text(json.dumps({"template_id": "actual_template"}) + "\n", encoding="utf-8")

    def fake_generate(edges, coords, terminal_boxes, config, *, candidate_diagnostics=None, **kwargs):
        assert terminal_boxes
        assert all(hasattr(box, "node") for box in terminal_boxes.values())
        if candidate_diagnostics is not None:
            candidate_diagnostics["edges"] = [
                {
                    "edge": [0, 1],
                    "raw_selected_skeleton_candidate_count": 1,
                    "final_selected_skeleton_candidate_count": 1,
                    "raw_actual_replay_candidate_count": 1,
                    "final_actual_replay_candidate_count": 1,
                    "selected_skeleton_candidate_failure_reason": "OK",
                    "actual_replay_candidate_failure_reason": "OK",
                }
            ]
        return {(0, 1): []}

    def fake_solve(edges, route_options, config, *, terminal_boxes=None, coords=None, **kwargs):
        assert terminal_boxes
        assert all(hasattr(box, "node") for box in terminal_boxes.values())
        return {"status": "OPTIMAL", "selected_route_options": [{"edge": (0, 1), "route_option": object()}]}

    def fake_verify(selected_routes, *, terminal_boxes=None, coords=None, config=None, layer_edges=None):
        assert selected_routes
        assert terminal_boxes
        assert all(hasattr(box, "node") for box in terminal_boxes.values())
        assert layer_edges == [(0, 1)]
        return {"is_legal": True, "violation_count": 0, "violations": [], "selected_route_count": 1}

    monkeypatch.setattr(calibration, "generate_route_options_for_layer", fake_generate)
    monkeypatch.setattr(calibration, "solve_route_options", fake_solve)
    monkeypatch.setattr(calibration, "verify_selected_route_options", fake_verify)

    summary = calibration.run_calibration(
        known_good_layers_file=known_file,
        actual_skeletons_file=actual_file,
        template_file=template_file,
        output_dir=tmp_path / "out",
        selected_skeleton_mapping_mode="actual_direct",
    )

    assert summary["skeleton_constrained_strict_legal_count"] == 1
    assert summary["actual_replay_edges_with_candidate"] == 1


def _ordered_actual_skeleton_record(edge=(0, 1)):
    return {
        "edge": list(edge),
        "source_edge": list(edge),
        "normalized_edge": sorted(list(edge)),
        "start_port_id": "n0_N0",
        "end_port_id": "n1_W0",
        "source_file": "synthetic_known_good.json",
        "source_layer_uid": "synthetic_known_good.json|0|edge_hash",
        "full_route_points_ordered": [[0, 1], [0, -3], [8, -3], [8, 0], [9, 0]],
        "full_route_segments_ordered": [[[0, 1], [0, -3]], [[0, -3], [8, -3]], [[8, -3], [8, 0]], [[8, 0], [9, 0]]],
        "body_vertices": [[0, -3], [1, -3], [2, -3], [3, -3], [4, -3], [5, -3], [6, -3], [7, -3], [8, -3]],
        "body_grid_edges": [
            [[0, -3], [1, -3]],
            [[1, -3], [2, -3]],
            [[2, -3], [3, -3]],
            [[3, -3], [4, -3]],
            [[4, -3], [5, -3]],
            [[5, -3], [6, -3]],
            [[6, -3], [7, -3]],
            [[7, -3], [8, -3]],
        ],
        "funnel_vertices": [[0, -3], [1, -3], [7, -3], [8, -3]],
        "body_entry_vertex": [0, -3],
        "body_exit_vertex": [8, -3],
        "ordered_body_waypoints": [[0, -3], [4, -3], [8, -3]],
        "ordered_body_segments": [[[0, -3], [4, -3]], [[4, -3], [8, -3]]],
        "skeleton_polyline_points": [[0, -3], [4, -3], [8, -3]],
        "skeleton_direction_sequence": ["E", "E"],
        "skeleton_source": "actual_derived",
        "outer_lane_used": False,
        "skeleton_family": "ACTUAL_TEST",
        "skeleton_id": "actual_test_replay",
    }


def test_ordered_skeleton_can_be_extracted_from_known_route():
    from experiments import calibrate_body_skeleton_oracle as calibration

    route_option = SimpleNamespace(
        edge=(0, 1),
        resource_polyline=((0, 0), (0, -3), (4, -3), (8, -3), (10, -3), (10, 0)),
        polyline=((0, -3), (4, -3), (8, -3), (10, -3)),
        route_family="KNOWN_ROUTE",
        body_vertices={(0, -3), (1, -3), (2, -3), (3, -3), (4, -3), (5, -3), (6, -3), (7, -3), (8, -3)},
        body_grid_edges={((i, -3), (i + 1, -3)) for i in range(8)},
        terminal_stub_vertices={(0, 0), (10, 0)},
        terminal_adjacent_vertices=set(),
        body_entry_vertex=(0, -3),
        body_exit_vertex=(8, -3),
        length=16,
        bend_count=2,
        outer_lane_used=False,
    )

    skeleton = calibration.extract_actual_body_skeleton((0, 1), route_option, GRID_COORDS)

    assert skeleton.ordered_body_waypoints == ((0, -3), (1, -3), (2, -3), (3, -3), (4, -3), (5, -3), (6, -3), (7, -3), (8, -3))
    assert skeleton.skeleton_polyline_points[0] == (0, -3)
    assert skeleton.skeleton_polyline_points[-1] == (8, -3)
    assert skeleton.skeleton_direction_sequence == ("E",)
    assert skeleton.skeleton_source == "actual_derived"
    assert skeleton.full_route_points_ordered == route_option.polyline
    assert skeleton.full_route_segments_ordered
    assert skeleton.full_route_grid_edges
    assert skeleton.full_route_grid_vertices


def test_actual_skeleton_entry_exit_follow_ordered_u_route_not_shared_bend_metadata():
    from experiments import calibrate_body_skeleton_oracle as calibration

    route_option = SimpleNamespace(
        edge=(11, 14),
        resource_polyline=((31, 20), (33, 20), (33, 33), (20, 33), (20, 31)),
        polyline=((31, 20), (33, 20), (33, 33), (20, 33), (20, 31)),
        grid_vertices=set(),
        terminal_stub_vertices={(31, 20), (32, 20), (20, 31), (20, 32)},
        terminal_adjacent_vertices={(33, 20), (33, 21), (20, 33), (21, 33)},
        body_vertices={
            *((33, y) for y in range(22, 34)),
            *((x, 33) for x in range(22, 33)),
        },
        body_grid_edges=set(),
        body_entry_vertex=(33, 33),
        body_exit_vertex=(33, 33),
        route_family="OUTER_U",
        length=30,
        bend_count=2,
        outer_lane_used=True,
    )

    skeleton = calibration.extract_actual_body_skeleton((11, 14), route_option, GRID_COORDS)

    assert skeleton.body_entry_vertex == (33, 22)
    assert skeleton.body_exit_vertex == (22, 33)


def test_actual_replay_route_reconstructs_source_route():
    from k16_router import route_generation as rg
    from k16_router.terminal import build_terminal_boxes

    selected_skeleton = _ordered_actual_skeleton_record()
    config = rg.CandidateRouteConfig(
        enable_body_skeleton_assignment=True,
        enable_skeleton_constrained_routing=True,
        max_routes_per_edge=8,
        preserve_selected_skeleton_candidates_in_pruning=True,
        min_skeleton_candidates_per_edge=1,
    )
    terminal_boxes = build_terminal_boxes(GRID_COORDS, [(0, 1)], config)

    options = rg.generate_route_options_for_layer(
        [(0, 1)],
        GRID_COORDS,
        terminal_boxes,
        config,
        selected_body_skeleton_by_edge_override={(0, 1): selected_skeleton},
    )
    replay_options = [option for option in options[(0, 1)] if option.skeleton_realization_family == "SKELETON_REALIZATION_ACTUAL_REPLAY"]

    assert replay_options
    assert replay_options[0].polyline == tuple(tuple(point) for point in selected_skeleton["full_route_points_ordered"])
    assert replay_options[0].follows_selected_skeleton
    assert replay_options[0].replay_from_source_route
    assert replay_options[0].actual_replay_exact
    assert replay_options[0].start_port.port_id == "n0_N0"
    assert replay_options[0].end_port.port_id == "n1_W0"


def test_make_actual_replay_route_option_uses_exact_saved_route():
    from k16_router import route_generation as rg
    from k16_router.terminal import build_terminal_boxes

    selected_skeleton = _ordered_actual_skeleton_record()
    selected_skeleton["full_route_points_ordered"] = [[0, 1], [0, -3], [0, -3], [8, -3], [8, 0], [9, 0]]
    config = rg.CandidateRouteConfig(
        enable_body_skeleton_assignment=True,
        enable_skeleton_constrained_routing=True,
        preserve_actual_replay_candidates_in_pruning=True,
    )
    terminal_boxes = build_terminal_boxes(GRID_COORDS, [(0, 1)], config)

    replay = rg.make_actual_replay_route_option(
        selected_skeleton,
        (0, 1),
        config,
        terminal_boxes=terminal_boxes,
    )

    assert replay is not None
    assert replay.skeleton_realization_family == "SKELETON_REALIZATION_ACTUAL_REPLAY"
    assert replay.actual_replay_exact
    assert replay.polyline == ((0, 1), (0, -3), (8, -3), (8, 0), (9, 0))


def test_template_generated_skeleton_realization_returns_manhattan_candidate():
    from k16_router import route_generation as rg
    from k16_router.terminal import build_terminal_boxes

    selected_skeleton = {
        "edge": [0, 1],
        "skeleton_id": "template_generated_test",
        "skeleton_family": "ACTUAL_DERIVED_TEST",
        "skeleton_template_id": "template_generated",
        "body_channel_lane_id": "lane",
        "body_entry_vertex": [0, -3],
        "body_exit_vertex": [8, -3],
        "ordered_body_waypoints": [[0, -3], [4, -3], [8, -3]],
        "skeleton_polyline_points": [[0, -3], [4, -3], [8, -3]],
        "body_vertices": [[0, -3], [4, -3], [8, -3]],
        "body_grid_edges": [[[0, -3], [4, -3]], [[4, -3], [8, -3]]],
        "skeleton_source": "actual_derived",
    }
    config = rg.CandidateRouteConfig(
        enable_body_skeleton_assignment=True,
        enable_skeleton_constrained_routing=True,
        preserve_selected_skeleton_candidates_in_pruning=True,
    )
    terminal_boxes = build_terminal_boxes(GRID_COORDS, [(0, 1)], config)

    options = rg.make_template_generated_skeleton_route_options(
        (0, 1),
        selected_skeleton,
        GRID_COORDS,
        terminal_boxes,
        config,
    )

    assert options
    assert options[0].skeleton_realization_family.startswith("TEMPLATE_GENERATED_SKELETON_FOLLOW")
    assert options[0].follows_selected_skeleton
    assert options[0].body_skeleton_retention
    assert options[0].grid_edges
    assert options[0].grid_vertices


def test_actual_replay_reverses_route_for_reversed_edge_orientation():
    from k16_router import route_generation as rg

    selected_skeleton = _ordered_actual_skeleton_record()
    replay = rg._actual_replay_polyline_for_edge(
        (1, 0),
        (9, 0),
        (0, 1),
        selected_skeleton,
    )

    assert replay == tuple(reversed(tuple(tuple(point) for point in selected_skeleton["full_route_points_ordered"])))
    assert rg._actual_replay_expected_port_ids((1, 0), selected_skeleton) == ("n1_W0", "n0_N0")


def test_actual_replay_candidate_is_not_pruned():
    from k16_router import route_generation as rg
    from k16_router.terminal import build_terminal_boxes

    selected_skeleton = _ordered_actual_skeleton_record()
    config = rg.CandidateRouteConfig(
        enable_body_skeleton_assignment=True,
        enable_skeleton_constrained_routing=True,
        max_routes_per_edge=1,
        preserve_selected_skeleton_candidates_in_pruning=True,
        min_skeleton_candidates_per_edge=1,
    )
    terminal_boxes = build_terminal_boxes(GRID_COORDS, [(0, 1)], config)
    diagnostics = {}

    options = rg.generate_route_options_for_layer(
        [(0, 1)],
        GRID_COORDS,
        terminal_boxes,
        config,
        candidate_diagnostics=diagnostics,
        selected_body_skeleton_by_edge_override={(0, 1): selected_skeleton},
    )

    assert len(options[(0, 1)]) == 1
    assert options[(0, 1)][0].skeleton_realization_family == "SKELETON_REALIZATION_ACTUAL_REPLAY"
    assert diagnostics["edges"][0]["raw_actual_replay_candidate_count"] == 1
    assert diagnostics["edges"][0]["final_actual_replay_candidate_count"] == 1


def test_source_layer_uid_prevents_layer_id_collision():
    from experiments import calibrate_skeleton_constrained_routing as calibration

    rows = [
        {"calibration_layer_id": 0, "edge_set_hash": "hash_b", "edge": [0, 1], "skeleton_id": "skeleton_b"},
        {"calibration_layer_id": 0, "edge_set_hash": "hash_a", "edge": [0, 1], "skeleton_id": "skeleton_a"},
    ]
    index = calibration.build_selected_skeleton_index(rows)
    selected, missing = calibration.select_actual_skeletons_for_layer(
        {"layer_id": 0, "edge_set_hash": "hash_b", "edge_list": [[0, 1]]},
        0,
        [(0, 1)],
        index,
    )

    assert not missing
    assert selected[(0, 1)]["skeleton_id"] == "skeleton_b"
    assert index["stats"]["layer_uid_collision_count"] >= 1


def test_saved_route_enrichment_supplies_replay_geometry(tmp_path):
    from experiments import calibrate_skeleton_constrained_routing as calibration

    edge_hash = calibration.edge_set_hash_for_edges([(0, 1)])
    known_file = tmp_path / "known_good_layers.jsonl"
    known_file.write_text(json.dumps({"layer_id": 0, "edge_list": [[0, 1]], "edge_set_hash": edge_hash}) + "\n", encoding="utf-8")
    legal_dir = tmp_path / "legal_layers"
    legal_dir.mkdir()
    (legal_dir / "layer_0.json").write_text(
        json.dumps(
            {
                "edge_list": [[0, 1]],
                "selected_routes": [
                    {
                        "edge": [0, 1],
                        "route_index": 7,
                        "start_port": "n0_N0",
                        "end_port": "n1_W0",
                        "polyline": [[0, 1], [0, -3], [8, -3], [8, 0], [9, 0]],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    layer = calibration.read_jsonl(known_file)[0]
    index = calibration.build_selected_skeleton_index(
        [{"calibration_layer_id": 0, "edge_set_hash": edge_hash, "edge": [0, 1], "skeleton_id": "legacy_without_route"}]
    )
    saved = calibration.build_saved_route_index([layer], known_file)
    selected, missing = calibration.select_actual_skeletons_for_layer(layer, 0, [(0, 1)], index, saved_route_index=saved, source_file=known_file)

    assert not missing
    assert selected[(0, 1)]["full_route_points_ordered"]
    assert selected[(0, 1)]["start_port_id"] == "n0_N0"
    assert selected[(0, 1)]["end_port_id"] == "n1_W0"


def test_replay_failure_diagnosis_distinguishes_causes():
    from experiments import calibrate_skeleton_constrained_routing as calibration

    base = {
        "layer": {"layer_id": 0, "edge_list": [[0, 1]]},
        "layer_index": 0,
        "edge": (0, 1),
        "source_file": "known.jsonl",
    }
    missing_route = calibration.diagnose_replay_failure(
        **base,
        skeleton={"skeleton_id": "s0"},
        report={},
        reason="SELECTED_SKELETON_REALIZATION_FAILED_LEGALITY",
    )
    missing_port = calibration.diagnose_replay_failure(
        **base,
        skeleton={"skeleton_id": "s1", "full_route_points_ordered": [[0, 1], [0, 0]]},
        report={},
        reason="SELECTED_SKELETON_REALIZATION_FAILED_LEGALITY",
    )
    legality = calibration.diagnose_replay_failure(
        **base,
        skeleton={**_ordered_actual_skeleton_record(), "start_port_id": "n0_N0", "end_port_id": "n1_W0"},
        report={"actual_replay_candidate_failure_reason": "REPLAY_LEGALITY_FILTER_FAILED"},
        reason="SELECTED_SKELETON_REALIZATION_FAILED_LEGALITY",
    )

    assert missing_route["failure_stage"] == "FULL_ROUTE_POINTS_MISSING"
    assert missing_port["failure_stage"] == "EDGE_ENDPOINT_MISMATCH"
    assert legality["failure_stage"] == "REPLAY_LEGALITY_FILTER_FAILED"


def test_actual_derived_template_preserves_ordered_waypoints(tmp_path):
    from experiments import extract_actual_derived_skeleton_templates as templates

    template = templates.template_from_actual_skeleton(_ordered_actual_skeleton_record())
    actual_file = tmp_path / "actual.jsonl"
    actual_file.write_text(json.dumps(_ordered_actual_skeleton_record()) + "\n", encoding="utf-8")
    template_file = tmp_path / "actual_derived_templates_v2.jsonl"
    templates.write_templates_from_actual_skeletons(
        actual_file,
        template_file,
        tmp_path / "summary.json",
    )

    assert template["relative_ordered_body_waypoints"] == [[0, -3], [4, -3], [8, -3]]
    assert template["relative_ordered_body_segments"] == [[[0, -3], [4, -3]], [[4, -3], [8, -3]]]
    assert template["relative_skeleton_polyline_points"] == [[0, -3], [4, -3], [8, -3]]
    assert template["skeleton_template_id"] == template["template_id"]


def test_skeleton_constrained_route_generation_creates_resourceized_candidate(tmp_path):
    from experiments import extract_actual_derived_skeleton_templates as templates
    from k16_router import route_generation as rg
    from k16_router.terminal import build_terminal_boxes

    template = templates.template_from_actual_skeleton(_ordered_actual_skeleton_record())
    template_file = tmp_path / "templates.jsonl"
    template_file.write_text(json.dumps(template) + "\n", encoding="utf-8")
    config = rg.CandidateRouteConfig(
        enable_body_skeleton_assignment=True,
        enable_skeleton_constrained_routing=True,
        enable_actual_derived_skeleton_palette=True,
        actual_derived_template_file=str(template_file),
        max_actual_derived_skeletons_per_edge=20,
        max_routes_per_edge=20,
        preserve_selected_skeleton_candidates_in_pruning=True,
        min_skeleton_candidates_per_edge=1,
    )
    terminal_boxes = build_terminal_boxes(GRID_COORDS, [(0, 1)], config)

    options = rg.generate_route_options_for_layer([(0, 1)], GRID_COORDS, terminal_boxes, config)
    skeleton_options = [option for option in options[(0, 1)] if option.follows_selected_skeleton]

    assert skeleton_options
    assert skeleton_options[0].skeleton_realization_family in {
        "ACTUAL_DERIVED_SKELETON_FOLLOW",
        "SKELETON_REALIZATION_DIRECT",
        "SKELETON_REALIZATION_DOGLEG_ENTRY",
        "SKELETON_REALIZATION_DOGLEG_EXIT",
        "SKELETON_REALIZATION_STAGGERED_ENTRY",
        "SKELETON_REALIZATION_STAGGERED_EXIT",
    } or skeleton_options[0].skeleton_realization_family.startswith("TEMPLATE_GENERATED_SKELETON_FOLLOW")
    assert skeleton_options[0].body_skeleton_id
    assert skeleton_options[0].skeleton_template_id == template["template_id"]
    assert skeleton_options[0].grid_edges
    assert skeleton_options[0].grid_vertices


def test_pruning_preserves_selected_skeleton_candidate(tmp_path):
    from experiments import extract_actual_derived_skeleton_templates as templates
    from k16_router import route_generation as rg
    from k16_router.terminal import build_terminal_boxes

    template = templates.template_from_actual_skeleton(_ordered_actual_skeleton_record())
    template_file = tmp_path / "templates.jsonl"
    template_file.write_text(json.dumps(template) + "\n", encoding="utf-8")
    config = rg.CandidateRouteConfig(
        enable_body_skeleton_assignment=True,
        enable_skeleton_constrained_routing=True,
        enable_actual_derived_skeleton_palette=True,
        actual_derived_template_file=str(template_file),
        max_actual_derived_skeletons_per_edge=20,
        max_routes_per_edge=2,
        preserve_selected_skeleton_candidates_in_pruning=True,
        min_skeleton_candidates_per_edge=1,
        skeleton_candidate_score_bonus=-500,
    )
    terminal_boxes = build_terminal_boxes(GRID_COORDS, [(0, 1)], config)
    diagnostics = {}

    options = rg.generate_route_options_for_layer([(0, 1)], GRID_COORDS, terminal_boxes, config, candidate_diagnostics=diagnostics)

    assert any(option.follows_selected_skeleton for option in options[(0, 1)])
    edge_report = diagnostics["edges"][0]
    assert edge_report["raw_selected_skeleton_candidate_count"] >= 1
    assert edge_report["final_selected_skeleton_candidate_count"] >= 1
    assert edge_report["selected_skeleton_candidate_failure_reason"] == "OK"


def test_selected_skeleton_override_reaches_route_generation(tmp_path):
    from experiments import extract_actual_derived_skeleton_templates as templates
    from k16_router import route_generation as rg
    from k16_router.terminal import build_terminal_boxes

    selected_skeleton = _ordered_actual_skeleton_record()
    selected_skeleton["skeleton_id"] = "actual_direct_test"
    selected_skeleton["skeleton_template_id"] = "actual_direct_template"
    template = templates.template_from_actual_skeleton(selected_skeleton)
    template_file = tmp_path / "templates.jsonl"
    template_file.write_text(json.dumps(template) + "\n", encoding="utf-8")
    config = rg.CandidateRouteConfig(
        enable_body_skeleton_assignment=True,
        enable_skeleton_constrained_routing=True,
        enable_actual_derived_skeleton_palette=False,
        actual_derived_template_file=str(template_file),
        max_routes_per_edge=2,
        preserve_selected_skeleton_candidates_in_pruning=True,
        min_skeleton_candidates_per_edge=1,
        skeleton_candidate_score_bonus=-500,
    )
    terminal_boxes = build_terminal_boxes(GRID_COORDS, [(0, 1)], config)
    diagnostics = {}

    options = rg.generate_route_options_for_layer(
        [(0, 1)],
        GRID_COORDS,
        terminal_boxes,
        config,
        candidate_diagnostics=diagnostics,
        selected_body_skeleton_by_edge_override={(0, 1): selected_skeleton},
    )

    assert any(option.follows_selected_skeleton for option in options[(0, 1)])
    assert diagnostics["edges"][0]["selected_skeleton_candidate_failure_reason"] == "OK"


def test_selected_skeleton_override_failure_is_not_reported_as_missing():
    from k16_router import route_generation as rg
    from k16_router.terminal import build_terminal_boxes

    config = rg.CandidateRouteConfig(
        enable_body_skeleton_assignment=True,
        enable_skeleton_constrained_routing=True,
        max_routes_per_edge=4,
        preserve_selected_skeleton_candidates_in_pruning=True,
    )
    terminal_boxes = build_terminal_boxes(GRID_COORDS, [(0, 1)], config)
    diagnostics = {}

    rg.generate_route_options_for_layer(
        [(0, 1)],
        GRID_COORDS,
        terminal_boxes,
        config,
        candidate_diagnostics=diagnostics,
        selected_body_skeleton_by_edge_override={(1, 0): {"skeleton_id": "missing_waypoints"}},
    )

    edge_report = diagnostics["edges"][0]
    assert edge_report["selected_skeleton_provided"] is True
    assert edge_report["selected_skeleton_candidate_failure_reason"] == "SELECTED_SKELETON_REALIZATION_FAILED_LEGALITY"


def test_template_generated_skeleton_fallback_orders_body_grid_edges():
    from k16_router import route_generation as rg
    from k16_router.terminal import build_terminal_boxes

    selected_skeleton = _ordered_actual_skeleton_record()
    selected_skeleton.pop("ordered_body_waypoints", None)
    selected_skeleton.pop("skeleton_polyline_points", None)
    selected_skeleton.pop("full_route_points_ordered", None)
    config = rg.CandidateRouteConfig(
        enable_body_skeleton_assignment=True,
        enable_skeleton_constrained_routing=True,
        preserve_selected_skeleton_candidates_in_pruning=True,
        max_template_skeleton_realization_attempts=16,
    )
    terminal_boxes = build_terminal_boxes(GRID_COORDS, [(0, 1)], config)

    options = rg.make_template_generated_skeleton_route_options((0, 1), selected_skeleton, GRID_COORDS, terminal_boxes, config)

    assert options
    assert any(option.skeleton_realization_family.startswith("TEMPLATE_GENERATED_SKELETON_FOLLOW") for option in options)


def test_template_generated_skeleton_exact_core_envelope_marks_retained_options_compliant():
    from k16_router import route_generation as rg
    from k16_router.terminal import build_terminal_boxes

    selected_skeleton = _ordered_actual_skeleton_record()
    config = rg.CandidateRouteConfig(
        enable_body_skeleton_assignment=True,
        enable_skeleton_constrained_routing=True,
        preserve_selected_skeleton_candidates_in_pruning=True,
        skeleton_envelope_policy="EXACT_CORE",
        reject_body_resource_leakage=True,
        max_template_skeleton_realization_attempts=16,
    )
    terminal_boxes = build_terminal_boxes(GRID_COORDS, [(0, 1)], config)

    options = rg.make_template_generated_skeleton_route_options((0, 1), selected_skeleton, GRID_COORDS, terminal_boxes, config)

    assert options
    assert all(option.envelope_compliant for option in options)
    assert all(option.skeleton_envelope_policy == "EXACT_CORE" for option in options)


def test_template_generated_skeleton_failure_diagnosis_is_specific():
    from k16_router import route_generation as rg
    from k16_router.terminal import build_terminal_boxes

    bad_skeleton = {
        "edge": [0, 1],
        "skeleton_id": "bad_non_manhattan",
        "skeleton_family": "DIRECT_BODY_SKELETON",
        "body_entry_vertex": [0, -3],
        "body_exit_vertex": [4, -2],
        "skeleton_polyline_points": [[0, -3], [4, -2]],
        "body_vertices": [[0, -3], [4, -2]],
    }
    config = rg.CandidateRouteConfig(
        enable_body_skeleton_assignment=True,
        enable_skeleton_constrained_routing=True,
        max_template_skeleton_realization_attempts=8,
    )
    terminal_boxes = build_terminal_boxes(GRID_COORDS, [(0, 1)], config)

    diagnosis = rg.diagnose_template_generated_skeleton_route_failure((0, 1), bad_skeleton, GRID_COORDS, terminal_boxes, config)

    assert diagnosis["failure_reason"] == "NON_MANHATTAN_SEGMENT"
    assert diagnosis["attempt_count"] >= 1


def test_fixed_node_aware_segment_router_detours_around_nonendpoint_node():
    from k16_router import route_generation as rg
    from k16_router.terminal import build_terminal_boxes

    coords = [(0, 0), (10, 0), (5, 0)]
    config = rg.CandidateRouteConfig(track_step=1)
    terminal_boxes = build_terminal_boxes(coords, [(0, 1)], config)

    variants = rg.fixed_node_aware_segment_variants(
        (0, 0),
        (10, 0),
        (0, 1),
        coords,
        terminal_boxes,
        config,
    )

    assert variants
    assert all(len(variant) > 2 for variant in variants)
    assert all(
        not any(rg._point_on_segment((5, 0), start, end) for start, end in zip(variant, variant[1:]))
        for variant in variants
    )
