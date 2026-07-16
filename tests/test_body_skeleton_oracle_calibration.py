from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

from k16_router.problem import GRID_COORDS


def _grid_edge(a, b):
    return (tuple(a), tuple(b)) if tuple(a) <= tuple(b) else (tuple(b), tuple(a))


def _fake_selected(edge, y_offset):
    start = GRID_COORDS[edge[0]]
    end = GRID_COORDS[edge[1]]
    lane_y = 100 + y_offset
    body_vertices = {(start[0], lane_y), (end[0], lane_y)}
    option = SimpleNamespace(
        edge=tuple(edge),
        route_family="FAKE_LEGAL_ROUTE",
        resource_polyline=(start, (start[0], lane_y), (end[0], lane_y), end),
        body_vertices=body_vertices,
        body_grid_edges={_grid_edge((start[0], lane_y), (end[0], lane_y))},
        terminal_stub_vertices=set(),
        terminal_adjacent_vertices=set(),
        body_entry_vertex=(start[0], lane_y),
        body_exit_vertex=(end[0], lane_y),
        outer_lane_used=False,
        length=3,
        bend_count=0,
        body_skeleton_family="",
    )
    return {"edge": tuple(edge), "route_index": 0, "route_option": option}


def test_extract_actual_body_skeleton_excludes_terminal_local_vertices():
    from experiments import calibrate_body_skeleton_oracle as calibration

    selected = _fake_selected((0, 1), 0)
    skeleton = calibration.extract_actual_body_skeleton(selected["edge"], selected["route_option"], GRID_COORDS)

    assert skeleton.edge == (0, 1)
    assert GRID_COORDS[0] not in skeleton.body_vertices
    assert GRID_COORDS[1] not in skeleton.body_vertices
    assert skeleton.body_entry_vertex == (0, 100)
    assert skeleton.body_exit_vertex == (10, 100)


def test_actual_skeleton_assignment_for_synthetic_legal_routes_feasible():
    from experiments import calibrate_body_skeleton_oracle as calibration

    selected = [_fake_selected((0, 1), 0), _fake_selected((2, 3), 10)]
    skeletons = [calibration.extract_actual_body_skeleton(item["edge"], item["route_option"], GRID_COORDS) for item in selected]

    result = calibration.assign_actual_skeletons([item["edge"] for item in selected], skeletons)

    assert result["macro_status"] == "OPTIMAL"
    assert len(result["selected_skeletons"]) == 2


def test_generated_palette_recall_can_calculate_similarity():
    from experiments import calibrate_body_skeleton_oracle as calibration

    actual = calibration.extract_actual_body_skeleton((0, 1), _fake_selected((0, 1), 0)["route_option"], GRID_COORDS)
    recall = calibration.compute_generated_palette_recall((0, 1), actual, [actual])

    assert recall["best_body_vertex_jaccard"] == 1.0
    assert recall["body_entry_match"] is True
    assert recall["has_similar_generated_skeleton"] is True


def test_summary_marks_actual_skeleton_inconsistency():
    from experiments import calibrate_body_skeleton_oracle as calibration

    summary = calibration.build_calibration_summary(
        output_dir="out",
        layer_records=[{"strict_verify_pass": True}],
        actual_assignment_results=[{"macro_status": "INFEASIBLE"}],
        palette_assignment_results=[],
        recall_records=[],
        inconsistent_layers=[],
    )

    assert summary["macro_oracle_consistency"] is False
    assert summary["main_calibration_conclusion"] == "MACRO_ORACLE_INCONSISTENT_WITH_STRICT_LEGAL_ROUTES"


def test_calibration_writes_summary_outputs(monkeypatch, tmp_path):
    from experiments import calibrate_body_skeleton_oracle as calibration
    from experiments import calibrate_known_good_layers

    candidate = calibrate_known_good_layers.build_transformed_local_layer(
        "LOCAL_30_EDGE_BENCHMARK",
        calibrate_known_good_layers.D4_TRANSFORMS["LOCAL_30_EDGE_BENCHMARK"],
    )
    legal_file = tmp_path / "known_good.jsonl"
    legal_file.write_text(json.dumps(candidate) + "\n", encoding="utf-8")

    def fake_solve(layer_edges, coords, attempt_configs):
        return {
            "status": "OPTIMAL",
            "selected_route_count": len(layer_edges),
            "selected_route_options": [_fake_selected(edge, index * 10) for index, edge in enumerate(layer_edges)],
            "verify_report": {"is_legal": True, "violation_count": 0},
            "is_legal": True,
        }

    monkeypatch.setattr(calibration, "solve_layer_with_escalation", fake_solve)

    summary = calibration.main(
        argparse.Namespace(
            known_legal_files=[legal_file],
            output_dir=tmp_path / "out",
            max_layers=1,
            max_skeletons_per_edge=2,
        )
    )

    assert summary["known_legal_layer_count"] == 1
    assert summary["strict_verify_pass_count"] == 1
    assert (tmp_path / "out" / "summary.json").exists()
    assert (tmp_path / "out" / "actual_skeletons.jsonl").exists()
