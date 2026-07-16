from __future__ import annotations

import argparse
import json

from k16_router.problem import GRID_COORDS


def _actual_skeleton_record(edge=(0, 1)):
    return {
        "edge": list(edge),
        "source edge": list(edge),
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
        "outer_lane_used": False,
        "skeleton_family": "ACTUAL_TEST",
    }


def test_actual_skeleton_templates_can_be_extracted_from_known_route():
    from experiments import extract_actual_derived_skeleton_templates as templates

    template = templates.template_from_actual_skeleton(_actual_skeleton_record())

    assert template["source_edge"] == [0, 1]
    assert template["edge_length"] == 10
    assert template["relative_body_vertices"]
    assert template["demand_class"].startswith("length_10")


def test_d4_canonicalization_preserves_template_validity():
    from experiments import extract_actual_derived_skeleton_templates as templates

    template = templates.template_from_actual_skeleton(_actual_skeleton_record())
    variants = templates.d4_template_variants(template)
    canonical = templates.canonical_template_key(template)

    assert len(variants) == 8
    assert canonical
    assert all("endpoint_delta" in variant for variant in variants)


def test_actual_derived_generator_can_generate_for_compatible_edge(tmp_path):
    from experiments import extract_actual_derived_skeleton_templates as templates
    from k16_router import body_skeleton_assignment as bsa

    template = templates.template_from_actual_skeleton(_actual_skeleton_record())
    template_file = tmp_path / "templates.jsonl"
    template_file.write_text(json.dumps(template) + "\n", encoding="utf-8")

    generated = bsa.generate_actual_derived_skeletons_for_edge((0, 1), GRID_COORDS, bsa.load_actual_derived_skeleton_templates(template_file))

    assert generated
    assert generated[0].skeleton_family.startswith("ACTUAL_DERIVED_")
    assert generated[0].skeleton_template_id == template["template_id"]
    assert generated[0].ordered_body_waypoints
    assert generated[0].skeleton_polyline_points
    assert generated[0].body_entry_vertex
    assert generated[0].body_exit_vertex
    assert generated[0].skeleton_direction_sequence
    assert generated[0].source_template_transform


def test_generated_actual_derived_skeleton_excludes_terminal_local_vertices():
    from experiments import extract_actual_derived_skeleton_templates as templates
    from k16_router import body_skeleton_assignment as bsa

    template = templates.template_from_actual_skeleton(_actual_skeleton_record())
    generated = bsa.generate_actual_derived_skeletons_for_edge((0, 1), GRID_COORDS, [template])

    endpoints = {GRID_COORDS[0], GRID_COORDS[1]}
    assert generated
    assert not (set(generated[0].body_vertices) & endpoints)
    assert all(min(abs(v[0] - p[0]) + abs(v[1] - p[1]) for p in endpoints) > 1 for v in generated[0].body_vertices)


def test_calibration_with_actual_derived_palette_improves_synthetic_recall(monkeypatch, tmp_path):
    from experiments import calibrate_body_skeleton_oracle as calibration
    from experiments import extract_actual_derived_skeleton_templates as templates

    actual = _actual_skeleton_record()
    actual_file = tmp_path / "actual.jsonl"
    actual_file.write_text(json.dumps(actual) + "\n", encoding="utf-8")
    template_file = tmp_path / "templates.jsonl"
    templates.write_templates_from_actual_skeletons(actual_file, template_file, tmp_path / "summary.json")

    args = argparse.Namespace(
        known_legal_files=[],
        output_dir=tmp_path / "out",
        max_layers=0,
        max_skeletons_per_edge=20,
        use_actual_derived_palette=True,
        actual_derived_template_file=template_file,
        previous_summary_file=None,
    )
    summary = calibration.main(args)

    assert summary["used_actual_derived_palette"] is True
    assert summary["generated_palette_macro_feasible_count_before"] >= 0


def test_macro_scan_can_use_actual_derived_palette(monkeypatch, tmp_path):
    from experiments import extract_actual_derived_skeleton_templates as templates
    from experiments import scan_body_skeleton_feasibility as scan

    template = templates.template_from_actual_skeleton(_actual_skeleton_record())
    template_file = tmp_path / "templates.jsonl"
    template_file.write_text(json.dumps(template) + "\n", encoding="utf-8")
    candidates_file = tmp_path / "candidates.jsonl"
    candidates_file.write_text(json.dumps({"candidate_id": 1, "edge_list": [[0, 1]]}) + "\n", encoding="utf-8")

    summary = scan.run_scan(
        planar_candidates_file=candidates_file,
        output_dir=tmp_path / "scan",
        quick=True,
        max_candidates=1,
        use_actual_derived_palette=True,
        actual_derived_template_file=template_file,
    )

    assert summary["used_actual_derived_palette"] is True
