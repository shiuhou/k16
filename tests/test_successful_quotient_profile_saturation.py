from __future__ import annotations

import json

from experiments import generate_template_legal_layers as template
from experiments import saturate_successful_quotient_profiles as saturation


def _empty_jsonl(path):
    path.write_text("", encoding="utf-8")
    return path


def test_extracts_successful_sorted_quotient_profile():
    layers = template.read_known_good_layers("outputs/legal_layer_pool/calibration/known_good_layers.jsonl")
    profile = saturation.sorted_quotient_profile(layers[0]["groups"], layers[0]["inter_edges"])

    assert profile == [0, 0, 1, 1, 2, 2]


def test_known_good_profile_no_longer_requires_k4_quotient():
    layers = template.read_known_good_layers("outputs/legal_layer_pool/calibration/known_good_layers.jsonl")
    candidate = template._build_candidate(
        source_transform="test",
        radius=1,
        mutation_steps=["test"],
        groups=layers[0]["groups"],
        inter_edges=layers[0]["inter_edges"],
        require_quotient_k4=False,
    )
    checks = template._fast_structural_check(candidate)

    assert checks["valid"] is True
    assert checks["quotient_pair_count_profile"] == [0, 0, 1, 1, 2, 2]
    assert checks["degree_sequence"] == [4] * 12 + [3] * 4
    assert all(count <= 1 for count in checks["inter_degree_by_node"].values())


def test_profile_candidate_passes_structure_checks():
    layers = template.read_known_good_layers("outputs/legal_layer_pool/calibration/known_good_layers.jsonl")
    partitions = saturation.extract_group_partitions(layers[:1])
    candidates = saturation.generate_profile_candidates(
        partitions,
        sorted_profiles=[[0, 0, 1, 1, 2, 2]],
        max_candidates=20,
        seed=0,
    )

    assert candidates
    for candidate in candidates:
        checks = template._fast_structural_check(candidate)
        assert checks["valid"] is True
        assert checks["quotient_pair_count_profile"] == [0, 0, 1, 1, 2, 2]
        assert checks["degree_sequence"] == [4] * 12 + [3] * 4
        assert all(count <= 1 for count in checks["inter_degree_by_node"].values())


def test_duplicate_edge_set_is_skipped(monkeypatch, tmp_path):
    layers = template.read_known_good_layers("outputs/legal_layer_pool/calibration/known_good_layers.jsonl")
    candidate = template._candidate_from_seed(layers[0], radius=0, mutation_steps=[])
    candidate["candidate_id"] = 0
    c63 = _empty_jsonl(tmp_path / "c63.jsonl")
    c64 = _empty_jsonl(tmp_path / "c64.jsonl")

    monkeypatch.setattr(saturation, "generate_profile_candidates", lambda *_args, **_kwargs: [candidate])

    summary = saturation.run_profile_saturation(
        c63_legal_file=c63,
        c64_legal_file=c64,
        output_dir=tmp_path / "out",
        max_candidates=1,
        max_routed_layers=1,
        time_limit_per_layer=1,
    )
    trials = [json.loads(line) for line in (tmp_path / "out" / "candidate_trials.jsonl").read_text().splitlines() if line.strip()]

    assert summary["tested_layer_count"] == 0
    assert trials[0]["cpsat_status"] == "SKIPPED_DUPLICATE_EDGE_SET"


def test_legal_layer_requires_strict_verifier(monkeypatch, tmp_path):
    layers = template.read_known_good_layers("outputs/legal_layer_pool/calibration/known_good_layers.jsonl")
    partitions = saturation.extract_group_partitions(layers[:1])
    candidates = saturation.generate_profile_candidates(
        partitions,
        sorted_profiles=[[0, 0, 1, 1, 2, 2]],
        max_candidates=1,
        seed=0,
    )
    c63 = _empty_jsonl(tmp_path / "c63.jsonl")
    c64 = _empty_jsonl(tmp_path / "c64.jsonl")

    def fake_evaluate(candidate, config):
        record = {
            **candidate,
            "layer_id": candidate["candidate_id"],
            "structural_checks": template._fast_structural_check(candidate),
            "planarity": {"is_planar": True},
            "cpsat_status": "OPTIMAL",
            "verify_is_legal": True,
            "failure_type": None,
            "solve_time": 0.01,
            "selected_route_count": 30,
        }
        return record, {"verify_report": {"is_legal": True}}

    monkeypatch.setattr(saturation, "generate_profile_candidates", lambda *_args, **_kwargs: candidates)
    monkeypatch.setattr(template, "_evaluate_candidate", fake_evaluate)

    summary = saturation.run_profile_saturation(
        c63_legal_file=c63,
        c64_legal_file=c64,
        output_dir=tmp_path / "out",
        max_candidates=1,
        max_routed_layers=1,
        time_limit_per_layer=1,
    )

    assert summary["mutated_legal_count"] == 1
    assert summary["legal_layer_count"] > summary["seed_legal_count"]
    assert (tmp_path / "out" / "summary.json").exists()


def test_quick_mode_outputs_summary_with_fake_solver(monkeypatch, tmp_path):
    layers = template.read_known_good_layers("outputs/legal_layer_pool/calibration/known_good_layers.jsonl")
    partitions = saturation.extract_group_partitions(layers[:1])
    candidates = saturation.generate_profile_candidates(
        partitions,
        sorted_profiles=[[0, 0, 1, 1, 2, 2]],
        max_candidates=2,
        seed=0,
    )
    c63 = _empty_jsonl(tmp_path / "c63.jsonl")
    c64 = _empty_jsonl(tmp_path / "c64.jsonl")

    def fake_evaluate(candidate, config):
        record = {
            **candidate,
            "layer_id": candidate["candidate_id"],
            "structural_checks": template._fast_structural_check(candidate),
            "planarity": {"is_planar": True},
            "cpsat_status": "INFEASIBLE",
            "verify_is_legal": False,
            "failure_type": "TYPE D: grid_vertex_bottleneck",
            "solve_time": 0.01,
            "selected_route_count": 0,
        }
        return record, None

    monkeypatch.setattr(saturation, "generate_profile_candidates", lambda *_args, **_kwargs: candidates)
    monkeypatch.setattr(template, "_evaluate_candidate", fake_evaluate)

    args = saturation.parse_args(
        [
            "--quick",
            "--max-candidates",
            "2",
            "--max-routed-layers",
            "2",
            "--c63-legal-file",
            str(c63),
            "--c64-legal-file",
            str(c64),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    summary = saturation.main(args)

    assert summary["candidate_count"] == len(candidates)
    assert summary["tested_layer_count"] == 2
    assert (tmp_path / "out" / "summary.json").exists()
