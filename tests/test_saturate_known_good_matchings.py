from __future__ import annotations

import json

from experiments import generate_template_legal_layers as template
from experiments import saturate_known_good_partition_matchings as saturation


def test_extracts_known_good_group_partitions():
    layers = template.read_known_good_layers("outputs/legal_layer_pool/calibration/known_good_layers.jsonl")
    partitions = saturation.extract_known_good_partitions(layers)

    assert partitions
    assert all(len(partition) == 4 for partition in partitions)
    assert all(sorted(node for group in partition for node in group) == list(range(16)) for partition in partitions)


def test_generated_matchings_are_degree_balanced_and_k4_quotient():
    layers = template.read_known_good_layers("outputs/legal_layer_pool/calibration/known_good_layers.jsonl")
    partitions = saturation.extract_known_good_partitions(layers)
    candidates = saturation.generate_matching_candidates(partitions[:1], max_candidates=20, seed=0)

    assert candidates
    for candidate in candidates:
        checks = template._fast_structural_check(candidate)
        assert checks["valid"] is True
        assert checks["degree_sequence"] == [4] * 12 + [3] * 4
        assert all(count <= 1 for count in checks["inter_degree_by_node"].values())
        assert checks["quotient_pair_count_profile"] == [1, 1, 1, 1, 1, 1]


def test_duplicate_edge_set_is_skipped(monkeypatch, tmp_path):
    layers = template.read_known_good_layers("outputs/legal_layer_pool/calibration/known_good_layers.jsonl")
    candidate = template._candidate_from_seed(layers[0], radius=0, mutation_steps=[])
    candidate["candidate_id"] = 0
    candidate["layer_id"] = 0

    monkeypatch.setattr(saturation, "extract_known_good_partitions", lambda _layers: [candidate["groups"]])
    monkeypatch.setattr(saturation, "generate_matching_candidates", lambda *_args, **_kwargs: [candidate])

    summary = saturation.run_saturation(output_dir=tmp_path, max_candidates=1, max_routed_layers=1, time_limit_per_layer=1)
    trials = [json.loads(line) for line in (tmp_path / "candidate_trials.jsonl").read_text().splitlines() if line.strip()]

    assert summary["tested_layer_count"] == 0
    assert trials[0]["cpsat_status"] == "SKIPPED_DUPLICATE_EDGE_SET"


def test_legal_layer_requires_strict_verifier(monkeypatch, tmp_path):
    layers = template.read_known_good_layers("outputs/legal_layer_pool/calibration/known_good_layers.jsonl")
    partitions = saturation.extract_known_good_partitions(layers)
    candidates = saturation.generate_matching_candidates(partitions[:1], max_candidates=1, seed=0)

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

    monkeypatch.setattr(saturation, "generate_matching_candidates", lambda *_args, **_kwargs: candidates)
    monkeypatch.setattr(template, "_evaluate_candidate", fake_evaluate)

    summary = saturation.run_saturation(output_dir=tmp_path, max_candidates=1, max_routed_layers=1, time_limit_per_layer=1)

    assert summary["mutated_legal_count"] == 1
    assert summary["legal_layer_count"] > summary["seed_legal_count"]
    assert (tmp_path / "summary.json").exists()
    assert (tmp_path / "legal_layers.jsonl").exists()


def test_quick_mode_outputs_summary_with_fake_solver(monkeypatch, tmp_path):
    layers = template.read_known_good_layers("outputs/legal_layer_pool/calibration/known_good_layers.jsonl")
    partitions = saturation.extract_known_good_partitions(layers)
    candidates = saturation.generate_matching_candidates(partitions[:1], max_candidates=2, seed=0)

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

    monkeypatch.setattr(saturation, "generate_matching_candidates", lambda *_args, **_kwargs: candidates)
    monkeypatch.setattr(template, "_evaluate_candidate", fake_evaluate)

    args = saturation.parse_args(["--quick", "--max-candidates", "2", "--max-routed-layers", "2", "--output-dir", str(tmp_path)])
    summary = saturation.main(args)

    assert summary["candidate_matching_count"] == len(candidates)
    assert summary["tested_layer_count"] == 2
    assert (tmp_path / "summary.json").exists()
    assert (tmp_path / "candidate_trials.jsonl").exists()
