from __future__ import annotations

import copy
from pathlib import Path

import pytest

from experiments import promote_stage6d9_legal_orbit as cli
from k16_router import legal_layer_promotion as promotion

ROOT = Path(__file__).resolve().parents[1]
STAGE6D9 = (
    ROOT
    / "outputs"
    / "legal_layer_pool"
    / "joint_pair_core_closure_v1"
)


@pytest.fixture(scope="module")
def bound():
    return promotion.load_bound_stage6d9_candidate(
        STAGE6D9, candidate_id=1
    )


@pytest.fixture(scope="module")
def d4_results():
    return [
        promotion.strict_replay_saved_artifact(
            STAGE6D9,
            candidate_id=1,
            transform_name=transform,
        )
        for transform in promotion.D4_POINT_TRANSFORMS
    ]


def test_stage6d9_artifact_hash_chain_is_valid():
    audit, bound = promotion.audit_stage6d9_artifacts(
        STAGE6D9,
        candidate_id=1,
        repo_root=ROOT,
    )
    assert audit["artifact_provenance_valid"] is True
    assert audit["promotion_level"] == "LPROMO1"
    assert audit["selected_route_count"] == 30
    assert bound.detailed["status"] == "OPTIMAL"


def test_exact_saved_route_replay_uses_authoritative_strict_verifier():
    result = promotion.strict_replay_saved_artifact(
        STAGE6D9,
        candidate_id=1,
        transform_name="identity",
    )
    assert result["selected_route_count"] == 30
    assert result["strict_verify_is_legal"] is True
    assert result["verify_report"] == {
        "is_legal": True,
        "violation_count": 0,
        "violations": [],
        "selected_route_count": 30,
    }


def test_d4_node_maps_are_permutations_and_preserve_grid():
    for transform in promotion.D4_POINT_TRANSFORMS:
        mapping = promotion.d4_node_map(transform)
        assert set(mapping) == set(range(16))
        assert set(mapping.values()) == set(range(16))


def test_d4_orbit_has_eight_legal_aliases_and_two_edge_sets(
    bound,
    d4_results,
):
    audit = promotion.validate_d4_orbit(
        d4_results, bound.summary
    )
    assert audit["d4_orbit_valid"] is True
    assert audit["strict_legal_transform_count"] == 8
    assert audit["unique_edge_set_count"] == 2
    assert audit["candidate_alias_counts"] == {"0": 4, "1": 4}
    assert audit["pair_metrics"]["intersection_edge_count"] == 28
    assert audit["pair_metrics"]["union_edge_count"] == 32
    assert (
        audit["pair_metrics"]["symmetric_difference_edge_count"]
        == 4
    )


def test_promotion_is_atomic_and_second_fresh_plan_is_idempotent(
    tmp_path,
    bound,
    d4_results,
):
    historical, reports = promotion.load_historical_legal_edge_sets(
        [
            ROOT
            / "outputs"
            / "legal_layer_pool"
            / "calibration"
            / "known_good_layers.jsonl"
        ]
    )
    pool = tmp_path / "canonical"
    initial = promotion.load_canonical_pool_state(pool)
    first_plan = promotion.build_promotion_plan(
        bound=bound,
        transform_results=d4_results,
        existing_state=initial,
        historical_entries=historical,
        historical_source_reports=reports,
        promotion_ready=True,
    )
    first_receipt = promotion.apply_promotion_plan(
        pool_dir=pool,
        plan=first_plan,
        bound=bound,
        transform_results=d4_results,
    )
    assert first_receipt["status"] == "APPLIED"
    assert (pool / "manifest.json").is_file()

    current = promotion.load_canonical_pool_state(pool)
    manifest_before_noop = (pool / "manifest.json").read_bytes()
    second_plan = promotion.build_promotion_plan(
        bound=bound,
        transform_results=d4_results,
        existing_state=current,
        historical_entries=historical,
        historical_source_reports=reports,
        promotion_ready=True,
    )
    second_receipt = promotion.apply_promotion_plan(
        pool_dir=pool,
        plan=second_plan,
        bound=bound,
        transform_results=d4_results,
    )
    assert second_receipt["status"] == "IDEMPOTENT_NOOP"
    assert second_receipt["new_edge_set_count"] == 0
    assert second_receipt["new_route_variant_count"] == 0
    assert second_receipt["new_transform_alias_count"] == 0
    assert second_receipt["coverage_delta"] == 0
    assert second_receipt["manifest_unchanged"] is True
    assert (pool / "manifest.json").read_bytes() == manifest_before_noop


def test_dry_run_is_default_and_exact_cover_is_only_a_gate(
    bound,
    d4_results,
):
    parsed = cli.parse_args([])
    assert parsed.promote is False
    historical, reports = promotion.load_historical_legal_edge_sets(
        cli.DEFAULT_HISTORICAL_SOURCES
    )
    plan = promotion.build_promotion_plan(
        bound=bound,
        transform_results=d4_results,
        existing_state={
            "manifest": None,
            "manifest_sha256": None,
            "edge_sets": [],
            "route_variants": [],
            "aliases": [],
        },
        historical_entries=historical,
        historical_source_reports=reports,
        promotion_ready=True,
    )
    assert plan["observed_coverage_before"] == 40
    assert plan["coverage_after_preview"] == 40
    assert plan["canonical_strict_coverage_before"] == 0
    assert plan["canonical_strict_coverage_after_preview"] == 32
    assert plan["historical_records_are_reference_only"] is True
    assert plan["exact_cover_gate_ready"] is False
    assert plan["exact_cover_executed"] is False


def test_forged_clean_boolean_with_violations_is_rejected(
    bound,
    d4_results,
):
    forged = copy.deepcopy(d4_results)
    forged[0]["verify_report"]["violation_count"] = 1
    forged[0]["verify_report"]["violations"] = [
        {"type": "forged"}
    ]
    forged[0]["verify_report_sha256"] = promotion.json_sha256(
        promotion.semantic_verify_report(
            forged[0]["verify_report"]
        )
    )
    with pytest.raises(
        promotion.PromotionError,
        match="INVALID_TRANSFORM_PROMOTION_EVIDENCE",
    ):
        promotion.build_promotion_plan(
            bound=bound,
            transform_results=forged,
            existing_state={
                "manifest": None,
                "manifest_sha256": None,
                "edge_sets": [],
                "route_variants": [],
                "aliases": [],
            },
            historical_entries={},
            historical_source_reports=[],
            promotion_ready=True,
        )


def test_coverage_rejects_non_k16_edges():
    with pytest.raises(
        promotion.PromotionError, match="NON_K16_EDGE"
    ):
        promotion.coverage_audit(
            [
                {
                    "edge_set_id": "bad",
                    "edge_list": [[0, 16]],
                }
            ]
        )


def test_in_range_edge_list_must_match_verified_routes(
    bound,
    d4_results,
):
    forged = copy.deepcopy(d4_results)
    forged[0]["edge_list"] = [
        list(edge) for edge in promotion.K16_EDGE_LIST[:30]
    ]
    with pytest.raises(
        promotion.PromotionError,
        match="INVALID_TRANSFORM_PROMOTION_EVIDENCE",
    ):
        promotion.build_promotion_plan(
            bound=bound,
            transform_results=forged,
            existing_state={
                "manifest": None,
                "manifest_sha256": None,
                "edge_sets": [],
                "route_variants": [],
                "aliases": [],
            },
            historical_entries={},
            historical_source_reports=[],
            promotion_ready=True,
        )


def test_apply_rejects_tampered_planned_state_even_with_new_hash(
    tmp_path,
    bound,
    d4_results,
):
    pool = tmp_path / "tampered_pool"
    state = promotion.load_canonical_pool_state(pool)
    plan = promotion.build_promotion_plan(
        bound=bound,
        transform_results=d4_results,
        existing_state=state,
        historical_entries={},
        historical_source_reports=[],
        promotion_ready=True,
    )
    forged = copy.deepcopy(plan)
    forged["planned_state"]["edge_sets"].append(
        {
            "edge_set_id": "forged",
            "edge_set_hash": promotion.edge_set_hash(
                promotion.K16_EDGE_LIST[:30]
            ),
            "edge_list": [
                list(edge)
                for edge in promotion.K16_EDGE_LIST[:30]
            ],
            "edge_count": 30,
            "strict_contract_complete": True,
            "route_variant_ids": [],
            "provenance_sources": [],
        }
    )
    forged["planned_state_sha256"] = promotion.json_sha256(
        forged["planned_state"]
    )
    with pytest.raises(
        promotion.PromotionError,
        match="PROMOTION_PLAN_DOES_NOT_MATCH_VERIFIED_EVIDENCE",
    ):
        promotion.apply_promotion_plan(
            pool_dir=pool,
            plan=forged,
            bound=bound,
            transform_results=d4_results,
        )
    assert not (pool / "manifest.json").exists()


def test_cli_dry_run_materializes_plan_without_mutating_pool(
    tmp_path,
    monkeypatch,
):
    invocation = 0

    def replay_in_process(
        *,
        stage6d9_dir,
        candidate_id,
        transform_name,
        output_path,
        timeout_seconds,
    ):
        nonlocal invocation
        invocation += 1
        result = promotion.strict_replay_saved_artifact(
            stage6d9_dir,
            candidate_id=candidate_id,
            transform_name=transform_name,
        )
        result["fresh_process_invocation_id"] = (
            f"test-invocation-{invocation}"
        )
        result["worker_pid"] = invocation
        promotion.atomic_write_json(output_path, result)
        return result

    monkeypatch.setattr(cli, "_run_fresh_worker", replay_in_process)
    output = tmp_path / "dry_run"
    pool = tmp_path / "pool"
    summary = cli.run_stage6d10(
        stage6d9_dir=STAGE6D9,
        output_dir=output,
        canonical_pool_dir=pool,
        historical_sources=cli.DEFAULT_HISTORICAL_SOURCES,
        promote=False,
    )
    assert summary["promotion_level"] == "LPROMO4"
    assert summary["promotion_ready"] is True
    assert summary["promotion_applied"] is False
    assert (output / "promotion_plan.json").is_file()
    assert not (pool / "manifest.json").exists()
