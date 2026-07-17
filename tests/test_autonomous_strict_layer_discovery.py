from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from pathlib import Path

import pytest

from experiments.run_autonomous_strict_layer_discovery import (
    build_config as build_cli_config,
    parse_args as parse_cli_args,
)
from k16_router import autonomous_strict_layer_discovery as discovery
from k16_router.autonomous_strict_layer_discovery import (
    AutonomousStrictLayerDiscovery,
    AttemptEvidence,
    ControllerError,
    DiscoveryConfig,
    audit_canonical_pool,
    classify_attempt,
    choose_policy_from_evidence,
    final_exact_cover_worst_case_seconds,
    load_candidate_universe,
    policy_worst_case_seconds,
    read_recoverable_controller_jsonl,
    run_autonomous_discovery,
    validate_predecessor_gate,
    write_source_freeze_manifest,
)

ROOT = Path(__file__).resolve().parents[1]


def _config(tmp_path, **changes):
    values = {
        "stage6d10_dir": str(
            ROOT
            / "outputs/legal_layer_pool/stage6d10_promotion"
        ),
        "canonical_pool_dir": str(
            ROOT
            / "outputs/legal_layer_pool/canonical_strict_pool"
        ),
        "macro_candidate_file": str(
            ROOT
            / "outputs/legal_layer_pool/"
            "body_skeleton_scan_actual_derived_full/"
            "macro_feasible_candidates.jsonl"
        ),
        "template_file": str(
            ROOT
            / "outputs/legal_layer_pool/"
            "body_skeleton_templates/"
            "actual_derived_templates_v3.jsonl"
        ),
        "calibration_summary_file": str(
            ROOT
            / "outputs/legal_layer_pool/"
            "joint_skeleton_connector_calibration/summary.json"
        ),
        "output_dir": str(tmp_path / "run"),
        "max_search_wall_clock_seconds": 180.0,
        "finalization_reserve_seconds": 0.0,
        "max_screened_candidates": 1,
        "max_full_pipeline_attempts": 0,
        "quick_solve_seconds": 0.1,
        "promote_strict_legal": False,
        "smoke": True,
    }
    values.update(changes)
    return DiscoveryConfig(**values)


def test_predecessor_and_canonical_pool_are_valid(tmp_path):
    config = _config(tmp_path)
    gate = validate_predecessor_gate(config, root=ROOT)
    assert gate["passed"] is True
    assert gate["authorized_branch_override"] is True
    audit = audit_canonical_pool(config.canonical_pool_dir)
    assert audit["valid"] is True
    assert audit["edge_set_count"] == 2
    assert audit["route_variant_count"] == 8
    assert audit["coverage"]["unique_covered_edge_count"] == 32


def test_candidate_universe_is_normalized_and_deduplicated(
    tmp_path,
):
    config = _config(tmp_path)
    pool = audit_canonical_pool(config.canonical_pool_dir)
    strict = {
        row["edge_set_hash"]
        for row in pool["state"]["edge_sets"]
    }
    universe = load_candidate_universe(
        config.macro_candidate_file,
        strict_hashes=strict,
    )
    assert universe["source_record_count"] == 188
    assert universe["unique_edge_set_count"] == 188
    assert all(
        len(row["edge_list"]) == 30
        for row in universe["candidate_records"]
    )


def test_policy_ladder_is_bounded_and_deterministic():
    assert choose_policy_from_evidence([]) == "SCREEN"
    assert choose_policy_from_evidence(
        [{"policy": "SCREEN", "maximum_assignable": 26}]
    ) == "CORE_STANDARD"
    assert choose_policy_from_evidence(
        [
            {
                "policy": "SCREEN",
                "maximum_assignable": 28,
                "compact_core": True,
            }
        ]
    ) == "PAIR_STANDARD"
    assert choose_policy_from_evidence(
        [{"policy": "SCREEN", "maximum_assignable": 29}]
    ) == "NEAR_COMPLETE_RESCUE"
    assert choose_policy_from_evidence(
        [
            {"policy": "SCREEN", "maximum_assignable": 25},
            {"policy": "SCREEN", "maximum_assignable": 25},
        ]
    ) is None
    assert classify_attempt(
        AttemptEvidence(
            candidate_id=1,
            edge_set_hash="edge",
            d4_orbit_key="orbit",
            policy="SCREEN",
            strict_legal=True,
        )
    ) == "STRICT_SUCCESS_READY_FOR_PROMOTION"


def test_cli_strict_success_actions_default_enabled():
    config = build_cli_config(parse_cli_args([]))
    assert config.promote_strict_legal is True
    assert config.run_exact_cover_when_ready is True
    assert (
        final_exact_cover_worst_case_seconds(config)
        < config.finalization_reserve_seconds
    )


def test_mocked_smoke_writes_checkpoint_and_summary(
    tmp_path,
    monkeypatch,
):
    config = _config(tmp_path)

    def fake_pipeline(*, candidate, config, policy, attempt_dir):
        result = AttemptEvidence(
            candidate_id=candidate["primary_candidate_id"],
            edge_set_hash=candidate["edge_set_hash"],
            d4_orbit_key=candidate["d4_orbit_key"],
            policy=policy,
            terminal_classification=(
                "JOINT_DIFFUSE_GLOBAL_CONFLICT"
            ),
            maximum_assignable=25,
            maximum_proven=True,
            solve_status="OPTIMAL",
        )
        Path(attempt_dir, "attempt_diagnostics.json").write_text(
            json.dumps(asdict(result))
        )
        return result

    monkeypatch.setattr(
        discovery,
        "run_candidate_pipeline",
        fake_pipeline,
    )
    summary = run_autonomous_discovery(config, root=ROOT)
    assert summary["run_complete"] is True
    assert summary["screened_candidate_count"] == 1
    assert summary["terminal_status"] == "SMOKE_COMPLETE"
    output = Path(config.output_dir)
    assert (output / "controller_state.json").is_file()
    assert (output / "candidate_universe.jsonl").is_file()
    assert (output / "abstract_frontier_history.jsonl").is_file()
    assert (output / "candidate_attempts.jsonl").is_file()
    assert (output / "final_summary.json").is_file()
    assert (output / "DONE.json").is_file()


def test_branch_mismatch_fails_closed(tmp_path):
    config = _config(
        tmp_path,
        expected_branch="definitely-not-this-branch",
        authorized_branch_override=False,
    )
    gate = validate_predecessor_gate(config, root=ROOT)
    assert gate["passed"] is False
    assert any(
        issue.startswith(
            "START_CHECKPOINT_LINEAGE_MISMATCH"
        )
        for issue in gate["issues"]
    )


def test_resume_config_fingerprint_excludes_resume_flag(
    tmp_path,
):
    first = _config(tmp_path, resume=False)
    second = _config(tmp_path, resume=True)
    assert first.scientific_dict() == second.scientific_dict()
    extended = _config(
        tmp_path,
        resume=True,
        resume_additional_search_wall_clock_seconds=60.0,
    )
    assert first.scientific_dict() == extended.scientific_dict()


def test_precomputed_source_freeze_and_empty_console_are_accepted(
    tmp_path,
):
    freeze_path = tmp_path / "source_freeze.json"
    config = _config(
        tmp_path,
        source_freeze_file=str(freeze_path),
    )
    frozen = write_source_freeze_manifest(
        config,
        root=ROOT,
        output_path=freeze_path,
    )
    assert frozen["source_fingerprint"]["sha256"]
    output = Path(config.output_dir)
    output.mkdir(parents=True)
    (output / "console.log").write_text("", encoding="utf-8")
    controller = AutonomousStrictLayerDiscovery(
        config,
        root=ROOT,
    )
    controller._prepare()
    consumed = json.loads(
        (output / "source_freeze_manifest.json").read_text()
    )
    assert (
        consumed["source_fingerprint"]["sha256"]
        == frozen["source_fingerprint"]["sha256"]
    )


def test_resume_marks_incomplete_attempt_interrupted(
    tmp_path,
):
    config = _config(tmp_path)
    controller = AutonomousStrictLayerDiscovery(
        config,
        root=ROOT,
    )
    controller._prepare()
    attempt_dir = Path(config.output_dir) / "attempts" / "attempt_partial"
    attempt_dir.mkdir()
    manifest = {
        "stage": discovery.STAGE,
        "run_id": controller.run_id,
        "attempt_id": "attempt_partial",
        "candidate_id": 7,
        "edge_set_hash": "edge-hash",
        "policy": "SCREEN",
        "source_fingerprint": controller.source_identity["sha256"],
        "config_fingerprint": controller.config_fingerprint,
    }
    (attempt_dir / "attempt_manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )
    resumed = AutonomousStrictLayerDiscovery(
        _config(tmp_path, resume=True),
        root=ROOT,
    )
    resumed._resume()
    assert resumed.attempts == []
    assert resumed.interrupted_attempt_count == 1
    marker = json.loads(
        (attempt_dir / "interrupted_attempt.json").read_text()
    )
    assert marker["classification"] == "INTERRUPTED_ATTEMPT"
    assert (
        resumed._attempt_id(
            {
                "edge_set_hash": "different-edge",
            },
            "SCREEN",
        )
        != "attempt_partial"
    )


def test_candidate_universe_checkpoint_is_not_duplicated(
    tmp_path,
):
    config = _config(tmp_path)
    controller = AutonomousStrictLayerDiscovery(
        config,
        root=ROOT,
    )
    controller._prepare()
    controller.pool_audit = audit_canonical_pool(
        config.canonical_pool_dir
    )
    controller._build_universe()
    universe_path = Path(config.output_dir) / "candidate_universe.jsonl"
    first_lines = universe_path.read_text().splitlines()
    controller._build_universe()
    assert universe_path.read_text().splitlines() == first_lines
    assert len(first_lines) == 188


def test_torn_jsonl_tail_is_archived_and_repaired(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_bytes(b'{"sequence":1}\n{"sequence":')
    rows = read_recoverable_controller_jsonl(path)
    assert rows == [{"sequence": 1}]
    assert path.read_text() == '{"sequence":1}\n'
    assert list(tmp_path.glob("events.jsonl.torn-tail-*.json"))


def test_live_external_pool_mutation_is_detected(
    tmp_path,
):
    pool = tmp_path / "pool"
    source_pool = ROOT / "outputs/legal_layer_pool/canonical_strict_pool"
    shutil.copytree(source_pool, pool)
    config = _config(
        tmp_path,
        canonical_pool_dir=str(pool),
    )
    controller = AutonomousStrictLayerDiscovery(
        config,
        root=ROOT,
    )
    controller._prepare()
    manifest_path = pool / "manifest.json"
    manifest_path.write_text(
        manifest_path.read_text() + "\n",
        encoding="utf-8",
    )
    with pytest.raises(
        ControllerError,
        match="EXTERNAL_POOL_MUTATION",
    ):
        controller._assert_pool_ownership()


def test_owned_promotion_window_is_reconciled(
    tmp_path,
    monkeypatch,
):
    pool = tmp_path / "pool"
    shutil.copytree(
        ROOT / "outputs/legal_layer_pool/canonical_strict_pool",
        pool,
    )
    config = _config(tmp_path, canonical_pool_dir=str(pool))
    controller = AutonomousStrictLayerDiscovery(
        config,
        root=ROOT,
    )
    controller._prepare()
    old_hash = controller.expected_pool_manifest_sha256
    attempt_id = "attempt_owned_promotion"
    attempt_dir = Path(config.output_dir) / "attempts" / attempt_id
    attempt_dir.mkdir()
    attempt_manifest = {
        "stage": discovery.STAGE,
        "run_id": controller.run_id,
        "attempt_id": attempt_id,
        "candidate_id": 11,
        "edge_set_hash": "owned-edge-set",
        "policy": "SCREEN",
        "source_fingerprint": controller.source_identity["sha256"],
        "config_fingerprint": controller.config_fingerprint,
    }
    (attempt_dir / "attempt_manifest.json").write_text(
        json.dumps(attempt_manifest),
        encoding="utf-8",
    )
    bound_path = attempt_dir / "bound_strict_artifact.json"
    transforms_path = attempt_dir / "d4_transforms.jsonl"
    bound_path.write_text("{}", encoding="utf-8")
    transforms_path.write_text("{}\n", encoding="utf-8")
    intent = {
        "stage": discovery.STAGE,
        "run_id": controller.run_id,
        "attempt_id": attempt_id,
        "candidate_id": 11,
        "edge_set_hash": "owned-edge-set",
        "d4_orbit_key": "owned-orbit",
        "promotion_id": "promotion-owned",
        "canonical_manifest_sha256_before": old_hash,
        "bound_artifact_path": str(bound_path),
        "d4_transform_artifact_path": str(transforms_path),
    }
    discovery.append_jsonl(
        Path(config.output_dir) / "promotion_intents.jsonl",
        intent,
    )
    manifest_path = pool / "manifest.json"
    manifest_path.write_text(
        manifest_path.read_text() + "\n",
        encoding="utf-8",
    )
    new_hash = discovery.file_sha256(manifest_path)
    fake_canonical_receipt = {
        "receipt_id": "receipt-owned",
        "promotion_id": "promotion-owned",
        "status": "APPLIED",
        "before_manifest_sha256": old_hash,
        "after_manifest_sha256": new_hash,
    }
    (pool / "receipts" / "receipt-owned.json").write_text(
        json.dumps(fake_canonical_receipt),
        encoding="utf-8",
    )
    resumed = AutonomousStrictLayerDiscovery(
        _config(
            tmp_path,
            canonical_pool_dir=str(pool),
            resume=True,
        ),
        root=ROOT,
    )
    resumed._resume()
    assert resumed.external_pool_mutation_detected is False
    assert len(resumed.reconciled_promotion_intents) == 1

    monkeypatch.setattr(
        discovery,
        "bound_artifact_from_json",
        lambda _value: object(),
    )

    def fake_promote(**_kwargs):
        return {
            "canonical_manifest_sha256_after": new_hash,
            "first_receipt": {
                "receipt_id": "receipt-reconcile-first",
                "status": "IDEMPOTENT_NOOP",
                "after_manifest_sha256": new_hash,
            },
            "idempotent_receipt": {
                "receipt_id": "receipt-reconcile-second",
                "status": "IDEMPOTENT_NOOP",
                "after_manifest_sha256": new_hash,
            },
            "validation": {
                "orbit": {
                    "strict_legal_transform_count": 8,
                }
            },
        }

    monkeypatch.setattr(
        discovery,
        "promote_strict_orbit",
        fake_promote,
    )
    resumed._complete_reconciled_promotions()
    assert resumed.expected_pool_manifest_sha256 == new_hash
    assert any(
        row.get("promotion_recovered_after_interruption")
        for row in resumed.strict_successes
    )


def test_finalization_reserve_blocks_new_attempt(
    tmp_path,
    monkeypatch,
):
    config = _config(
        tmp_path,
        max_search_wall_clock_seconds=30.0,
        finalization_reserve_seconds=10.0,
        smoke=False,
    )

    def unexpected_pipeline(**_kwargs):
        raise AssertionError("pipeline must not start in reserve")

    monkeypatch.setattr(
        discovery,
        "run_candidate_pipeline",
        unexpected_pipeline,
    )
    summary = run_autonomous_discovery(config, root=ROOT)
    assert summary["terminal_status"] == "BUDGET_STOP"
    assert summary["screened_candidate_count"] == 0
    assert summary["full_pipeline_attempt_count"] == 0
    assert (
        policy_worst_case_seconds(config, "SCREEN")
        + config.finalization_reserve_seconds
        > config.max_search_wall_clock_seconds
    )


def test_budget_terminal_checkpoint_can_reopen_with_explicit_budget(
    tmp_path,
    monkeypatch,
):
    config = _config(
        tmp_path,
        max_search_wall_clock_seconds=30.0,
        finalization_reserve_seconds=10.0,
        smoke=False,
    )
    monkeypatch.setattr(
        discovery,
        "run_candidate_pipeline",
        lambda **_kwargs: pytest.fail(
            "reserve must prevent pipeline"
        ),
    )
    summary = run_autonomous_discovery(config, root=ROOT)
    assert summary["terminal_status"] == "BUDGET_STOP"
    resumed = AutonomousStrictLayerDiscovery(
        _config(
            tmp_path,
            max_search_wall_clock_seconds=30.0,
            finalization_reserve_seconds=10.0,
            smoke=False,
            resume=True,
            resume_additional_search_wall_clock_seconds=60.0,
        ),
        root=ROOT,
    )
    resumed._resume()
    assert resumed.remaining_search_seconds > 59.0
    assert not (Path(config.output_dir) / "DONE.json").exists()
    assert list(
        (Path(config.output_dir) / "terminal_checkpoints").iterdir()
    )
