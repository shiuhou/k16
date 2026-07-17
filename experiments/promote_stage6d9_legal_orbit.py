from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from time import monotonic
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k16_router.legal_layer_promotion import (  # noqa: E402
    D4_POINT_TRANSFORMS,
    PromotionError,
    apply_promotion_plan,
    atomic_write_json,
    atomic_write_jsonl,
    audit_stage6d9_artifacts,
    build_promotion_plan,
    json_sha256,
    load_canonical_pool_state,
    load_historical_legal_edge_sets,
    semantic_verify_report,
    strict_replay_saved_artifact,
    utc_now,
    validate_d4_orbit,
)

DEFAULT_STAGE6D9_DIR = (
    ROOT
    / "outputs"
    / "legal_layer_pool"
    / "joint_pair_core_closure_v1"
)
DEFAULT_OUTPUT_DIR = (
    ROOT / "outputs" / "legal_layer_pool" / "stage6d10_promotion"
)
DEFAULT_CANONICAL_POOL_DIR = (
    ROOT / "outputs" / "legal_layer_pool" / "canonical_strict_pool"
)
DEFAULT_HISTORICAL_SOURCES = (
    ROOT
    / "outputs"
    / "legal_layer_pool"
    / "calibration"
    / "known_good_layers.jsonl",
    ROOT
    / "outputs"
    / "overnight"
    / "gated_c64_smoke"
    / "legal_layers.jsonl",
    ROOT
    / "outputs"
    / "legal_layer_pool"
    / "profile_saturation"
    / "legal_layers.jsonl",
    ROOT
    / "outputs"
    / "legal_layer_pool"
    / "saturation"
    / "legal_layers.jsonl",
)


def run_stage6d10(
    *,
    stage6d9_dir: str | Path = DEFAULT_STAGE6D9_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    canonical_pool_dir: str | Path = DEFAULT_CANONICAL_POOL_DIR,
    candidate_id: int = 1,
    historical_sources: Sequence[str | Path] = DEFAULT_HISTORICAL_SOURCES,
    promote: bool = False,
    per_verifier_timeout_seconds: float = 120.0,
    total_runtime_limit_seconds: float = 1800.0,
) -> dict[str, Any]:
    started = monotonic()
    deadline = started + float(total_runtime_limit_seconds)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    _prepare_output(output)
    worker_dir = output / "worker_results"
    route_dir = output / "d4_route_artifacts"
    report_dir = output / "d4_verifier_reports"
    worker_dir.mkdir(parents=True, exist_ok=True)
    route_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    run_manifest = {
        "stage": "6D.10",
        "code_path_version": "stage6d10-strict-legal-orbit-promotion-v1",
        "run_started_at": utc_now(),
        "stage6d9_dir": str(Path(stage6d9_dir)),
        "candidate_id": int(candidate_id),
        "promote_requested": bool(promote),
        "canonical_pool_dir": str(Path(canonical_pool_dir)),
        "per_verifier_timeout_seconds": float(
            per_verifier_timeout_seconds
        ),
        "total_runtime_limit_seconds": float(
            total_runtime_limit_seconds
        ),
        "prohibited_work": {
            "stage6d9_rerun": False,
            "route_generation": False,
            "joint_solver": False,
            "detailed_solver": False,
            "exact_cover_solver": False,
            "all_candidate_scan": False,
        },
        "run_complete": False,
    }
    atomic_write_json(output / "run_manifest.json", run_manifest)

    try:
        audit, bound = audit_stage6d9_artifacts(
            stage6d9_dir,
            candidate_id=candidate_id,
            repo_root=ROOT,
        )
        atomic_write_json(output / "artifact_audit.json", audit)
        _require_time(deadline)

        independent_replays = [
            _run_fresh_worker(
                stage6d9_dir=stage6d9_dir,
                candidate_id=candidate_id,
                transform_name="identity",
                output_path=worker_dir
                / f"independent_replay_{index}.json",
                timeout_seconds=_bounded_timeout(
                    deadline, per_verifier_timeout_seconds
                ),
            )
            for index in (1, 2)
        ]
        replay_audit = _validate_independent_replays(
            independent_replays,
            bound.verifier.get("verify_report", {}),
            expected_route_hash=str(
                bound.detailed.get("route_artifact_sha256")
            ),
        )
        atomic_write_jsonl(
            output / "independent_strict_replays.jsonl",
            independent_replays,
        )
        atomic_write_json(
            output / "independent_replay_audit.json",
            replay_audit,
        )
        if not replay_audit["independent_replays_valid"]:
            raise PromotionError("INDEPENDENT_STRICT_REPLAY_FAILED")

        transform_results: list[dict[str, Any]] = []
        for transform_name in D4_POINT_TRANSFORMS:
            _require_time(deadline)
            result = _run_fresh_worker(
                stage6d9_dir=stage6d9_dir,
                candidate_id=candidate_id,
                transform_name=transform_name,
                output_path=worker_dir
                / f"d4_{transform_name}.json",
                timeout_seconds=_bounded_timeout(
                    deadline, per_verifier_timeout_seconds
                ),
            )
            report = result.get("verify_report")
            if not (
                result.get("strict_verify_is_legal") is True
                and int(result.get("selected_route_count", 0)) == 30
                and isinstance(report, Mapping)
                and report.get("is_legal") is True
                and int(report.get("violation_count", -1)) == 0
                and int(report.get("selected_route_count", 0)) == 30
                and list(report.get("violations", [])) == []
            ):
                raise PromotionError(
                    f"D4_STRICT_VERIFICATION_FAILED:{transform_name}"
                )
            transform_results.append(result)
            atomic_write_json(
                route_dir
                / f"{result['route_geometry_sha256']}.json",
                {
                    key: result[key]
                    for key in (
                        "source_run_id",
                        "candidate_id",
                        "transform",
                        "node_map",
                        "edge_set_hash",
                        "edge_list",
                        "route_geometry_sha256",
                        "selected_route_count",
                        "selected_routes",
                    )
                },
            )
            atomic_write_json(
                report_dir / f"{transform_name}.json",
                {
                    "transform": transform_name,
                    "route_geometry_sha256": result[
                        "route_geometry_sha256"
                    ],
                    "verify_report_sha256": result[
                        "verify_report_sha256"
                    ],
                    "verify_report": result["verify_report"],
                },
            )

        orbit_audit = validate_d4_orbit(
            transform_results, bound.summary
        )
        atomic_write_json(
            output / "d4_orbit_audit.json", orbit_audit
        )
        atomic_write_jsonl(
            output / "d4_transforms.jsonl",
            [_transform_summary(result) for result in transform_results],
        )
        atomic_write_jsonl(
            output / "d4_strict_verifier_reports.jsonl",
            [
                {
                    "transform": result["transform"],
                    "edge_set_hash": result["edge_set_hash"],
                    "route_geometry_sha256": result[
                        "route_geometry_sha256"
                    ],
                    "verify_report_sha256": result[
                        "verify_report_sha256"
                    ],
                    "verify_report": result["verify_report"],
                }
                for result in transform_results
            ],
        )
        if not orbit_audit["d4_orbit_valid"]:
            raise PromotionError("D4_ORBIT_VALIDATION_FAILED")

        existing_state = load_canonical_pool_state(
            canonical_pool_dir
        )
        historical_entries, source_reports = (
            load_historical_legal_edge_sets(historical_sources)
        )
        promotion_ready = bool(
            audit["artifact_provenance_valid"]
            and replay_audit["independent_replays_valid"]
            and orbit_audit["d4_orbit_valid"]
        )
        plan = build_promotion_plan(
            bound=bound,
            transform_results=transform_results,
            existing_state=existing_state,
            historical_entries=historical_entries,
            historical_source_reports=source_reports,
            promotion_ready=promotion_ready,
        )
        plan["promote_requested"] = bool(promote)
        atomic_write_json(
            output / "promotion_plan.json",
            _without_planned_state(plan),
        )
        atomic_write_json(
            output / "coverage_audit.json",
            plan["coverage_audit"],
        )

        receipt = None
        if promote:
            _require_time(deadline)
            receipt = apply_promotion_plan(
                pool_dir=canonical_pool_dir,
                plan=plan,
                bound=bound,
                transform_results=transform_results,
            )
            atomic_write_json(
                output / "promotion_receipt.json", receipt
            )

        elapsed = monotonic() - started
        summary = _success_summary(
            audit=audit,
            replay_audit=replay_audit,
            orbit_audit=orbit_audit,
            plan=plan,
            receipt=receipt,
            promote=promote,
            elapsed_seconds=elapsed,
        )
        atomic_write_json(output / "summary.json", summary)
        run_manifest.update(
            {
                "run_completed_at": utc_now(),
                "run_complete": True,
                "elapsed_seconds": elapsed,
                "promotion_level": summary["promotion_level"],
                "main_conclusion": summary["main_conclusion"],
            }
        )
        atomic_write_json(
            output / "run_manifest.json", run_manifest
        )
        return summary
    except Exception as error:
        elapsed = monotonic() - started
        summary = {
            "stage": "6D.10",
            "run_complete": False,
            "promotion_applied": False,
            "promotion_forbidden": True,
            "promotion_level": "LPROMO0",
            "failure_type": type(error).__name__,
            "failure_reason": str(error),
            "elapsed_seconds": elapsed,
            "main_conclusion": "LP10_FAIL_CLOSED",
            "recommended_next_action": (
                "Repair the reported artifact/replay/orbit binding "
                "before promotion."
            ),
        }
        atomic_write_json(output / "summary.json", summary)
        run_manifest.update(
            {
                "run_completed_at": utc_now(),
                "run_complete": False,
                "elapsed_seconds": elapsed,
                "failure_type": type(error).__name__,
                "failure_reason": str(error),
            }
        )
        atomic_write_json(
            output / "run_manifest.json", run_manifest
        )
        raise


def _run_fresh_worker(
    *,
    stage6d9_dir: str | Path,
    candidate_id: int,
    transform_name: str,
    output_path: Path,
    timeout_seconds: float,
) -> dict[str, Any]:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--strict-replay-worker",
        "--stage6d9-dir",
        str(stage6d9_dir),
        "--candidate-id",
        str(candidate_id),
        "--transform",
        transform_name,
        "--worker-output",
        str(output_path),
        "--worker-invocation-id",
        output_path.stem,
    ]
    try:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout=max(0.1, float(timeout_seconds)),
        )
    except subprocess.TimeoutExpired as error:
        raise PromotionError(
            f"STRICT_REPLAY_TIMEOUT:{transform_name}"
        ) from error
    if completed.returncode != 0:
        raise PromotionError(
            "STRICT_REPLAY_WORKER_FAILED:"
            f"{transform_name}:{completed.stderr.strip()}"
        )
    if not output_path.is_file():
        raise PromotionError(
            f"STRICT_REPLAY_OUTPUT_MISSING:{transform_name}"
        )
    result = json.loads(output_path.read_text(encoding="utf-8"))
    if result.get("transform") != transform_name:
        raise PromotionError(
            f"STRICT_REPLAY_TRANSFORM_MISMATCH:{transform_name}"
        )
    return result


def _prepare_output(output: Path) -> None:
    for dirname in (
        "worker_results",
        "d4_route_artifacts",
        "d4_verifier_reports",
    ):
        path = output / dirname
        if path.exists():
            shutil.rmtree(path)
    for filename in (
        "artifact_audit.json",
        "independent_strict_replays.jsonl",
        "independent_replay_audit.json",
        "d4_orbit_audit.json",
        "d4_transforms.jsonl",
        "d4_strict_verifier_reports.jsonl",
        "promotion_plan.json",
        "coverage_audit.json",
        "promotion_receipt.json",
        "summary.json",
        "run_manifest.json",
    ):
        path = output / filename
        if path.exists():
            path.unlink()


def _validate_independent_replays(
    replays: Sequence[Mapping[str, Any]],
    original_report: Mapping[str, Any],
    *,
    expected_route_hash: str,
) -> dict[str, Any]:
    issues: list[str] = []
    original_semantic_hash = json_sha256(
        semantic_verify_report(original_report)
    )
    replay_semantic_hashes = [
        str(replay.get("verify_report_sha256"))
        for replay in replays
    ]
    worker_pids = [
        int(replay.get("worker_pid", -1)) for replay in replays
    ]
    invocation_ids = [
        str(replay.get("fresh_process_invocation_id", ""))
        for replay in replays
    ]
    if len(replays) != 2:
        issues.append(f"INDEPENDENT_REPLAY_COUNT:{len(replays)}")
    if any(
        replay.get("strict_verify_is_legal") is not True
        for replay in replays
    ):
        issues.append("INDEPENDENT_REPLAY_NOT_STRICT_LEGAL")
    if any(
        int(replay.get("selected_route_count", 0)) != 30
        for replay in replays
    ):
        issues.append("INDEPENDENT_REPLAY_ROUTE_COUNT_MISMATCH")
    if any(
        str(replay.get("source_route_artifact_sha256"))
        != expected_route_hash
        for replay in replays
    ):
        issues.append("INDEPENDENT_REPLAY_SOURCE_HASH_MISMATCH")
    if any(
        value != original_semantic_hash
        for value in replay_semantic_hashes
    ):
        issues.append("INDEPENDENT_REPLAY_SEMANTIC_REPORT_MISMATCH")
    if len(set(replay_semantic_hashes)) != 1:
        issues.append("INDEPENDENT_REPLAYS_DISAGREE")
    if (
        any(not value for value in invocation_ids)
        or len(set(invocation_ids)) != len(invocation_ids)
    ):
        issues.append("INDEPENDENT_REPLAY_INVOCATION_NOT_DISTINCT")
    return {
        "replay_count": len(replays),
        "fresh_process_count": len(set(invocation_ids)),
        "worker_pids": worker_pids,
        "fresh_process_invocation_ids": invocation_ids,
        "original_semantic_verify_report_sha256": (
            original_semantic_hash
        ),
        "replay_semantic_verify_report_sha256": (
            replay_semantic_hashes
        ),
        "blocking_issues": issues,
        "independent_replays_valid": not issues,
        "promotion_level": "LPROMO2" if not issues else "LPROMO1",
    }


def _transform_summary(
    result: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        key: result[key]
        for key in (
            "source_run_id",
            "candidate_id",
            "source_edge_set_hash",
            "source_assignment_sha256",
            "source_route_artifact_sha256",
            "transform",
            "node_map",
            "edge_set_hash",
            "edge_list",
            "selected_route_count",
            "route_geometry_sha256",
            "verify_report_sha256",
            "strict_verify_is_legal",
        )
    }


def _without_planned_state(
    plan: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        key: value
        for key, value in plan.items()
        if key != "planned_state"
    }


def _success_summary(
    *,
    audit: Mapping[str, Any],
    replay_audit: Mapping[str, Any],
    orbit_audit: Mapping[str, Any],
    plan: Mapping[str, Any],
    receipt: Mapping[str, Any] | None,
    promote: bool,
    elapsed_seconds: float,
) -> dict[str, Any]:
    if promote:
        level = "LPROMO5"
        conclusion = (
            "LP10_PROMOTION_IDEMPOTENT_NOOP"
            if receipt and receipt.get("status") == "IDEMPOTENT_NOOP"
            else "LP10_NEW_STRICT_LEGAL_ORBIT_PROMOTED"
        )
    else:
        level = "LPROMO4"
        conclusion = "LP10_PROMOTION_READY_NOT_APPLIED"
    return {
        "stage": "6D.10",
        "run_complete": True,
        "promotion_level": level,
        "artifact_provenance_valid": audit[
            "artifact_provenance_valid"
        ],
        "independent_replay_count": replay_audit[
            "replay_count"
        ],
        "independent_replays_valid": replay_audit[
            "independent_replays_valid"
        ],
        "d4_transform_count": orbit_audit["transform_count"],
        "d4_strict_legal_count": orbit_audit[
            "strict_legal_transform_count"
        ],
        "d4_unique_edge_set_count": orbit_audit[
            "unique_edge_set_count"
        ],
        "d4_unique_route_geometry_count": orbit_audit[
            "unique_route_geometry_count"
        ],
        "candidate_alias_counts": orbit_audit[
            "candidate_alias_counts"
        ],
        "pair_metrics": orbit_audit["pair_metrics"],
        "promotion_ready": plan["promotion_ready"],
        "promotion_requested": bool(promote),
        "promotion_applied": bool(promote),
        "promotion_receipt_status": (
            receipt.get("status") if receipt else None
        ),
        "observed_coverage_before": plan[
            "observed_coverage_before"
        ],
        "coverage_after_preview": plan[
            "coverage_after_preview"
        ],
        "canonical_strict_coverage_before": plan[
            "canonical_strict_coverage_before"
        ],
        "canonical_strict_coverage_after_preview": plan[
            "canonical_strict_coverage_after_preview"
        ],
        "coverage_after_actual": (
            receipt.get("coverage_after") if receipt else None
        ),
        "marginal_newly_covered_edge_count": plan[
            "marginal_newly_covered_edge_count"
        ],
        "marginal_newly_covered_edges": plan[
            "marginal_newly_covered_edges"
        ],
        "remaining_uncovered_edge_count": len(
            plan["remaining_uncovered_edges"]
        ),
        "remaining_uncovered_edges": plan[
            "remaining_uncovered_edges"
        ],
        "new_transform_alias_count": plan[
            "new_transform_alias_count"
        ],
        "new_route_geometry_variant_count": plan[
            "new_route_geometry_variant_count"
        ],
        "new_unique_edge_set_count": plan[
            "new_unique_edge_set_count"
        ],
        "exact_cover_gate_ready": plan[
            "exact_cover_gate_ready"
        ],
        "exact_cover_executed": False,
        "elapsed_seconds": elapsed_seconds,
        "main_conclusion": conclusion,
        "recommended_next_action": (
            "Review the dry-run artifacts, then rerun the same "
            "command with --promote."
            if not promote
            else "Use the updated strict coverage audit to define "
            "the bounded Stage 6D.11 search target."
        ),
    }


def _bounded_timeout(
    deadline: float, configured: float
) -> float:
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise PromotionError("TOTAL_RUNTIME_LIMIT_EXCEEDED")
    return min(float(configured), remaining)


def _require_time(deadline: float) -> None:
    if monotonic() >= deadline:
        raise PromotionError("TOTAL_RUNTIME_LIMIT_EXCEEDED")


def parse_args(
    argv: Sequence[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stage 6D.10 independently verify, D4-close, and "
            "optionally promote the Stage 6D.9 strict-legal layer."
        )
    )
    parser.add_argument(
        "--stage6d9-dir",
        type=Path,
        default=DEFAULT_STAGE6D9_DIR,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument(
        "--canonical-pool-dir",
        type=Path,
        default=DEFAULT_CANONICAL_POOL_DIR,
    )
    parser.add_argument("--candidate-id", type=int, default=1)
    parser.add_argument(
        "--historical-legal-source",
        type=Path,
        action="append",
        default=None,
    )
    parser.add_argument(
        "--per-verifier-timeout-seconds",
        type=float,
        default=120.0,
    )
    parser.add_argument(
        "--total-runtime-limit-seconds",
        type=float,
        default=1800.0,
    )
    parser.add_argument(
        "--promote",
        action="store_true",
        help=(
            "Apply the verified plan atomically. Omit for the "
            "default dry run."
        ),
    )
    parser.add_argument(
        "--strict-replay-worker",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--transform",
        choices=tuple(D4_POINT_TRANSFORMS),
        default="identity",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--worker-output",
        type=Path,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--worker-invocation-id",
        default="manual-worker",
        help=argparse.SUPPRESS,
    )
    return parser.parse_args(argv)


def main(
    args: argparse.Namespace | None = None,
) -> dict[str, Any]:
    parsed = args or parse_args()
    if parsed.strict_replay_worker:
        if parsed.worker_output is None:
            raise SystemExit("--worker-output is required")
        result = strict_replay_saved_artifact(
            parsed.stage6d9_dir,
            candidate_id=parsed.candidate_id,
            transform_name=parsed.transform,
        )
        result["fresh_process_invocation_id"] = (
            parsed.worker_invocation_id
        )
        atomic_write_json(parsed.worker_output, result)
        return result
    historical_sources = (
        parsed.historical_legal_source
        if parsed.historical_legal_source is not None
        else DEFAULT_HISTORICAL_SOURCES
    )
    summary = run_stage6d10(
        stage6d9_dir=parsed.stage6d9_dir,
        output_dir=parsed.output_dir,
        canonical_pool_dir=parsed.canonical_pool_dir,
        candidate_id=parsed.candidate_id,
        historical_sources=historical_sources,
        promote=parsed.promote,
        per_verifier_timeout_seconds=(
            parsed.per_verifier_timeout_seconds
        ),
        total_runtime_limit_seconds=(
            parsed.total_runtime_limit_seconds
        ),
    )
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
