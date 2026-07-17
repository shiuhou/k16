"""Stage 6D.11 deterministic strict-layer discovery controller."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import traceback
import uuid
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from experiments import (
    route_actual_derived_macro_feasible_candidates as macro_routing,
)

from .cpsat_router import solve_route_options
from .exact_cover_frontier import (
    K16_EDGE_UNIVERSE,
    build_unique_edge_set_records,
    candidate_priority_tuple,
    canonical_d4_orbit_key,
    canonical_edge_set_hash,
    compute_candidate_plan_features,
    compute_partial_frontier,
    compute_strict_set_packing_state,
    edge_coverage_audit,
    enumerate_ranked_abstract_plans,
    normalize_edge,
    normalize_edge_set,
    stable_json_hash,
)
from .joint_conflict_core import (
    ConflictCoreConfig,
    build_core_conflict_graph,
    diagnose_joint_unsat_core,
    enumerate_max_assignable_witnesses,
    select_targeted_joint_options,
)
from .joint_pair_core_closure import (
    PairCoreClosureConfig,
    curate_shared_guided_cap,
    enumerate_guided_witnesses,
    generate_witness_conditioned_pair_bundles,
)
from .joint_skeleton_connector_assignment import (
    JointAssignmentConfig,
    JointRouteMacroOption,
    generate_joint_options_for_layer,
    run_joint_then_detailed,
)
from .legal_layer_promotion import (
    D4_POINT_TRANSFORMS,
    PromotionError,
    atomic_write_json,
    atomic_write_jsonl,
    canonical_route_geometry,
    coverage_audit,
    file_sha256,
    json_sha256,
    load_canonical_pool_state,
    make_bound_strict_artifact,
    read_json,
    read_jsonl,
    rebuild_selected_route_options,
    semantic_verify_report,
    verify_selected_route_options,
)
from .problem import GRID_COORDS
from .strict_legal_promotion import (
    bound_artifact_from_json,
    promote_strict_orbit,
    write_bound_artifact,
)
from .terminal import build_terminal_boxes

Edge = tuple[int, int]

STAGE = "6D.11"
CODE_PATH_VERSION = "stage6d11-autonomous-discovery-v1"
EXPECTED_STAGE6D9_RUN_ID = "20260716T194331926741Z-pair-core"
EXPECTED_STAGE6D9_ANCHOR = "54cee83"
AUTHORIZED_BRANCH = "agent/stage6d9-pair-core-closure"

CONTROLLER_STATES = {
    "PREDECESSOR_GATE",
    "SOURCE_FREEZE",
    "POOL_AUDIT",
    "CANDIDATE_UNIVERSE_BUILD",
    "ABSTRACT_FRONTIER_BUILD",
    "CANDIDATE_SELECT",
    "TIER0_PREFLIGHT",
    "TIER1_QUICK_JOINT",
    "TIER2_CORE_GUIDED",
    "TIER3_PAIR_CORE_CLOSURE",
    "TIER4_DETAILED_STRICT",
    "TIER5_D4_PROMOTION",
    "POOL_RELOAD",
    "FRONTIER_RECOMPUTE",
    "EXACT_COVER_CHECK",
    "BATCH_AUDIT",
    "FINAL_AUDIT",
    "SUCCESS",
    "BUDGET_STOP",
    "PLATEAU_STOP",
    "BLOCKED",
}

JSONL_ARTIFACTS = (
    "controller_events.jsonl",
    "canonical_pool_snapshots.jsonl",
    "candidate_universe.jsonl",
    "d4_orbits.jsonl",
    "abstract_exact_cover_plans.jsonl",
    "abstract_frontier_history.jsonl",
    "candidate_priority_history.jsonl",
    "candidate_attempts.jsonl",
    "policy_decisions.jsonl",
    "strict_successes.jsonl",
    "promotion_intents.jsonl",
    "promotion_receipts.jsonl",
    "coverage_history.jsonl",
    "exact_cover_attempts.jsonl",
    "failure_ledger.jsonl",
)

SOURCE_FILES = (
    "k16_router/__init__.py",
    "k16_router/autonomous_strict_layer_discovery.py",
    "k16_router/body_channel_assignment.py",
    "k16_router/body_channel_compatibility.py",
    "k16_router/body_entry_compatibility.py",
    "k16_router/exact_cover_frontier.py",
    "k16_router/strict_legal_promotion.py",
    "k16_router/legal_layer_promotion.py",
    "k16_router/joint_conflict_core.py",
    "k16_router/joint_pair_core_closure.py",
    "k16_router/joint_skeleton_connector_assignment.py",
    "k16_router/body_skeleton_assignment.py",
    "k16_router/macro_to_detailed.py",
    "k16_router/geometry.py",
    "k16_router/planarity.py",
    "k16_router/problem.py",
    "k16_router/resources.py",
    "k16_router/route_generation.py",
    "k16_router/route_grid_aware.py",
    "k16_router/route_simple.py",
    "k16_router/terminal.py",
    "k16_router/terminal_stub_compatibility.py",
    "k16_router/cpsat_router.py",
    "k16_router/verifier.py",
    "experiments/run_autonomous_strict_layer_discovery.py",
    "experiments/run_strict_promotion_worker.py",
    "experiments/route_actual_derived_macro_feasible_candidates.py",
    "experiments/route_planar_structural_candidates.py",
)


class ControllerError(RuntimeError):
    """Fail-closed controller/provenance/invariant error."""


@dataclass(frozen=True)
class DiscoveryConfig:
    stage6d10_dir: str
    canonical_pool_dir: str
    macro_candidate_file: str
    template_file: str
    calibration_summary_file: str
    output_dir: str
    expected_stage6d9_run_id: str = EXPECTED_STAGE6D9_RUN_ID
    stage6d9_start_anchor: str = EXPECTED_STAGE6D9_ANCHOR
    expected_branch: str = AUTHORIZED_BRANCH
    authorized_branch_override: bool = True
    stale_expected_branch: str = "agent/stage6d8-conflict-core"
    max_search_wall_clock_seconds: float = 28_800.0
    finalization_reserve_seconds: float = 1_800.0
    max_screened_candidates: int = 96
    max_full_pipeline_attempts: int = 24
    max_orientations_per_orbit: int = 2
    max_near_complete_orientations_per_orbit: int = 4
    max_abstract_plans: int = 1000
    quick_solve_seconds: float = 10.0
    standard_solve_seconds: float = 30.0
    max_edge_set_witnesses: int = 20
    max_option_witnesses_per_edge_set: int = 2
    max_anchor_witnesses_per_pair: int = 6
    max_core_options_per_edge: int = 40
    max_pair_bundles_per_pair: int = 80
    max_guided_options_per_edge: int = 40
    max_routes_per_edge: int = 200
    per_verifier_timeout_seconds: float = 30.0
    random_seed: int = 0
    num_solver_workers: int = 8
    promote_strict_legal: bool = True
    run_exact_cover_when_ready: bool = True
    source_freeze_file: str | None = None
    heartbeat_interval_seconds: float = 300.0
    resume: bool = False
    resume_additional_search_wall_clock_seconds: float = 0.0
    smoke: bool = False
    code_epoch: int = 0

    def scientific_dict(self) -> dict[str, Any]:
        values = asdict(self)
        values.pop("resume", None)
        values.pop(
            "resume_additional_search_wall_clock_seconds",
            None,
        )
        values.pop("output_dir", None)
        return values


@dataclass
class AttemptEvidence:
    candidate_id: Any
    edge_set_hash: str
    d4_orbit_key: str
    policy: str
    terminal_classification: str = "UNKNOWN"
    maximum_assignable: int = 0
    maximum_proven: bool = False
    solve_status: str = "UNKNOWN"
    zero_option_edges: list[list[int]] = field(default_factory=list)
    compact_core: bool = False
    objective_improved: bool = False
    detailed_tested: bool = False
    detailed_status: str | None = None
    strict_legal: bool = False
    timeout: bool = False
    selected_routes: list[dict[str, Any]] = field(default_factory=list)
    selected_joint_options: list[dict[str, Any]] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)


def validate_discovery_config(config: DiscoveryConfig) -> None:
    if config.max_search_wall_clock_seconds <= 0:
        raise ControllerError("INVALID_CONFIG:SEARCH_WALL_CLOCK")
    if config.finalization_reserve_seconds < 0:
        raise ControllerError("INVALID_CONFIG:FINALIZATION_RESERVE")
    if config.resume_additional_search_wall_clock_seconds < 0:
        raise ControllerError(
            "INVALID_CONFIG:RESUME_ADDITIONAL_BUDGET"
        )
    if (
        not config.smoke
        and config.finalization_reserve_seconds
        >= config.max_search_wall_clock_seconds
    ):
        raise ControllerError(
            "INVALID_CONFIG:FINALIZATION_RESERVE_EXHAUSTS_BUDGET"
        )
    integer_limits = {
        "max_screened_candidates": config.max_screened_candidates,
        "max_full_pipeline_attempts": (
            config.max_full_pipeline_attempts
        ),
        "max_orientations_per_orbit": (
            config.max_orientations_per_orbit
        ),
        "max_abstract_plans": config.max_abstract_plans,
        "max_routes_per_edge": config.max_routes_per_edge,
        "num_solver_workers": config.num_solver_workers,
    }
    zero_allowed = {
        "max_screened_candidates",
        "max_full_pipeline_attempts",
    }
    for name, value in integer_limits.items():
        minimum = 0 if name in zero_allowed else 1
        if int(value) < minimum:
            raise ControllerError(f"INVALID_CONFIG:{name}")
    if config.max_near_complete_orientations_per_orbit < (
        config.max_orientations_per_orbit
    ):
        raise ControllerError(
            "INVALID_CONFIG:NEAR_COMPLETE_ORIENTATION_CAP"
        )
    if Path(config.output_dir).resolve() == Path(
        config.canonical_pool_dir
    ).resolve():
        raise ControllerError(
            "INVALID_CONFIG:OUTPUT_EQUALS_CANONICAL_POOL"
        )


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_jsonl(path: str | Path, row: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        _json_safe(dict(row)),
        sort_keys=True,
        separators=(",", ":"),
    )
    with target.open("a", encoding="utf-8") as stream:
        stream.write(payload + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_recoverable_controller_jsonl(
    path: str | Path,
) -> list[dict[str, Any]]:
    """Read controller JSONL and atomically discard only a torn tail."""
    target = Path(path)
    if not target.is_file():
        return []
    payload = target.read_bytes()
    if not payload:
        return []
    rows: list[dict[str, Any]] = []
    lines = payload.splitlines(keepends=True)
    for index, raw_line in enumerate(lines):
        if not raw_line.strip():
            continue
        try:
            value = json.loads(raw_line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            is_torn_tail = (
                index == len(lines) - 1
                and not raw_line.endswith((b"\n", b"\r"))
            )
            if not is_torn_tail:
                raise ControllerError(
                    f"CONTROLLER_INVARIANT_BUG:"
                    f"JSONL_CORRUPTION:{target}:{index + 1}"
                ) from error
            recovery_path = target.with_name(
                f"{target.name}.torn-tail-"
                f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}.json"
            )
            atomic_write_json(
                recovery_path,
                {
                    "stage": STAGE,
                    "source_path": str(target),
                    "detected_at": utc_now(),
                    "valid_row_count": len(rows),
                    "discarded_tail_size": len(raw_line),
                    "discarded_tail_sha256": hashlib.sha256(
                        raw_line
                    ).hexdigest(),
                },
            )
            atomic_write_jsonl(target, rows)
            return rows
        if not isinstance(value, dict):
            raise ControllerError(
                f"CONTROLLER_INVARIANT_BUG:"
                f"JSONL_NON_OBJECT:{target}:{index + 1}"
            )
        rows.append(value)
    return rows


def source_fingerprint(
    root: str | Path,
    paths: Sequence[str] = SOURCE_FILES,
) -> dict[str, Any]:
    base = Path(root)
    files = []
    for relative in paths:
        path = base / relative
        if not path.is_file():
            raise ControllerError(f"SOURCE_FILE_MISSING:{relative}")
        files.append(
            {
                "path": relative,
                "sha256": file_sha256(path),
                "size": path.stat().st_size,
            }
        )
    return {
        "files": files,
        "sha256": stable_json_hash(files),
    }


def build_source_freeze_manifest(
    config: DiscoveryConfig,
    *,
    root: str | Path,
) -> dict[str, Any]:
    validate_discovery_config(config)
    source = source_fingerprint(root)
    inventory = input_inventory(config)
    git = git_state(root)
    return {
        "stage": STAGE,
        "created_at": utc_now(),
        "source_fingerprint": source,
        "config_fingerprint": stable_json_hash(
            config.scientific_dict()
        ),
        "input_fingerprint": inventory["fingerprint"],
        "input_inventory": inventory,
        "git_state": git,
    }


def write_source_freeze_manifest(
    config: DiscoveryConfig,
    *,
    root: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    """Atomically freeze the exact source, config, and input identity."""
    manifest = build_source_freeze_manifest(config, root=root)
    target = Path(output_path)
    atomic_write_json(target, manifest)
    return {
        **manifest,
        "path": str(target),
        "manifest_sha256": file_sha256(target),
    }


def input_inventory(config: DiscoveryConfig) -> dict[str, Any]:
    paths = {
        "stage6d10_summary": Path(config.stage6d10_dir)
        / "summary.json",
        "stage6d10_run_manifest": Path(config.stage6d10_dir)
        / "run_manifest.json",
        "stage6d10_artifact_audit": Path(config.stage6d10_dir)
        / "artifact_audit.json",
        "stage6d10_d4_audit": Path(config.stage6d10_dir)
        / "d4_orbit_audit.json",
        "stage6d10_replay_audit": Path(config.stage6d10_dir)
        / "independent_replay_audit.json",
        "canonical_manifest": Path(config.canonical_pool_dir)
        / "manifest.json",
        "macro_candidate_file": Path(config.macro_candidate_file),
        "template_file": Path(config.template_file),
        "calibration_summary_file": Path(
            config.calibration_summary_file
        ),
    }
    inventory = {}
    for name, path in paths.items():
        if not path.is_file():
            raise ControllerError(f"INPUT_ARTIFACT_MISSING:{name}")
        inventory[name] = {
            "path": str(path),
            "sha256": file_sha256(path),
            "size": path.stat().st_size,
        }
    inventory["fingerprint"] = stable_json_hash(inventory)
    return inventory


def git_state(root: str | Path) -> dict[str, Any]:
    base = Path(root)

    def run(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=base,
            check=check,
            capture_output=True,
            text=True,
        )

    branch = run("branch", "--show-current").stdout.strip()
    head = run("rev-parse", "HEAD").stdout.strip()
    status = run(
        "status",
        "--porcelain=v1",
        "--untracked-files=normal",
    ).stdout
    return {
        "branch": branch,
        "head_commit": head,
        "worktree_status": status,
        "worktree_dirty": bool(status.strip()),
    }


def validate_predecessor_gate(
    config: DiscoveryConfig,
    *,
    root: str | Path,
) -> dict[str, Any]:
    stage_dir = Path(config.stage6d10_dir)
    summary = read_json(stage_dir / "summary.json")
    run_manifest = read_json(stage_dir / "run_manifest.json")
    artifact_audit = read_json(stage_dir / "artifact_audit.json")
    d4_audit = read_json(stage_dir / "d4_orbit_audit.json")
    replay_audit = read_json(
        stage_dir / "independent_replay_audit.json"
    )
    state = git_state(root)
    ancestor = subprocess.run(
        [
            "git",
            "merge-base",
            "--is-ancestor",
            config.stage6d9_start_anchor,
            "HEAD",
        ],
        cwd=root,
        check=False,
    ).returncode == 0
    issues: list[str] = []
    if state["branch"] != config.expected_branch:
        issues.append("START_CHECKPOINT_LINEAGE_MISMATCH:BRANCH")
    if not ancestor:
        issues.append("START_CHECKPOINT_LINEAGE_MISMATCH:ANCESTRY")
    if (
        config.authorized_branch_override
        and config.expected_branch
        == config.stale_expected_branch
    ):
        issues.append("AUTHORIZED_BRANCH_OVERRIDE_NOT_APPLIED")
    checks = {
        "stage": summary.get("stage") == "6D.10",
        "run_complete": summary.get("run_complete") is True,
        "promotion_level": summary.get("promotion_level")
        == "LPROMO5",
        "artifact_provenance_valid": summary.get(
            "artifact_provenance_valid"
        )
        is True,
        "source_run_id": artifact_audit.get("run_id")
        == config.expected_stage6d9_run_id,
        "candidate_id": int(
            artifact_audit.get("candidate_id", -1)
        )
        == 1,
        "source_strict_legal": artifact_audit.get(
            "strict_verify_is_legal"
        )
        is True,
        "artifact_blocking_issues_empty": not artifact_audit.get(
            "blocking_issues"
        ),
        "independent_replays": int(
            summary.get("independent_replay_count", 0)
        )
        >= 2,
        "independent_replays_valid": summary.get(
            "independent_replays_valid"
        )
        is True,
        "replay_audit_valid": replay_audit.get(
            "independent_replays_valid"
        )
        is True,
        "d4_count": int(summary.get("d4_transform_count", 0))
        == 8,
        "d4_legal_count": int(
            summary.get("d4_strict_legal_count", 0)
        )
        == 8,
        "d4_orbit_valid": d4_audit.get("d4_orbit_valid") is True,
        "promotion_applied": summary.get("promotion_applied") is True,
        "promotion_receipt_noop": summary.get(
            "promotion_receipt_status"
        )
        == "IDEMPOTENT_NOOP",
        "run_manifest_complete": run_manifest.get("run_complete")
        is True,
    }
    issues.extend(
        f"PREDECESSOR_NOT_READY:{name}"
        for name, passed in checks.items()
        if not passed
    )
    receipt_statuses = []
    for path in sorted(
        (Path(config.canonical_pool_dir) / "receipts").glob(
            "*.json"
        )
    ):
        receipt_statuses.append(read_json(path).get("status"))
    if "APPLIED" not in receipt_statuses:
        issues.append("PREDECESSOR_NOT_READY:APPLIED_RECEIPT")
    if "IDEMPOTENT_NOOP" not in receipt_statuses:
        issues.append("PREDECESSOR_NOT_READY:NOOP_RECEIPT")
    return {
        "passed": not issues,
        "issues": issues,
        "checks": checks,
        "git_state": state,
        "anchor_is_ancestor": ancestor,
        "authorized_branch_override": bool(
            config.authorized_branch_override
        ),
        "stale_expected_branch": config.stale_expected_branch,
        "effective_expected_branch": config.expected_branch,
        "stage6d10_summary_sha256": file_sha256(
            stage_dir / "summary.json"
        ),
        "stage6d10_run_manifest_sha256": file_sha256(
            stage_dir / "run_manifest.json"
        ),
        "artifact_audit_sha256": file_sha256(
            stage_dir / "artifact_audit.json"
        ),
        "promotion_receipt_statuses": receipt_statuses,
    }


def audit_canonical_pool(
    pool_dir: str | Path,
    *,
    rerun_strict_verifier: bool = False,
) -> dict[str, Any]:
    pool = Path(pool_dir)
    state = load_canonical_pool_state(pool)
    issues: list[str] = []
    edge_sets = state.get("edge_sets", [])
    routes = state.get("route_variants", [])
    aliases = state.get("aliases", [])
    edge_by_id = {
        str(row.get("edge_set_id")): row for row in edge_sets
    }
    for row in edge_sets:
        try:
            normalized = normalize_edge_set(row.get("edge_list", []))
            actual_hash = canonical_edge_set_hash(normalized)
        except ValueError as error:
            issues.append(f"POOL_EDGE_SET_INVALID:{error}")
            continue
        if row.get("edge_count") != 30:
            issues.append("POOL_EDGE_COUNT_NOT_30")
        if actual_hash != row.get("edge_set_hash"):
            issues.append("POOL_EDGE_SET_HASH_MISMATCH")
        if row.get("strict_contract_complete") is not True:
            issues.append("POOL_STRICT_CONTRACT_INCOMPLETE")
    for row in routes:
        edge_record = edge_by_id.get(str(row.get("edge_set_id")))
        if edge_record is None:
            issues.append("POOL_ROUTE_EDGE_SET_MISSING")
            continue
        route_path = pool / str(row.get("route_artifact_path"))
        report_path = pool / str(row.get("verify_report_path"))
        if not route_path.is_file() or not report_path.is_file():
            issues.append("POOL_ROUTE_OR_REPORT_MISSING")
            continue
        route_payload = read_json(route_path)
        report_payload = read_json(report_path)
        selected_routes = route_payload.get("selected_routes", [])
        report = report_payload.get("verify_report", {})
        try:
            geometry_hash = json_sha256(
                canonical_route_geometry(selected_routes)
            )
            route_edge_hash = canonical_edge_set_hash(
                item["edge"] for item in selected_routes
            )
        except (KeyError, TypeError, ValueError) as error:
            issues.append(f"POOL_ROUTE_INVALID:{error}")
            continue
        if geometry_hash != row.get("route_geometry_sha256"):
            issues.append("POOL_ROUTE_GEOMETRY_HASH_MISMATCH")
        if route_edge_hash != row.get("edge_set_hash"):
            issues.append("POOL_ROUTE_EDGE_SET_HASH_MISMATCH")
        semantic = semantic_verify_report(report)
        if not (
            semantic.get("is_legal") is True
            and semantic.get("selected_route_count") == 30
            and semantic.get("violation_count") == 0
            and not semantic.get("violations")
        ):
            issues.append("POOL_STRICT_REPORT_NOT_CLEAN")
        if (
            json_sha256(semantic)
            != report_payload.get("verify_report_sha256")
        ):
            issues.append("POOL_STRICT_REPORT_HASH_MISMATCH")
        if rerun_strict_verifier:
            try:
                selected, terminal_boxes, route_config = (
                    rebuild_selected_route_options(selected_routes)
                )
                replay = verify_selected_route_options(
                    selected,
                    terminal_boxes=terminal_boxes,
                    coords=GRID_COORDS,
                    config=route_config,
                    layer_edges=[
                        tuple(route["edge"])
                        for route in selected_routes
                    ],
                )
                replay_semantic = semantic_verify_report(replay)
                if not (
                    replay_semantic.get("is_legal") is True
                    and replay_semantic.get(
                        "selected_route_count"
                    )
                    == 30
                    and replay_semantic.get("violation_count")
                    == 0
                    and not replay_semantic.get("violations")
                ):
                    issues.append(
                        "POOL_FRESH_STRICT_REPLAY_NOT_CLEAN"
                    )
            except Exception as error:
                issues.append(
                    "POOL_FRESH_STRICT_REPLAY_FAILED:"
                    f"{type(error).__name__}:{error}"
                )
    alias_ids = [str(row.get("alias_id")) for row in aliases]
    if len(alias_ids) != len(set(alias_ids)):
        issues.append("POOL_DUPLICATE_ALIAS_ID")
    coverage = coverage_audit(edge_sets)
    return {
        "valid": not issues,
        "issues": sorted(set(issues)),
        "manifest_sha256": state.get("manifest_sha256"),
        "edge_set_count": len(edge_sets),
        "route_variant_count": len(routes),
        "alias_count": len(aliases),
        "coverage": coverage,
        "state": state,
    }


def load_candidate_universe(
    macro_candidate_file: str | Path,
    *,
    strict_hashes: Iterable[str],
) -> dict[str, Any]:
    source_rows = read_jsonl(macro_candidate_file)
    records = build_unique_edge_set_records(
        source_rows,
        strict_hashes=strict_hashes,
    )
    source_by_hash: dict[str, list[dict[str, Any]]] = defaultdict(
        list
    )
    for source in source_rows:
        normalized = normalize_edge_set(source.get("edge_list", []))
        edge_hash = canonical_edge_set_hash(normalized)
        source_by_hash[edge_hash].append(dict(source))
    for record in records:
        sources = source_by_hash[record["edge_set_hash"]]
        record["candidate_ids"] = sorted(
            {
                source.get("candidate_id")
                for source in sources
                if source.get("candidate_id") is not None
            },
            key=str,
        )
        record["primary_candidate_id"] = (
            record["candidate_ids"][0]
            if record["candidate_ids"]
            else None
        )
        record["feature_summary"] = dict(
            sources[0].get("feature_summary", {})
        )
        record["macro_objective_score"] = sources[0].get(
            "macro_objective_score"
        )
        record["estimated_body_pressure"] = sources[0].get(
            "estimated_body_pressure"
        )
        record["source_record_count"] = len(sources)
    orbits: dict[str, list[str]] = defaultdict(list)
    for record in records:
        orbits[str(record["d4_orbit_key"])].append(
            str(record["edge_set_hash"])
        )
    return {
        "source_record_count": len(source_rows),
        "unique_edge_set_count": len(records),
        "candidate_records": records,
        "source_rows_by_hash": source_by_hash,
        "d4_orbits": [
            {
                "d4_orbit_key": key,
                "edge_set_hashes": sorted(values),
                "orientation_count": len(values),
            }
            for key, values in sorted(orbits.items())
        ],
        "fingerprint": stable_json_hash(
            [
                {
                    "edge_set_hash": record["edge_set_hash"],
                    "candidate_ids": record["candidate_ids"],
                }
                for record in records
            ]
        ),
    }


def choose_policy_from_evidence(
    history: Sequence[Mapping[str, Any]],
) -> str | None:
    if not history:
        return "SCREEN"
    policies = {str(row.get("policy")) for row in history}
    latest = history[-1]
    maximum = int(latest.get("maximum_assignable", 0) or 0)
    compact = bool(latest.get("compact_core", False))
    improved = bool(latest.get("objective_improved", False))
    if latest.get("strict_legal") is True:
        return None
    if maximum >= 30:
        return None
    if (
        maximum >= 29
        and "NEAR_COMPLETE_RESCUE" not in policies
    ):
        return "NEAR_COMPLETE_RESCUE"
    if (
        maximum >= 27
        and (compact or improved)
        and "PAIR_STANDARD" not in policies
    ):
        return "PAIR_STANDARD"
    if maximum >= 26 and "CORE_STANDARD" not in policies:
        return "CORE_STANDARD"
    return None


def policy_limits(
    config: DiscoveryConfig,
    policy: str,
) -> dict[str, Any]:
    if policy == "SCREEN":
        solve_seconds = config.quick_solve_seconds
        witnesses = min(2, config.max_edge_set_witnesses)
    elif policy == "NEAR_COMPLETE_RESCUE":
        solve_seconds = max(
            config.standard_solve_seconds,
            config.standard_solve_seconds * 2,
        )
        witnesses = config.max_edge_set_witnesses
    else:
        solve_seconds = config.standard_solve_seconds
        witnesses = (
            config.max_edge_set_witnesses
            if policy == "PAIR_STANDARD"
            else min(10, config.max_edge_set_witnesses)
        )
    return {
        "solve_seconds": float(solve_seconds),
        "max_witnesses": int(witnesses),
        "run_core": policy
        in {
            "CORE_STANDARD",
            "PAIR_STANDARD",
            "NEAR_COMPLETE_RESCUE",
        },
        "run_pair": policy
        in {"PAIR_STANDARD", "NEAR_COMPLETE_RESCUE"},
    }


def policy_worst_case_seconds(
    config: DiscoveryConfig,
    policy: str,
) -> float:
    if policy == "SCREEN":
        pipeline_seconds = max(
            120.0,
            config.quick_solve_seconds * 6,
        )
    elif policy == "CORE_STANDARD":
        pipeline_seconds = max(
            1_200.0,
            config.standard_solve_seconds * 40,
        )
    elif policy == "PAIR_STANDARD":
        pipeline_seconds = max(
            1_800.0,
            config.standard_solve_seconds * 55,
        )
    elif policy == "NEAR_COMPLETE_RESCUE":
        pipeline_seconds = max(
            2_400.0,
            config.standard_solve_seconds * 70,
        )
    else:
        raise ValueError(f"UNKNOWN_POLICY:{policy}")
    promotion_seconds = (
        len(D4_POINT_TRANSFORMS)
        * config.per_verifier_timeout_seconds
        + 120.0
        if config.promote_strict_legal
        else 0.0
    )
    return pipeline_seconds + promotion_seconds


def final_exact_cover_worst_case_seconds(
    config: DiscoveryConfig,
) -> float:
    return (
        4
        * len(D4_POINT_TRANSFORMS)
        * config.per_verifier_timeout_seconds
        + 180.0
    )


def classify_attempt(evidence: AttemptEvidence) -> str:
    if evidence.strict_legal:
        return "STRICT_SUCCESS_READY_FOR_PROMOTION"
    if evidence.timeout:
        return "SUBPROCESS_TIMEOUT"
    if evidence.zero_option_edges:
        return "JOINT_ZERO_OPTION_EDGE"
    if evidence.maximum_assignable >= 30:
        if evidence.detailed_status in {"INFEASIBLE", "UNKNOWN"}:
            return "JOINT_30_DETAILED_INFEASIBLE"
        return "DETAILED_FEASIBLE_VERIFIER_REJECTED"
    if evidence.compact_core and evidence.maximum_assignable >= 27:
        return "PAIR_BUNDLES_NO_GAIN"
    if evidence.diagnostics.get("non_pair_global_core"):
        return "NON_PAIR_GLOBAL_CORE"
    if (
        evidence.maximum_assignable <= 25
        or not evidence.compact_core
    ):
        return "JOINT_DIFFUSE_GLOBAL_CONFLICT"
    return "JOINT_COMPACT_CORE_NO_NOVEL_OPTIONS"


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _json_safe(item)
            for key, item in value.items()
            if not str(key).startswith("_")
        }
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "to_json"):
        return _json_safe(value.to_json())
    return value


def _conditioned_option_provider(
    *,
    boxes: Mapping[int, Any],
    route_config: Any,
    joint_config: JointAssignmentConfig,
    guided_options_by_edge: Mapping[
        Edge, Sequence[JointRouteMacroOption]
    ],
    max_guided_options_per_edge: int,
):
    cache: dict[
        tuple[Any, ...], list[JointRouteMacroOption]
    ] = {}
    expanded_config = JointAssignmentConfig(
        time_limit_seconds=joint_config.time_limit_seconds,
        num_workers=joint_config.num_workers,
        random_seed=joint_config.random_seed,
        max_skeletons_per_edge=60,
        max_connectors_per_skeleton=12,
        max_joint_options_per_edge=(
            joint_config.max_joint_options_per_edge
            + max_guided_options_per_edge
        ),
    )

    def provider(
        edge: Edge,
        avoid_options: Sequence[JointRouteMacroOption],
        context: Mapping[str, Any],
    ) -> Sequence[JointRouteMacroOption]:
        normalized = normalize_edge(edge)
        avoid_vertices = sorted(
            {
                vertex
                for option in avoid_options
                for vertex in option.full_macro_vertices
            }
        )
        key = (
            normalized,
            stable_json_hash(
                [list(point) for point in avoid_vertices]
            ),
            str(context.get("mode", "")),
        )
        if key not in cache:
            generated, _stats = generate_joint_options_for_layer(
                [normalized],
                GRID_COORDS,
                boxes,
                route_config,
                skeleton_hotspots={
                    "hotspot_vertices": [
                        list(point) for point in avoid_vertices
                    ],
                    "forbidden_hotspot_vertices": [
                        list(point) for point in avoid_vertices
                    ],
                },
                config=expanded_config,
            )
            cache[key] = [
                *guided_options_by_edge.get(normalized, []),
                *generated.get(normalized, []),
            ]
        return cache[key]

    return provider


def _run_detailed_gate(
    *,
    edges: Sequence[Edge],
    options_by_edge: Mapping[
        Edge, Sequence[JointRouteMacroOption]
    ],
    route_config: Any,
    boxes: Mapping[int, Any],
    joint_config: JointAssignmentConfig,
) -> dict[str, Any]:
    def detailed_solver(
        selected_options: Mapping[Edge, Sequence[Any]],
    ) -> Mapping[str, Any]:
        return solve_route_options(
            edges,
            selected_options,
            route_config,
            terminal_boxes=boxes,
            coords=GRID_COORDS,
            include_failure_diagnostics=True,
        )

    return run_joint_then_detailed(
        edges,
        options_by_edge,
        config=joint_config,
        detailed_solver=detailed_solver,
    )


def _update_evidence_from_detailed(
    evidence: AttemptEvidence,
    result: Mapping[str, Any],
) -> None:
    evidence.detailed_tested = bool(
        result.get("full_detailed_tested")
    )
    evidence.detailed_status = str(
        result.get("full_detailed_status", "UNKNOWN")
    )
    evidence.strict_legal = bool(
        result.get("strict_verify_is_legal") is True
    )
    evidence.selected_joint_options = [
        dict(item)
        for item in result.get("selected_joint_options", [])
    ]
    detailed = result.get("detailed_result", {})
    if isinstance(detailed, Mapping):
        evidence.selected_routes = [
            dict(item)
            for item in detailed.get("selected_routes", [])
        ]
        evidence.diagnostics["verify_report"] = _json_safe(
            detailed.get("verify_report", {})
        )
        evidence.diagnostics["detailed_solve_time"] = (
            detailed.get("solve_time", 0.0)
        )


def run_candidate_pipeline(
    *,
    candidate: Mapping[str, Any],
    config: DiscoveryConfig,
    policy: str,
    attempt_dir: str | Path,
) -> AttemptEvidence:
    """Run one bounded policy against one exact edge-set orientation."""
    attempt = Path(attempt_dir)
    attempt.mkdir(parents=True, exist_ok=True)
    edges = list(
        normalize_edge_set(candidate.get("edge_list", []))
    )
    edge_hash = canonical_edge_set_hash(edges)
    limits = policy_limits(config, policy)
    solve_seconds = float(limits["solve_seconds"])
    route_config = macro_routing.build_actual_derived_routing_config(
        time_limit_per_layer=solve_seconds,
        max_routes_per_edge=config.max_routes_per_edge,
        template_file=config.template_file,
        skeleton_constrained_routing=True,
    )
    boxes = build_terminal_boxes(
        GRID_COORDS,
        edges,
        route_config,
    )
    joint_config = JointAssignmentConfig(
        time_limit_seconds=solve_seconds,
        num_workers=config.num_solver_workers,
        random_seed=config.random_seed,
    )
    core_config = ConflictCoreConfig(
        time_limit_seconds=solve_seconds,
        num_workers=config.num_solver_workers,
        max_witnesses=int(limits["max_witnesses"]),
        max_core_options_per_edge=(
            config.max_core_options_per_edge
        ),
        random_seed=config.random_seed,
    )
    evidence = AttemptEvidence(
        candidate_id=candidate.get("primary_candidate_id"),
        edge_set_hash=edge_hash,
        d4_orbit_key=str(candidate.get("d4_orbit_key")),
        policy=policy,
    )
    baseline_options, option_stats = (
        generate_joint_options_for_layer(
            edges,
            GRID_COORDS,
            boxes,
            route_config,
            config=joint_config,
        )
    )
    zero_edges = [
        list(edge)
        for edge in edges
        if not baseline_options.get(edge)
    ]
    evidence.zero_option_edges = zero_edges
    atomic_write_json(
        attempt / "tier1_option_stats.json",
        {
            "joint_option_count_total": sum(
                len(baseline_options.get(edge, []))
                for edge in edges
            ),
            "joint_option_count_by_edge": {
                f"({edge[0]},{edge[1]})": len(
                    baseline_options.get(edge, [])
                )
                for edge in edges
            },
            "zero_option_edges": zero_edges,
            "generation_stats": option_stats,
        },
    )
    baseline = enumerate_max_assignable_witnesses(
        edges,
        baseline_options,
        core_config,
        max_witnesses=int(limits["max_witnesses"]),
    )
    evidence.maximum_assignable = int(
        baseline.get("maximum_assignable_edge_count", 0)
        or 0
    )
    evidence.maximum_proven = bool(
        baseline.get("maximum_proven", False)
    )
    evidence.solve_status = str(
        baseline.get("status", "UNKNOWN")
    )
    evidence.timeout = bool(
        baseline.get("solve_timed_out")
        or baseline.get("witness_enumeration_timed_out")
    )
    evidence.diagnostics["baseline"] = _json_safe(baseline)
    current_options = baseline_options
    current_max = evidence.maximum_assignable

    if current_max >= len(edges):
        detailed = _run_detailed_gate(
            edges=edges,
            options_by_edge=current_options,
            route_config=route_config,
            boxes=boxes,
            joint_config=joint_config,
        )
        _update_evidence_from_detailed(evidence, detailed)
        evidence.terminal_classification = classify_attempt(
            evidence
        )
        atomic_write_json(
            attempt / "attempt_diagnostics.json",
            asdict(evidence),
        )
        return evidence

    if limits["run_core"] and not zero_edges:
        core = diagnose_joint_unsat_core(
            edges,
            baseline_options,
            core_config,
        )
        evidence.diagnostics["conflict_core"] = _json_safe(core)
        raw_core_edges = (
            core.get("core_edges")
            or core.get("shrunk_core_edges")
            or baseline.get("always_unassigned_edges")
            or (
                baseline.get("witnesses", [{}])[0].get(
                    "unassigned_edges", []
                )
                if baseline.get("witnesses")
                else []
            )
        )
        analysis_edges = sorted(
            {
                normalize_edge(edge)
                for edge in raw_core_edges
            }
        )
        if not analysis_edges:
            analysis_edges = sorted(
                {
                    normalize_edge(edge)
                    for witness in baseline.get("witnesses", [])
                    for edge in witness.get(
                        "unassigned_edges", []
                    )
                }
            )
        analysis_edges = analysis_edges[:8]
        graph = build_core_conflict_graph(
            analysis_edges,
            baseline_options,
        )
        evidence.diagnostics["core_conflict_graph"] = _json_safe(
            graph
        )
        blocking_vertices = [
            tuple(row["vertex"])
            for row in graph.get("top_blocking_vertices", [])
            if row.get("vertex") is not None
        ]
        blocking_zone_pairs = [
            row.get("zone_pair", [])
            for row in graph.get(
                "top_blocking_zone_pairs", []
            )
        ]
        high_conflict_pairs = [
            row.get("edges", [])
            for row in graph.get(
                "core_edge_pair_conflicts", []
            )
            if float(row.get("conflict_ratio", 0.0)) >= 0.75
        ]
        target_core = analysis_edges[:6]
        expanded_config = JointAssignmentConfig(
            time_limit_seconds=solve_seconds,
            num_workers=config.num_solver_workers,
            random_seed=config.random_seed,
            max_skeletons_per_edge=60,
            max_connectors_per_skeleton=12,
            max_joint_options_per_edge=(
                joint_config.max_joint_options_per_edge
                + config.max_core_options_per_edge
            ),
        )
        expanded_options: dict[
            Edge, Sequence[JointRouteMacroOption]
        ] = {}
        if target_core:
            expanded_options, _expanded_stats = (
                generate_joint_options_for_layer(
                    target_core,
                    GRID_COORDS,
                    boxes,
                    route_config,
                    skeleton_hotspots={
                        "hotspot_vertices": [
                            list(point)
                            for point in blocking_vertices
                        ],
                        "forbidden_hotspot_vertices": [
                            list(point)
                            for point in blocking_vertices
                        ],
                    },
                    config=expanded_config,
                )
            )
        targeted = select_targeted_joint_options(
            edges,
            target_core,
            baseline_options,
            expanded_options,
            blocking_vertices=blocking_vertices,
            blocking_zone_pairs=blocking_zone_pairs,
            high_conflict_edge_pairs=high_conflict_pairs,
            coords=GRID_COORDS,
            max_new_options_per_edge=(
                config.max_core_options_per_edge
            ),
        )
        current_options = targeted["guided_options_by_edge"]
        guided = enumerate_max_assignable_witnesses(
            edges,
            current_options,
            core_config,
            max_witnesses=int(limits["max_witnesses"]),
        )
        guided_max = int(
            guided.get("maximum_assignable_edge_count", 0)
            or 0
        )
        evidence.objective_improved = guided_max > current_max
        evidence.maximum_assignable = max(
            evidence.maximum_assignable,
            guided_max,
        )
        evidence.maximum_proven = bool(
            guided.get("maximum_proven", False)
            if guided_max >= current_max
            else evidence.maximum_proven
        )
        evidence.solve_status = str(
            guided.get("status", evidence.solve_status)
        )
        evidence.timeout = bool(
            evidence.timeout
            or guided.get("solve_timed_out")
            or guided.get("witness_enumeration_timed_out")
        )
        residual_sets = [
            tuple(
                sorted(
                    normalize_edge(edge)
                    for edge in witness.get(
                        "unassigned_edges", []
                    )
                )
            )
            for witness in guided.get("witnesses", [])
        ]
        evidence.compact_core = bool(
            residual_sets
            and max(len(items) for items in residual_sets) <= 4
        )
        evidence.diagnostics["targeted_expansion"] = {
            "target_core_edges": [
                list(edge) for edge in target_core
            ],
            "targeted_options_generated": targeted.get(
                "targeted_options_generated", 0
            ),
            "targeted_options_novel": targeted.get(
                "targeted_options_novel", 0
            ),
            "core_edges_with_new_options": targeted.get(
                "core_edges_with_new_options", []
            ),
            "core_edges_without_new_options": targeted.get(
                "core_edges_without_new_options", []
            ),
            "guided_result": _json_safe(guided),
        }
        current_max = guided_max
        if current_max >= len(edges):
            detailed = _run_detailed_gate(
                edges=edges,
                options_by_edge=current_options,
                route_config=route_config,
                boxes=boxes,
                joint_config=joint_config,
            )
            _update_evidence_from_detailed(evidence, detailed)

    if (
        limits["run_pair"]
        and not evidence.strict_legal
        and current_max < len(edges)
    ):
        pair_config = PairCoreClosureConfig(
            time_limit_seconds=solve_seconds,
            num_workers=config.num_solver_workers,
            random_seed=config.random_seed,
            max_edge_set_witnesses=(
                config.max_edge_set_witnesses
            ),
            max_option_witnesses_per_edge_set=(
                config.max_option_witnesses_per_edge_set
            ),
            max_anchor_witnesses_per_pair=(
                config.max_anchor_witnesses_per_pair
            ),
            max_pair_bundles_per_pair=(
                config.max_pair_bundles_per_pair
            ),
            max_guided_options_per_edge=(
                config.max_guided_options_per_edge
            ),
        )
        pair_witnesses = enumerate_guided_witnesses(
            edges,
            current_options,
            pair_config,
        )
        residual_pairs = sorted(
            {
                tuple(
                    sorted(
                        normalize_edge(edge)
                        for edge in witness.get(
                            "unassigned_edges", []
                        )
                    )
                )
                for witness in pair_witnesses.get(
                    "witnesses", []
                )
                if len(witness.get("unassigned_edges", [])) == 2
            }
        )
        if not residual_pairs:
            evidence.diagnostics["non_pair_global_core"] = True
        else:
            provider = _conditioned_option_provider(
                boxes=boxes,
                route_config=route_config,
                joint_config=joint_config,
                guided_options_by_edge=current_options,
                max_guided_options_per_edge=(
                    config.max_guided_options_per_edge
                ),
            )
            pair_generated: dict[
                Edge, list[JointRouteMacroOption]
            ] = defaultdict(list)
            bundle_rows = []
            for pair in residual_pairs[:3]:
                bundle = generate_witness_conditioned_pair_bundles(
                    pair,
                    pair_witnesses.get("witnesses", []),
                    current_options,
                    pair_config,
                    option_provider=provider,
                )
                bundle_rows.append(_json_safe(bundle))
                for edge, options in bundle.get(
                    "generated_options_by_edge", {}
                ).items():
                    pair_generated[normalize_edge(edge)].extend(
                        options
                    )
            curated = curate_shared_guided_cap(
                edges,
                baseline_options,
                current_options,
                pair_generated,
                max_guided_options_per_edge=min(
                    config.max_guided_options_per_edge,
                    40,
                ),
            )
            current_options = curated[
                "curated_options_by_edge"
            ]
            after_pair = enumerate_max_assignable_witnesses(
                edges,
                current_options,
                core_config,
                max_witnesses=1,
            )
            pair_max = int(
                after_pair.get(
                    "maximum_assignable_edge_count", 0
                )
                or 0
            )
            evidence.objective_improved = bool(
                evidence.objective_improved
                or pair_max > current_max
            )
            evidence.maximum_assignable = max(
                evidence.maximum_assignable,
                pair_max,
            )
            evidence.maximum_proven = bool(
                after_pair.get("maximum_proven", False)
                if pair_max >= current_max
                else evidence.maximum_proven
            )
            evidence.solve_status = str(
                after_pair.get("status", evidence.solve_status)
            )
            evidence.diagnostics["pair_closure"] = {
                "residual_pairs": [
                    [list(edge) for edge in pair]
                    for pair in residual_pairs
                ],
                "bundle_results": bundle_rows,
                "option_retention": curated.get(
                    "option_retention", []
                ),
                "after_pair_result": _json_safe(after_pair),
            }
            if pair_max >= len(edges):
                detailed = _run_detailed_gate(
                    edges=edges,
                    options_by_edge=current_options,
                    route_config=route_config,
                    boxes=boxes,
                    joint_config=joint_config,
                )
                _update_evidence_from_detailed(
                    evidence,
                    detailed,
                )

    evidence.terminal_classification = classify_attempt(evidence)
    atomic_write_json(
        attempt / "attempt_diagnostics.json",
        asdict(evidence),
    )
    return evidence


class AutonomousStrictLayerDiscovery:
    """Crash-consistent deterministic Stage 6D.11 controller."""

    def __init__(
        self,
        config: DiscoveryConfig,
        *,
        root: str | Path,
    ):
        validate_discovery_config(config)
        self.config = config
        self.root = Path(root).resolve()
        self.output = Path(config.output_dir)
        self.run_id = ""
        self.sequence = 0
        self.started_monotonic = time.monotonic()
        self.prior_elapsed_seconds = 0.0
        self.effective_search_wall_clock_seconds = float(
            config.max_search_wall_clock_seconds
        )
        self.source_identity: dict[str, Any] = {}
        self.frozen_git_state: dict[str, Any] = {}
        self.frozen_input_fingerprint = ""
        self.inventory: dict[str, Any] = {}
        self.config_fingerprint = stable_json_hash(
            config.scientific_dict()
        )
        self.pool_audit: dict[str, Any] = {}
        self.expected_pool_manifest_sha256: str | None = None
        self.universe: dict[str, Any] = {}
        self.frontier: dict[str, Any] = {}
        self.initial_frontier_snapshot: dict[str, Any] = {}
        self.attempts: list[dict[str, Any]] = []
        self.strict_successes: list[dict[str, Any]] = []
        self.promotion_receipts: list[dict[str, Any]] = []
        self.initial_pool_snapshot: dict[str, Any] = {}
        self.current_state = "PREDECESSOR_GATE"
        self.terminal_status = ""
        self.result_classification = ""
        self.success_level = "ADISC1"
        self.plateau_counter = 0
        self.screened_candidate_count = 0
        self.full_pipeline_attempt_count = 0
        self.subprocess_timeout_count = 0
        self.checkpoint_resume_count = 0
        self.interrupted_attempt_count = 0
        self.controller_invariant_failure_count = 0
        self.external_pool_mutation_detected = False
        self.best_metrics: tuple[int, int, int, int] | None = None
        self.final_solution: dict[str, Any] | None = None
        self.resume_candidate_universe_fingerprint: str | None = None
        self.reconciled_promotion_intents: list[
            dict[str, Any]
        ] = []
        self._heartbeat_stop = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None

    @property
    def elapsed_seconds(self) -> float:
        return self.prior_elapsed_seconds + (
            time.monotonic() - self.started_monotonic
        )

    @property
    def remaining_search_seconds(self) -> float:
        return max(
            0.0,
            self.effective_search_wall_clock_seconds
            - self.elapsed_seconds,
        )

    def _path(self, name: str) -> Path:
        return self.output / name

    def _write_heartbeat(self, status: str = "RUNNING") -> None:
        if not self.output.exists():
            return
        atomic_write_json(
            self._path("heartbeat.json"),
            {
                "stage": STAGE,
                "run_id": self.run_id,
                "pid": os.getpid(),
                "status": status,
                "state": self.current_state,
                "sequence": self.sequence,
                "updated_at": utc_now(),
                "elapsed_seconds": self.elapsed_seconds,
                "remaining_search_seconds": (
                    self.remaining_search_seconds
                ),
                "effective_search_wall_clock_seconds": (
                    self.effective_search_wall_clock_seconds
                ),
                "source_fingerprint": self.source_identity.get(
                    "sha256"
                ),
                "config_fingerprint": self.config_fingerprint,
            },
        )

    def _heartbeat_loop(self) -> None:
        interval = max(
            1.0,
            float(self.config.heartbeat_interval_seconds),
        )
        while not self._heartbeat_stop.wait(interval):
            try:
                self._write_heartbeat()
            except Exception as error:
                atomic_write_json(
                    self._path("heartbeat_error.json"),
                    {
                        "stage": STAGE,
                        "run_id": self.run_id,
                        "created_at": utc_now(),
                        "error_type": type(error).__name__,
                        "error": str(error),
                    },
                )
                return

    def _start_heartbeat(self) -> None:
        if self._heartbeat_thread is not None:
            return
        self._heartbeat_stop.clear()
        self._write_heartbeat()
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop,
            name="stage6d11-heartbeat",
            daemon=True,
        )
        self._heartbeat_thread.start()

    def _stop_heartbeat(self) -> None:
        self._heartbeat_stop.set()
        thread = self._heartbeat_thread
        if thread is not None:
            thread.join(timeout=2.0)
        self._heartbeat_thread = None
        try:
            self._write_heartbeat(
                "TERMINAL" if self.terminal_status else "STOPPED"
            )
        except Exception:
            pass

    def _prepare(self) -> None:
        if self.config.resume:
            self._resume()
            return
        if self.output.exists():
            unexpected = [
                path
                for path in self.output.iterdir()
                if not (
                    path.name == "console.log"
                    and path.is_file()
                    and path.stat().st_size == 0
                )
            ]
            if unexpected:
                raise ControllerError("OUTPUT_DIR_NOT_EMPTY")
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / "attempts").mkdir(exist_ok=True)
        for name in JSONL_ARTIFACTS:
            self._path(name).write_text("", encoding="utf-8")
        started = datetime.now(timezone.utc)
        self.run_id = (
            f"{started.strftime('%Y%m%dT%H%M%S%fZ')}-"
            f"{uuid.uuid4().hex[:8]}"
        )
        computed_freeze = build_source_freeze_manifest(
            self.config,
            root=self.root,
        )
        if self.config.source_freeze_file:
            supplied_freeze = read_json(
                self.config.source_freeze_file
            )
            for key in (
                "stage",
                "source_fingerprint",
                "config_fingerprint",
                "input_fingerprint",
            ):
                if supplied_freeze.get(key) != computed_freeze.get(
                    key
                ):
                    raise ControllerError(
                        f"SOURCE_FINGERPRINT_MISMATCH:{key}"
                    )
            supplied_git = supplied_freeze.get("git_state", {})
            computed_git = computed_freeze.get("git_state", {})
            for key in (
                "branch",
                "head_commit",
                "worktree_status",
            ):
                if supplied_git.get(key) != computed_git.get(key):
                    raise ControllerError(
                        f"SOURCE_FINGERPRINT_MISMATCH:GIT_{key}"
                    )
            freeze = supplied_freeze
        else:
            freeze = computed_freeze
        self.source_identity = dict(
            freeze["source_fingerprint"]
        )
        self.frozen_git_state = dict(freeze.get("git_state", {}))
        self.frozen_input_fingerprint = str(
            freeze.get("input_fingerprint", "")
        )
        self.inventory = dict(
            freeze.get("input_inventory")
            or input_inventory(self.config)
        )
        self.expected_pool_manifest_sha256 = str(
            self.inventory.get("canonical_manifest", {}).get(
                "sha256", ""
            )
        ) or None
        git = git_state(self.root)
        run_manifest = {
            "stage": STAGE,
            "code_path_version": CODE_PATH_VERSION,
            "run_id": self.run_id,
            "code_epoch": self.config.code_epoch,
            "run_started_at": started.isoformat(),
            "run_complete": False,
            "branch": git["branch"],
            "head_commit": git["head_commit"],
            "initial_worktree_status": git["worktree_status"],
            "authorized_branch_override": (
                self.config.authorized_branch_override
            ),
            "stale_expected_branch": (
                self.config.stale_expected_branch
            ),
            "effective_expected_branch": (
                self.config.expected_branch
            ),
        }
        atomic_write_json(
            self._path("run_manifest.json"),
            run_manifest,
        )
        atomic_write_json(
            self._path("controller_config.json"),
            {
                **asdict(self.config),
                "config_fingerprint": self.config_fingerprint,
            },
        )
        atomic_write_json(
            self._path("input_artifact_inventory.json"),
            self.inventory,
        )
        freeze = {
            **freeze,
            "run_id": self.run_id,
            "consumed_at": utc_now(),
        }
        atomic_write_json(
            self._path("source_freeze_manifest.json"),
            freeze,
        )
        self._write_state()

    def _resume(self) -> None:
        if not self._path("run_manifest.json").is_file():
            raise ControllerError("RESUME_RUN_MANIFEST_MISSING")
        manifest = read_json(self._path("run_manifest.json"))
        state = read_json(self._path("controller_state.json"))
        reopened_terminal_checkpoint = False
        reopen_terminal_status = ""
        if (
            manifest.get("run_complete") is True
            or self._path("DONE.json").is_file()
        ):
            done = (
                read_json(self._path("DONE.json"))
                if self._path("DONE.json").is_file()
                else {}
            )
            terminal_status = str(
                done.get("terminal_status")
                or manifest.get("terminal_status")
                or ""
            )
            if not (
                terminal_status == "BUDGET_STOP"
                and self.config
                .resume_additional_search_wall_clock_seconds
                > 0
            ):
                raise ControllerError(
                    "RESUME_RUN_ALREADY_TERMINAL"
                )
            reopen_terminal_status = terminal_status
        stored_config = read_json(
            self._path("controller_config.json")
        )
        freeze = read_json(
            self._path("source_freeze_manifest.json")
        )
        if manifest.get("stage") != STAGE:
            raise ControllerError("RESUME_STAGE_MISMATCH")
        if (
            stored_config.get("config_fingerprint")
            != self.config_fingerprint
        ):
            raise ControllerError(
                "SOURCE_FINGERPRINT_MISMATCH:CONFIG"
            )
        current_source = source_fingerprint(self.root)
        current_inventory = input_inventory(self.config)
        stored_inventory = read_json(
            self._path("input_artifact_inventory.json")
        )
        if (
            current_source.get("sha256")
            != freeze.get("source_fingerprint", {}).get("sha256")
        ):
            raise ControllerError("SOURCE_FINGERPRINT_MISMATCH")
        current_git = git_state(self.root)
        frozen_git = freeze.get("git_state", {})
        for key in ("branch", "head_commit", "worktree_status"):
            if current_git.get(key) != frozen_git.get(key):
                raise ControllerError(
                    f"SOURCE_FINGERPRINT_MISMATCH:GIT_{key}"
                )
        for name in JSONL_ARTIFACTS:
            read_recoverable_controller_jsonl(
                self._path(name)
            )
        current_pool = load_canonical_pool_state(
            self.config.canonical_pool_dir
        )
        reconciled_pool_receipt_ids: list[str] = []
        if (
            state.get("canonical_pool_manifest_sha256")
            != current_pool.get("manifest_sha256")
        ):
            recorded_receipts = read_recoverable_controller_jsonl(
                self._path("promotion_receipts.jsonl")
            )
            reconciled_pool_receipt_ids = [
                str(row.get("receipt_id"))
                for row in recorded_receipts
                if row.get("run_id") == manifest.get("run_id")
                and row.get("after_manifest_sha256")
                == current_pool.get("manifest_sha256")
            ]
            intents = read_recoverable_controller_jsonl(
                self._path("promotion_intents.jsonl")
            )
            intent_by_promotion_id = {
                str(row.get("promotion_id")): row
                for row in intents
                if row.get("run_id") == manifest.get("run_id")
                and row.get(
                    "canonical_manifest_sha256_before"
                )
                == state.get("canonical_pool_manifest_sha256")
            }
            canonical_receipts = [
                read_json(path)
                for path in sorted(
                    (
                        Path(self.config.canonical_pool_dir)
                        / "receipts"
                    ).glob("*.json")
                )
            ]
            owned_receipts = [
                row
                for row in canonical_receipts
                if row.get("after_manifest_sha256")
                == current_pool.get("manifest_sha256")
                and str(row.get("promotion_id"))
                in intent_by_promotion_id
            ]
            if owned_receipts:
                existing_receipt_ids = {
                    str(row.get("receipt_id"))
                    for row in recorded_receipts
                }
                for receipt in owned_receipts:
                    receipt_id = str(receipt.get("receipt_id"))
                    if receipt_id not in existing_receipt_ids:
                        append_jsonl(
                            self._path(
                                "promotion_receipts.jsonl"
                            ),
                            {
                                "run_id": manifest.get("run_id"),
                                "receipt_role": (
                                    "RECOVERED_CANONICAL_RECEIPT"
                                ),
                                **receipt,
                            },
                        )
                        existing_receipt_ids.add(receipt_id)
                    reconciled_pool_receipt_ids.append(receipt_id)
                owned_promotion_ids = {
                    str(row.get("promotion_id"))
                    for row in owned_receipts
                }
                self.reconciled_promotion_intents = [
                    dict(intent_by_promotion_id[promotion_id])
                    for promotion_id in sorted(
                        owned_promotion_ids
                    )
                ]
            reconciled_pool_receipt_ids = sorted(
                set(reconciled_pool_receipt_ids)
            )
            if not reconciled_pool_receipt_ids:
                self.external_pool_mutation_detected = True
                raise ControllerError("EXTERNAL_POOL_MUTATION")
        for key, expected in stored_inventory.items():
            if key in {"fingerprint", "canonical_manifest"}:
                continue
            if current_inventory.get(key) != expected:
                raise ControllerError(
                    f"INPUT_ARTIFACT_MISMATCH:{key}"
                )
        if reopen_terminal_status:
            checkpoint_dir = (
                self.output
                / "terminal_checkpoints"
                / (
                    f"sequence_{int(state.get('sequence', 0)):08d}_"
                    f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
                )
            )
            checkpoint_dir.mkdir(parents=True, exist_ok=False)
            atomic_write_json(
                checkpoint_dir / "run_manifest.json",
                manifest,
            )
            for name in ("DONE.json", "final_summary.json"):
                source = self._path(name)
                if source.is_file():
                    os.replace(source, checkpoint_dir / name)
            manifest.update(
                {
                    "run_complete": False,
                    "terminal_status": None,
                    "resumed_from_terminal_status": (
                        reopen_terminal_status
                    ),
                    "resumed_at": utc_now(),
                    "resume_additional_search_wall_clock_seconds": (
                        self.config
                        .resume_additional_search_wall_clock_seconds
                    ),
                }
            )
            atomic_write_json(
                self._path("run_manifest.json"),
                manifest,
            )
            reopened_terminal_checkpoint = True
        self.run_id = str(manifest.get("run_id"))
        self.source_identity = current_source
        self.frozen_git_state = dict(freeze.get("git_state", {}))
        self.frozen_input_fingerprint = str(
            freeze.get("input_fingerprint", "")
        )
        self.inventory = current_inventory
        self.expected_pool_manifest_sha256 = str(
            current_pool.get("manifest_sha256")
        )
        self.sequence = int(state.get("sequence", 0))
        heartbeat = (
            read_json(self._path("heartbeat.json"))
            if self._path("heartbeat.json").is_file()
            else {}
        )
        self.prior_elapsed_seconds = max(
            float(state.get("elapsed_seconds", 0.0)),
            float(heartbeat.get("elapsed_seconds", 0.0)),
        )
        self.effective_search_wall_clock_seconds = float(
            state.get(
                "effective_search_wall_clock_seconds",
                self.config.max_search_wall_clock_seconds,
            )
        )
        if reopened_terminal_checkpoint:
            self.effective_search_wall_clock_seconds = (
                self.prior_elapsed_seconds
                + self.config
                .resume_additional_search_wall_clock_seconds
            )
        self.started_monotonic = time.monotonic()
        self.current_state = str(
            state.get("state", "PREDECESSOR_GATE")
        )
        self.terminal_status = ""
        self.resume_candidate_universe_fingerprint = state.get(
            "candidate_universe_fingerprint"
        )
        self.attempts = read_recoverable_controller_jsonl(
            self._path("candidate_attempts.jsonl")
        )
        reconciliation = self._reconcile_attempt_directories()
        self.strict_successes = read_recoverable_controller_jsonl(
            self._path("strict_successes.jsonl")
        )
        self.promotion_receipts = read_recoverable_controller_jsonl(
            self._path("promotion_receipts.jsonl")
        )
        self.screened_candidate_count = sum(
            row.get("policy") == "SCREEN"
            for row in self.attempts
        )
        self.full_pipeline_attempt_count = sum(
            row.get("policy") != "SCREEN"
            for row in self.attempts
        )
        self.subprocess_timeout_count = sum(
            bool(row.get("timeout")) for row in self.attempts
        )
        self.plateau_counter = int(
            state.get("plateau_counter", 0)
        )
        if self._path("initial_pool_snapshot.json").is_file():
            self.initial_pool_snapshot = read_json(
                self._path("initial_pool_snapshot.json")
            )
        if self._path(
            "initial_frontier_snapshot.json"
        ).is_file():
            self.initial_frontier_snapshot = read_json(
                self._path("initial_frontier_snapshot.json")
            )
        self.checkpoint_resume_count = int(
            state.get("checkpoint_resume_count", 0)
        ) + 1
        self._event(
            "RESUME",
            {
                "checkpoint_resume_count": (
                    self.checkpoint_resume_count
                ),
                "prior_state": self.current_state,
                "attempt_reconciliation": reconciliation,
                "canonical_pool_reconciled_from_receipts": (
                    bool(reconciled_pool_receipt_ids)
                ),
                "reconciled_pool_receipt_ids": (
                    reconciled_pool_receipt_ids
                ),
                "reopened_terminal_budget_checkpoint": (
                    reopened_terminal_checkpoint
                ),
                "effective_search_wall_clock_seconds": (
                    self.effective_search_wall_clock_seconds
                ),
            },
        )

    def _reconcile_attempt_directories(self) -> dict[str, Any]:
        attempts_dir = self.output / "attempts"
        attempts_dir.mkdir(parents=True, exist_ok=True)
        completed_ids = {
            str(row.get("attempt_id")) for row in self.attempts
        }
        failure_rows = read_recoverable_controller_jsonl(
            self._path("failure_ledger.jsonl")
        )
        interrupted_ids = {
            str(row.get("attempt_id"))
            for row in failure_rows
            if row.get("classification") == "INTERRUPTED_ATTEMPT"
        }
        recovered: list[str] = []
        interrupted: list[str] = []
        for attempt_dir in sorted(
            path for path in attempts_dir.iterdir() if path.is_dir()
        ):
            attempt_id = attempt_dir.name
            manifest_path = attempt_dir / "attempt_manifest.json"
            result_path = attempt_dir / "attempt_result.json"
            manifest = (
                read_json(manifest_path)
                if manifest_path.is_file()
                else {}
            )
            if manifest and (
                manifest.get("attempt_id") != attempt_id
                or manifest.get("source_fingerprint")
                != self.source_identity.get("sha256")
                or manifest.get("config_fingerprint")
                != self.config_fingerprint
            ):
                raise ControllerError(
                    "CONTROLLER_INVARIANT_BUG:"
                    f"ATTEMPT_MANIFEST_MISMATCH:{attempt_id}"
                )
            if result_path.is_file():
                result = read_json(result_path)
                if result.get("attempt_id") != attempt_id:
                    raise ControllerError(
                        "CONTROLLER_INVARIANT_BUG:"
                        f"ATTEMPT_RESULT_MISMATCH:{attempt_id}"
                    )
                if attempt_id not in completed_ids:
                    append_jsonl(
                        self._path("candidate_attempts.jsonl"),
                        result,
                    )
                    self.attempts.append(result)
                    completed_ids.add(attempt_id)
                    recovered.append(attempt_id)
                continue
            interrupted.append(attempt_id)
            marker = {
                "stage": STAGE,
                "run_id": self.run_id,
                "attempt_id": attempt_id,
                "detected_at": utc_now(),
                "classification": "INTERRUPTED_ATTEMPT",
                "attempt_manifest_present": manifest_path.is_file(),
                "attempt_result_present": False,
                "safe_resume_disposition": (
                    "NOT_COUNTED_COMPLETE_RETRY_WITH_NEW_ATTEMPT_ID"
                ),
            }
            if not (attempt_dir / "interrupted_attempt.json").is_file():
                atomic_write_json(
                    attempt_dir / "interrupted_attempt.json",
                    marker,
                )
            if attempt_id not in interrupted_ids:
                append_jsonl(
                    self._path("failure_ledger.jsonl"),
                    {
                        **marker,
                        "candidate_id": manifest.get("candidate_id"),
                        "edge_set_hash": manifest.get(
                            "edge_set_hash"
                        ),
                        "policy": manifest.get("policy"),
                    },
                )
                interrupted_ids.add(attempt_id)
        self.interrupted_attempt_count = len(interrupted)
        return {
            "recovered_completed_attempt_ids": recovered,
            "interrupted_attempt_ids": interrupted,
            "recovered_completed_count": len(recovered),
            "interrupted_count": len(interrupted),
        }

    def _assert_source_frozen(self) -> None:
        current = source_fingerprint(self.root)
        if current.get("sha256") != self.source_identity.get(
            "sha256"
        ):
            raise ControllerError("SOURCE_FINGERPRINT_MISMATCH")
        if (
            stable_json_hash(self.config.scientific_dict())
            != self.config_fingerprint
        ):
            raise ControllerError(
                "SOURCE_FINGERPRINT_MISMATCH:CONFIG"
            )
        current_inventory = input_inventory(self.config)
        for key, expected in self.inventory.items():
            if key in {"fingerprint", "canonical_manifest"}:
                continue
            if current_inventory.get(key) != expected:
                raise ControllerError(
                    f"INPUT_ARTIFACT_MISMATCH:{key}"
                )
        current_git = git_state(self.root)
        for key in ("branch", "head_commit", "worktree_status"):
            if (
                self.frozen_git_state
                and current_git.get(key)
                != self.frozen_git_state.get(key)
            ):
                raise ControllerError(
                    f"SOURCE_FINGERPRINT_MISMATCH:GIT_{key}"
                )
        self._assert_pool_ownership()

    def _assert_pool_ownership(self) -> None:
        manifest_path = (
            Path(self.config.canonical_pool_dir)
            / "manifest.json"
        )
        if not manifest_path.is_file():
            raise ControllerError("EXTERNAL_POOL_MUTATION")
        current_hash = file_sha256(manifest_path)
        if (
            self.expected_pool_manifest_sha256 is not None
            and current_hash
            != self.expected_pool_manifest_sha256
        ):
            self.external_pool_mutation_detected = True
            raise ControllerError("EXTERNAL_POOL_MUTATION")

    def _event(
        self,
        event_type: str,
        payload: Mapping[str, Any] | None = None,
    ) -> None:
        self.sequence += 1
        append_jsonl(
            self._path("controller_events.jsonl"),
            {
                "sequence": self.sequence,
                "created_at": utc_now(),
                "event_type": event_type,
                "state": self.current_state,
                "payload": dict(payload or {}),
            },
        )
        self._write_state()

    def _transition(
        self,
        state: str,
        payload: Mapping[str, Any] | None = None,
    ) -> None:
        if state not in CONTROLLER_STATES:
            raise ControllerError(
                f"CONTROLLER_INVARIANT_BUG:UNKNOWN_STATE:{state}"
            )
        previous = self.current_state
        self.current_state = state
        self._event(
            "STATE_TRANSITION",
            {
                "from": previous,
                "to": state,
                **dict(payload or {}),
            },
        )

    def _write_state(self) -> None:
        pool_hash = None
        manifest_path = (
            Path(self.config.canonical_pool_dir)
            / "manifest.json"
        )
        if manifest_path.is_file():
            pool_hash = file_sha256(manifest_path)
        if (
            self.expected_pool_manifest_sha256 is not None
            and pool_hash != self.expected_pool_manifest_sha256
        ):
            self.external_pool_mutation_detected = True
            raise ControllerError("EXTERNAL_POOL_MUTATION")
        atomic_write_json(
            self._path("controller_state.json"),
            {
                "stage": STAGE,
                "run_id": self.run_id,
                "sequence": self.sequence,
                "state": self.current_state,
                "elapsed_seconds": self.elapsed_seconds,
                "remaining_search_seconds": (
                    self.remaining_search_seconds
                ),
                "plateau_counter": self.plateau_counter,
                "checkpoint_resume_count": (
                    self.checkpoint_resume_count
                ),
                "canonical_pool_manifest_sha256": pool_hash,
                "screened_candidate_count": (
                    self.screened_candidate_count
                ),
                "full_pipeline_attempt_count": (
                    self.full_pipeline_attempt_count
                ),
                "interrupted_attempt_count": (
                    self.interrupted_attempt_count
                ),
                "terminal_status": self.terminal_status,
                "candidate_universe_fingerprint": (
                    self.universe.get("fingerprint")
                ),
            },
        )
        if self._heartbeat_thread is not None:
            self._write_heartbeat()

    def _record_pool_snapshot(
        self,
        reason: str,
    ) -> dict[str, Any]:
        self._assert_pool_ownership()
        audit = audit_canonical_pool(
            self.config.canonical_pool_dir
        )
        if not audit["valid"]:
            raise ControllerError(
                "CONTROLLER_INVARIANT_BUG:POOL_AUDIT:"
                + ";".join(audit["issues"])
            )
        snapshot = {
            "sequence": self.sequence,
            "created_at": utc_now(),
            "reason": reason,
            "manifest_sha256": audit["manifest_sha256"],
            "edge_set_count": audit["edge_set_count"],
            "route_variant_count": audit[
                "route_variant_count"
            ],
            "alias_count": audit["alias_count"],
            "d4_orbit_count": len(
                {
                    canonical_d4_orbit_key(row["edge_list"])
                    for row in audit["state"].get(
                        "edge_sets", []
                    )
                }
            ),
            "coverage": audit["coverage"],
        }
        append_jsonl(
            self._path("canonical_pool_snapshots.jsonl"),
            snapshot,
        )
        append_jsonl(
            self._path("coverage_history.jsonl"),
            snapshot,
        )
        self.pool_audit = audit
        self.expected_pool_manifest_sha256 = str(
            audit["manifest_sha256"]
        )
        return snapshot

    def _build_universe(self) -> None:
        strict_hashes = {
            str(row["edge_set_hash"])
            for row in self.pool_audit["state"].get(
                "edge_sets", []
            )
        }
        self.universe = load_candidate_universe(
            self.config.macro_candidate_file,
            strict_hashes=strict_hashes,
        )
        if self.universe["source_record_count"] <= 0:
            raise ControllerError("CANDIDATE_UNIVERSE_INVALID")
        if (
            self.resume_candidate_universe_fingerprint
            and self.resume_candidate_universe_fingerprint
            != self.universe["fingerprint"]
        ):
            raise ControllerError(
                "CANDIDATE_UNIVERSE_INVALID:"
                "STATE_FINGERPRINT_MISMATCH"
            )
        existing_records = read_recoverable_controller_jsonl(
            self._path("candidate_universe.jsonl")
        )
        existing_orbits = read_recoverable_controller_jsonl(
            self._path("d4_orbits.jsonl")
        )
        if existing_records:
            existing_fingerprint = stable_json_hash(
                [
                    {
                        "edge_set_hash": row["edge_set_hash"],
                        "candidate_ids": row.get(
                            "candidate_ids", []
                        ),
                    }
                    for row in existing_records
                ]
            )
            if existing_fingerprint != self.universe["fingerprint"]:
                raise ControllerError(
                    "CANDIDATE_UNIVERSE_INVALID:"
                    "RESUME_FINGERPRINT_MISMATCH"
                )
        else:
            for row in self.universe["candidate_records"]:
                append_jsonl(
                    self._path("candidate_universe.jsonl"),
                    row,
                )
        if existing_orbits:
            if stable_json_hash(existing_orbits) != stable_json_hash(
                self.universe["d4_orbits"]
            ):
                raise ControllerError(
                    "CANDIDATE_UNIVERSE_INVALID:"
                    "D4_ORBIT_FINGERPRINT_MISMATCH"
                )
        else:
            for row in self.universe["d4_orbits"]:
                append_jsonl(self._path("d4_orbits.jsonl"), row)

    def _build_frontier(
        self,
        *,
        reason: str,
    ) -> dict[str, Any]:
        strict_records = self.pool_audit["state"].get(
            "edge_sets", []
        )
        strict_hashes = {
            str(row["edge_set_hash"]) for row in strict_records
        }
        combined = [
            *self.universe["candidate_records"],
            *strict_records,
        ]
        history_by_hash = self._attempt_history_by_hash()
        evidence = {
            edge_hash: max(
                (
                    int(row.get("maximum_assignable", 0) or 0)
                    for row in rows
                ),
                default=0,
            )
            for edge_hash, rows in history_by_hash.items()
        }
        failures = {
            edge_hash: len(rows)
            for edge_hash, rows in history_by_hash.items()
        }
        orientations = {
            row["edge_set_hash"]: len(
                next(
                    orbit["edge_set_hashes"]
                    for orbit in self.universe["d4_orbits"]
                    if orbit["d4_orbit_key"]
                    == row["d4_orbit_key"]
                )
            )
            for row in self.universe["candidate_records"]
        }
        exact = enumerate_ranked_abstract_plans(
            combined,
            strict_hashes=strict_hashes,
            legalizability_evidence=evidence,
            failed_attempt_counts=failures,
            orientation_counts=orientations,
            max_plans=self.config.max_abstract_plans,
        )
        partial = compute_partial_frontier(
            combined,
            strict_hashes=strict_hashes,
        )
        packing = compute_strict_set_packing_state(
            strict_records
        )
        coverage = edge_coverage_audit(strict_records)
        plan_features = compute_candidate_plan_features(
            self.universe["candidate_records"],
            exact["plans"],
            strict_hashes=strict_hashes,
        )
        snapshot = {
            "sequence": self.sequence,
            "created_at": utc_now(),
            "reason": reason,
            "strict_hashes": sorted(strict_hashes),
            "strict_coverage": coverage,
            "strict_set_packing": packing,
            "abstract_exact_cover": {
                key: value
                for key, value in exact.items()
                if key != "plans"
            },
            "partial_frontier": partial,
            "best_plan": (
                exact["plans"][0] if exact["plans"] else None
            ),
            "plan_features": plan_features,
        }
        for plan in exact["plans"]:
            append_jsonl(
                self._path(
                    "abstract_exact_cover_plans.jsonl"
                ),
                {
                    "frontier_sequence": self.sequence,
                    **plan,
                },
            )
        append_jsonl(
            self._path("abstract_frontier_history.jsonl"),
            {
                key: value
                for key, value in snapshot.items()
                if key != "plan_features"
            },
        )
        self.frontier = snapshot
        return snapshot

    def _attempt_history_by_hash(
        self,
    ) -> dict[str, list[dict[str, Any]]]:
        history: dict[str, list[dict[str, Any]]] = defaultdict(
            list
        )
        for row in self.attempts:
            history[str(row.get("edge_set_hash"))].append(row)
        return history

    def _select_candidate(
        self,
    ) -> tuple[dict[str, Any], str, dict[str, Any]] | None:
        strict_hashes = set(self.frontier["strict_hashes"])
        strict_edges = {
            normalize_edge(edge)
            for row in self.pool_audit["state"].get(
                "edge_sets", []
            )
            for edge in row.get("edge_list", [])
        }
        strict_records = self.pool_audit["state"].get(
            "edge_sets", []
        )
        strict_masks = [
            set(normalize_edge_set(row.get("edge_list", [])))
            for row in strict_records
        ]
        candidate_edge_frequency: Counter[Edge] = Counter()
        for record in self.universe["candidate_records"]:
            candidate_edge_frequency.update(
                normalize_edge_set(record["edge_list"])
            )
        history = self._attempt_history_by_hash()
        attempted_hashes_by_orbit: dict[str, set[str]] = (
            defaultdict(set)
        )
        strict_orbits = {
            canonical_d4_orbit_key(row.get("edge_list", []))
            for row in strict_records
        }
        for edge_hash, rows in history.items():
            if rows:
                attempted_hashes_by_orbit[
                    str(rows[-1].get("d4_orbit_key"))
                ].add(edge_hash)
        choices = []
        for record in self.universe["candidate_records"]:
            edge_hash = str(record["edge_set_hash"])
            if edge_hash in strict_hashes:
                continue
            rows = history.get(edge_hash, [])
            policy = choose_policy_from_evidence(rows)
            if policy is None:
                continue
            if (
                policy == "SCREEN"
                and self.screened_candidate_count
                >= self.config.max_screened_candidates
            ):
                continue
            if (
                policy != "SCREEN"
                and self.full_pipeline_attempt_count
                >= self.config.max_full_pipeline_attempts
            ):
                continue
            orbit = str(record["d4_orbit_key"])
            attempted_orientations = attempted_hashes_by_orbit[
                orbit
            ]
            max_orientation = (
                self.config.max_orientations_per_orbit
            )
            near_complete = any(
                int(row.get("maximum_assignable", 0) or 0)
                >= 28
                for attempted_hash in attempted_orientations
                for row in history.get(attempted_hash, [])
            )
            plan_feature = self.frontier[
                "plan_features"
            ].get(edge_hash, {})
            if (
                near_complete
                and int(
                    plan_feature.get(
                        "plan_participation_count", 0
                    )
                    or 0
                )
                > 0
            ):
                max_orientation = (
                    self.config
                    .max_near_complete_orientations_per_orbit
                )
            if (
                edge_hash not in attempted_orientations
                and len(attempted_orientations)
                >= max_orientation
            ):
                continue
            edges = set(
                normalize_edge_set(record["edge_list"])
            )
            marginal = len(edges - strict_edges)
            rarity = sum(
                1.0
                / max(1, candidate_edge_frequency[edge])
                for edge in edges - strict_edges
            )
            disjoint_partners = sum(
                not (edges & strict_set)
                for strict_set in strict_masks
            )
            projected = int(disjoint_partners > 0)
            prior_max = max(
                (
                    int(row.get("maximum_assignable", 0) or 0)
                    for row in rows
                ),
                default=0,
            )
            base_priority = candidate_priority_tuple(
                plan_features=plan_feature,
                projected_set_packing_improvement=projected,
                marginal_uncovered_edge_count=marginal,
                rarity_weighted_uncovered_contribution=rarity,
                disjoint_strict_partner_count=disjoint_partners,
                prior_max_assignable=prior_max,
                retry_count=len(rows),
                d4_orbit_novel=orbit not in strict_orbits,
                edge_set_hash=edge_hash,
            )
            selection_mode = "EXACT_COVER_FRONTIER"
            priority: tuple[Any, ...] = base_priority
            if self.plateau_counter >= 8:
                selection_mode = "PLATEAU_ORBIT_RARITY_EXPLORATION"
                priority = (
                    0 if orbit not in strict_orbits else 1,
                    -float(rarity),
                    len(rows),
                    edge_hash,
                    *base_priority,
                )
            features = {
                "edge_set_hash": edge_hash,
                "candidate_id": record.get(
                    "primary_candidate_id"
                ),
                "d4_orbit_key": orbit,
                "policy": policy,
                "selection_mode": selection_mode,
                "priority_tuple": list(priority),
                "plan_features": plan_feature,
                "projected_strict_set_packing_improvement": (
                    projected
                ),
                "marginal_uncovered_edge_count": marginal,
                "rarity_weighted_uncovered_contribution": (
                    rarity
                ),
                "disjoint_strict_partner_count": (
                    disjoint_partners
                ),
                "prior_max_assignable": prior_max,
                "retry_count": len(rows),
                "d4_orbit_novel": orbit not in strict_orbits,
            }
            choices.append((priority, record, policy, features))
        if not choices:
            return None
        choices.sort(key=lambda item: item[0])
        selected = choices[0]
        append_jsonl(
            self._path("candidate_priority_history.jsonl"),
            {
                "sequence": self.sequence,
                "created_at": utc_now(),
                "selected_edge_set_hash": selected[1][
                    "edge_set_hash"
                ],
                "eligible_candidate_count": len(choices),
                "ranked_candidates": [
                    item[3] for item in choices[:100]
                ],
            },
        )
        return selected[1], selected[2], selected[3]

    def _attempt_id(
        self,
        candidate: Mapping[str, Any],
        policy: str,
    ) -> str:
        attempts_dir = self.output / "attempts"
        existing_attempt_directory_count = sum(
            path.is_dir()
            for path in attempts_dir.iterdir()
        )
        return (
            "attempt_"
            + stable_json_hash(
                {
                    "run_id": self.run_id,
                    "edge_set_hash": candidate[
                        "edge_set_hash"
                    ],
                    "policy": policy,
                    "attempt_number": (
                        existing_attempt_directory_count
                    ),
                    "source_fingerprint": self.source_identity[
                        "sha256"
                    ],
                    "config_fingerprint": (
                        self.config_fingerprint
                    ),
                }
            )[:24]
        )

    def _run_strict_workers(
        self,
        *,
        bound_path: Path,
        attempt_dir: Path,
    ) -> list[dict[str, Any]]:
        worker_results = []
        worker_dir = attempt_dir / "d4_workers"
        worker_dir.mkdir(parents=True, exist_ok=True)
        for transform in D4_POINT_TRANSFORMS:
            result_path = worker_dir / f"{transform}.json"
            stdout_path = worker_dir / f"{transform}.stdout.log"
            stderr_path = worker_dir / f"{transform}.stderr.log"
            command = [
                sys.executable,
                str(
                    self.root
                    / "experiments/run_strict_promotion_worker.py"
                ),
                "--bound-artifact",
                str(bound_path),
                "--transform",
                transform,
                "--output",
                str(result_path),
            ]
            started = time.monotonic()
            try:
                completed = subprocess.run(
                    command,
                    cwd=self.root,
                    capture_output=True,
                    text=True,
                    timeout=(
                        self.config.per_verifier_timeout_seconds
                    ),
                    check=False,
                )
            except subprocess.TimeoutExpired as error:
                self.subprocess_timeout_count += 1
                stdout_path.write_text(
                    error.stdout or "",
                    encoding="utf-8",
                )
                stderr_path.write_text(
                    error.stderr or "",
                    encoding="utf-8",
                )
                raise ControllerError(
                    f"SUBPROCESS_TIMEOUT:D4:{transform}"
                ) from error
            stdout_path.write_text(
                completed.stdout,
                encoding="utf-8",
            )
            stderr_path.write_text(
                completed.stderr,
                encoding="utf-8",
            )
            if completed.returncode != 0 or not result_path.is_file():
                raise ControllerError(
                    f"D4_CLOSURE_FAILED:{transform}:"
                    f"{completed.returncode}"
                )
            result = read_json(result_path)
            result["worker_elapsed_seconds"] = (
                time.monotonic() - started
            )
            result["worker_exit_code"] = completed.returncode
            worker_results.append(result)
        return worker_results

    def _promote_success(
        self,
        *,
        evidence: AttemptEvidence,
        attempt_dir: Path,
    ) -> dict[str, Any]:
        verify_report = evidence.diagnostics.get(
            "verify_report", {}
        )
        bound = make_bound_strict_artifact(
            source_stage=STAGE,
            run_id=self.run_id,
            candidate_id=int(evidence.candidate_id),
            selected_joint_options=(
                evidence.selected_joint_options
            ),
            selected_routes=evidence.selected_routes,
            verify_report=verify_report,
        )
        bound_path = attempt_dir / "bound_strict_artifact.json"
        write_bound_artifact(bound_path, bound)
        worker_results = self._run_strict_workers(
            bound_path=bound_path,
            attempt_dir=attempt_dir,
        )
        transforms_path = attempt_dir / "d4_transforms.jsonl"
        transforms_path.write_text("", encoding="utf-8")
        for result in worker_results:
            append_jsonl(transforms_path, result)
        self._assert_pool_ownership()

        def record_promotion_intent(
            plan: Mapping[str, Any],
        ) -> None:
            intent = {
                "stage": STAGE,
                "run_id": self.run_id,
                "attempt_id": attempt_dir.name,
                "candidate_id": evidence.candidate_id,
                "edge_set_hash": evidence.edge_set_hash,
                "d4_orbit_key": evidence.d4_orbit_key,
                "promotion_id": plan.get("promotion_id"),
                "canonical_manifest_sha256_before": (
                    plan.get(
                        "canonical_manifest_sha256_before"
                    )
                ),
                "planned_state_sha256": plan.get(
                    "planned_state_sha256"
                ),
                "bound_artifact_path": str(bound_path.resolve()),
                "d4_transform_artifact_path": str(
                    transforms_path.resolve()
                ),
                "created_at": utc_now(),
                "status": "INTENT_COMMITTED",
            }
            atomic_write_json(
                attempt_dir / "promotion_intent.json",
                intent,
            )
            append_jsonl(
                self._path("promotion_intents.jsonl"),
                intent,
            )
            self._event(
                "PROMOTION_INTENT_COMMITTED",
                {
                    "attempt_id": attempt_dir.name,
                    "promotion_id": plan.get("promotion_id"),
                },
            )

        promotion = promote_strict_orbit(
            bound=bound,
            transform_results=worker_results,
            canonical_pool_dir=self.config.canonical_pool_dir,
            require_idempotent_replay=True,
            before_apply=record_promotion_intent,
        )
        self.expected_pool_manifest_sha256 = str(
            promotion["canonical_manifest_sha256_after"]
        )
        atomic_write_json(
            attempt_dir / "promotion_result.json",
            promotion,
        )
        for receipt_name in (
            "first_receipt",
            "idempotent_receipt",
        ):
            receipt = promotion.get(receipt_name)
            if receipt:
                row = {
                    "run_id": self.run_id,
                    "candidate_id": evidence.candidate_id,
                    "edge_set_hash": evidence.edge_set_hash,
                    "receipt_role": receipt_name,
                    **receipt,
                }
                append_jsonl(
                    self._path("promotion_receipts.jsonl"),
                    row,
                )
                self.promotion_receipts.append(row)
        success = {
            "run_id": self.run_id,
            "candidate_id": evidence.candidate_id,
            "source_edge_set_hash": evidence.edge_set_hash,
            "d4_orbit_key": evidence.d4_orbit_key,
            "strict_route_artifact": str(bound_path),
            "d4_transform_artifact": str(transforms_path),
            "promotion_result_path": str(
                attempt_dir / "promotion_result.json"
            ),
            "canonical_manifest_sha256_after": promotion[
                "canonical_manifest_sha256_after"
            ],
            "strict_legal_transform_count": promotion[
                "validation"
            ]["orbit"]["strict_legal_transform_count"],
            "promoted_unique_edge_set_count": promotion[
                "first_receipt"
            ].get("new_edge_set_count", 0),
        }
        append_jsonl(
            self._path("strict_successes.jsonl"),
            success,
        )
        self.strict_successes.append(success)
        return promotion

    def _complete_reconciled_promotions(self) -> None:
        if not self.reconciled_promotion_intents:
            return
        existing_receipt_ids = {
            str(row.get("receipt_id"))
            for row in self.promotion_receipts
        }
        existing_success_edge_hashes = {
            str(row.get("source_edge_set_hash"))
            for row in self.strict_successes
        }
        for intent in self.reconciled_promotion_intents:
            bound_path = Path(str(intent["bound_artifact_path"]))
            transforms_path = Path(
                str(intent["d4_transform_artifact_path"])
            )
            if not bound_path.is_file() or not transforms_path.is_file():
                raise ControllerError(
                    "PROMOTION_BLOCKED:"
                    "RECONCILIATION_ARTIFACT_MISSING"
                )
            bound = bound_artifact_from_json(read_json(bound_path))
            transform_results = (
                read_recoverable_controller_jsonl(
                    transforms_path
                )
            )
            promotion = promote_strict_orbit(
                bound=bound,
                transform_results=transform_results,
                canonical_pool_dir=self.config.canonical_pool_dir,
                require_idempotent_replay=True,
            )
            self.expected_pool_manifest_sha256 = str(
                promotion["canonical_manifest_sha256_after"]
            )
            attempt_dir = self.output / "attempts" / str(
                intent["attempt_id"]
            )
            atomic_write_json(
                attempt_dir
                / "promotion_reconciliation_result.json",
                promotion,
            )
            for role in ("first_receipt", "idempotent_receipt"):
                receipt = promotion.get(role)
                if not receipt:
                    continue
                receipt_id = str(receipt.get("receipt_id"))
                if receipt_id in existing_receipt_ids:
                    continue
                row = {
                    "run_id": self.run_id,
                    "candidate_id": intent.get("candidate_id"),
                    "edge_set_hash": intent.get("edge_set_hash"),
                    "receipt_role": (
                        f"RECONCILIATION_{role.upper()}"
                    ),
                    **receipt,
                }
                append_jsonl(
                    self._path("promotion_receipts.jsonl"),
                    row,
                )
                self.promotion_receipts.append(row)
                existing_receipt_ids.add(receipt_id)
            success_edge_hash = str(intent.get("edge_set_hash"))
            if success_edge_hash not in existing_success_edge_hashes:
                success = {
                    "run_id": self.run_id,
                    "candidate_id": intent.get("candidate_id"),
                    "source_edge_set_hash": intent.get(
                        "edge_set_hash"
                    ),
                    "d4_orbit_key": intent.get("d4_orbit_key"),
                    "promotion_id": intent.get("promotion_id"),
                    "strict_route_artifact": str(bound_path),
                    "d4_transform_artifact": str(
                        transforms_path
                    ),
                    "promotion_recovered_after_interruption": True,
                    "canonical_manifest_sha256_after": (
                        promotion[
                            "canonical_manifest_sha256_after"
                        ]
                    ),
                    "strict_legal_transform_count": (
                        promotion["validation"]["orbit"][
                            "strict_legal_transform_count"
                        ]
                    ),
                    "promoted_unique_edge_set_count": 0,
                }
                append_jsonl(
                    self._path("strict_successes.jsonl"),
                    success,
                )
                self.strict_successes.append(success)
                existing_success_edge_hashes.add(
                    success_edge_hash
                )
            self._event(
                "PROMOTION_RECONCILED",
                {
                    "attempt_id": intent.get("attempt_id"),
                    "promotion_id": intent.get("promotion_id"),
                    "canonical_manifest_sha256": (
                        self.expected_pool_manifest_sha256
                    ),
                },
            )

    def _metrics(self) -> tuple[int, int, int, int]:
        coverage = int(
            self.frontier["strict_coverage"][
                "unique_covered_edge_count"
            ]
        )
        strict_count = len(self.frontier["strict_hashes"])
        packing = int(
            self.frontier["strict_set_packing"][
                "maximum_disjoint_strict_layer_count"
            ]
        )
        best = self.frontier.get("best_plan")
        unresolved_score = -int(
            best.get("unresolved_count", 99) if best else 99
        )
        return strict_count, coverage, packing, unresolved_score

    def _frontier_improved(self) -> bool:
        metrics = self._metrics()
        if self.best_metrics is None or metrics > self.best_metrics:
            self.best_metrics = metrics
            return True
        return False

    def _run_exact_cover_check(self) -> bool:
        strict_records = self.pool_audit["state"].get(
            "edge_sets", []
        )
        coverage_count = int(
            self.frontier["strict_coverage"][
                "unique_covered_edge_count"
            ]
        )
        attempt = {
            "sequence": self.sequence,
            "created_at": utc_now(),
            "strict_coverage_count": coverage_count,
            "strict_coverage_gate_ready": coverage_count == 120,
            "solver_invoked": False,
            "solver_status": "GATE_CLOSED",
            "exact_cover_found": False,
            "worst_case_seconds": (
                final_exact_cover_worst_case_seconds(
                    self.config
                )
            ),
            "remaining_search_seconds": (
                self.remaining_search_seconds
            ),
        }
        if not self.config.run_exact_cover_when_ready:
            attempt["solver_status"] = "DISABLED_BY_CONFIG"
            append_jsonl(
                self._path("exact_cover_attempts.jsonl"),
                attempt,
            )
            return False
        if coverage_count < 120:
            append_jsonl(
                self._path("exact_cover_attempts.jsonl"),
                attempt,
            )
            return False
        if self.remaining_search_seconds < attempt[
            "worst_case_seconds"
        ]:
            attempt["solver_status"] = (
                "DEFERRED_INSUFFICIENT_FINALIZATION_BUDGET"
            )
            append_jsonl(
                self._path("exact_cover_attempts.jsonl"),
                attempt,
            )
            return False
        strict_hashes = {
            str(row["edge_set_hash"]) for row in strict_records
        }
        result = enumerate_ranked_abstract_plans(
            strict_records,
            strict_hashes=strict_hashes,
            max_plans=100,
        )
        attempt.update(
            {
                "solver_invoked": True,
                "solver_status": result["solver_status"],
                "plan_count": result["plan_count_total"],
                "exact_cover_found": bool(result["plans"]),
            }
        )
        append_jsonl(
            self._path("exact_cover_attempts.jsonl"),
            attempt,
        )
        if not result["plans"]:
            return False
        plan = result["plans"][0]
        selected_hashes = plan["edge_set_hashes"]
        by_hash = {
            str(row["edge_set_hash"]): row
            for row in strict_records
        }
        route_variants = self.pool_audit["state"].get(
            "route_variants", []
        )
        final_dir = self.output / "final_exact_cover"
        final_dir.mkdir(parents=True, exist_ok=True)
        route_rows = []
        verifier_rows = []
        selected_edges = []
        for layer_index, edge_hash in enumerate(selected_hashes):
            edge_record = by_hash[edge_hash]
            selected_edges.append(
                set(normalize_edge_set(edge_record["edge_list"]))
            )
            variants = sorted(
                (
                    row
                    for row in route_variants
                    if row.get("edge_set_hash") == edge_hash
                ),
                key=lambda row: str(row.get("route_variant_id")),
            )
            if not variants:
                raise ControllerError(
                    "CONTROLLER_INVARIANT_BUG:"
                    "FINAL_ROUTE_VARIANT_MISSING"
                )
            variant = variants[0]
            route_payload = read_json(
                Path(self.config.canonical_pool_dir)
                / str(variant["route_artifact_path"])
            )
            report_payload = read_json(
                Path(self.config.canonical_pool_dir)
                / str(variant["verify_report_path"])
            )
            bound = make_bound_strict_artifact(
                source_stage=STAGE,
                run_id=self.run_id,
                candidate_id=layer_index,
                selected_joint_options=[],
                selected_routes=route_payload[
                    "selected_routes"
                ],
                verify_report=report_payload["verify_report"],
            )
            layer_dir = final_dir / f"layer_{layer_index}"
            layer_dir.mkdir(exist_ok=True)
            bound_path = layer_dir / "bound_artifact.json"
            write_bound_artifact(bound_path, bound)
            results = self._run_strict_workers(
                bound_path=bound_path,
                attempt_dir=layer_dir,
            )
            identity = next(
                row
                for row in results
                if row.get("transform") == "identity"
            )
            if identity.get("strict_verify_is_legal") is not True:
                raise ControllerError(
                    "CONTROLLER_INVARIANT_BUG:"
                    "FINAL_INDEPENDENT_VERIFY_FAILED"
                )
            route_rows.append(
                {
                    "layer_index": layer_index,
                    "edge_set_hash": edge_hash,
                    "route_variant_id": variant[
                        "route_variant_id"
                    ],
                    "route_artifact": route_payload,
                }
            )
            verifier_rows.append(
                {
                    "layer_index": layer_index,
                    "edge_set_hash": edge_hash,
                    "identity_result": identity,
                }
            )
        pairwise_disjoint = all(
            not (left & right)
            for left, right in combinations(selected_edges, 2)
        )
        union = set().union(*selected_edges)
        if (
            len(selected_edges) != 4
            or any(len(edges) != 30 for edges in selected_edges)
            or not pairwise_disjoint
            or union != set(K16_EDGE_UNIVERSE)
        ):
            raise ControllerError(
                "CONTROLLER_INVARIANT_BUG:"
                "FINAL_EXACT_COVER_PROOF_FAILED"
            )
        routes_path = self._path(
            "final_exact_cover_routes.jsonl"
        )
        reports_path = self._path(
            "final_exact_cover_verifier_reports.jsonl"
        )
        routes_path.write_text("", encoding="utf-8")
        reports_path.write_text("", encoding="utf-8")
        for row in route_rows:
            append_jsonl(routes_path, row)
        for row in verifier_rows:
            append_jsonl(reports_path, row)
        proof = {
            "stage": STAGE,
            "run_id": self.run_id,
            "selected_final_edge_set_hashes": selected_hashes,
            "selected_final_layer_ids": [
                by_hash[value]["edge_set_id"]
                for value in selected_hashes
            ],
            "layer_count": 4,
            "edge_count_by_layer": [30, 30, 30, 30],
            "final_layers_independently_reverified": True,
            "final_pairwise_disjoint": pairwise_disjoint,
            "final_union_edge_count": len(union),
            "final_union_is_k16": union
            == set(K16_EDGE_UNIVERSE),
            "canonical_pool_manifest_sha256": (
                self.pool_audit["manifest_sha256"]
            ),
            "routes_artifact_sha256": file_sha256(routes_path),
            "reports_artifact_sha256": file_sha256(reports_path),
        }
        atomic_write_json(
            self._path("final_exact_cover_proof.json"),
            proof,
        )
        solution = {
            "stage": STAGE,
            "run_id": self.run_id,
            "plan": plan,
            "proof": proof,
            "artifact_paths": {
                "routes": str(routes_path),
                "reports": str(reports_path),
                "proof": str(
                    self._path("final_exact_cover_proof.json")
                ),
            },
        }
        atomic_write_json(
            self._path("final_exact_cover.json"),
            solution,
        )
        self.final_solution = solution
        return True

    def _finalize(
        self,
        *,
        terminal_status: str,
        result_classification: str,
        recommended_next_action: str,
        blocker: str | None = None,
    ) -> dict[str, Any]:
        self.terminal_status = terminal_status
        self.result_classification = result_classification
        if terminal_status == "FINAL_EXACT_COVER_FOUND":
            self.success_level = "ADISC6"
        elif self.strict_successes:
            before_coverage = int(
                self.initial_pool_snapshot.get(
                    "coverage", {}
                ).get("unique_covered_edge_count", 0)
            )
            after_coverage = int(
                self.pool_audit.get("coverage", {}).get(
                    "unique_covered_edge_count", 0
                )
            )
            self.success_level = (
                "ADISC4"
                if after_coverage > before_coverage
                else "ADISC3"
            )
        elif not self.config.smoke:
            self.success_level = "ADISC2"
        else:
            self.success_level = "ADISC1"
        try:
            self._assert_pool_ownership()
            final_pool = audit_canonical_pool(
                self.config.canonical_pool_dir,
                rerun_strict_verifier=True,
            )
            if not final_pool["valid"]:
                raise ControllerError(
                    "FINAL_POOL_AUDIT_FAILED:"
                    + ";".join(final_pool["issues"])
                )
            self.pool_audit = final_pool
        except Exception as error:
            if blocker is None:
                blocker = str(error)
            self.controller_invariant_failure_count += 1
        if blocker is not None:
            terminal_status = "BLOCKED"
            result_classification = (
                "LDISC10: CONTROLLER_OR_PROVENANCE_BLOCKER"
            )
            recommended_next_action = (
                "Resolve the exact recorded blocker without "
                "weakening provenance, strict verification, or "
                "canonical-pool integrity."
            )
            self.success_level = "ADISC1"
            self.terminal_status = terminal_status
            self.result_classification = result_classification
        final_coverage = self.pool_audit.get("coverage", {})
        initial_coverage = self.initial_pool_snapshot.get(
            "coverage", {}
        )
        initial_edge_count = int(
            self.initial_pool_snapshot.get("edge_set_count", 0)
        )
        after_edge_count = int(
            self.pool_audit.get("edge_set_count", 0)
        )
        current_packing = (
            self.frontier.get("strict_set_packing")
            or compute_strict_set_packing_state(
                self.pool_audit.get("state", {}).get(
                    "edge_sets", []
                )
            )
        )
        initial_packing = (
            self.initial_frontier_snapshot.get(
                "strict_set_packing"
            )
            or current_packing
        )
        terminal_histogram = Counter(
            str(row.get("terminal_classification"))
            for row in self.attempts
        )
        policy_histogram = Counter(
            str(row.get("policy")) for row in self.attempts
        )
        tier_histogram = Counter()
        for row in self.attempts:
            tier_histogram["TIER1"] += 1
            if row.get("policy") != "SCREEN":
                tier_histogram["TIER2"] += 1
            if row.get("policy") in {
                "PAIR_STANDARD",
                "NEAR_COMPLETE_RESCUE",
            }:
                tier_histogram["TIER3"] += 1
            if row.get("detailed_tested"):
                tier_histogram["TIER4"] += 1
        git = git_state(self.root)
        exact_attempts = (
            read_recoverable_controller_jsonl(
                self._path("exact_cover_attempts.jsonl")
            )
            if self._path("exact_cover_attempts.jsonl").is_file()
            else []
        )
        final_exact = exact_attempts[-1] if exact_attempts else {}
        manifest = (
            read_json(self._path("run_manifest.json"))
            if self._path("run_manifest.json").is_file()
            else {}
        )
        summary = {
            "stage": STAGE,
            "run_id": self.run_id,
            "code_epoch": self.config.code_epoch,
            "run_started_at": manifest.get("run_started_at"),
            "run_completed_at": utc_now(),
            "run_complete": True,
            "terminal_status": terminal_status,
            "success_level": self.success_level,
            "result_classification": result_classification,
            "branch": git["branch"],
            "head_commit": git["head_commit"],
            "anchor_54cee83_is_ancestor": (
                subprocess.run(
                    [
                        "git",
                        "merge-base",
                        "--is-ancestor",
                        self.config.stage6d9_start_anchor,
                        "HEAD",
                    ],
                    cwd=self.root,
                    check=False,
                ).returncode
                == 0
            ),
            "initial_worktree_status": manifest.get(
                "initial_worktree_status", ""
            ),
            "final_worktree_status": git["worktree_status"],
            "source_fingerprint": self.source_identity.get(
                "sha256"
            ),
            "config_fingerprint": self.config_fingerprint,
            "input_fingerprint": self.frozen_input_fingerprint,
            "source_freeze_manifest_sha256": (
                file_sha256(
                    self._path("source_freeze_manifest.json")
                )
                if self._path(
                    "source_freeze_manifest.json"
                ).is_file()
                else None
            ),
            "strict_verifier_fingerprint": next(
                (
                    row["sha256"]
                    for row in self.source_identity.get(
                        "files", []
                    )
                    if row["path"]
                    == "k16_router/verifier.py"
                ),
                None,
            ),
            "stage6d10_summary_sha256": (
                self.inventory.get("stage6d10_summary", {}).get(
                    "sha256"
                )
            ),
            "stage6d10_run_manifest_sha256": (
                self.inventory.get(
                    "stage6d10_run_manifest", {}
                ).get("sha256")
            ),
            "canonical_pool_manifest_hash_before": (
                self.initial_pool_snapshot.get("manifest_sha256")
            ),
            "canonical_pool_manifest_hash_after": (
                self.pool_audit.get("manifest_sha256")
            ),
            "candidate_universe_fingerprint": (
                self.universe.get("fingerprint")
            ),
            "configured_search_wall_clock_seconds": (
                self.config.max_search_wall_clock_seconds
            ),
            "effective_search_wall_clock_seconds": (
                self.effective_search_wall_clock_seconds
            ),
            "resume_additional_search_wall_clock_seconds": (
                self.config
                .resume_additional_search_wall_clock_seconds
            ),
            "configured_finalization_reserve_seconds": (
                self.config.finalization_reserve_seconds
            ),
            "actual_elapsed_seconds": self.elapsed_seconds,
            "budget_stop_triggered": terminal_status
            == "BUDGET_STOP",
            "plateau_stop_triggered": terminal_status
            == "PLATEAU_STOP",
            "screened_candidate_count": (
                self.screened_candidate_count
            ),
            "full_pipeline_attempt_count": (
                self.full_pipeline_attempt_count
            ),
            "orbit_attempt_count": len(
                {
                    row.get("d4_orbit_key")
                    for row in self.attempts
                }
            ),
            "subprocess_timeout_count": (
                self.subprocess_timeout_count
            ),
            "code_repair_epoch_count": self.config.code_epoch,
            "strict_route_variant_count_before": (
                self.initial_pool_snapshot.get(
                    "route_variant_count", 0
                )
            ),
            "strict_route_variant_count_after": (
                self.pool_audit.get("route_variant_count", 0)
            ),
            "strict_unique_edge_set_count_before": (
                initial_edge_count
            ),
            "strict_unique_edge_set_count_after": (
                after_edge_count
            ),
            "strict_d4_orbit_count_before": (
                self.initial_pool_snapshot.get(
                    "d4_orbit_count", 0
                )
            ),
            "strict_d4_orbit_count_after": len(
                {
                    canonical_d4_orbit_key(row["edge_list"])
                    for row in self.pool_audit.get(
                        "state", {}
                    ).get("edge_sets", [])
                }
            ),
            "strict_coverage_before": initial_coverage.get(
                "unique_covered_edge_count", 0
            ),
            "strict_coverage_after": final_coverage.get(
                "unique_covered_edge_count", 0
            ),
            "newly_covered_edges": sorted(
                {
                    tuple(edge)
                    for edge in final_coverage.get(
                        "covered_edges", []
                    )
                }
                - {
                    tuple(edge)
                    for edge in initial_coverage.get(
                        "covered_edges", []
                    )
                }
            ),
            "remaining_uncovered_edges": final_coverage.get(
                "uncovered_edges", []
            ),
            "edge_multiplicity_histogram_before": (
                initial_coverage.get(
                    "edge_multiplicity_histogram", {}
                )
            ),
            "edge_multiplicity_histogram_after": (
                final_coverage.get(
                    "edge_multiplicity_histogram", {}
                )
            ),
            "maximum_disjoint_strict_layer_count_before": (
                initial_packing.get(
                    "maximum_disjoint_strict_layer_count", 0
                )
            ),
            "maximum_disjoint_strict_layer_count_after": (
                current_packing.get(
                    "maximum_disjoint_strict_layer_count", 0
                )
            ),
            "best_strict_partial_packings": (
                current_packing.get("best_packings", [])
            ),
            "abstract_candidate_edge_set_count": (
                self.universe.get("unique_edge_set_count", 0)
            ),
            "abstract_d4_orbit_count": len(
                self.universe.get("d4_orbits", [])
            ),
            "abstract_exact_cover_solver_status": (
                self.frontier.get("abstract_exact_cover", {}).get(
                    "solver_status"
                )
            ),
            "abstract_plan_count_stored": (
                self.frontier.get("abstract_exact_cover", {}).get(
                    "plan_count_stored", 0
                )
            ),
            "abstract_plan_enumeration_complete": (
                self.frontier.get("abstract_exact_cover", {}).get(
                    "enumeration_complete", False
                )
            ),
            "best_plan_unresolved_count_before": (
                self.initial_frontier_snapshot.get(
                    "best_plan", {}
                ).get("unresolved_count")
                if self.initial_frontier_snapshot.get(
                    "best_plan"
                )
                else None
            ),
            "best_plan_unresolved_count_after": (
                self.frontier.get("best_plan", {}).get(
                    "unresolved_count"
                )
                if self.frontier.get("best_plan")
                else None
            ),
            "best_plan_strict_count_before": (
                self.initial_frontier_snapshot.get(
                    "best_plan", {}
                ).get("strict_count")
                if self.initial_frontier_snapshot.get(
                    "best_plan"
                )
                else None
            ),
            "best_plan_strict_count_after": (
                self.frontier.get("best_plan", {}).get(
                    "strict_count"
                )
                if self.frontier.get("best_plan")
                else None
            ),
            "candidate_plan_priority_statistics": {
                "priority_recomputation_count": len(
                    read_recoverable_controller_jsonl(
                        self._path(
                            "candidate_priority_history.jsonl"
                        )
                    )
                )
                if self._path(
                    "candidate_priority_history.jsonl"
                ).is_file()
                else 0,
            },
            "attempt_count_by_tier": dict(tier_histogram),
            "attempt_count_by_policy": dict(policy_histogram),
            "attempt_count_by_terminal_classification": dict(
                terminal_histogram
            ),
            "best_joint_objective_distribution": dict(
                Counter(
                    int(row.get("maximum_assignable", 0) or 0)
                    for row in self.attempts
                )
            ),
            "proven_joint_maximum_distribution": dict(
                Counter(
                    int(row.get("maximum_assignable", 0) or 0)
                    for row in self.attempts
                    if row.get("maximum_proven") is True
                )
            ),
            "candidate_ids_reaching_28": sorted(
                {
                    row.get("candidate_id")
                    for row in self.attempts
                    if int(
                        row.get("maximum_assignable", 0) or 0
                    )
                    >= 28
                },
                key=str,
            ),
            "candidate_edge_set_hashes_reaching_28": sorted(
                {
                    str(row.get("edge_set_hash"))
                    for row in self.attempts
                    if int(
                        row.get("maximum_assignable", 0) or 0
                    )
                    >= 28
                }
            ),
            "candidate_ids_reaching_29": sorted(
                {
                    row.get("candidate_id")
                    for row in self.attempts
                    if int(
                        row.get("maximum_assignable", 0) or 0
                    )
                    >= 29
                },
                key=str,
            ),
            "candidate_edge_set_hashes_reaching_29": sorted(
                {
                    str(row.get("edge_set_hash"))
                    for row in self.attempts
                    if int(
                        row.get("maximum_assignable", 0) or 0
                    )
                    >= 29
                }
            ),
            "candidate_ids_reaching_30": sorted(
                {
                    row.get("candidate_id")
                    for row in self.attempts
                    if int(
                        row.get("maximum_assignable", 0) or 0
                    )
                    >= 30
                },
                key=str,
            ),
            "candidate_edge_set_hashes_reaching_30": sorted(
                {
                    str(row.get("edge_set_hash"))
                    for row in self.attempts
                    if int(
                        row.get("maximum_assignable", 0) or 0
                    )
                    >= 30
                }
            ),
            "full_detailed_tested_count": sum(
                bool(row.get("detailed_tested"))
                for row in self.attempts
            ),
            "full_detailed_feasible_count": sum(
                row.get("detailed_status")
                in {"OPTIMAL", "FEASIBLE"}
                for row in self.attempts
            ),
            "strict_legal_source_count": len(
                self.strict_successes
            ),
            "strict_legal_d4_orbit_count": len(
                {
                    row.get("d4_orbit_key")
                    for row in self.strict_successes
                }
            ),
            "promoted_unique_edge_set_count": (
                after_edge_count - initial_edge_count
            ),
            "promotion_idempotent_noop_count": sum(
                row.get("status") == "IDEMPOTENT_NOOP"
                for row in self.promotion_receipts
            ),
            "strict_coverage_gate_ready": int(
                final_coverage.get(
                    "unique_covered_edge_count", 0
                )
            )
            == 120,
            "strict_exact_cover_solver_invoked": bool(
                final_exact.get("solver_invoked", False)
            ),
            "strict_exact_cover_solver_status": (
                final_exact.get("solver_status")
            ),
            "strict_exact_cover_found": bool(
                self.final_solution
            ),
            "selected_final_layer_ids": (
                self.final_solution["proof"][
                    "selected_final_layer_ids"
                ]
                if self.final_solution
                else []
            ),
            "selected_final_edge_set_hashes": (
                self.final_solution["proof"][
                    "selected_final_edge_set_hashes"
                ]
                if self.final_solution
                else []
            ),
            "final_layers_independently_reverified": bool(
                self.final_solution
            ),
            "final_pairwise_disjoint": bool(
                self.final_solution
            ),
            "final_union_edge_count": (
                120 if self.final_solution else 0
            ),
            "final_solution_bundle_paths": (
                self.final_solution.get("artifact_paths", {})
                if self.final_solution
                else {}
            ),
            "checkpoint_resume_count": (
                self.checkpoint_resume_count
            ),
            "interrupted_attempt_count": (
                self.interrupted_attempt_count
            ),
            "controller_invariant_failure_count": (
                self.controller_invariant_failure_count
            ),
            "external_pool_mutation_detected": (
                self.external_pool_mutation_detected
            ),
            "unresolved_blocking_findings": (
                [blocker] if blocker else []
            ),
            "safe_resume_supported": (
                terminal_status == "BUDGET_STOP"
            ),
            "safe_resume_requirement": (
                "Use the identical frozen scientific config with "
                "--resume and a positive "
                "--resume-additional-search-wall-clock-seconds."
                if terminal_status == "BUDGET_STOP"
                else None
            ),
            "recommended_next_action": recommended_next_action,
        }
        summary["newly_covered_edges"] = [
            list(edge) for edge in summary["newly_covered_edges"]
        ]
        atomic_write_json(
            self._path("final_summary.json"),
            summary,
        )
        done = {
            "stage": STAGE,
            "run_id": self.run_id,
            "terminal_status": terminal_status,
            "success_level": self.success_level,
            "result_classification": result_classification,
            "final_summary_sha256": file_sha256(
                self._path("final_summary.json")
            ),
            "completed_at": utc_now(),
        }
        atomic_write_json(self._path("DONE.json"), done)
        if self._path("run_manifest.json").is_file():
            manifest = read_json(
                self._path("run_manifest.json")
            )
            manifest.update(
                {
                    "run_completed_at": utc_now(),
                    "run_complete": True,
                    "terminal_status": terminal_status,
                    "success_level": self.success_level,
                    "result_classification": (
                        result_classification
                    ),
                }
            )
            atomic_write_json(
                self._path("run_manifest.json"),
                manifest,
            )
        self._write_state()
        return summary

    def run(self) -> dict[str, Any]:
        blocker = None
        try:
            self._prepare()
            self._start_heartbeat()
            self._complete_reconciled_promotions()
            self._transition("PREDECESSOR_GATE")
            predecessor = validate_predecessor_gate(
                self.config,
                root=self.root,
            )
            atomic_write_json(
                self._path("predecessor_gate.json"),
                predecessor,
            )
            if not predecessor["passed"]:
                raise ControllerError(
                    predecessor["issues"][0]
                )
            self._transition("SOURCE_FREEZE")
            self._assert_source_frozen()
            self._transition("POOL_AUDIT")
            initial = self._record_pool_snapshot("INITIAL")
            if not self.initial_pool_snapshot:
                self.initial_pool_snapshot = initial
                atomic_write_json(
                    self._path("initial_pool_snapshot.json"),
                    initial,
                )
            self._transition("CANDIDATE_UNIVERSE_BUILD")
            self._build_universe()
            self._transition("ABSTRACT_FRONTIER_BUILD")
            self._build_frontier(reason="INITIAL")
            if not self.initial_frontier_snapshot:
                self.initial_frontier_snapshot = {
                    key: value
                    for key, value in self.frontier.items()
                    if key != "plan_features"
                }
                atomic_write_json(
                    self._path(
                        "initial_frontier_snapshot.json"
                    ),
                    self.initial_frontier_snapshot,
                )
            self._frontier_improved()

            while True:
                self._assert_source_frozen()
                if self._run_exact_cover_check():
                    self._transition("SUCCESS")
                    return self._finalize(
                        terminal_status=(
                            "FINAL_EXACT_COVER_FOUND"
                        ),
                        result_classification=(
                            "LDISC7: "
                            "FINAL_STRICT_EXACT_COVER_FOUND"
                        ),
                        recommended_next_action=(
                            "Use the saved four-layer strict proof "
                            "bundle as the final K16 solution."
                        ),
                    )
                if (
                    self.remaining_search_seconds
                    <= self.config.finalization_reserve_seconds
                ):
                    self._transition("BUDGET_STOP")
                    return self._finalize(
                        terminal_status="BUDGET_STOP",
                        result_classification=(
                            "LDISC8: "
                            "BUDGET_EXHAUSTED_WITH_RESUMABLE_CHECKPOINT"
                        ),
                        recommended_next_action=(
                            "Resume with the exact recorded source, "
                            "config, input, and canonical-pool state."
                        ),
                    )
                self._transition("CANDIDATE_SELECT")
                selected = self._select_candidate()
                if selected is None:
                    terminal = (
                        "PLATEAU_STOP"
                        if self.attempts
                        else "ABSTRACT_EXACT_COVER_FRONTIER_EMPTY"
                    )
                    classification = (
                        "LDISC9: PLATEAU_STOP_WITH_EVIDENCE"
                        if self.attempts
                        else "LDISC2: "
                        "NO_ABSTRACT_EXACT_COVER_FRONTIER"
                    )
                    self._transition(
                        "PLATEAU_STOP"
                        if self.attempts
                        else "FINAL_AUDIT"
                    )
                    return self._finalize(
                        terminal_status=terminal,
                        result_classification=classification,
                        recommended_next_action=(
                            "Expand only a provenance-bound "
                            "structural family that can improve "
                            "strict disjoint packing; the current "
                            "family has no remaining eligible action."
                        ),
                    )
                candidate, policy, priority = selected
                worst_case_seconds = policy_worst_case_seconds(
                    self.config,
                    policy,
                )
                required_seconds = (
                    self.config.finalization_reserve_seconds
                    + worst_case_seconds
                )
                if self.remaining_search_seconds <= required_seconds:
                    self._event(
                        "FINALIZATION_RESERVE_GUARD",
                        {
                            "policy": policy,
                            "remaining_search_seconds": (
                                self.remaining_search_seconds
                            ),
                            "policy_worst_case_seconds": (
                                worst_case_seconds
                            ),
                            "finalization_reserve_seconds": (
                                self.config
                                .finalization_reserve_seconds
                            ),
                            "required_seconds": required_seconds,
                        },
                    )
                    self._transition("BUDGET_STOP")
                    return self._finalize(
                        terminal_status="BUDGET_STOP",
                        result_classification=(
                            "LDISC8: "
                            "BUDGET_EXHAUSTED_WITH_RESUMABLE_CHECKPOINT"
                        ),
                        recommended_next_action=(
                            "Resume with the exact frozen source, "
                            "config, inputs, and canonical-pool "
                            "state; no attempt was started inside "
                            "the finalization reserve."
                        ),
                    )
                append_jsonl(
                    self._path("policy_decisions.jsonl"),
                    {
                        "sequence": self.sequence,
                        "created_at": utc_now(),
                        "edge_set_hash": candidate[
                            "edge_set_hash"
                        ],
                        "candidate_id": candidate.get(
                            "primary_candidate_id"
                        ),
                        "policy": policy,
                        "limits": policy_limits(
                            self.config, policy
                        ),
                        "policy_worst_case_seconds": (
                            worst_case_seconds
                        ),
                        "selection_evidence": priority,
                    },
                )
                attempt_id = self._attempt_id(
                    candidate, policy
                )
                attempt_dir = (
                    self.output / "attempts" / attempt_id
                )
                attempt_dir.mkdir(parents=True, exist_ok=False)
                (attempt_dir / "stdout.log").write_text(
                    "In-process deterministic candidate pipeline; "
                    "structured outputs are stored in this attempt "
                    "directory and controller console output is in "
                    "the run-level console.log.\n",
                    encoding="utf-8",
                )
                (attempt_dir / "stderr.log").write_text(
                    "",
                    encoding="utf-8",
                )
                attempt_manifest = {
                    "stage": STAGE,
                    "run_id": self.run_id,
                    "attempt_id": attempt_id,
                    "created_at": utc_now(),
                    "candidate_id": candidate.get(
                        "primary_candidate_id"
                    ),
                    "edge_set_hash": candidate[
                        "edge_set_hash"
                    ],
                    "d4_orbit_key": candidate[
                        "d4_orbit_key"
                    ],
                    "edge_list": candidate["edge_list"],
                    "policy": policy,
                    "policy_limits": policy_limits(
                        self.config, policy
                    ),
                    "source_fingerprint": (
                        self.source_identity["sha256"]
                    ),
                    "config_fingerprint": (
                        self.config_fingerprint
                    ),
                    "input_fingerprint": (
                        self.inventory["fingerprint"]
                    ),
                }
                atomic_write_json(
                    attempt_dir / "attempt_manifest.json",
                    attempt_manifest,
                )
                self._transition("TIER0_PREFLIGHT")
                if policy == "SCREEN":
                    self._transition("TIER1_QUICK_JOINT")
                    self.screened_candidate_count += 1
                else:
                    self._transition("TIER2_CORE_GUIDED")
                    self.full_pipeline_attempt_count += 1
                    if policy in {
                        "PAIR_STANDARD",
                        "NEAR_COMPLETE_RESCUE",
                    }:
                        self._transition(
                            "TIER3_PAIR_CORE_CLOSURE"
                        )
                attempt_started = time.monotonic()
                evidence = run_candidate_pipeline(
                    candidate=candidate,
                    config=self.config,
                    policy=policy,
                    attempt_dir=attempt_dir,
                )
                row = {
                    "run_id": self.run_id,
                    "attempt_id": attempt_id,
                    "attempt_started_at": (
                        attempt_manifest["created_at"]
                    ),
                    "attempt_completed_at": utc_now(),
                    "elapsed_seconds": (
                        time.monotonic() - attempt_started
                    ),
                    **asdict(evidence),
                }
                if evidence.detailed_tested:
                    self._transition("TIER4_DETAILED_STRICT")
                if (
                    evidence.strict_legal
                    and self.config.promote_strict_legal
                ):
                    self._transition("TIER5_D4_PROMOTION")
                    promotion = self._promote_success(
                        evidence=evidence,
                        attempt_dir=attempt_dir,
                    )
                    row["promotion"] = {
                        "first_status": promotion[
                            "first_receipt"
                        ]["status"],
                        "idempotent_status": promotion[
                            "idempotent_receipt"
                        ]["status"],
                        "canonical_manifest_sha256_after": (
                            promotion[
                                "canonical_manifest_sha256_after"
                            ]
                        ),
                    }
                    row["terminal_classification"] = (
                        "STRICT_SUCCESS_PROMOTED"
                    )
                elif evidence.strict_legal:
                    row["terminal_classification"] = (
                        "STRICT_SUCCESS_NOT_PROMOTED_BY_CONFIG"
                    )
                atomic_write_json(
                    attempt_dir / "attempt_result.json",
                    row,
                )
                append_jsonl(
                    self._path("candidate_attempts.jsonl"),
                    row,
                )
                self.attempts.append(row)
                if row["terminal_classification"] != (
                    "STRICT_SUCCESS_PROMOTED"
                ):
                    append_jsonl(
                        self._path("failure_ledger.jsonl"),
                        {
                            "attempt_id": attempt_id,
                            "candidate_id": row["candidate_id"],
                            "edge_set_hash": row[
                                "edge_set_hash"
                            ],
                            "policy": policy,
                            "classification": row[
                                "terminal_classification"
                            ],
                            "maximum_assignable": row[
                                "maximum_assignable"
                            ],
                            "maximum_proven": row[
                                "maximum_proven"
                            ],
                        },
                    )
                self._transition("BATCH_AUDIT")
                self._assert_source_frozen()
                self._record_pool_snapshot(
                    f"AFTER_{attempt_id}"
                )
                self._transition("FRONTIER_RECOMPUTE")
                self._build_frontier(
                    reason=f"AFTER_{attempt_id}"
                )
                improved = self._frontier_improved()
                if policy != "SCREEN":
                    self.plateau_counter = (
                        0
                        if improved
                        else self.plateau_counter + 1
                    )
                self._event(
                    "BATCH_COMPLETE",
                    {
                        "attempt_id": attempt_id,
                        "frontier_improved": improved,
                        "plateau_counter": (
                            self.plateau_counter
                        ),
                    },
                )
                if self.config.smoke:
                    self._transition("FINAL_AUDIT")
                    return self._finalize(
                        terminal_status="SMOKE_COMPLETE",
                        result_classification=(
                            "SMOKE_WIRING_COMPLETE"
                        ),
                        recommended_next_action=(
                            "Smoke wiring passed; launch the frozen "
                            "bounded controller configuration."
                        ),
                    )
                if self.plateau_counter >= 16:
                    self._transition("PLATEAU_STOP")
                    return self._finalize(
                        terminal_status="PLATEAU_STOP",
                        result_classification=(
                            "LDISC9: "
                            "PLATEAU_STOP_WITH_EVIDENCE"
                        ),
                        recommended_next_action=(
                            "Use the failure ledger and strict "
                            "packing frontier to define one new "
                            "bounded structural family."
                        ),
                    )
                if self.plateau_counter == 8:
                    self._event(
                        "PLATEAU_EXPLORATION_BATCH_ENABLED",
                        {
                            "selection_policy": (
                                "D4_ORBIT_AND_EDGE_RARITY"
                            )
                        },
                    )
        except ControllerError as error:
            blocker = str(error)
            self.controller_invariant_failure_count += int(
                blocker.startswith(
                    "CONTROLLER_INVARIANT_BUG"
                )
            )
            if "EXTERNAL_POOL_MUTATION" in blocker:
                self.external_pool_mutation_detected = True
            self.output.mkdir(parents=True, exist_ok=True)
            if not self.run_id:
                self.run_id = (
                    f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
                    "-blocked"
                )
            if self._path("controller_events.jsonl").is_file():
                self._transition(
                    "BLOCKED",
                    {"blocker": blocker},
                )
            return self._finalize(
                terminal_status="BLOCKED",
                result_classification=(
                    "LDISC10: CONTROLLER_OR_PROVENANCE_BLOCKER"
                ),
                recommended_next_action=(
                    "Resolve the exact recorded blocker without "
                    "weakening provenance, verifier, or pool gates."
                ),
                blocker=blocker,
            )
        except Exception as error:
            blocker = f"PROGRAM_BUG:{type(error).__name__}:{error}"
            self.output.mkdir(parents=True, exist_ok=True)
            if not self.run_id:
                self.run_id = (
                    f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
                    "-program-bug"
                )
            atomic_write_json(
                self._path("program_bug.json"),
                {
                    "stage": STAGE,
                    "run_id": self.run_id,
                    "created_at": utc_now(),
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "traceback": traceback.format_exc(),
                    "state": self.current_state,
                    "sequence": self.sequence,
                },
            )
            if self._path("controller_events.jsonl").is_file():
                self._transition(
                    "BLOCKED",
                    {"blocker": blocker},
                )
            return self._finalize(
                terminal_status="BLOCKED",
                result_classification=(
                    "LDISC10: CONTROLLER_OR_PROVENANCE_BLOCKER"
                ),
                recommended_next_action=(
                    "Reproduce from program_bug.json, add a "
                    "regression test, and use one bounded code "
                    "repair epoch."
                ),
                blocker=blocker,
            )
        finally:
            self._stop_heartbeat()


def run_autonomous_discovery(
    config: DiscoveryConfig,
    *,
    root: str | Path,
) -> dict[str, Any]:
    return AutonomousStrictLayerDiscovery(
        config,
        root=root,
    ).run()


__all__ = [
    "AutonomousStrictLayerDiscovery",
    "ControllerError",
    "DiscoveryConfig",
    "audit_canonical_pool",
    "build_source_freeze_manifest",
    "choose_policy_from_evidence",
    "classify_attempt",
    "final_exact_cover_worst_case_seconds",
    "git_state",
    "input_inventory",
    "load_candidate_universe",
    "policy_limits",
    "policy_worst_case_seconds",
    "read_recoverable_controller_jsonl",
    "run_autonomous_discovery",
    "run_candidate_pipeline",
    "source_fingerprint",
    "validate_discovery_config",
    "validate_predecessor_gate",
    "write_source_freeze_manifest",
]
