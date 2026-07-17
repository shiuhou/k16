from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from .cpsat_router import verify_selected_route_options
from .problem import GRID_COORDS, K16_EDGE_LIST
from .route_generation import (
    CandidateRouteConfig,
    RouteOption,
    make_actual_replay_route_option,
)
from .terminal import Port, TerminalBox, build_terminal_boxes, get_ports_for_node

Coordinate = tuple[int, int]
Edge = tuple[int, int]
PointTransform = Callable[[Coordinate], Coordinate]

SCHEMA_VERSION = "stage6d10-canonical-strict-pool-v1"
KNOWN_STAGE6D9_ANCHOR = "54cee83"
REQUIRED_STAGE6D9_FILES = (
    "run_manifest.json",
    "summary.json",
    "joint_30_assignments.jsonl",
    "detailed_solutions.jsonl",
    "strict_verifier_reports.jsonl",
    "strict_legal_layers.jsonl",
)

D4_POINT_TRANSFORMS: dict[str, PointTransform] = {
    "identity": lambda point: point,
    "rotate_90": lambda point: (30 - point[1], point[0]),
    "rotate_180": lambda point: (30 - point[0], 30 - point[1]),
    "rotate_270": lambda point: (point[1], 30 - point[0]),
    "reflect_x": lambda point: (point[0], 30 - point[1]),
    "reflect_y": lambda point: (30 - point[0], point[1]),
    "reflect_diag": lambda point: (point[1], point[0]),
    "reflect_anti_diag": lambda point: (30 - point[1], 30 - point[0]),
}


class PromotionError(RuntimeError):
    """Fail-closed Stage 6D.10 artifact or promotion error."""


@dataclass(frozen=True)
class BoundStage6D9Artifact:
    manifest: dict[str, Any]
    summary: dict[str, Any]
    assignment: dict[str, Any]
    detailed: dict[str, Any]
    verifier: dict[str, Any]
    legal: dict[str, Any]


def make_bound_strict_artifact(
    *,
    source_stage: str,
    run_id: str,
    candidate_id: int,
    selected_joint_options: Sequence[Mapping[str, Any]],
    selected_routes: Sequence[Mapping[str, Any]],
    verify_report: Mapping[str, Any],
) -> BoundStage6D9Artifact:
    """Build the hash-bound promotion contract for a newly strict route."""
    routes = [dict(route) for route in selected_routes]
    if len(routes) != 30:
        raise PromotionError("STRICT_SOURCE_ROUTE_COUNT_NOT_30")
    edge_hash_value = edge_set_hash(route.get("edge", ()) for route in routes)
    assignment = [dict(option) for option in selected_joint_options]
    assignment_hash = json_sha256(assignment)
    route_hash = json_sha256(routes)
    semantic_report = semantic_verify_report(verify_report)
    if (
        semantic_report.get("is_legal") is not True
        or semantic_report.get("selected_route_count") != 30
        or semantic_report.get("violation_count") != 0
        or semantic_report.get("violations")
    ):
        raise PromotionError("STRICT_SOURCE_VERIFY_REPORT_NOT_CLEAN")
    report_hash = json_sha256(semantic_report)
    common = {
        "candidate_id": int(candidate_id),
        "edge_set_hash": edge_hash_value,
        "assignment_sha256": assignment_hash,
        "route_artifact_sha256": route_hash,
    }
    return BoundStage6D9Artifact(
        manifest={
            "stage": str(source_stage),
            "run_id": str(run_id),
            "run_complete": True,
        },
        summary={
            "stage": str(source_stage),
            "run_id": str(run_id),
            "run_complete": True,
        },
        assignment={
            **common,
            "selected_joint_options": assignment,
        },
        detailed={
            **common,
            "selected_routes": routes,
        },
        verifier={
            **common,
            "verify_report": dict(verify_report),
        },
        legal={
            **common,
            "verify_report_sha256": report_hash,
            "strict_verify_is_legal": True,
        },
    )


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_edge(edge: Sequence[int]) -> Edge:
    if len(edge) != 2:
        raise PromotionError(f"INVALID_EDGE:{edge!r}")
    left, right = int(edge[0]), int(edge[1])
    if not (0 <= left < 16 and 0 <= right < 16):
        raise PromotionError(f"NON_K16_EDGE:{edge!r}")
    if left == right:
        raise PromotionError(f"SELF_LOOP_EDGE:{edge!r}")
    return (left, right) if left < right else (right, left)


def edge_key(edge: Sequence[int]) -> str:
    left, right = normalize_edge(edge)
    return f"({left},{right})"


def edge_set_hash(edges: Iterable[Sequence[int]]) -> str:
    return "|".join(
        edge_key(edge) for edge in sorted({normalize_edge(edge) for edge in edges})
    )


def parse_edge_set_hash(value: str) -> list[Edge]:
    result: list[Edge] = []
    for item in str(value).split("|"):
        stripped = item.strip()
        if not stripped:
            continue
        if not (stripped.startswith("(") and stripped.endswith(")")):
            raise PromotionError(f"INVALID_EDGE_SET_HASH:{value}")
        left, right = stripped[1:-1].split(",", maxsplit=1)
        result.append(normalize_edge((int(left), int(right))))
    return sorted(set(result))


def canonical_json_bytes(value: Any, *, pretty: bool = False) -> bytes:
    if pretty:
        text = json.dumps(value, indent=2, sort_keys=True) + "\n"
    else:
        text = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return text.encode("utf-8")


def json_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise PromotionError(f"EXPECTED_JSON_OBJECT:{path}")
    return value


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    source = Path(path)
    if not source.exists():
        return result
    for line_number, line in enumerate(
        source.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise PromotionError(f"EXPECTED_JSONL_OBJECT:{source}:{line_number}")
        result.append(value)
    return result


def atomic_write_json(path: str | Path, value: Any) -> None:
    _atomic_write_bytes(Path(path), canonical_json_bytes(value, pretty=True))


def atomic_write_jsonl(
    path: str | Path, rows: Iterable[Mapping[str, Any]]
) -> None:
    _atomic_write_bytes(Path(path), _jsonl_bytes(rows))


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        if temporary.exists():
            temporary.unlink()


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def audit_stage6d9_artifacts(
    stage6d9_dir: str | Path,
    *,
    candidate_id: int = 1,
    repo_root: str | Path | None = None,
    git_anchor: str = KNOWN_STAGE6D9_ANCHOR,
) -> tuple[dict[str, Any], BoundStage6D9Artifact]:
    stage_dir = Path(stage6d9_dir).resolve()
    root = (
        Path(repo_root).resolve()
        if repo_root is not None
        else stage_dir.parents[2]
    )
    issues: list[str] = []
    for filename in REQUIRED_STAGE6D9_FILES:
        if not (stage_dir / filename).is_file():
            issues.append(f"MISSING_REQUIRED_ARTIFACT:{filename}")
    if issues:
        raise PromotionError(";".join(issues))

    manifest = read_json(stage_dir / "run_manifest.json")
    summary = read_json(stage_dir / "summary.json")
    if manifest.get("run_complete") is not True:
        issues.append("MANIFEST_RUN_INCOMPLETE")
    if summary.get("run_complete") is not True:
        issues.append("SUMMARY_RUN_INCOMPLETE")
    if str(manifest.get("run_id")) != str(summary.get("run_id")):
        issues.append("RUN_ID_MISMATCH")

    artifact_checks: list[dict[str, Any]] = []
    for filename, identity in sorted(
        (manifest.get("artifact_identities") or {}).items()
    ):
        path = stage_dir / filename
        actual_exists = path.is_file()
        actual_size = path.stat().st_size if actual_exists else None
        actual_hash = file_sha256(path) if actual_exists else None
        expected_size = (
            identity.get("size_bytes") if isinstance(identity, Mapping) else None
        )
        expected_hash = (
            identity.get("sha256") if isinstance(identity, Mapping) else None
        )
        valid = bool(
            actual_exists
            and actual_size == expected_size
            and actual_hash == expected_hash
        )
        artifact_checks.append(
            {
                "filename": filename,
                "exists": actual_exists,
                "expected_size_bytes": expected_size,
                "actual_size_bytes": actual_size,
                "expected_sha256": expected_hash,
                "actual_sha256": actual_hash,
                "valid": valid,
            }
        )
        if not valid:
            issues.append(f"ARTIFACT_IDENTITY_MISMATCH:{filename}")

    assignments = _records_for_candidate(
        stage_dir / "joint_30_assignments.jsonl", candidate_id
    )
    detailed_rows = _records_for_candidate(
        stage_dir / "detailed_solutions.jsonl", candidate_id
    )
    verifier_rows = _records_for_candidate(
        stage_dir / "strict_verifier_reports.jsonl", candidate_id
    )
    legal_rows = _records_for_candidate(
        stage_dir / "strict_legal_layers.jsonl", candidate_id
    )
    for name, rows in (
        ("JOINT_ASSIGNMENT", assignments),
        ("DETAILED_SOLUTION", detailed_rows),
        ("STRICT_VERIFIER_REPORT", verifier_rows),
        ("STRICT_LEGAL_LAYER", legal_rows),
    ):
        if len(rows) != 1:
            issues.append(f"{name}_CARDINALITY:{len(rows)}")
    if issues:
        raise PromotionError(";".join(issues))

    assignment, detailed, verifier, legal = (
        assignments[0],
        detailed_rows[0],
        verifier_rows[0],
        legal_rows[0],
    )
    identifiers = {
        "candidate_id": candidate_id,
        "edge_set_hash": str(detailed.get("edge_set_hash")),
        "assignment_sha256": str(detailed.get("assignment_sha256")),
        "route_artifact_sha256": str(detailed.get("route_artifact_sha256")),
    }
    for name, row in (
        ("assignment", assignment),
        ("verifier", verifier),
        ("legal", legal),
    ):
        for key, expected in identifiers.items():
            if key == "route_artifact_sha256" and name == "assignment":
                continue
            if key not in row:
                issues.append(f"MISSING_BINDING:{name}:{key}")
            elif str(row.get(key)) != str(expected):
                issues.append(f"BINDING_MISMATCH:{name}:{key}")

    selected_joint_options = assignment.get("selected_joint_options")
    selected_routes = detailed.get("selected_routes")
    report = verifier.get("verify_report")
    if not isinstance(selected_joint_options, list) or len(selected_joint_options) != 30:
        issues.append("INVALID_SELECTED_JOINT_OPTION_COUNT")
    elif json_sha256(selected_joint_options) != identifiers["assignment_sha256"]:
        issues.append("ASSIGNMENT_HASH_MISMATCH")
    if not isinstance(selected_routes, list) or len(selected_routes) != 30:
        issues.append("INVALID_SELECTED_ROUTE_COUNT")
    elif json_sha256(selected_routes) != identifiers["route_artifact_sha256"]:
        issues.append("ROUTE_ARTIFACT_HASH_MISMATCH")
    if not isinstance(report, Mapping):
        issues.append("MISSING_AUTHORITATIVE_VERIFY_REPORT")
    else:
        report_hash = json_sha256(report)
        if report_hash != str(legal.get("verify_report_sha256")):
            issues.append("VERIFY_REPORT_HASH_MISMATCH")
        if (
            report.get("is_legal") is not True
            or int(report.get("violation_count", -1)) != 0
        ):
            issues.append("SAVED_STRICT_REPORT_NOT_LEGAL")

    selected_edges = [
        normalize_edge(route.get("edge", ())) for route in selected_routes or []
    ]
    derived_edge_hash = edge_set_hash(selected_edges)
    if len(set(selected_edges)) != 30:
        issues.append("DETAILED_EDGE_SET_NOT_30_UNIQUE_EDGES")
    if derived_edge_hash != identifiers["edge_set_hash"]:
        issues.append("DETAILED_EDGE_SET_HASH_MISMATCH")
    if str(detailed.get("status")) not in {"OPTIMAL", "FEASIBLE"}:
        issues.append("DETAILED_STATUS_NOT_FEASIBLE")
    if legal.get("strict_verify_is_legal") is not True:
        issues.append("STRICT_LEGAL_FLAG_FALSE")
    if verifier.get("strict_verifier_invoked") is not True:
        issues.append("STRICT_VERIFIER_NOT_INVOKED")

    candidate_summary = [
        row
        for row in summary.get("candidate_summaries", [])
        if int(row.get("candidate_id", -1)) == int(candidate_id)
    ]
    if len(candidate_summary) != 1:
        issues.append(f"CANDIDATE_SUMMARY_CARDINALITY:{len(candidate_summary)}")
    else:
        candidate = candidate_summary[0]
        if candidate.get("pcore_level") != "PCORE5":
            issues.append("CANDIDATE_NOT_PCORE5")
        if candidate.get("joint_30_feasible") is not True:
            issues.append("CANDIDATE_JOINT_30_FALSE")
        if candidate.get("strict_verify_is_legal") is not True:
            issues.append("CANDIDATE_STRICT_LEGAL_FALSE")

    source_checks: list[dict[str, Any]] = []
    for identity in (manifest.get("source_fingerprint") or {}).get("files", []):
        if not isinstance(identity, Mapping):
            continue
        source = Path(str(identity.get("path", "")))
        if not source.is_absolute():
            source = root / source
        exists = source.is_file()
        actual_hash = file_sha256(source) if exists else None
        valid = exists and actual_hash == identity.get("sha256")
        source_checks.append(
            {
                "path": str(source),
                "exists": exists,
                "expected_sha256": identity.get("sha256"),
                "actual_sha256": actual_hash,
                "valid": valid,
            }
        )
        if not valid:
            issues.append(f"SOURCE_FINGERPRINT_MISMATCH:{source.name}")

    git_state = _git_anchor_state(root, git_anchor)
    if git_state["anchor_is_ancestor"] is not True:
        issues.append("KNOWN_STAGE6D9_ANCHOR_NOT_ANCESTOR")

    audit = {
        "stage": "6D.10",
        "source_stage": "6D.9",
        "stage6d9_dir": str(stage_dir),
        "candidate_id": candidate_id,
        "run_id": manifest.get("run_id"),
        "artifact_checks": artifact_checks,
        "source_fingerprint_checks": source_checks,
        "bindings": identifiers,
        "derived_edge_set_hash": derived_edge_hash,
        "selected_route_count": len(selected_routes or []),
        "strict_verifier_invoked": verifier.get("strict_verifier_invoked") is True,
        "strict_verify_is_legal": bool(
            report and report.get("is_legal") is True
        ),
        "git_state": git_state,
        "blocking_issues": issues,
        "artifact_provenance_valid": not issues,
        "promotion_level": "LPROMO1" if not issues else "LPROMO0",
    }
    if issues:
        raise PromotionError(";".join(issues))
    return audit, BoundStage6D9Artifact(
        manifest, summary, assignment, detailed, verifier, legal
    )


def load_bound_stage6d9_candidate(
    stage6d9_dir: str | Path,
    *,
    candidate_id: int = 1,
) -> BoundStage6D9Artifact:
    """Load and hash-bind the exact saved candidate without re-running Stage 6D.9."""
    stage_dir = Path(stage6d9_dir)
    manifest = read_json(stage_dir / "run_manifest.json")
    summary = read_json(stage_dir / "summary.json")
    assignment = _single_candidate_record(
        stage_dir / "joint_30_assignments.jsonl", candidate_id
    )
    detailed = _single_candidate_record(
        stage_dir / "detailed_solutions.jsonl", candidate_id
    )
    verifier = _single_candidate_record(
        stage_dir / "strict_verifier_reports.jsonl", candidate_id
    )
    legal = _single_candidate_record(
        stage_dir / "strict_legal_layers.jsonl", candidate_id
    )
    if manifest.get("run_complete") is not True or summary.get("run_complete") is not True:
        raise PromotionError("STAGE6D9_RUN_INCOMPLETE")
    if (
        json_sha256(assignment.get("selected_joint_options"))
        != assignment.get("assignment_sha256")
    ):
        raise PromotionError("ASSIGNMENT_HASH_MISMATCH")
    if (
        json_sha256(detailed.get("selected_routes"))
        != detailed.get("route_artifact_sha256")
    ):
        raise PromotionError("ROUTE_ARTIFACT_HASH_MISMATCH")
    report = verifier.get("verify_report")
    if json_sha256(report) != legal.get("verify_report_sha256"):
        raise PromotionError("VERIFY_REPORT_HASH_MISMATCH")
    expected = (
        candidate_id,
        str(detailed.get("edge_set_hash")),
        str(detailed.get("assignment_sha256")),
        str(detailed.get("route_artifact_sha256")),
    )
    for name, row in (
        ("assignment", assignment),
        ("verifier", verifier),
        ("legal", legal),
    ):
        actual = (
            int(row.get("candidate_id", -1)),
            str(row.get("edge_set_hash")),
            str(row.get("assignment_sha256")),
            str(row.get("route_artifact_sha256", expected[3])),
        )
        if actual != expected:
            raise PromotionError(f"CROSS_RECORD_BINDING_MISMATCH:{name}")
    return BoundStage6D9Artifact(
        manifest, summary, assignment, detailed, verifier, legal
    )


def strict_replay_saved_artifact(
    stage6d9_dir: str | Path,
    *,
    candidate_id: int = 1,
    transform_name: str = "identity",
) -> dict[str, Any]:
    bound = load_bound_stage6d9_candidate(
        stage6d9_dir, candidate_id=candidate_id
    )
    transformed_routes, node_map = transform_saved_routes(
        bound.detailed.get("selected_routes", []), transform_name
    )
    selected, terminal_boxes, config = rebuild_selected_route_options(
        transformed_routes
    )
    report = verify_selected_route_options(
        selected,
        terminal_boxes,
        GRID_COORDS,
        config,
        layer_edges=[
            normalize_edge(route["edge"]) for route in transformed_routes
        ],
    )
    materialized = [_route_option_to_json(item) for item in selected]
    geometry_payload = canonical_route_geometry(materialized)
    transformed_edge_hash = edge_set_hash(
        route["edge"] for route in materialized
    )
    return {
        "stage": "6D.10",
        "worker_pid": os.getpid(),
        "source_run_id": bound.manifest.get("run_id"),
        "candidate_id": candidate_id,
        "source_edge_set_hash": bound.detailed.get("edge_set_hash"),
        "source_assignment_sha256": bound.detailed.get("assignment_sha256"),
        "source_route_artifact_sha256": bound.detailed.get(
            "route_artifact_sha256"
        ),
        "transform": transform_name,
        "node_map": {
            str(node): mapped for node, mapped in sorted(node_map.items())
        },
        "edge_set_hash": transformed_edge_hash,
        "edge_list": [
            list(edge)
            for edge in sorted(
                normalize_edge(route["edge"]) for route in materialized
            )
        ],
        "selected_route_count": len(materialized),
        "selected_routes": materialized,
        "route_geometry_sha256": json_sha256(geometry_payload),
        "route_geometry_payload": geometry_payload,
        "verify_report": report,
        "verify_report_sha256": json_sha256(
            semantic_verify_report(report)
        ),
        "strict_verify_is_legal": report.get("is_legal") is True,
    }


def transform_saved_routes(
    saved_routes: Sequence[Mapping[str, Any]],
    transform_name: str,
) -> tuple[list[dict[str, Any]], dict[int, int]]:
    if transform_name not in D4_POINT_TRANSFORMS:
        raise PromotionError(f"UNKNOWN_D4_TRANSFORM:{transform_name}")
    transform = D4_POINT_TRANSFORMS[transform_name]
    node_map = d4_node_map(transform_name)
    transformed: list[dict[str, Any]] = []
    for source in saved_routes:
        source_edge = normalize_edge(source.get("edge", ()))
        mapped_ordered = (node_map[source_edge[0]], node_map[source_edge[1]])
        points = [
            transform(_point(point)) for point in source.get("polyline", [])
        ]
        if len(points) < 2:
            raise PromotionError(f"EMPTY_ROUTE_POLYLINE:{source_edge}")
        if mapped_ordered[0] <= mapped_ordered[1]:
            edge = mapped_ordered
        else:
            edge = (mapped_ordered[1], mapped_ordered[0])
            points.reverse()
        transformed.append(
            {
                "edge": list(edge),
                "polyline": [list(point) for point in points],
                "source_edge": list(source_edge),
                "source_start_port": source.get("start_port"),
                "source_end_port": source.get("end_port"),
                "source_skeleton_id": source.get("skeleton_id"),
                "source_connector_option_id": source.get(
                    "connector_option_id"
                ),
                "transform": transform_name,
            }
        )
    transformed.sort(key=lambda route: normalize_edge(route["edge"]))
    if (
        len(transformed) != 30
        or len({normalize_edge(route["edge"]) for route in transformed}) != 30
    ):
        raise PromotionError("TRANSFORMED_EDGE_SET_NOT_30_UNIQUE_EDGES")
    return transformed, node_map


def d4_node_map(transform_name: str) -> dict[int, int]:
    transform = D4_POINT_TRANSFORMS.get(transform_name)
    if transform is None:
        raise PromotionError(f"UNKNOWN_D4_TRANSFORM:{transform_name}")
    coord_to_node = {
        tuple(coord): node for node, coord in enumerate(GRID_COORDS)
    }
    result: dict[int, int] = {}
    for node, coord in enumerate(GRID_COORDS):
        transformed = transform(_point(coord))
        if transformed not in coord_to_node:
            raise PromotionError(
                f"D4_NODE_COORDINATE_OUT_OF_GRID:{transform_name}:{transformed}"
            )
        result[node] = coord_to_node[transformed]
    if set(result.values()) != set(range(16)):
        raise PromotionError(f"D4_NODE_MAP_NOT_PERMUTATION:{transform_name}")
    return result


def rebuild_selected_route_options(
    routes: Sequence[Mapping[str, Any]],
) -> tuple[
    list[dict[str, Any]],
    dict[int, TerminalBox],
    CandidateRouteConfig,
]:
    edges = [normalize_edge(route.get("edge", ())) for route in routes]
    config = CandidateRouteConfig(
        config_name="Stage 6D.10 strict saved-artifact replay",
        track_step=1,
        box_radius=1,
        ports_per_side=1,
        port_slack=0,
        enforce_grid_edge_capacity=True,
        enforce_grid_vertex_capacity=True,
        enforce_port_capacity=True,
    )
    terminal_boxes = build_terminal_boxes(GRID_COORDS, edges, config)
    selected: list[dict[str, Any]] = []
    for route_index, route in enumerate(
        sorted(routes, key=lambda item: normalize_edge(item["edge"]))
    ):
        edge = normalize_edge(route["edge"])
        polyline = tuple(
            _point(point) for point in route.get("polyline", [])
        )
        start_port = _port_at_coordinate(
            terminal_boxes, edge[0], polyline[0]
        )
        end_port = _port_at_coordinate(
            terminal_boxes, edge[1], polyline[-1]
        )
        skeleton_record = {
            "source_edge": list(edge),
            "full_route_points_ordered": [
                list(point) for point in polyline
            ],
            "start_port_id": start_port.port_id,
            "end_port_id": end_port.port_id,
            "skeleton_id": (
                route.get("source_skeleton_id")
                or "stage6d10_saved_route"
            ),
            "template_id": (
                route.get("source_skeleton_id")
                or "stage6d10_saved_route"
            ),
            "skeleton_source": "stage6d9_exact_saved_route",
        }
        option = make_actual_replay_route_option(
            skeleton_record,
            edge,
            config,
            coords=GRID_COORDS,
            terminal_boxes=terminal_boxes,
            start_port=start_port,
            end_port=end_port,
        )
        if option is None:
            raise PromotionError(
                f"EXACT_SAVED_ROUTE_RECONSTRUCTION_FAILED:{edge_key(edge)}"
            )
        if tuple(option.resource_polyline) != polyline:
            raise PromotionError(
                f"EXACT_SAVED_ROUTE_GEOMETRY_CHANGED:{edge_key(edge)}"
            )
        selected.append(
            {
                "edge": edge,
                "route_index": route_index,
                "route_option": option,
            }
        )
    return selected, terminal_boxes, config


def semantic_verify_report(
    report: Mapping[str, Any],
) -> dict[str, Any]:
    violations = [dict(item) for item in report.get("violations", [])]
    violations.sort(
        key=lambda item: json.dumps(
            item, sort_keys=True, separators=(",", ":")
        )
    )
    return {
        "is_legal": report.get("is_legal") is True,
        "violation_count": int(
            report.get("violation_count", len(violations)) or 0
        ),
        "violations": violations,
        "selected_route_count": int(
            report.get("selected_route_count", 0) or 0
        ),
    }


def canonical_route_geometry(
    routes: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    result = []
    for route in routes:
        edge = normalize_edge(route["edge"])
        points = [_point(point) for point in route.get("polyline", [])]
        start_port = str(route.get("start_port", ""))
        end_port = str(route.get("end_port", ""))
        if int(route["edge"][0]) > int(route["edge"][1]):
            points.reverse()
            start_port, end_port = end_port, start_port
        result.append(
            {
                "edge": list(edge),
                "polyline": [list(point) for point in points],
                "start_port": start_port,
                "end_port": end_port,
            }
        )
    return sorted(
        result, key=lambda route: normalize_edge(route["edge"])
    )


def validate_d4_orbit(
    transform_results: Sequence[Mapping[str, Any]],
    source_summary: Mapping[str, Any],
) -> dict[str, Any]:
    expected_hash_to_candidate = {
        str(row.get("edge_set_hash")): int(row.get("candidate_id"))
        for row in source_summary.get("candidate_summaries", [])
        if row.get("edge_set_hash") is not None
    }
    transforms = {
        str(row.get("transform")): row for row in transform_results
    }
    issues: list[str] = []
    if set(transforms) != set(D4_POINT_TRANSFORMS):
        issues.append("D4_TRANSFORM_SET_INCOMPLETE")
    legal_count = sum(
        _strict_transform_result_is_clean(row)
        for row in transform_results
    )
    if legal_count != 8:
        issues.append(f"D4_STRICT_LEGAL_COUNT:{legal_count}")
    edge_hashes = [
        str(row.get("edge_set_hash")) for row in transform_results
    ]
    route_hashes = [
        str(row.get("route_geometry_sha256"))
        for row in transform_results
    ]
    aliases_by_candidate: Counter[int] = Counter()
    unknown_hashes: list[str] = []
    for value in edge_hashes:
        candidate = expected_hash_to_candidate.get(value)
        if candidate is None:
            unknown_hashes.append(value)
        else:
            aliases_by_candidate[candidate] += 1
    if unknown_hashes:
        issues.append("D4_EDGE_SET_OUTSIDE_STAGE6D9_PAIR")
    if dict(aliases_by_candidate) != {0: 4, 1: 4}:
        issues.append(
            f"D4_CANDIDATE_ALIAS_COUNTS:{dict(aliases_by_candidate)}"
        )
    if len(set(edge_hashes)) != 2:
        issues.append(
            f"D4_UNIQUE_EDGE_SET_COUNT:{len(set(edge_hashes))}"
        )

    pair_metrics: dict[str, Any] = {}
    candidate_edges: dict[int, set[Edge]] = {}
    for value, candidate in expected_hash_to_candidate.items():
        if candidate in {0, 1}:
            candidate_edges[candidate] = set(parse_edge_set_hash(value))
    if set(candidate_edges) == {0, 1}:
        intersection = candidate_edges[0] & candidate_edges[1]
        union = candidate_edges[0] | candidate_edges[1]
        symmetric = candidate_edges[0] ^ candidate_edges[1]
        pair_metrics = {
            "intersection_edge_count": len(intersection),
            "union_edge_count": len(union),
            "symmetric_difference_edge_count": len(symmetric),
            "symmetric_difference_edges": [
                list(edge) for edge in sorted(symmetric)
            ],
        }
        if (
            len(intersection),
            len(union),
            len(symmetric),
        ) != (28, 32, 4):
            issues.append("STAGE6D9_PAIR_ORBIT_IDENTITY_MISMATCH")
    else:
        issues.append("STAGE6D9_PAIR_HASHES_MISSING")

    return {
        "transform_count": len(transform_results),
        "strict_legal_transform_count": legal_count,
        "unique_edge_set_count": len(set(edge_hashes)),
        "unique_route_geometry_count": len(set(route_hashes)),
        "transform_alias_count": len(transform_results),
        "candidate_alias_counts": {
            str(key): value
            for key, value in sorted(aliases_by_candidate.items())
        },
        "pair_metrics": pair_metrics,
        "blocking_issues": issues,
        "d4_orbit_valid": not issues,
        "promotion_level": "LPROMO3" if not issues else "LPROMO2",
    }


def validate_generic_d4_orbit(
    transform_results: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Validate a complete strict D4 closure without Stage 6D.9 pair assumptions."""
    transforms = {
        str(row.get("transform")): row for row in transform_results
    }
    issues: list[str] = []
    if set(transforms) != set(D4_POINT_TRANSFORMS):
        issues.append("D4_TRANSFORM_SET_INCOMPLETE")
    legal_count = sum(
        _strict_transform_result_is_clean(row)
        for row in transform_results
    )
    if legal_count != 8:
        issues.append(f"D4_STRICT_LEGAL_COUNT:{legal_count}")
    edge_hashes = [
        str(row.get("edge_set_hash")) for row in transform_results
    ]
    route_hashes = [
        str(row.get("route_geometry_sha256"))
        for row in transform_results
    ]
    source_hashes = {
        str(row.get("source_edge_set_hash"))
        for row in transform_results
    }
    if len(source_hashes) != 1:
        issues.append("D4_SOURCE_EDGE_SET_HASH_MISMATCH")
    orbit_members = set(edge_hashes)
    try:
        source_edges = parse_edge_set_hash(next(iter(source_hashes)))
        expected_orbit = {
            edge_set_hash(
                (
                    d4_node_map(transform)[left],
                    d4_node_map(transform)[right],
                )
                for left, right in source_edges
            )
            for transform in D4_POINT_TRANSFORMS
        }
    except (PromotionError, StopIteration, ValueError):
        expected_orbit = set()
        issues.append("D4_SOURCE_EDGE_SET_INVALID")
    if expected_orbit and orbit_members != expected_orbit:
        issues.append("D4_EDGE_SET_ORBIT_IDENTITY_MISMATCH")
    return {
        "transform_count": len(transform_results),
        "strict_legal_transform_count": legal_count,
        "unique_edge_set_count": len(orbit_members),
        "unique_route_geometry_count": len(set(route_hashes)),
        "transform_alias_count": len(transform_results),
        "candidate_alias_counts": {},
        "pair_metrics": {},
        "blocking_issues": issues,
        "d4_orbit_valid": not issues,
        "promotion_level": "LPROMO3" if not issues else "LPROMO2",
    }


def validate_transform_results_for_promotion(
    bound: BoundStage6D9Artifact,
    transform_results: Sequence[Mapping[str, Any]],
    *,
    rerun_strict_verifier: bool = True,
) -> dict[str, Any]:
    issues: list[str] = []
    expected_run_id = str(bound.manifest.get("run_id"))
    expected_candidate = int(bound.detailed.get("candidate_id", -1))
    expected_assignment = str(
        bound.detailed.get("assignment_sha256")
    )
    expected_route_hash = str(
        bound.detailed.get("route_artifact_sha256")
    )
    seen_transforms: set[str] = set()
    for result in transform_results:
        transform = str(result.get("transform", ""))
        if transform in seen_transforms:
            issues.append(f"DUPLICATE_TRANSFORM_RESULT:{transform}")
        seen_transforms.add(transform)
        if transform not in D4_POINT_TRANSFORMS:
            issues.append(f"UNKNOWN_TRANSFORM_RESULT:{transform}")
        if str(result.get("source_run_id")) != expected_run_id:
            issues.append(f"SOURCE_RUN_ID_MISMATCH:{transform}")
        if int(result.get("candidate_id", -1)) != expected_candidate:
            issues.append(f"SOURCE_CANDIDATE_MISMATCH:{transform}")
        if (
            str(result.get("source_assignment_sha256"))
            != expected_assignment
        ):
            issues.append(f"SOURCE_ASSIGNMENT_MISMATCH:{transform}")
        if (
            str(result.get("source_route_artifact_sha256"))
            != expected_route_hash
        ):
            issues.append(f"SOURCE_ROUTE_HASH_MISMATCH:{transform}")
        routes = result.get("selected_routes")
        if not isinstance(routes, list) or len(routes) != 30:
            issues.append(f"SELECTED_ROUTE_COUNT_INVALID:{transform}")
            continue
        try:
            derived_edges = sorted(
                {
                    normalize_edge(route.get("edge", ()))
                    for route in routes
                }
            )
            derived_edge_hash = edge_set_hash(derived_edges)
            derived_geometry_hash = json_sha256(
                canonical_route_geometry(routes)
            )
        except (PromotionError, TypeError, ValueError) as error:
            issues.append(
                f"TRANSFORM_ROUTE_PAYLOAD_INVALID:{transform}:{error}"
            )
            continue
        if derived_edge_hash != str(result.get("edge_set_hash")):
            issues.append(f"TRANSFORM_EDGE_HASH_MISMATCH:{transform}")
        try:
            recorded_edges = sorted(
                {
                    normalize_edge(edge)
                    for edge in result.get("edge_list", [])
                }
            )
        except (PromotionError, TypeError, ValueError) as error:
            issues.append(
                f"TRANSFORM_EDGE_LIST_INVALID:{transform}:{error}"
            )
            recorded_edges = []
        if (
            len(recorded_edges) != 30
            or recorded_edges != derived_edges
        ):
            issues.append(
                f"TRANSFORM_EDGE_LIST_ROUTE_MISMATCH:{transform}"
            )
        if derived_geometry_hash != str(
            result.get("route_geometry_sha256")
        ):
            issues.append(
                f"TRANSFORM_GEOMETRY_HASH_MISMATCH:{transform}"
            )
        report = result.get("verify_report")
        if not isinstance(report, Mapping):
            issues.append(f"TRANSFORM_VERIFY_REPORT_MISSING:{transform}")
            continue
        if not _strict_transform_result_is_clean(result):
            issues.append(
                f"TRANSFORM_VERIFY_REPORT_NOT_CLEAN:{transform}"
            )
        if json_sha256(semantic_verify_report(report)) != str(
            result.get("verify_report_sha256")
        ):
            issues.append(
                f"TRANSFORM_VERIFY_REPORT_HASH_MISMATCH:{transform}"
            )
        if rerun_strict_verifier:
            try:
                selected, boxes, config = (
                    rebuild_selected_route_options(routes)
                )
                replay_report = verify_selected_route_options(
                    selected,
                    boxes,
                    GRID_COORDS,
                    config,
                    layer_edges=[
                        normalize_edge(route["edge"])
                        for route in routes
                    ],
                )
            except (PromotionError, TypeError, ValueError) as error:
                issues.append(
                    f"PROMOTION_STRICT_REPLAY_FAILED:{transform}:{error}"
                )
                continue
            if (
                semantic_verify_report(replay_report)
                != semantic_verify_report(report)
            ):
                issues.append(
                    f"PROMOTION_STRICT_REPLAY_DISAGREES:{transform}"
                )
    if seen_transforms != set(D4_POINT_TRANSFORMS):
        issues.append("PROMOTION_TRANSFORM_SET_INCOMPLETE")
    if str(bound.manifest.get("stage", "6D.9")) == "6D.9":
        orbit = validate_d4_orbit(transform_results, bound.summary)
    else:
        orbit = validate_generic_d4_orbit(transform_results)
    issues.extend(
        issue
        for issue in orbit["blocking_issues"]
        if issue not in issues
    )
    return {
        "valid": not issues,
        "blocking_issues": issues,
        "strict_verifier_rerun": bool(rerun_strict_verifier),
        "orbit": orbit,
    }


def _strict_transform_result_is_clean(
    result: Mapping[str, Any],
) -> bool:
    report = result.get("verify_report")
    return bool(
        result.get("strict_verify_is_legal") is True
        and int(result.get("selected_route_count", 0) or 0) == 30
        and isinstance(report, Mapping)
        and report.get("is_legal") is True
        and int(report.get("violation_count", -1)) == 0
        and int(report.get("selected_route_count", 0) or 0) == 30
        and list(report.get("violations", [])) == []
    )


def load_historical_legal_edge_sets(
    sources: Sequence[str | Path],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    entries: dict[str, dict[str, Any]] = {}
    source_reports: list[dict[str, Any]] = []
    for raw_source in sources:
        source = Path(raw_source)
        accepted = 0
        rejected = 0
        if not source.is_file():
            source_reports.append(
                {
                    "path": str(source),
                    "exists": False,
                    "accepted": 0,
                    "rejected": 0,
                }
            )
            continue
        for line_number, record in enumerate(
            read_jsonl(source), start=1
        ):
            legal = (
                record.get("strict_verify_is_legal") is True
                or record.get("verify_is_legal") is True
            )
            raw_edges = record.get("edge_list")
            if raw_edges is None and isinstance(
                record.get("selected_routes"), list
            ):
                raw_edges = [
                    route.get("edge")
                    for route in record["selected_routes"]
                ]
            try:
                edges = sorted(
                    {normalize_edge(edge) for edge in raw_edges or []}
                )
            except (PromotionError, TypeError, ValueError):
                edges = []
            if not legal or len(edges) != 30:
                rejected += 1
                continue
            accepted += 1
            hash_value = edge_set_hash(edges)
            identifier = stable_id("edgeset", hash_value)
            entry = entries.setdefault(
                hash_value,
                {
                    "edge_set_id": identifier,
                    "edge_set_hash": hash_value,
                    "edge_list": [list(edge) for edge in edges],
                    "edge_count": len(edges),
                    "strict_contract_complete": False,
                    "route_variant_ids": [],
                    "provenance_sources": [],
                },
            )
            source_ref = {
                "source_file": str(source),
                "source_line": line_number,
                "source_record_id": record.get(
                    "layer_id", record.get("candidate_id")
                ),
                "strict_flag_field": (
                    "strict_verify_is_legal"
                    if record.get("strict_verify_is_legal") is True
                    else "verify_is_legal"
                ),
            }
            if source_ref not in entry["provenance_sources"]:
                entry["provenance_sources"].append(source_ref)
        source_reports.append(
            {
                "path": str(source),
                "exists": True,
                "accepted": accepted,
                "rejected": rejected,
            }
        )
    return entries, source_reports


def build_promotion_plan(
    *,
    bound: BoundStage6D9Artifact,
    transform_results: Sequence[Mapping[str, Any]],
    existing_state: Mapping[str, Sequence[Mapping[str, Any]]],
    historical_entries: Mapping[str, Mapping[str, Any]],
    historical_source_reports: Sequence[Mapping[str, Any]],
    promotion_ready: bool,
) -> dict[str, Any]:
    transform_validation = validate_transform_results_for_promotion(
        bound,
        transform_results,
        rerun_strict_verifier=True,
    )
    if not transform_validation["valid"]:
        raise PromotionError(
            "INVALID_TRANSFORM_PROMOTION_EVIDENCE:"
            + ";".join(transform_validation["blocking_issues"])
        )
    current_edges = _index_by(
        existing_state.get("edge_sets", []), "edge_set_hash"
    )
    reference_edges_before = {
        key: _copy_json(value)
        for key, value in historical_entries.items()
    }
    reference_edges_before.update(_copy_json(current_edges))
    coverage_source_mode = (
        "canonical_plus_historical_reference"
        if current_edges
        else "historical_reference_only"
    )
    current_routes = _index_by(
        existing_state.get("route_variants", []),
        "route_geometry_sha256",
    )
    current_aliases = _index_by(
        existing_state.get("aliases", []), "alias_id"
    )
    planned_edges = _copy_json(current_edges)
    planned_routes = _copy_json(current_routes)
    planned_aliases = _copy_json(current_aliases)

    run_id = str(bound.manifest.get("run_id"))
    source_stage = str(bound.manifest.get("stage") or "6D.9")
    source_route_hash = str(
        bound.detailed.get("route_artifact_sha256")
    )
    for result in transform_results:
        edge_hash_value = str(result["edge_set_hash"])
        geometry_hash = str(result["route_geometry_sha256"])
        edge_id = stable_id("edgeset", edge_hash_value)
        route_id = stable_id("route", geometry_hash)
        alias_id = stable_id(
            "alias",
            (
                f"{run_id}|{result['candidate_id']}|"
                f"{result['transform']}|{geometry_hash}"
            ),
        )
        entry = planned_edges.setdefault(
            edge_hash_value,
            {
                "edge_set_id": edge_id,
                "edge_set_hash": edge_hash_value,
                "edge_list": [
                    list(edge)
                    for edge in sorted(
                        {
                            normalize_edge(route["edge"])
                            for route in result["selected_routes"]
                        }
                    )
                ],
                "edge_count": 30,
                "strict_contract_complete": True,
                "route_variant_ids": [],
                "provenance_sources": [],
            },
        )
        entry["strict_contract_complete"] = True
        if route_id not in entry.setdefault("route_variant_ids", []):
            entry["route_variant_ids"].append(route_id)
            entry["route_variant_ids"].sort()
        provenance = {
            "stage": source_stage,
            "run_id": run_id,
            "candidate_id": result["candidate_id"],
            "transform": result["transform"],
            "source_route_artifact_sha256": source_route_hash,
            "strict_verify_report_sha256": result[
                "verify_report_sha256"
            ],
        }
        if provenance not in entry.setdefault("provenance_sources", []):
            entry["provenance_sources"].append(provenance)

        planned_routes.setdefault(
            geometry_hash,
            {
                "route_variant_id": route_id,
                "route_geometry_sha256": geometry_hash,
                "edge_set_id": edge_id,
                "edge_set_hash": edge_hash_value,
                "selected_route_count": 30,
                "source_stage": source_stage,
                "source_run_id": run_id,
                "source_candidate_id": result["candidate_id"],
                "source_route_artifact_sha256": source_route_hash,
                "strict_verify_report_sha256": result[
                    "verify_report_sha256"
                ],
                "route_artifact_path": (
                    f"artifacts/routes/{route_id}.json"
                ),
                "verify_report_path": (
                    f"artifacts/reports/{route_id}.json"
                ),
                "strict_contract_complete": True,
            },
        )
        planned_aliases.setdefault(
            alias_id,
            {
                "alias_id": alias_id,
                "source_run_id": run_id,
                "source_candidate_id": result["candidate_id"],
                "transform": result["transform"],
                "edge_set_id": edge_id,
                "route_variant_id": route_id,
                "route_geometry_sha256": geometry_hash,
            },
        )

    reference_edges_after = _copy_json(reference_edges_before)
    reference_edges_after.update(_copy_json(planned_edges))
    canonical_coverage_before = coverage_audit(
        current_edges.values()
    )
    canonical_coverage_after = coverage_audit(
        planned_edges.values()
    )
    coverage_before = coverage_audit(
        reference_edges_before.values()
    )
    coverage_after = coverage_audit(
        reference_edges_after.values()
    )
    new_edges = sorted(
        set(_edges_from_entries(reference_edges_after.values()))
        - set(_edges_from_entries(reference_edges_before.values()))
    )
    promotion_id = stable_id(
        "promotion",
        {
            "run_id": run_id,
            "candidate_id": bound.detailed.get("candidate_id"),
            "assignment_sha256": bound.detailed.get(
                "assignment_sha256"
            ),
            "source_route_artifact_sha256": source_route_hash,
            "transform_route_hashes": sorted(
                (
                    str(result["transform"]),
                    str(result["route_geometry_sha256"]),
                )
                for result in transform_results
            ),
        },
    )
    all_contract_complete = bool(planned_edges) and all(
        bool(entry.get("strict_contract_complete"))
        for entry in planned_edges.values()
    )
    exact_cover_gate_ready = bool(
        canonical_coverage_after["unique_covered_edge_count"] == 120
        and all(
            int(entry.get("edge_count", 0)) == 30
            for entry in planned_edges.values()
        )
        and all_contract_complete
    )
    planned_state = {
        "edge_sets": sorted(
            planned_edges.values(),
            key=lambda item: item["edge_set_hash"],
        ),
        "route_variants": sorted(
            planned_routes.values(),
            key=lambda item: item["route_geometry_sha256"],
        ),
        "aliases": sorted(
            planned_aliases.values(),
            key=lambda item: item["alias_id"],
        ),
    }
    return {
        "stage": "6D.10",
        "promotion_id": promotion_id,
        "promotion_ready": bool(promotion_ready),
        "promote_requested": False,
        "canonical_manifest_sha256_before": existing_state.get(
            "manifest_sha256"
        ),
        "planned_state_sha256": json_sha256(planned_state),
        "coverage_source_mode": coverage_source_mode,
        "historical_records_are_reference_only": True,
        "historical_baseline_sources": list(
            historical_source_reports
        ),
        "expected_historical_coverage": 40,
        "canonical_strict_coverage_before": (
            canonical_coverage_before["unique_covered_edge_count"]
        ),
        "canonical_strict_coverage_after_preview": (
            canonical_coverage_after["unique_covered_edge_count"]
        ),
        "observed_coverage_before": coverage_before[
            "unique_covered_edge_count"
        ],
        "coverage_after_preview": coverage_after[
            "unique_covered_edge_count"
        ],
        "marginal_newly_covered_edge_count": len(new_edges),
        "marginal_newly_covered_edges": [
            list(edge) for edge in new_edges
        ],
        "remaining_uncovered_edges": coverage_after[
            "uncovered_edges"
        ],
        "edge_multiplicity_histogram_after": coverage_after[
            "edge_multiplicity_histogram"
        ],
        "contributors_by_edge_after": coverage_after[
            "contributors_by_edge"
        ],
        "transform_alias_count_before": len(current_aliases),
        "transform_alias_count_after": len(planned_aliases),
        "new_transform_alias_count": (
            len(planned_aliases) - len(current_aliases)
        ),
        "route_geometry_variant_count_before": len(current_routes),
        "route_geometry_variant_count_after": len(planned_routes),
        "new_route_geometry_variant_count": (
            len(planned_routes) - len(current_routes)
        ),
        "unique_edge_set_count_before": len(current_edges),
        "unique_edge_set_count_after": len(planned_edges),
        "new_unique_edge_set_count": (
            len(planned_edges) - len(current_edges)
        ),
        "all_contributing_artifacts_strict_contract_complete": (
            all_contract_complete
        ),
        "exact_cover_gate_ready": exact_cover_gate_ready,
        "exact_cover_executed": False,
        "planned_state": planned_state,
        "coverage_audit": coverage_after,
        "canonical_strict_coverage_audit": (
            canonical_coverage_after
        ),
        "transform_promotion_validation": transform_validation,
    }


def coverage_audit(
    edge_set_entries: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    counts: Counter[Edge] = Counter()
    contributors: dict[Edge, list[str]] = defaultdict(list)
    for entry in edge_set_entries:
        identifier = str(
            entry.get("edge_set_id")
            or stable_id("edgeset", entry.get("edge_set_hash", ""))
        )
        for edge in sorted(
            {
                normalize_edge(edge)
                for edge in entry.get("edge_list", [])
            }
        ):
            counts[edge] += 1
            contributors[edge].append(identifier)
    all_edges = {normalize_edge(edge) for edge in K16_EDGE_LIST}
    covered = set(counts)
    multiplicity = Counter(counts.values())
    return {
        "unique_covered_edge_count": len(covered),
        "legal_edge_coverage_ratio": len(covered) / len(all_edges),
        "covered_edges": [
            list(edge) for edge in sorted(covered)
        ],
        "uncovered_edges": [
            list(edge) for edge in sorted(all_edges - covered)
        ],
        "edge_multiplicity_histogram": {
            str(key): value
            for key, value in sorted(multiplicity.items())
        },
        "contributors_by_edge": {
            edge_key(edge): sorted(values)
            for edge, values in sorted(contributors.items())
        },
    }


def load_canonical_pool_state(
    pool_dir: str | Path,
) -> dict[str, Any]:
    pool = Path(pool_dir)
    manifest_path = pool / "manifest.json"
    if not manifest_path.is_file():
        return {
            "manifest": None,
            "manifest_sha256": None,
            "edge_sets": [],
            "route_variants": [],
            "aliases": [],
        }
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise PromotionError("CANONICAL_POOL_SCHEMA_MISMATCH")
    snapshot_relative = manifest.get("active_snapshot")
    if not snapshot_relative:
        raise PromotionError(
            "CANONICAL_POOL_ACTIVE_SNAPSHOT_MISSING"
        )
    snapshot = pool / str(snapshot_relative)
    state: dict[str, Any] = {
        "manifest": manifest,
        "manifest_sha256": hashlib.sha256(
            manifest_bytes
        ).hexdigest(),
    }
    for key, filename in (
        ("edge_sets", "edge_sets.jsonl"),
        ("route_variants", "route_variants.jsonl"),
        ("aliases", "aliases.jsonl"),
    ):
        identity = (manifest.get("snapshot_files") or {}).get(
            filename, {}
        )
        path = snapshot / filename
        if (
            not path.is_file()
            or file_sha256(path) != identity.get("sha256")
        ):
            raise PromotionError(
                f"CANONICAL_POOL_SNAPSHOT_HASH_MISMATCH:{filename}"
            )
        state[key] = read_jsonl(path)
    return state


def apply_promotion_plan(
    *,
    pool_dir: str | Path,
    plan: Mapping[str, Any],
    bound: BoundStage6D9Artifact,
    transform_results: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if plan.get("promotion_ready") is not True:
        raise PromotionError("PROMOTION_NOT_READY")
    pool = Path(pool_dir)
    pool.mkdir(parents=True, exist_ok=True)
    lock_path = pool / ".promotion.lock"
    lock_path.touch(exist_ok=True)
    with lock_path.open("r+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            current = load_canonical_pool_state(pool)
            if current.get("manifest_sha256") != plan.get(
                "canonical_manifest_sha256_before"
            ):
                raise PromotionError(
                    "CANONICAL_POOL_CHANGED_SINCE_DRY_RUN"
                )
            transform_validation = (
                validate_transform_results_for_promotion(
                    bound,
                    transform_results,
                    rerun_strict_verifier=True,
                )
            )
            if not transform_validation["valid"]:
                raise PromotionError(
                    "INVALID_TRANSFORM_PROMOTION_EVIDENCE:"
                    + ";".join(
                        transform_validation["blocking_issues"]
                    )
                )
            expected_plan = build_promotion_plan(
                bound=bound,
                transform_results=transform_results,
                existing_state=current,
                historical_entries={},
                historical_source_reports=[],
                promotion_ready=True,
            )
            supplied_state = plan.get("planned_state") or {}
            supplied_state_hash = json_sha256(supplied_state)
            if supplied_state_hash != str(
                plan.get("planned_state_sha256")
            ):
                raise PromotionError(
                    "PROMOTION_PLAN_STATE_HASH_MISMATCH"
                )
            if (
                str(plan.get("promotion_id"))
                != str(expected_plan.get("promotion_id"))
                or supplied_state_hash
                != str(expected_plan.get("planned_state_sha256"))
            ):
                raise PromotionError(
                    "PROMOTION_PLAN_DOES_NOT_MATCH_VERIFIED_EVIDENCE"
                )
            planned = expected_plan["planned_state"]
            current_edge_hashes = {
                str(row.get("edge_set_hash"))
                for row in current.get("edge_sets", [])
            }
            current_route_hashes = {
                str(row.get("route_geometry_sha256"))
                for row in current.get("route_variants", [])
            }
            current_alias_ids = {
                str(row.get("alias_id"))
                for row in current.get("aliases", [])
            }
            planned_edges = [
                dict(row) for row in planned.get("edge_sets", [])
            ]
            planned_routes = [
                dict(row)
                for row in planned.get("route_variants", [])
            ]
            planned_aliases = [
                dict(row) for row in planned.get("aliases", [])
            ]

            new_edge_sets = sum(
                str(row.get("edge_set_hash"))
                not in current_edge_hashes
                for row in planned_edges
            )
            new_route_variants = sum(
                str(row.get("route_geometry_sha256"))
                not in current_route_hashes
                for row in planned_routes
            )
            new_aliases = sum(
                str(row.get("alias_id")) not in current_alias_ids
                for row in planned_aliases
            )
            status = (
                "IDEMPOTENT_NOOP"
                if new_edge_sets == new_route_variants == new_aliases == 0
                else "APPLIED"
            )
            if status == "IDEMPOTENT_NOOP":
                current_coverage = coverage_audit(
                    current.get("edge_sets", [])
                )["unique_covered_edge_count"]
                timestamp = datetime.now(timezone.utc).strftime(
                    "%Y%m%dT%H%M%S%fZ"
                )
                receipt_id = (
                    f"receipt_{plan['promotion_id']}_{timestamp}"
                )
                receipt = {
                    "receipt_id": receipt_id,
                    "promotion_id": plan["promotion_id"],
                    "status": status,
                    "created_at": utc_now(),
                    "before_manifest_sha256": current.get(
                        "manifest_sha256"
                    ),
                    "after_manifest_sha256": current.get(
                        "manifest_sha256"
                    ),
                    "snapshot_id": (
                        (current.get("manifest") or {}).get(
                            "snapshot_id"
                        )
                    ),
                    "new_edge_set_count": 0,
                    "new_route_variant_count": 0,
                    "new_transform_alias_count": 0,
                    "registry_new_edge_set_count": 0,
                    "canonical_registry_coverage_before": (
                        current_coverage
                    ),
                    "canonical_registry_coverage_after": (
                        current_coverage
                    ),
                    "coverage_before": int(
                        plan.get("observed_coverage_before", 0)
                    ),
                    "coverage_after": int(
                        plan.get("coverage_after_preview", 0)
                    ),
                    "coverage_delta": 0,
                    "canonical_initialization_coverage_delta": 0,
                    "manifest_unchanged": True,
                }
                atomic_write_json(
                    pool / "receipts" / f"{receipt_id}.json",
                    receipt,
                )
                return receipt

            by_geometry = {
                str(result["route_geometry_sha256"]): result
                for result in transform_results
            }
            for route_record in planned_routes:
                geometry_hash = str(
                    route_record["route_geometry_sha256"]
                )
                result = by_geometry.get(geometry_hash)
                if result is None:
                    continue
                route_path = pool / str(
                    route_record["route_artifact_path"]
                )
                report_path = pool / str(
                    route_record["verify_report_path"]
                )
                route_payload = {
                    "route_variant_id": route_record[
                        "route_variant_id"
                    ],
                    "route_geometry_sha256": geometry_hash,
                    "edge_set_hash": result["edge_set_hash"],
                    "selected_routes": result["selected_routes"],
                    "source": {
                        "run_id": result["source_run_id"],
                        "candidate_id": result["candidate_id"],
                        "transform": result["transform"],
                        "source_route_artifact_sha256": result[
                            "source_route_artifact_sha256"
                        ],
                    },
                }
                report_payload = {
                    "route_variant_id": route_record[
                        "route_variant_id"
                    ],
                    "route_geometry_sha256": geometry_hash,
                    "verify_report": result["verify_report"],
                    "verify_report_sha256": result[
                        "verify_report_sha256"
                    ],
                }
                _write_content_addressed(route_path, route_payload)
                _write_content_addressed(report_path, report_payload)

            snapshot_files = {
                "edge_sets.jsonl": _jsonl_bytes(
                    sorted(
                        planned_edges,
                        key=lambda item: item["edge_set_hash"],
                    )
                ),
                "route_variants.jsonl": _jsonl_bytes(
                    sorted(
                        planned_routes,
                        key=lambda item: item[
                            "route_geometry_sha256"
                        ],
                    )
                ),
                "aliases.jsonl": _jsonl_bytes(
                    sorted(
                        planned_aliases,
                        key=lambda item: item["alias_id"],
                    )
                ),
            }
            snapshot_digest = hashlib.sha256()
            for filename, payload in sorted(
                snapshot_files.items()
            ):
                snapshot_digest.update(filename.encode("utf-8"))
                snapshot_digest.update(b"\0")
                snapshot_digest.update(payload)
            snapshot_id = (
                f"snapshot_{snapshot_digest.hexdigest()[:24]}"
            )
            snapshot_relative = Path("snapshots") / snapshot_id
            snapshot_dir = pool / snapshot_relative
            if not snapshot_dir.exists():
                snapshot_dir.parent.mkdir(parents=True, exist_ok=True)
                temporary = (
                    snapshot_dir.parent
                    / f".{snapshot_id}.{os.getpid()}.tmp"
                )
                temporary.mkdir(parents=True, exist_ok=False)
                try:
                    for filename, payload in snapshot_files.items():
                        target = temporary / filename
                        target.write_bytes(payload)
                        with target.open("rb") as source:
                            os.fsync(source.fileno())
                    _fsync_directory(temporary)
                    os.replace(temporary, snapshot_dir)
                    _fsync_directory(snapshot_dir.parent)
                finally:
                    if temporary.exists():
                        shutil.rmtree(temporary)
            else:
                for filename, payload in snapshot_files.items():
                    if (snapshot_dir / filename).read_bytes() != payload:
                        raise PromotionError(
                            "CANONICAL_SNAPSHOT_CONTENT_CONFLICT:"
                            f"{filename}"
                        )

            timestamp = datetime.now(timezone.utc).strftime(
                "%Y%m%dT%H%M%S%fZ"
            )
            receipt_id = (
                f"receipt_{plan['promotion_id']}_{timestamp}"
            )
            manifest = {
                "schema_version": SCHEMA_VERSION,
                "updated_at": utc_now(),
                "active_snapshot": str(snapshot_relative),
                "snapshot_id": snapshot_id,
                "snapshot_files": {
                    filename: {
                        "sha256": hashlib.sha256(
                            payload
                        ).hexdigest(),
                        "size_bytes": len(payload),
                    }
                    for filename, payload in sorted(
                        snapshot_files.items()
                    )
                },
                "latest_promotion_id": plan["promotion_id"],
                "latest_receipt_id": receipt_id,
                "counts": {
                    "edge_sets": len(planned_edges),
                    "route_variants": len(planned_routes),
                    "aliases": len(planned_aliases),
                },
                "coverage": coverage_audit(planned_edges),
            }
            manifest_bytes = canonical_json_bytes(
                manifest, pretty=True
            )
            after_manifest_hash = hashlib.sha256(
                manifest_bytes
            ).hexdigest()
            before_coverage = coverage_audit(
                current.get("edge_sets", [])
            )["unique_covered_edge_count"]
            after_coverage = manifest["coverage"][
                "unique_covered_edge_count"
            ]
            receipt = {
                "receipt_id": receipt_id,
                "promotion_id": plan["promotion_id"],
                "status": status,
                "created_at": utc_now(),
                "before_manifest_sha256": current.get(
                    "manifest_sha256"
                ),
                "after_manifest_sha256": after_manifest_hash,
                "snapshot_id": snapshot_id,
                "new_edge_set_count": int(
                    plan.get("new_unique_edge_set_count", 0)
                ),
                "new_route_variant_count": new_route_variants,
                "new_transform_alias_count": new_aliases,
                "registry_new_edge_set_count": new_edge_sets,
                "canonical_registry_coverage_before": before_coverage,
                "canonical_registry_coverage_after": after_coverage,
                "coverage_before": int(
                    plan.get("observed_coverage_before", 0)
                ),
                "coverage_after": int(
                    plan.get("coverage_after_preview", 0)
                ),
                "coverage_delta": int(
                    plan.get(
                        "marginal_newly_covered_edge_count", 0
                    )
                ),
                "canonical_initialization_coverage_delta": (
                    after_coverage - before_coverage
                ),
            }
            atomic_write_json(
                pool / "receipts" / f"{receipt_id}.json",
                receipt,
            )
            _atomic_write_bytes(pool / "manifest.json", manifest_bytes)
            return receipt
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def stable_id(prefix: str, value: Any) -> str:
    is_digest = (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )
    digest = str(value) if is_digest else json_sha256(value)
    return f"{prefix}_{digest[:24]}"


def _single_candidate_record(
    path: Path, candidate_id: int
) -> dict[str, Any]:
    records = _records_for_candidate(path, candidate_id)
    if len(records) != 1:
        raise PromotionError(
            f"CANDIDATE_RECORD_CARDINALITY:{path.name}:{len(records)}"
        )
    return records[0]


def _records_for_candidate(
    path: Path, candidate_id: int
) -> list[dict[str, Any]]:
    return [
        row
        for row in read_jsonl(path)
        if int(row.get("candidate_id", -1)) == int(candidate_id)
    ]


def _git_anchor_state(root: Path, anchor: str) -> dict[str, Any]:
    try:
        current_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            text=True,
        ).strip()
        branch = subprocess.check_output(
            ["git", "branch", "--show-current"],
            cwd=root,
            text=True,
        ).strip()
        result = subprocess.run(
            ["git", "merge-base", "--is-ancestor", anchor, "HEAD"],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
        )
        dirty = bool(
            subprocess.check_output(
                [
                    "git",
                    "status",
                    "--porcelain",
                    "--untracked-files=normal",
                ],
                cwd=root,
                text=True,
            ).strip()
        )
        return {
            "known_anchor": anchor,
            "anchor_is_ancestor": result.returncode == 0,
            "current_commit": current_commit,
            "branch": branch,
            "worktree_dirty": dirty,
        }
    except (OSError, subprocess.SubprocessError) as error:
        return {
            "known_anchor": anchor,
            "anchor_is_ancestor": False,
            "error": str(error),
        }


def _point(value: Sequence[int]) -> Coordinate:
    return int(value[0]), int(value[1])


def _port_at_coordinate(
    terminal_boxes: Mapping[int, TerminalBox],
    node: int,
    coordinate: Coordinate,
) -> Port:
    matches = [
        port
        for port in get_ports_for_node(terminal_boxes, node)
        if port.coord == coordinate
    ]
    if len(matches) != 1:
        raise PromotionError(
            f"PORT_COORDINATE_CARDINALITY:n{node}:"
            f"{coordinate}:{len(matches)}"
        )
    return matches[0]


def _route_option_to_json(
    selected: Mapping[str, Any],
) -> dict[str, Any]:
    edge = normalize_edge(selected["edge"])
    option: RouteOption = selected["route_option"]
    return {
        "edge": list(edge),
        "route_index": int(selected.get("route_index", 0)),
        "polyline": [
            list(point) for point in option.resource_polyline
        ],
        "start_port": option.start_port.port_id,
        "end_port": option.end_port.port_id,
        "length": int(option.length),
        "bend_count": int(option.bend_count),
        "outside_penalty": int(option.outside_penalty),
        "score": int(option.score),
        "route_family": option.route_family,
    }


def _index_by(
    rows: Sequence[Mapping[str, Any]], key: str
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        value = str(row.get(key))
        if value in result and result[value] != dict(row):
            raise PromotionError(
                f"CANONICAL_REGISTRY_DUPLICATE_CONFLICT:{key}:{value}"
            )
        result[value] = _copy_json(row)
    return result


def _copy_json(value: Any) -> Any:
    return json.loads(json.dumps(value))


def _edges_from_entries(
    entries: Iterable[Mapping[str, Any]],
) -> list[Edge]:
    return [
        normalize_edge(edge)
        for entry in entries
        for edge in entry.get("edge_list", [])
    ]


def _jsonl_bytes(
    rows: Iterable[Mapping[str, Any]],
) -> bytes:
    return b"".join(
        canonical_json_bytes(dict(row)) + b"\n" for row in rows
    )


def _write_content_addressed(
    path: Path, payload: Mapping[str, Any]
) -> None:
    encoded = canonical_json_bytes(dict(payload), pretty=True)
    if path.exists():
        if path.read_bytes() != encoded:
            raise PromotionError(
                f"CONTENT_ADDRESSED_ARTIFACT_CONFLICT:{path}"
            )
        return
    _atomic_write_bytes(path, encoded)
