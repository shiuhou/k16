"""Generic strict-route D4 closure and canonical-pool promotion."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .legal_layer_promotion import (
    BoundStage6D9Artifact,
    D4_POINT_TRANSFORMS,
    PromotionError,
    apply_promotion_plan,
    atomic_write_json,
    build_promotion_plan,
    canonical_route_geometry,
    edge_set_hash,
    json_sha256,
    load_canonical_pool_state,
    make_bound_strict_artifact,
    rebuild_selected_route_options,
    semantic_verify_report,
    transform_saved_routes,
    validate_transform_results_for_promotion,
    verify_selected_route_options,
    GRID_COORDS,
)


def bound_artifact_to_json(
    bound: BoundStage6D9Artifact,
) -> dict[str, Any]:
    return asdict(bound)


def bound_artifact_from_json(
    value: Mapping[str, Any],
) -> BoundStage6D9Artifact:
    required = (
        "manifest",
        "summary",
        "assignment",
        "detailed",
        "verifier",
        "legal",
    )
    if any(not isinstance(value.get(key), Mapping) for key in required):
        raise PromotionError("BOUND_STRICT_ARTIFACT_SCHEMA_INVALID")
    return BoundStage6D9Artifact(
        **{key: dict(value[key]) for key in required}
    )


def materialize_strict_transform(
    bound: BoundStage6D9Artifact,
    transform_name: str,
) -> dict[str, Any]:
    """Transform, reconstruct, and strictly verify one saved route."""
    transformed_routes, node_map = transform_saved_routes(
        bound.detailed.get("selected_routes", []),
        transform_name,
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
            tuple(route["edge"]) for route in transformed_routes
        ],
    )
    materialized = [
        {
            "edge": list(item["edge"]),
            "polyline": [
                list(point)
                for point in item["route_option"].resource_polyline
            ],
            "start_port": _port_id(
                item["route_option"].start_port
            ),
            "end_port": _port_id(
                item["route_option"].end_port
            ),
            "route_family": str(
                item["route_option"].route_family
            ),
            "skeleton_id": getattr(
                item["route_option"],
                "body_skeleton_id",
                None,
            ),
            "connector_option_id": getattr(
                item["route_option"],
                "connector_option_id",
                None,
            ),
        }
        for item in selected
    ]
    geometry = canonical_route_geometry(materialized)
    semantic_report = semantic_verify_report(report)
    return {
        "stage": "6D.11",
        "source_stage": bound.manifest.get("stage"),
        "source_run_id": bound.manifest.get("run_id"),
        "candidate_id": int(
            bound.detailed.get("candidate_id", -1)
        ),
        "source_edge_set_hash": bound.detailed.get(
            "edge_set_hash"
        ),
        "source_assignment_sha256": bound.detailed.get(
            "assignment_sha256"
        ),
        "source_route_artifact_sha256": bound.detailed.get(
            "route_artifact_sha256"
        ),
        "transform": transform_name,
        "node_map": {
            str(node): mapped
            for node, mapped in sorted(node_map.items())
        },
        "edge_set_hash": edge_set_hash(
            route["edge"] for route in materialized
        ),
        "edge_list": [
            route["edge"]
            for route in sorted(
                materialized,
                key=lambda item: tuple(item["edge"]),
            )
        ],
        "selected_route_count": len(materialized),
        "selected_routes": materialized,
        "route_geometry_sha256": json_sha256(geometry),
        "route_geometry_payload": geometry,
        "verify_report": report,
        "verify_report_sha256": json_sha256(semantic_report),
        "strict_verify_is_legal": (
            semantic_report.get("is_legal") is True
            and semantic_report.get("selected_route_count") == 30
            and semantic_report.get("violation_count") == 0
            and not semantic_report.get("violations")
        ),
    }


def _port_id(value: Any) -> str:
    return str(getattr(value, "port_id", value))


def materialize_full_strict_orbit(
    bound: BoundStage6D9Artifact,
) -> list[dict[str, Any]]:
    return [
        materialize_strict_transform(bound, transform_name)
        for transform_name in D4_POINT_TRANSFORMS
    ]


def promote_strict_orbit(
    *,
    bound: BoundStage6D9Artifact,
    transform_results: Sequence[Mapping[str, Any]],
    canonical_pool_dir: str | Path,
    require_idempotent_replay: bool = True,
    before_apply: Callable[[Mapping[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Validate, apply, and optionally replay one strict D4 promotion."""
    validation = validate_transform_results_for_promotion(
        bound,
        transform_results,
        rerun_strict_verifier=True,
    )
    if not validation["valid"]:
        raise PromotionError(
            "STRICT_ORBIT_VALIDATION_FAILED:"
            + ";".join(validation["blocking_issues"])
        )
    before = load_canonical_pool_state(canonical_pool_dir)
    plan = build_promotion_plan(
        bound=bound,
        transform_results=transform_results,
        existing_state=before,
        historical_entries={},
        historical_source_reports=[],
        promotion_ready=True,
    )
    if before_apply is not None:
        before_apply(plan)
    first_receipt = apply_promotion_plan(
        pool_dir=canonical_pool_dir,
        plan=plan,
        bound=bound,
        transform_results=transform_results,
    )
    after_first = load_canonical_pool_state(canonical_pool_dir)
    second_receipt = None
    if require_idempotent_replay:
        replay_plan = build_promotion_plan(
            bound=bound,
            transform_results=transform_results,
            existing_state=after_first,
            historical_entries={},
            historical_source_reports=[],
            promotion_ready=True,
        )
        second_receipt = apply_promotion_plan(
            pool_dir=canonical_pool_dir,
            plan=replay_plan,
            bound=bound,
            transform_results=transform_results,
        )
        if (
            second_receipt.get("status") != "IDEMPOTENT_NOOP"
            or second_receipt.get("manifest_unchanged") is not True
        ):
            raise PromotionError(
                "STRICT_ORBIT_PROMOTION_NOT_IDEMPOTENT"
            )
    final_state = load_canonical_pool_state(canonical_pool_dir)
    return {
        "validation": validation,
        "promotion_plan": plan,
        "first_receipt": first_receipt,
        "idempotent_receipt": second_receipt,
        "canonical_manifest_sha256_before": before.get(
            "manifest_sha256"
        ),
        "canonical_manifest_sha256_after": final_state.get(
            "manifest_sha256"
        ),
        "canonical_edge_set_count_after": len(
            final_state.get("edge_sets", [])
        ),
        "canonical_route_variant_count_after": len(
            final_state.get("route_variants", [])
        ),
        "canonical_alias_count_after": len(
            final_state.get("aliases", [])
        ),
    }


def write_bound_artifact(
    path: str | Path,
    bound: BoundStage6D9Artifact,
) -> None:
    atomic_write_json(path, bound_artifact_to_json(bound))


__all__ = [
    "bound_artifact_from_json",
    "bound_artifact_to_json",
    "make_bound_strict_artifact",
    "materialize_full_strict_orbit",
    "materialize_strict_transform",
    "promote_strict_orbit",
    "write_bound_artifact",
]
