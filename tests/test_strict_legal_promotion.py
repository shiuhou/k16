from __future__ import annotations

import json
from pathlib import Path

from k16_router.legal_layer_promotion import (
    make_bound_strict_artifact,
)
from k16_router.strict_legal_promotion import (
    materialize_full_strict_orbit,
    promote_strict_orbit,
)

ROOT = Path(__file__).resolve().parents[1]
POOL = ROOT / "outputs/legal_layer_pool/canonical_strict_pool"


def _first_fixture():
    manifest = json.loads((POOL / "manifest.json").read_text())
    snapshot = POOL / manifest["active_snapshot"]
    variant = json.loads(
        (snapshot / "route_variants.jsonl")
        .read_text()
        .splitlines()[0]
    )
    route = json.loads(
        (POOL / variant["route_artifact_path"]).read_text()
    )
    report = json.loads(
        (POOL / variant["verify_report_path"]).read_text()
    )
    return route, report


def test_generic_strict_orbit_is_verified_and_idempotent(tmp_path):
    route, report = _first_fixture()
    bound = make_bound_strict_artifact(
        source_stage="6D.11",
        run_id="synthetic-stage6d11",
        candidate_id=77,
        selected_joint_options=[],
        selected_routes=route["selected_routes"],
        verify_report=report["verify_report"],
    )
    results = materialize_full_strict_orbit(bound)
    assert len(results) == 8
    assert all(row["strict_verify_is_legal"] for row in results)
    intents = []
    promotion = promote_strict_orbit(
        bound=bound,
        transform_results=results,
        canonical_pool_dir=tmp_path / "pool",
        require_idempotent_replay=True,
        before_apply=lambda plan: intents.append(
            {
                "promotion_id": plan["promotion_id"],
                "manifest_before": plan[
                    "canonical_manifest_sha256_before"
                ],
            }
        ),
    )
    assert len(intents) == 1
    assert intents[0]["promotion_id"]
    assert promotion["first_receipt"]["status"] == "APPLIED"
    assert promotion["idempotent_receipt"]["status"] == (
        "IDEMPOTENT_NOOP"
    )
    assert promotion["canonical_edge_set_count_after"] == 2
    assert promotion["canonical_route_variant_count_after"] == 8
    assert promotion["canonical_alias_count_after"] == 8
