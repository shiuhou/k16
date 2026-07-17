from __future__ import annotations

from k16_router.exact_cover_frontier import (
    K16_EDGE_UNIVERSE,
    build_k16_edge_universe,
    candidate_priority_tuple,
    canonical_d4_orbit_key,
    canonical_edge_set_hash,
    compute_candidate_plan_features,
    compute_partial_frontier,
    compute_strict_set_packing_state,
    enumerate_ranked_abstract_plans,
    normalize_edge_set,
)
from k16_router.legal_layer_promotion import d4_node_map


def _record(edges, label):
    return {
        "candidate_id": label,
        "edge_list": [list(edge) for edge in edges],
        "edge_set_hash": canonical_edge_set_hash(edges),
    }


def _chunk_cover():
    return [
        K16_EDGE_UNIVERSE[index : index + 30]
        for index in range(0, 120, 30)
    ]


def _striped_cover():
    return [
        tuple(K16_EDGE_UNIVERSE[offset::4])
        for offset in range(4)
    ]


def test_k16_universe_and_hash_are_canonical():
    assert len(build_k16_edge_universe()) == 120
    assert len(set(build_k16_edge_universe())) == 120
    edges = list(_chunk_cover()[0])
    reversed_edges = [
        (right, left) for left, right in reversed(edges)
    ]
    assert normalize_edge_set(edges) == normalize_edge_set(
        reversed_edges
    )
    assert canonical_edge_set_hash(edges) == (
        canonical_edge_set_hash(reversed_edges)
    )


def test_abstract_frontier_finds_and_ranks_exact_cover():
    chunks = _chunk_cover()
    records = [
        _record(edges, index)
        for index, edges in enumerate(chunks)
    ]
    strict = {
        records[0]["edge_set_hash"],
        records[1]["edge_set_hash"],
        records[2]["edge_set_hash"],
    }
    result = enumerate_ranked_abstract_plans(
        records,
        strict_hashes=strict,
        max_plans=100,
    )
    assert result["solver_status"] == "OPTIMAL"
    assert result["plan_count_total"] == 1
    assert result["plans"][0]["strict_count"] == 3
    assert result["plans"][0]["unresolved_count"] == 1
    features = compute_candidate_plan_features(
        records,
        result["plans"],
        strict_hashes=strict,
    )
    unresolved = records[3]["edge_set_hash"]
    assert features[unresolved][
        "maximum_already_strict_count_over_plans_containing_candidate"
    ] == 3


def test_overlapping_or_incomplete_sets_have_no_exact_cover():
    chunks = _chunk_cover()
    records = [
        _record(chunks[0], 0),
        _record(chunks[0], 1),
        _record(chunks[1], 2),
        _record(chunks[2], 3),
    ]
    result = enumerate_ranked_abstract_plans(
        records,
        strict_hashes=set(),
    )
    assert result["solver_status"] == "INFEASIBLE"
    assert result["plans"] == []
    partial = compute_partial_frontier(
        records,
        strict_hashes=set(),
    )
    assert partial["maximum_pairwise_disjoint_set_count"] == 3


def test_limited_plan_enumeration_is_labeled_non_exhaustive():
    records = [
        *[
            _record(edges, f"chunk-{index}")
            for index, edges in enumerate(_chunk_cover())
        ],
        *[
            _record(edges, f"stripe-{index}")
            for index, edges in enumerate(_striped_cover())
        ],
    ]
    result = enumerate_ranked_abstract_plans(
        records,
        strict_hashes=set(),
        max_plans=1,
    )
    assert result["plan_count_total"] >= 2
    assert result["plan_count_stored"] == 1
    assert result["enumeration_limited"] is True
    assert result["enumeration_complete"] is False


def test_d4_orbit_key_is_stable_under_transform():
    source = _chunk_cover()[0]
    source_key = canonical_d4_orbit_key(source)
    node_map = d4_node_map("rotate_90")
    transformed = [
        (node_map[left], node_map[right])
        for left, right in source
    ]
    assert canonical_d4_orbit_key(transformed) == source_key


def test_set_packing_deduplicates_route_variants():
    chunks = _chunk_cover()
    records = [
        _record(chunks[0], "a"),
        _record(chunks[0], "a-duplicate"),
        _record(chunks[1], "b"),
        _record(chunks[2], "c"),
        _record(chunks[3], "d"),
    ]
    packing = compute_strict_set_packing_state(records)
    assert packing["strict_unique_edge_set_count"] == 4
    assert packing["maximum_disjoint_strict_layer_count"] == 4


def test_priority_prefers_three_strict_partner_plan():
    better = candidate_priority_tuple(
        plan_features={
            "maximum_already_strict_count_over_plans_containing_candidate": 3,
            "minimum_unresolved_count_over_plans_containing_candidate": 1,
        },
        projected_set_packing_improvement=0,
        marginal_uncovered_edge_count=1,
        rarity_weighted_uncovered_contribution=1.0,
        disjoint_strict_partner_count=0,
        prior_max_assignable=20,
        retry_count=0,
        d4_orbit_novel=False,
        edge_set_hash="z",
    )
    worse = candidate_priority_tuple(
        plan_features={
            "maximum_already_strict_count_over_plans_containing_candidate": 0,
            "minimum_unresolved_count_over_plans_containing_candidate": 4,
        },
        projected_set_packing_improvement=1,
        marginal_uncovered_edge_count=30,
        rarity_weighted_uncovered_contribution=30.0,
        disjoint_strict_partner_count=3,
        prior_max_assignable=29,
        retry_count=0,
        d4_orbit_novel=True,
        edge_set_hash="a",
    )
    assert better < worse

