"""Deterministic exact-cover and set-packing helpers for Stage 6D.11."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from typing import Any, Iterable, Mapping, Sequence

from .legal_layer_promotion import d4_node_map

Edge = tuple[int, int]


def build_k16_edge_universe() -> tuple[Edge, ...]:
    """Return the canonical undirected K16 edge universe."""
    return tuple((left, right) for left in range(16) for right in range(left + 1, 16))


K16_EDGE_UNIVERSE = build_k16_edge_universe()
_EDGE_INDEX = {edge: index for index, edge in enumerate(K16_EDGE_UNIVERSE)}
_FULL_MASK = (1 << len(K16_EDGE_UNIVERSE)) - 1


def normalize_edge(edge: Sequence[int]) -> Edge:
    if len(edge) != 2:
        raise ValueError(f"INVALID_EDGE:{edge!r}")
    left, right = int(edge[0]), int(edge[1])
    if not (0 <= left < 16 and 0 <= right < 16):
        raise ValueError(f"NON_K16_EDGE:{edge!r}")
    if left == right:
        raise ValueError(f"SELF_LOOP_EDGE:{edge!r}")
    return (left, right) if left < right else (right, left)


def normalize_edge_set(
    edges: Iterable[Sequence[int]],
    *,
    require_layer_size: bool = True,
) -> tuple[Edge, ...]:
    normalized = tuple(sorted({normalize_edge(edge) for edge in edges}))
    if require_layer_size and len(normalized) != 30:
        raise ValueError(f"LAYER_EDGE_COUNT_NOT_30:{len(normalized)}")
    return normalized


def canonical_edge_set_hash(edges: Iterable[Sequence[int]]) -> str:
    return "|".join(f"({left},{right})" for left, right in normalize_edge_set(edges))


def edge_set_mask(edges: Iterable[Sequence[int]]) -> int:
    mask = 0
    for edge in normalize_edge_set(edges):
        mask |= 1 << _EDGE_INDEX[edge]
    return mask


def canonical_d4_orbit_key(edges: Iterable[Sequence[int]]) -> str:
    normalized = normalize_edge_set(edges)
    transformed_hashes = []
    for transform_name in (
        "identity",
        "rotate_90",
        "rotate_180",
        "rotate_270",
        "reflect_x",
        "reflect_y",
        "reflect_diag",
        "reflect_anti_diag",
    ):
        node_map = d4_node_map(transform_name)
        transformed_hashes.append(
            canonical_edge_set_hash(
                (node_map[left], node_map[right]) for left, right in normalized
            )
        )
    return min(transformed_hashes)


def stable_json_hash(value: Any) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_unique_edge_set_records(
    records: Iterable[Mapping[str, Any]],
    *,
    strict_hashes: Iterable[str] = (),
) -> list[dict[str, Any]]:
    strict = set(strict_hashes)
    by_hash: dict[str, dict[str, Any]] = {}
    for source in records:
        edges = normalize_edge_set(source.get("edge_list", []))
        edge_hash = canonical_edge_set_hash(edges)
        supplied_hash = source.get("edge_set_hash")
        if supplied_hash not in (None, "", edge_hash):
            raise ValueError("EDGE_SET_HASH_MISMATCH")
        entry = by_hash.setdefault(
            edge_hash,
            {
                "edge_set_hash": edge_hash,
                "edge_list": [list(edge) for edge in edges],
                "edge_count": 30,
                "d4_orbit_key": canonical_d4_orbit_key(edges),
                "source_aliases": [],
                "strict": edge_hash in strict,
            },
        )
        entry["strict"] = bool(entry["strict"] or edge_hash in strict)
        alias = {
            key: source.get(key)
            for key in (
                "candidate_id",
                "edge_set_id",
                "source",
                "source_file",
            )
            if source.get(key) is not None
        }
        if alias and alias not in entry["source_aliases"]:
            entry["source_aliases"].append(alias)
    return sorted(by_hash.values(), key=lambda item: item["edge_set_hash"])


def enumerate_ranked_abstract_plans(
    edge_set_records: Sequence[Mapping[str, Any]],
    *,
    strict_hashes: Iterable[str],
    legalizability_evidence: Mapping[str, float] | None = None,
    failed_attempt_counts: Mapping[str, int] | None = None,
    orientation_counts: Mapping[str, int] | None = None,
    max_plans: int = 1000,
) -> dict[str, Any]:
    """Enumerate exact four-set covers and rank them lexicographically."""
    records = build_unique_edge_set_records(
        edge_set_records,
        strict_hashes=strict_hashes,
    )
    strict = set(strict_hashes)
    evidence = dict(legalizability_evidence or {})
    failures = dict(failed_attempt_counts or {})
    orientations = dict(orientation_counts or {})
    masks = [edge_set_mask(record["edge_list"]) for record in records]
    disjoint_pairs_by_union: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for left in range(len(records)):
        for right in range(left + 1, len(records)):
            if masks[left] & masks[right]:
                continue
            disjoint_pairs_by_union[masks[left] | masks[right]].append((left, right))

    plan_indices: set[tuple[int, int, int, int]] = set()
    for union_mask, pairs in sorted(disjoint_pairs_by_union.items()):
        complement = _FULL_MASK ^ union_mask
        partner_pairs = disjoint_pairs_by_union.get(complement, [])
        for left_pair in pairs:
            for right_pair in partner_pairs:
                indices = tuple(sorted((*left_pair, *right_pair)))
                if len(set(indices)) != 4:
                    continue
                combined = 0
                for index in indices:
                    combined |= masks[index]
                if combined == _FULL_MASK:
                    plan_indices.add(indices)

    plans = []
    for indices in plan_indices:
        members = [records[index] for index in indices]
        hashes = [str(item["edge_set_hash"]) for item in members]
        unresolved = [value for value in hashes if value not in strict]
        unresolved_orbits = {
            str(item["d4_orbit_key"])
            for item in members
            if item["edge_set_hash"] not in strict
        }
        plan_hash = stable_json_hash(sorted(hashes))
        rank = (
            len(unresolved),
            len(unresolved_orbits),
            -sum(value in strict for value in hashes),
            -sum(float(evidence.get(value, 0.0)) for value in unresolved),
            sum(int(failures.get(value, 0)) for value in unresolved),
            -sum(int(orientations.get(value, 1)) for value in unresolved),
            plan_hash,
        )
        plans.append(
            {
                "plan_hash": plan_hash,
                "edge_set_hashes": sorted(hashes),
                "strict_edge_set_hashes": sorted(
                    value for value in hashes if value in strict
                ),
                "unresolved_edge_set_hashes": sorted(unresolved),
                "unresolved_count": len(unresolved),
                "unresolved_d4_orbit_count": len(unresolved_orbits),
                "strict_count": 4 - len(unresolved),
                "rank_components": {
                    "unresolved_count": len(unresolved),
                    "unresolved_d4_orbit_count": len(unresolved_orbits),
                    "strict_count": 4 - len(unresolved),
                    "legalizability_evidence_sum": sum(
                        float(evidence.get(value, 0.0))
                        for value in unresolved
                    ),
                    "failed_attempt_count": sum(
                        int(failures.get(value, 0))
                        for value in unresolved
                    ),
                    "orientation_count": sum(
                        int(orientations.get(value, 1))
                        for value in unresolved
                    ),
                },
                "_rank": rank,
            }
        )
    plans.sort(key=lambda item: item["_rank"])
    total_count = len(plans)
    stored = plans[: max(0, int(max_plans))]
    for index, plan in enumerate(stored):
        plan["rank"] = index
        plan.pop("_rank", None)
    return {
        "solver_status": "OPTIMAL" if total_count else "INFEASIBLE",
        "plan_count_total": total_count,
        "plan_count_stored": len(stored),
        "enumeration_complete": total_count <= max(0, int(max_plans)),
        "enumeration_limited": total_count > max(0, int(max_plans)),
        "plans": stored,
        "compatible_pair_count": sum(
            len(value) for value in disjoint_pairs_by_union.values()
        ),
    }


def compute_strict_set_packing_state(
    strict_records: Sequence[Mapping[str, Any]],
    *,
    max_packings: int = 100,
) -> dict[str, Any]:
    records = build_unique_edge_set_records(
        strict_records,
        strict_hashes=[
            canonical_edge_set_hash(record.get("edge_list", []))
            for record in strict_records
        ],
    )
    masks = [edge_set_mask(record["edge_list"]) for record in records]
    best_size = 0
    best: list[tuple[int, ...]] = []

    def visit(start: int, selected: tuple[int, ...], used: int) -> None:
        nonlocal best_size, best
        if len(selected) > best_size:
            best_size = len(selected)
            best = [selected]
        elif len(selected) == best_size and selected not in best:
            best.append(selected)
        if len(selected) >= 4:
            return
        for index in range(start, len(records)):
            if masks[index] & used:
                continue
            visit(index + 1, (*selected, index), used | masks[index])

    visit(0, (), 0)
    unique_best = sorted(set(best))[: max(1, int(max_packings))]
    partner_counts = {}
    for index, record in enumerate(records):
        partner_counts[record["edge_set_hash"]] = sum(
            index != other and not (masks[index] & masks[other])
            for other in range(len(records))
        )
    return {
        "strict_unique_edge_set_count": len(records),
        "maximum_disjoint_strict_layer_count": best_size,
        "best_packings": [
            [records[index]["edge_set_hash"] for index in packing]
            for packing in unique_best
        ],
        "best_packing_enumeration_limited": len(set(best)) > len(unique_best),
        "disjoint_partner_count_by_edge_set": partner_counts,
    }


def compute_partial_frontier(
    edge_set_records: Sequence[Mapping[str, Any]],
    *,
    strict_hashes: Iterable[str],
    max_packings: int = 100,
) -> dict[str, Any]:
    records = build_unique_edge_set_records(
        edge_set_records,
        strict_hashes=strict_hashes,
    )
    strict = set(strict_hashes)
    masks = [edge_set_mask(record["edge_list"]) for record in records]
    best_key = (-1, -1)
    best: list[tuple[int, ...]] = []

    def visit(start: int, selected: tuple[int, ...], used: int) -> None:
        nonlocal best_key, best
        strict_count = sum(
            records[index]["edge_set_hash"] in strict for index in selected
        )
        key = (len(selected), strict_count)
        if key > best_key:
            best_key = key
            best = [selected]
        elif key == best_key and selected not in best:
            best.append(selected)
        if len(selected) >= 4:
            return
        for index in range(start, len(records)):
            if masks[index] & used:
                continue
            visit(index + 1, (*selected, index), used | masks[index])

    visit(0, (), 0)
    selected = sorted(set(best))[: max(1, int(max_packings))]
    return {
        "maximum_pairwise_disjoint_set_count": best_key[0],
        "maximum_strict_count_at_best_size": best_key[1],
        "best_partial_packings": [
            {
                "edge_set_hashes": [
                    records[index]["edge_set_hash"] for index in packing
                ],
                "strict_count": sum(
                    records[index]["edge_set_hash"] in strict
                    for index in packing
                ),
            }
            for packing in selected
        ],
        "enumeration_limited": len(set(best)) > len(selected),
    }


def compute_candidate_plan_features(
    edge_set_records: Sequence[Mapping[str, Any]],
    plans: Sequence[Mapping[str, Any]],
    *,
    strict_hashes: Iterable[str],
) -> dict[str, dict[str, Any]]:
    strict = set(strict_hashes)
    features: dict[str, dict[str, Any]] = {}
    by_hash = {
        canonical_edge_set_hash(record.get("edge_list", [])): record
        for record in edge_set_records
    }
    for edge_hash, record in by_hash.items():
        if edge_hash in strict:
            continue
        containing = [
            plan
            for plan in plans
            if edge_hash in plan.get("edge_set_hashes", [])
        ]
        strict_counts = [
            int(plan.get("strict_count", 0)) for plan in containing
        ]
        unresolved_counts = [
            int(plan.get("unresolved_count", 4)) for plan in containing
        ]
        partner_hashes = sorted(
            {
                member
                for plan in containing
                for member in plan.get("edge_set_hashes", [])
                if member != edge_hash
            }
        )
        features[edge_hash] = {
            "edge_set_hash": edge_hash,
            "d4_orbit_key": record.get("d4_orbit_key")
            or canonical_d4_orbit_key(record.get("edge_list", [])),
            "minimum_unresolved_count_over_plans_containing_candidate": (
                min(unresolved_counts) if unresolved_counts else None
            ),
            "maximum_already_strict_count_over_plans_containing_candidate": (
                max(strict_counts) if strict_counts else 0
            ),
            "plan_participation_count": len(containing),
            "best_plan_rank": (
                min(int(plan.get("rank", 0)) for plan in containing)
                if containing
                else None
            ),
            "partner_edge_set_hashes": partner_hashes,
            "partner_strict_count": sum(value in strict for value in partner_hashes),
            "distinct_plan_orbit_count": len(
                {
                    plan.get("plan_hash")
                    for plan in containing
                }
            ),
        }
    return features


def edge_coverage_audit(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    normalized = build_unique_edge_set_records(records)
    multiplicity: Counter[Edge] = Counter()
    for record in normalized:
        multiplicity.update(
            normalize_edge_set(record.get("edge_list", []))
        )
    covered = set(multiplicity)
    universe = set(K16_EDGE_UNIVERSE)
    return {
        "unique_covered_edge_count": len(covered),
        "coverage_ratio": len(covered) / len(universe),
        "covered_edges": [list(edge) for edge in sorted(covered)],
        "uncovered_edges": [
            list(edge) for edge in sorted(universe - covered)
        ],
        "edge_multiplicity_histogram": {
            str(value): count
            for value, count in sorted(
                Counter(multiplicity.values()).items()
            )
        },
        "edge_multiplicity": {
            f"({edge[0]},{edge[1]})": count
            for edge, count in sorted(multiplicity.items())
        },
    }


def candidate_priority_tuple(
    *,
    plan_features: Mapping[str, Any],
    projected_set_packing_improvement: int,
    marginal_uncovered_edge_count: int,
    rarity_weighted_uncovered_contribution: float,
    disjoint_strict_partner_count: int,
    prior_max_assignable: int,
    retry_count: int,
    d4_orbit_novel: bool,
    edge_set_hash: str,
) -> tuple[Any, ...]:
    strict_partners = int(
        plan_features.get(
            "maximum_already_strict_count_over_plans_containing_candidate",
            0,
        )
        or 0
    )
    unresolved = plan_features.get(
        "minimum_unresolved_count_over_plans_containing_candidate"
    )
    return (
        -strict_partners,
        int(unresolved) if unresolved is not None else 99,
        -int(projected_set_packing_improvement),
        -int(marginal_uncovered_edge_count),
        -float(rarity_weighted_uncovered_contribution),
        -int(disjoint_strict_partner_count),
        -int(prior_max_assignable),
        int(retry_count),
        0 if d4_orbit_novel else 1,
        str(edge_set_hash),
    )

