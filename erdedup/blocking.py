"""Candidate generation: standard (key) blocking + sorted-neighbourhood."""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations

import pandas as pd

from .similarity import soundex

Pair = tuple[int, int]


def _ordered(i: int, j: int) -> Pair:
    return (i, j) if i < j else (j, i)


def block_keys(row: pd.Series) -> dict[str, str]:
    """Blocking keys for one normalized record ('' means no key)."""
    sf, sl = soundex(row["n_first"]), soundex(row["n_last"])
    keys = {
        "phone": row["n_phone"],
        "email": row["n_email"],
        "last_sdx_postcode": f"{sl}|{row['n_postcode']}" if sl and row["n_postcode"] else "",
        # order-free pair of phonetic codes catches swapped first/last names
        "name_sdx_pair": "|".join(sorted([sf, sl])) if sf and sl else "",
        "dob_first_initial": f"{row['n_dob']}|{row['n_first'][:1]}" if row["n_dob"] and row["n_first"] else "",
    }
    return keys


def standard_blocking(df: pd.DataFrame, max_block: int = 60) -> dict[str, set[Pair]]:
    """Pairs that share any blocking key. Oversized blocks are skipped (logged as stop-blocks)."""
    buckets: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for idx, row in df.iterrows():
        for name, key in block_keys(row).items():
            if key:
                buckets[name][key].append(idx)
    out: dict[str, set[Pair]] = {}
    for name, groups in buckets.items():
        pairs: set[Pair] = set()
        for members in groups.values():
            if 1 < len(members) <= max_block:
                pairs.update(_ordered(a, b) for a, b in combinations(members, 2))
        out[name] = pairs
    return out


def sorted_neighbourhood(df: pd.DataFrame, key_cols: list[str], window: int = 5) -> set[Pair]:
    """Sort records by concatenated key and pair each record with the next window-1 records."""
    if window < 2:
        raise ValueError("window must be >= 2")
    key = df[key_cols].astype(str).agg("".join, axis=1)
    order = list(key.sort_values(kind="mergesort").index)
    pairs: set[Pair] = set()
    for pos, i in enumerate(order):
        for j in order[pos + 1: pos + window]:
            pairs.add(_ordered(i, j))
    return pairs


def generate_candidates(df: pd.DataFrame, window: int = 5, max_block: int = 60
                        ) -> tuple[set[Pair], dict[str, set[Pair]]]:
    """Union of all blocking passes. Returns (pairs, pairs_by_pass)."""
    passes = standard_blocking(df, max_block=max_block)
    passes["sn_last_first"] = sorted_neighbourhood(df, ["n_last", "n_first"], window)
    passes["sn_first_last"] = sorted_neighbourhood(df, ["n_first", "n_last"], window)
    union: set[Pair] = set()
    for p in passes.values():
        union |= p
    return union, passes


def true_match_pairs(entity_ids: list[str]) -> set[Pair]:
    """All index pairs (i<j) whose records share a ground-truth entity id."""
    groups: dict[str, list[int]] = defaultdict(list)
    for i, e in enumerate(entity_ids):
        groups[e].append(i)
    return {(a, b) for g in groups.values() for a, b in combinations(sorted(g), 2)}


def blocking_stats(candidates: set[Pair], true_pairs: set[Pair], n_records: int) -> dict:
    total = n_records * (n_records - 1) // 2
    found = len(candidates & true_pairs)
    return {
        "n_records": n_records,
        "total_pairs": total,
        "candidate_pairs": len(candidates),
        "true_match_pairs": len(true_pairs),
        "reduction_ratio": 1 - len(candidates) / total if total else 0.0,
        "pair_completeness": found / len(true_pairs) if true_pairs else 1.0,
        "pair_quality": found / len(candidates) if candidates else 0.0,
    }
