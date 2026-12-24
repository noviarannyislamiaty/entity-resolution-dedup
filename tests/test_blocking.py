import pandas as pd
import pytest

from erdedup.blocking import (blocking_stats, generate_candidates, sorted_neighbourhood,
                              standard_blocking, true_match_pairs)
from erdedup.normalize import normalize_records


def _df(rows):
    base = {"first_name": "", "last_name": "", "email": "", "phone": "", "address": "", "city": "",
            "postcode": "", "dob": ""}
    return normalize_records(pd.DataFrame([{**base, **r} for r in rows]))


def test_phone_block_pairs_reformatted_phones():
    df = _df([{"first_name": "A", "last_name": "B", "phone": "(555) 000-1111"},
              {"first_name": "X", "last_name": "Y", "phone": "555.000.1111"},
              {"first_name": "Q", "last_name": "R", "phone": "555-999-0000"}])
    assert standard_blocking(df)["phone"] == {(0, 1)}


def test_swapped_names_share_soundex_pair_key():
    df = _df([{"first_name": "Maria", "last_name": "Santoso"}, {"first_name": "Santoso", "last_name": "Maria"}])
    assert (0, 1) in standard_blocking(df)["name_sdx_pair"]


def test_oversized_blocks_skipped():
    df = _df([{"first_name": f"n{i}", "last_name": "z", "phone": "5551112222"} for i in range(10)])
    assert standard_blocking(df, max_block=5)["phone"] == set()
    assert len(standard_blocking(df, max_block=10)["phone"]) == 45


def test_sorted_neighbourhood_window():
    df = pd.DataFrame({"k": ["a", "b", "c", "d"]})
    assert sorted_neighbourhood(df, ["k"], 2) == {(0, 1), (1, 2), (2, 3)}
    assert len(sorted_neighbourhood(df, ["k"], 3)) == 5
    with pytest.raises(ValueError):
        sorted_neighbourhood(df, ["k"], 1)


def test_pairs_are_ordered():
    df = _df([{"first_name": "Bill", "last_name": "Lee"}, {"first_name": "William", "last_name": "Lee"},
              {"first_name": "Will", "last_name": "Lee"}])
    pairs, _ = generate_candidates(df, window=3)
    assert all(i < j for i, j in pairs)


def test_true_match_pairs():
    assert true_match_pairs(["a", "b", "a", "a"]) == {(0, 2), (0, 3), (2, 3)}
    assert true_match_pairs(["a", "b"]) == set()


def test_blocking_stats_math():
    s = blocking_stats({(0, 1), (2, 3)}, {(0, 1), (1, 2)}, 5)
    assert s["total_pairs"] == 10
    assert s["reduction_ratio"] == pytest.approx(0.8)
    assert s["pair_completeness"] == pytest.approx(0.5)
    assert s["pair_quality"] == pytest.approx(0.5)


def test_blocking_on_generated_data_keeps_most_matches(small_result):
    _, res, _, _ = small_result
    assert res["blocking"]["pair_completeness"] > 0.95
    assert res["blocking"]["reduction_ratio"] > 0.95
