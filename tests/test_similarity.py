import pytest

from erdedup.similarity import (jaro, jaro_winkler, levenshtein, levenshtein_ratio, soundex,
                                token_set_ratio)


def test_jaro_known_value():
    assert jaro("martha", "marhta") == pytest.approx(0.9444, abs=1e-4)


def test_jaro_winkler_known_values():
    assert jaro_winkler("martha", "marhta") == pytest.approx(0.9611, abs=1e-4)
    assert jaro_winkler("dwayne", "duane") == pytest.approx(0.84, abs=1e-2)


def test_jaro_identical_and_empty():
    assert jaro("abc", "abc") == 1.0
    assert jaro("", "") == 0.0
    assert jaro("abc", "") == 0.0


def test_jaro_no_common_chars():
    assert jaro("abc", "xyz") == 0.0


def test_jaro_winkler_symmetric_and_bounded():
    for a, b in [("smith", "smyth"), ("kim", "kimberly"), ("x", "yy")]:
        assert jaro_winkler(a, b) == pytest.approx(jaro_winkler(b, a))
        assert 0.0 <= jaro_winkler(a, b) <= 1.0


def test_levenshtein():
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("", "abc") == 3
    assert levenshtein_ratio("", "") == 1.0


def test_token_set_order_free():
    assert token_set_ratio("12 maple street", "maple street 12") == 1.0
    assert token_set_ratio("12 maple street apartment 4", "12 maple street") == 1.0


def test_token_set_empty():
    assert token_set_ratio("", "abc") == 0.0


@pytest.mark.parametrize("name,code", [("Robert", "R163"), ("Rupert", "R163"), ("Ashcraft", "A261"),
                                       ("Tymczak", "T522"), ("Pfister", "P236"), ("Lee", "L000")])
def test_soundex_reference_codes(name, code):
    assert soundex(name) == code


def test_soundex_empty():
    assert soundex("") == ""
    assert soundex("123") == ""
