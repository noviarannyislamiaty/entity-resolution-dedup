import numpy as np
import pandas as pd
import pytest

from erdedup.features import FEATURES, build_features, compare
from erdedup.matcher import (FellegiSunter, LogisticMatcher, best_f1_threshold, threshold_for_precision,
                             threshold_for_recall)
from erdedup.normalize import normalize_records


def _rec(**kw):
    base = {"first_name": "", "last_name": "", "email": "", "phone": "", "address": "", "city": "",
            "postcode": "", "dob": ""}
    return normalize_records(pd.DataFrame([{**base, **kw}])).iloc[0].to_dict()


def test_compare_identical_records():
    a = _rec(first_name="Ana", last_name="Silva", email="ana@x.example", phone="5551112222",
             address="1 Oak Rd", postcode="10234", dob="1990-01-01")
    f = compare(a, a)
    assert f["jw_first"] == f["jw_last"] == 1.0
    assert f["email_eq"] == f["phone_eq"] == f["dob_eq"] == 1.0
    assert f["email_missing"] == f["phone_missing"] == 0.0


def test_compare_missing_fields_flagged():
    a = _rec(first_name="Ana", last_name="Silva")
    f = compare(a, a)
    assert f["email_missing"] == f["phone_missing"] == f["addr_missing"] == f["dob_missing"] == 1.0
    assert f["email_eq"] == 0.0


def test_compare_swapped_and_nickname():
    a = _rec(first_name="Bill", last_name="Novak")
    b = _rec(first_name="Novak", last_name="William")
    assert compare(a, b)["jw_swapped"] > 0.4
    c = _rec(first_name="William", last_name="Novak")
    assert compare(a, c)["nickname_match"] == 1.0


def test_build_features_empty():
    df = normalize_records(pd.DataFrame([{"first_name": "a", "last_name": "b", "email": "", "phone": "",
                                          "address": "", "city": "", "postcode": "", "dob": ""}]))
    assert len(build_features(df, set())) == 0


def test_thresholds_on_toy_scores():
    y = np.array([1, 1, 1, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.4, 0.5, 0.2, 0.1])
    assert best_f1_threshold(y, p) in (0.8, 0.4)
    assert threshold_for_precision(y, p, 1.0) == 0.8
    assert threshold_for_recall(y, p, 1.0) == 0.4


def test_threshold_for_precision_unreachable():
    assert threshold_for_precision(np.array([0, 1]), np.array([0.9, 0.1]), 1.0) == 1.0


def test_logistic_requires_fit_and_two_classes():
    m = LogisticMatcher()
    with pytest.raises(RuntimeError):
        m.predict_proba(pd.DataFrame(columns=FEATURES))
    feat = pd.DataFrame(np.zeros((4, len(FEATURES))), columns=FEATURES)
    with pytest.raises(ValueError):
        m.fit(feat, [0, 0, 0, 0])


def test_lr_learns_sensible_signs(small_result):
    model, _, _, _ = small_result
    coef = model.matcher.coefficients()
    assert coef["email_eq"] > 0 and coef["phone_eq"] > 0 and coef["jw_last"] > 0


def test_thresholds_are_ordered(small_result):
    model, _, _, _ = small_result
    assert 0 <= model.t_low <= model.t_best <= model.t_high <= 1


def test_fellegi_sunter_parameters(small_result):
    _, res, _, _ = small_result
    fs = res["fs_model"]
    assert (fs.m > fs.u).all()  # agreement more likely among matches for every field
    p = fs.predict_proba(res["features"])
    assert ((p >= 0) & (p <= 1)).all()
    assert 0 < fs.lam < 0.5


def test_fellegi_sunter_separates_toy_data():
    rng = np.random.default_rng(0)
    rows = []
    for k in range(400):
        match = k < 80
        agree = lambda pm, pu: float(rng.random() < (pm if match else pu))  # noqa: E731
        rows.append({"jw_first": 0.95 if agree(0.95, 0.05) else 0.5, "jw_last": 0.95, "jw_swapped": 0.0,
                     "email_eq": agree(0.9, 0.01), "email_missing": 0.0, "phone_eq": agree(0.9, 0.05),
                     "phone_missing": 0.0, "addr_token_set": 0.9 if agree(0.9, 0.1) else 0.3,
                     "addr_missing": 0.0, "postcode_eq": agree(0.9, 0.2), "dob_eq": agree(0.9, 0.01),
                     "dob_missing": 0.0, "is_match": match})
    feat = pd.DataFrame(rows)
    p = FellegiSunter().fit(feat).predict_proba(feat)
    assert p[feat["is_match"]].mean() > 0.8 and p[~feat["is_match"]].mean() < 0.2
