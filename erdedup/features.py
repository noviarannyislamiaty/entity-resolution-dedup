"""Pairwise comparison features."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .similarity import jaro_winkler, token_set_ratio

FEATURES = [
    "jw_first", "jw_last", "jw_swapped", "name_token_set", "nickname_match",
    "email_eq", "email_missing", "email_user_jw", "phone_eq", "phone_missing",
    "addr_token_set", "addr_missing", "postcode_eq", "dob_eq", "dob_missing",
]


def _eq(a: str, b: str) -> tuple[float, float]:
    """(equal, missing) indicator pair."""
    if not a or not b:
        return 0.0, 1.0
    return float(a == b), 0.0


def compare(a: dict, b: dict) -> dict[str, float]:
    jw_first = jaro_winkler(a["n_first"], b["n_first"])
    jw_last = jaro_winkler(a["n_last"], b["n_last"])
    straight = (jw_first + jw_last) / 2
    swapped = (jaro_winkler(a["n_first"], b["n_last"]) + jaro_winkler(a["n_last"], b["n_first"])) / 2
    email_eq, email_missing = _eq(a["n_email"], b["n_email"])
    email_user_jw = 0.0 if email_missing else jaro_winkler(a["n_email"].split("@")[0], b["n_email"].split("@")[0])
    phone_eq, phone_missing = _eq(a["n_phone"], b["n_phone"])
    addr_missing = float(not a["n_address"] or not b["n_address"])
    addr_ts = 0.0 if addr_missing else token_set_ratio(a["n_address"], b["n_address"])
    pc_eq, _ = _eq(a["n_postcode"], b["n_postcode"])
    dob_eq, dob_missing = _eq(a["n_dob"], b["n_dob"])
    return {
        "jw_first": jw_first, "jw_last": jw_last,
        "jw_swapped": max(swapped - straight, 0.0),
        "name_token_set": token_set_ratio(f"{a['n_first']} {a['n_last']}", f"{b['n_first']} {b['n_last']}"),
        "nickname_match": float(a["n_first"] == b["n_first"] and a["n_first_raw"] != b["n_first_raw"]),
        "email_eq": email_eq, "email_missing": email_missing, "email_user_jw": email_user_jw,
        "phone_eq": phone_eq, "phone_missing": phone_missing,
        "addr_token_set": addr_ts, "addr_missing": addr_missing,
        "postcode_eq": pc_eq, "dob_eq": dob_eq, "dob_missing": dob_missing,
    }


def build_features(df: pd.DataFrame, pairs) -> pd.DataFrame:
    """Feature table with columns i, j + FEATURES, one row per candidate pair (sorted)."""
    cols = ["n_first", "n_first_raw", "n_last", "n_email", "n_phone", "n_address", "n_postcode", "n_dob"]
    recs = df[cols].to_dict("records")
    rows = []
    for i, j in sorted(pairs):
        f = compare(recs[i], recs[j])
        f["i"], f["j"] = i, j
        rows.append(f)
    out = pd.DataFrame(rows, columns=["i", "j", *FEATURES])
    if out.empty:
        return out.astype({"i": int, "j": int})
    return out


def feature_matrix(feat: pd.DataFrame) -> np.ndarray:
    return feat[FEATURES].to_numpy(dtype=float)
