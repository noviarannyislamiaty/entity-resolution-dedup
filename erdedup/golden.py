"""Golden-record survivorship rules."""
from __future__ import annotations

from collections import Counter

import pandas as pd

SOURCE_PRIORITY = {"CRM": 0, "ECOM": 1, "POS": 2}
EMAIL_PRIORITY = {"ECOM": 0, "CRM": 1, "POS": 2}

RULES = {
    "first_name": "most frequent nickname-canonical first name; tie -> source priority CRM>ECOM>POS, then newest",
    "last_name": "most frequent normalized surname; tie -> source priority, then newest",
    "email": "newest non-empty email from ECOM, else CRM, else POS",
    "phone": "most frequent normalized phone; tie -> newest",
    "address": "address/city/postcode taken together from the newest record that has an address",
    "dob": "most frequent non-empty date of birth; tie -> source priority",
}


def _vote(rows: pd.DataFrame, col: str, priority: dict[str, int]) -> str:
    vals = rows[rows[col] != ""]
    if vals.empty:
        return ""
    counts = Counter(vals[col])
    best = max(counts.values())
    tied = vals[vals[col].map(counts) == best].copy()
    tied["_prio"] = tied["source"].map(priority).fillna(9)
    tied = tied.sort_values(["_prio", "updated_at"], ascending=[True, False], kind="mergesort")
    return tied.iloc[0][col]


def build_golden_record(rows: pd.DataFrame) -> dict:
    """rows: normalized records of one cluster."""
    rows = rows.copy()
    rows["updated_at"] = rows["updated_at"].fillna("").astype(str)
    newest_first = rows.sort_values("updated_at", ascending=False, kind="mergesort")
    em = rows[rows["n_email"] != ""].copy()
    email = ""
    if not em.empty:
        em["_p"] = em["source"].map(EMAIL_PRIORITY).fillna(9)
        email = em.sort_values(["_p", "updated_at"], ascending=[True, False], kind="mergesort").iloc[0]["n_email"]
    phone_rows = rows[rows["n_phone"] != ""]
    phone = ""
    if not phone_rows.empty:
        c = Counter(phone_rows["n_phone"])
        best = max(c.values())
        phone = phone_rows[phone_rows["n_phone"].map(c) == best].sort_values(
            "updated_at", ascending=False, kind="mergesort").iloc[0]["n_phone"]
    addr_rows = newest_first[newest_first["n_address"] != ""]
    addr = addr_rows.iloc[0] if not addr_rows.empty else None
    conflicts = sum(rows.loc[rows[c] != "", c].nunique() > 1
                    for c in ["n_first", "n_last", "n_email", "n_phone", "n_address", "n_dob"])
    return {
        "first_name": _vote(rows, "n_first", SOURCE_PRIORITY).title(),
        "last_name": _vote(rows, "n_last", SOURCE_PRIORITY).title(),
        "email": email,
        "phone": phone,
        "address": addr["n_address"].title() if addr is not None else "",
        "city": addr["n_city"].title() if addr is not None else "",
        "postcode": addr["n_postcode"] if addr is not None else "",
        "dob": _vote(rows, "n_dob", SOURCE_PRIORITY),
        "n_records": len(rows),
        "sources": "|".join(sorted(set(rows["source"]))),
        "source_record_ids": "|".join(sorted(rows["record_id"])),
        "field_conflicts": int(conflicts),
    }


def build_golden_records(norm: pd.DataFrame, labels: list[int]) -> pd.DataFrame:
    df = norm.assign(_cluster=labels)
    out = []
    for lab, rows in df.groupby("_cluster", sort=True):
        rec = build_golden_record(rows)
        rec["golden_id"] = f"G{lab:06d}"
        out.append(rec)
    cols = ["golden_id", "first_name", "last_name", "email", "phone", "address", "city",
            "postcode", "dob", "n_records", "sources", "source_record_ids", "field_conflicts"]
    return pd.DataFrame(out, columns=cols)
