"""Field normalization: names, nicknames, phones, emails, addresses, dates."""
from __future__ import annotations

import re
import unicodedata

import pandas as pd

from .generator import NICKNAMES

NICK_TO_CANON = {nick: canon for canon, nicks in NICKNAMES.items() for nick in nicks}

ADDRESS_ABBREV = {
    "st": "street", "ave": "avenue", "av": "avenue", "rd": "road", "blvd": "boulevard",
    "ln": "lane", "dr": "drive", "ct": "court", "pl": "place", "apt": "apartment",
    "#": "apartment", "n": "north", "s": "south", "e": "east", "w": "west",
}


def _blank(x) -> bool:
    return x is None or (isinstance(x, float) and x != x) or str(x).strip() == ""


def clean_text(s) -> str:
    """Lowercase, strip accents, keep letters/digits/spaces, squeeze whitespace."""
    if _blank(s):
        return ""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-z0-9# ]+", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def canonical_first_name(s) -> str:
    """Normalize a first name and map common nicknames to the formal name."""
    s = clean_text(s).replace(" ", "")
    return NICK_TO_CANON.get(s, s)


def normalize_phone(s) -> str:
    """Keep the last 10 digits (drops +1 / 1- country prefixes). '' if too short."""
    if _blank(s):
        return ""
    digits = re.sub(r"\D", "", str(s))
    if len(digits) == 11 and digits.startswith("1"):
        digits = digits[1:]
    return digits if len(digits) == 10 else ""


def normalize_email(s) -> str:
    if _blank(s):
        return ""
    s = str(s).strip().lower()
    return s if re.fullmatch(r"[^@\s]+@[^@\s]+\.[a-z]+", s) else ""


def normalize_address(s) -> str:
    """Lowercase and expand abbreviations ('12 Maple St. Apt 4' -> '12 maple street apartment 4')."""
    s = clean_text(str(s).replace("#", " # ") if not _blank(s) else "")
    return " ".join(ADDRESS_ABBREV.get(tok, tok) for tok in s.split())


def normalize_postcode(s) -> str:
    if _blank(s):
        return ""
    d = re.sub(r"\D", "", str(s).split(".")[0])
    return d.zfill(5) if d else ""


def normalize_dob(s) -> str:
    if _blank(s):
        return ""
    try:
        return pd.Timestamp(str(s)).date().isoformat()
    except (ValueError, TypeError):
        return ""


def normalize_records(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with n_* normalized columns added."""
    out = df.copy()
    out["n_first"] = out["first_name"].map(canonical_first_name)
    out["n_first_raw"] = out["first_name"].map(lambda x: clean_text(x).replace(" ", ""))
    out["n_last"] = out["last_name"].map(lambda x: clean_text(x).replace(" ", ""))
    out["n_email"] = out["email"].map(normalize_email)
    out["n_phone"] = out["phone"].map(normalize_phone)
    out["n_address"] = out["address"].map(normalize_address)
    out["n_city"] = out["city"].map(clean_text)
    out["n_postcode"] = out["postcode"].map(normalize_postcode)
    out["n_dob"] = out["dob"].map(normalize_dob)
    return out
