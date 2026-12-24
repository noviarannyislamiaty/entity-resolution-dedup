import pandas as pd
import pytest

from erdedup.normalize import (canonical_first_name, clean_text, normalize_address, normalize_dob,
                               normalize_email, normalize_phone, normalize_postcode, normalize_records)


@pytest.mark.parametrize("raw", ["(555) 123-4567", "555-123-4567", "555.123.4567", "5551234567",
                                 "+1 555 123 4567", "1-555-123-4567"])
def test_phone_formats_collapse(raw):
    assert normalize_phone(raw) == "5551234567"


def test_phone_invalid_or_missing():
    assert normalize_phone("12345") == ""
    assert normalize_phone(None) == ""
    assert normalize_phone(float("nan")) == ""


def test_nicknames_map_to_formal():
    assert canonical_first_name("Bill") == "william"
    assert canonical_first_name("  KATIE ") == "katherine"
    assert canonical_first_name("Siti") == "siti"


def test_address_abbreviations_expand():
    assert normalize_address("12 Maple St. Apt 4") == "12 maple street apartment 4"
    assert normalize_address("12 Maple Street # 4") == "12 maple street apartment 4"
    assert normalize_address("") == ""


def test_email():
    assert normalize_email(" Bob.Lee@Mailbox.Example ") == "bob.lee@mailbox.example"
    assert normalize_email("not-an-email") == ""


def test_clean_text_accents_and_punct():
    assert clean_text("  José-Luis  O'Neil ") == "jose luis o neil"


def test_postcode_and_dob():
    assert normalize_postcode("1234") == "01234"
    assert normalize_postcode("20417.0") == "20417"
    assert normalize_dob("1980-02-03") == "1980-02-03"
    assert normalize_dob("garbage") == ""
    assert normalize_dob("") == ""


def test_normalize_records_adds_columns():
    df = pd.DataFrame([{"first_name": "Bill", "last_name": "Smith", "email": "", "phone": "555.111.2222",
                        "address": "1 Oak Rd", "city": "Port Alder", "postcode": "10234", "dob": ""}])
    out = normalize_records(df)
    assert out.loc[0, "n_first"] == "william" and out.loc[0, "n_first_raw"] == "bill"
    assert out.loc[0, "n_address"] == "1 oak road"
    assert "first_name" in out.columns  # original kept
