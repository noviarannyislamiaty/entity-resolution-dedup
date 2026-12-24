import random

from erdedup.generator import NoiseConfig, format_phone, generate, typo
from erdedup.normalize import normalize_phone


def test_deterministic_with_seed():
    a, _ = generate(50, 3)
    b, _ = generate(50, 3)
    assert a.equals(b)


def test_different_seed_differs():
    a, _ = generate(50, 3)
    b, _ = generate(50, 4)
    assert not a.equals(b)


def test_truth_alignment_and_unique_ids():
    r, t = generate(120, 5)
    assert list(r["record_id"]) == list(t["record_id"])
    assert r["record_id"].is_unique
    assert t["entity_id"].nunique() == 120
    assert set(r["source"]) <= {"CRM", "ECOM", "POS"}


def test_duplicates_exist():
    _, t = generate(300, 5)
    assert (t["entity_id"].value_counts() > 1).sum() > 100


def test_typo_changes_by_one_edit():
    rng = random.Random(1)
    for _ in range(50):
        s = typo("margaret", rng)
        assert abs(len(s) - 8) <= 1


def test_format_phone_roundtrip():
    rng = random.Random(0)
    for _ in range(30):
        assert normalize_phone(format_phone("5559876543", rng)) == "5559876543"


def test_zero_noise_config_gives_clean_names():
    cfg = NoiseConfig(typo_first=0, typo_last=0, nickname=0, swap_names=0, upper_case=0, surname_change=0)
    r, t = generate(60, 9, cfg)
    merged = r.assign(e=t["entity_id"])
    # with no name noise every entity has exactly one spelling
    assert (merged.groupby("e")["first_name"].nunique() == 1).all()


def test_households_share_phone_across_entities():
    r, t = generate(400, 8, NoiseConfig(household_rate=0.5, phone_missing=0, phone_typo=0))
    from erdedup.normalize import normalize_phone as np_
    m = r.assign(e=t["entity_id"], p=r["phone"].map(np_))
    assert (m.groupby("p")["e"].nunique() > 1).sum() > 10


def test_record_ids_do_not_leak_grouping():
    r, t = generate(300, 5)
    nums = t.assign(n=t["record_id"].str[1:].astype(int))
    multi = nums.groupby("entity_id")["n"].agg(lambda s: s.max() - s.min())
    multi = multi[nums.groupby("entity_id").size() > 1]
    assert multi.median() > 50  # ids of the same customer are scattered, not consecutive
