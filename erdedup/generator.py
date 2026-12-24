"""Seeded synthetic customer data generator with ground-truth entity IDs.

Simulates three exports of the fictional multi-branch retailer
"Kestrel & Finch Home Goods (fictional)": CRM, e-commerce (ECOM) and
point-of-sale loyalty (POS). Every record carries the id of the real-world
customer it belongs to (kept in a separate truth table), and realistic noise
is injected: typos, nicknames, swapped first/last names, phone formats,
address abbreviations, missing fields, households that share an address and
phone (hard negatives), moves and surname changes (hard positives).
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

NICKNAMES: dict[str, list[str]] = {
    "william": ["bill", "will", "billy"], "robert": ["bob", "rob", "bobby"],
    "elizabeth": ["liz", "beth", "eliza"], "katherine": ["kate", "katie", "kathy"],
    "michael": ["mike", "mikey"], "james": ["jim", "jimmy", "jamie"],
    "jennifer": ["jen", "jenny"], "margaret": ["maggie", "peggy", "meg"],
    "richard": ["rick", "rich", "dick"], "joseph": ["joe", "joey"],
    "thomas": ["tom", "tommy"], "christopher": ["chris", "topher"],
    "daniel": ["dan", "danny"], "matthew": ["matt"], "anthony": ["tony"],
    "patricia": ["pat", "trish", "patty"], "susan": ["sue", "susie"],
    "deborah": ["deb", "debbie"], "alexander": ["alex", "xander"],
    "samantha": ["sam", "sammy"], "nicholas": ["nick", "nicky"],
    "jonathan": ["jon", "johnny"], "benjamin": ["ben", "benny"],
    "rebecca": ["becky", "becca"], "victoria": ["vicky", "tori"],
    "steven": ["steve"], "andrew": ["andy", "drew"], "edward": ["ed", "ted", "eddie"],
    "charles": ["charlie", "chuck"], "jessica": ["jess", "jessie"],
}
PLAIN_FIRST = [
    "maria", "ana", "siti", "dewi", "rizky", "putri", "ahmad", "laura", "olivia",
    "noah", "liam", "emma", "sofia", "lucas", "mei", "hana", "arjun", "priya",
    "omar", "fatima", "yusuf", "nadia", "kevin", "grace", "irene", "felix",
    "clara", "hugo", "ines", "ravi", "sara", "tariq", "wulan", "bayu", "citra",
]
FIRST_NAMES = list(NICKNAMES) + PLAIN_FIRST
LAST_NAMES = [
    "smith", "johnson", "williams", "brown", "jones", "garcia", "miller", "davis",
    "rodriguez", "martinez", "hernandez", "lopez", "wilson", "anderson", "thomas",
    "taylor", "moore", "jackson", "martin", "lee", "thompson", "white", "harris",
    "clark", "lewis", "robinson", "walker", "young", "allen", "king", "wright",
    "scott", "green", "baker", "adams", "nelson", "hill", "campbell", "mitchell",
    "roberts", "carter", "phillips", "evans", "turner", "torres", "parker",
    "collins", "edwards", "stewart", "morris", "santoso", "wijaya", "hartono",
    "setiawan", "kusuma", "pratama", "nugroho", "halim", "tan", "lim", "wong",
    "nguyen", "tran", "kim", "park", "chen", "wang", "singh", "patel", "khan",
    "ali", "rahman", "fischer", "weber", "schneider", "rossi", "bianchi",
    "dubois", "moreau", "silva", "costa", "novak",
]
STREETS = [
    "maple", "harbor", "juniper", "willow", "cedar", "lantern", "orchard",
    "falcon", "meadow", "copper", "silverleaf", "kingfisher", "bramble",
    "heron", "tidewater", "ashgrove", "quarry", "lighthouse", "pinecone", "saffron",
]
STREET_TYPES = {"street": "st", "avenue": "ave", "road": "rd", "boulevard": "blvd",
                "lane": "ln", "drive": "dr", "court": "ct", "place": "pl"}
CITIES = {"port alder": "10234", "ravenmoor": "20417", "lindenvale": "30822",
          "brightwater bay": "41095", "oakhurst hollow": "52310", "sablecrest": "63148"}
EMAIL_DOMAINS = ["mailbox.example", "inboxly.example", "post.example", "kfmail.example"]
SOURCES = ["CRM", "ECOM", "POS"]


@dataclass
class NoiseConfig:
    typo_first: float = 0.12
    typo_last: float = 0.12
    nickname: float = 0.30
    swap_names: float = 0.04
    upper_case: float = 0.15
    phone_missing: float = 0.12
    phone_typo: float = 0.03
    email_typo: float = 0.03
    email_case: float = 0.20
    address_abbrev: float = 0.55
    address_missing: float = 0.08
    address_typo: float = 0.08
    moved: float = 0.05
    surname_change: float = 0.02
    dob_missing: float = 0.25
    dob_swap: float = 0.03
    household_rate: float = 0.15


def typo(s: str, rng: random.Random) -> str:
    """Apply one random character edit (insert, delete, substitute, transpose)."""
    if len(s) < 2:
        return s
    i = rng.randrange(len(s) - 1)
    op = rng.choice(["ins", "del", "sub", "swap"])
    letters = "abcdefghijklmnopqrstuvwxyz"
    if op == "ins":
        return s[:i] + rng.choice(letters) + s[i:]
    if op == "del":
        return s[:i] + s[i + 1:]
    if op == "sub":
        return s[:i] + rng.choice(letters) + s[i + 1:]
    return s[:i] + s[i + 1] + s[i] + s[i + 2:]


def format_phone(digits: str, rng: random.Random) -> str:
    a, b, c = digits[:3], digits[3:6], digits[6:]
    style = rng.randrange(6)
    return [f"({a}) {b}-{c}", f"{a}-{b}-{c}", f"{a}.{b}.{c}", f"{a}{b}{c}",
            f"+1 {a} {b} {c}", f"1-{a}-{b}-{c}"][style]


def _base_entity(eid: int, rng: random.Random) -> dict:
    first = rng.choice(FIRST_NAMES)
    last = rng.choice(LAST_NAMES)
    city = rng.choice(list(CITIES))
    dob = date(1950, 1, 1) + timedelta(days=rng.randrange(365 * 55))
    tag = rng.randrange(10, 9999)
    return {
        "entity_id": f"E{eid:05d}", "first": first, "last": last,
        "email": f"{first}.{last}{tag}@{rng.choice(EMAIL_DOMAINS)}",
        "phone": "555" + "".join(str(rng.randrange(10)) for _ in range(7)),
        "house_no": str(rng.randrange(1, 9999)), "street": rng.choice(STREETS),
        "street_type": rng.choice(list(STREET_TYPES)),
        "unit": (f"apartment {rng.randrange(1, 40)}" if rng.random() < 0.25 else ""),
        "city": city, "postcode": CITIES[city], "dob": dob,
    }


def _noisy_record(ent: dict, source: str, rng: random.Random, cfg: NoiseConfig) -> dict:
    first, last = ent["first"], ent["last"]
    if rng.random() < cfg.surname_change:
        last = rng.choice(LAST_NAMES)
    if first in NICKNAMES and rng.random() < cfg.nickname:
        first = rng.choice(NICKNAMES[first])
    if rng.random() < cfg.typo_first:
        first = typo(first, rng)
    if rng.random() < cfg.typo_last:
        last = typo(last, rng)
    if rng.random() < cfg.swap_names:
        first, last = last, first
    first, last = first.title(), last.title()
    if rng.random() < cfg.upper_case:
        first, last = first.upper(), last.upper()

    phone = format_phone(ent["phone"], rng)
    if rng.random() < cfg.phone_typo:
        d = list(ent["phone"])
        d[rng.randrange(3, 10)] = str(rng.randrange(10))
        phone = format_phone("".join(d), rng)
    p_missing = cfg.phone_missing * (0.3 if source == "POS" else 1.0)
    if rng.random() < p_missing:
        phone = ""

    email = ent["email"]
    if rng.random() < cfg.email_typo:
        user, dom = email.split("@")
        email = typo(user, rng) + "@" + dom
    if rng.random() < cfg.email_case:
        email = email.capitalize() if rng.random() < 0.5 else email.upper()
    if source == "POS" and rng.random() < 0.7:
        email = ""
    elif source == "CRM" and rng.random() < 0.15:
        email = ""

    house, street, stype, unit = ent["house_no"], ent["street"], ent["street_type"], ent["unit"]
    city, postcode = ent["city"], ent["postcode"]
    if rng.random() < cfg.moved:
        house, street = str(rng.randrange(1, 9999)), rng.choice(STREETS)
        city = rng.choice(list(CITIES))
        postcode = CITIES[city]
    if rng.random() < cfg.address_typo:
        street = typo(street, rng)
    if rng.random() < cfg.address_abbrev:
        stype = STREET_TYPES[stype] + ("." if rng.random() < 0.3 else "")
        unit = unit.replace("apartment", rng.choice(["apt", "apt.", "#"]))
    address = " ".join(x for x in [house, street, stype, unit] if x).title()
    if rng.random() < cfg.address_missing:
        address, postcode = "", ""

    dob = ent["dob"]
    dob_str = dob.isoformat()
    if rng.random() < cfg.dob_swap and dob.day <= 12:
        dob_str = date(dob.year, dob.day, dob.month).isoformat()
    if rng.random() < cfg.dob_missing or (source == "POS" and rng.random() < 0.6):
        dob_str = ""

    updated = date(2023, 1, 1) + timedelta(days=rng.randrange(1000))
    return {
        "source": source, "first_name": first, "last_name": last, "email": email,
        "phone": phone, "address": address, "city": city.title() if address else "",
        "postcode": postcode, "dob": dob_str, "updated_at": updated.isoformat(),
    }


def generate(n_entities: int = 1500, seed: int = 7, cfg: NoiseConfig | None = None
             ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (records, truth). `truth` maps record_id -> entity_id."""
    cfg = cfg or NoiseConfig()
    rng = random.Random(seed)
    entities: list[dict] = []
    for i in range(n_entities):
        ent = _base_entity(i, rng)
        if entities and rng.random() < cfg.household_rate:
            # household member: same surname, address and landline, other person
            host = rng.choice(entities)
            for k in ("last", "phone", "house_no", "street", "street_type", "unit",
                      "city", "postcode"):
                ent[k] = host[k]
            ent["email"] = f"{ent['first']}.{ent['last']}{rng.randrange(10, 9999)}@{rng.choice(EMAIL_DOMAINS)}"
        entities.append(ent)

    rows, truth = [], []
    rid = 0
    for ent in entities:
        n = rng.choices([1, 2, 3, 4], weights=[40, 30, 20, 10])[0]
        for _ in range(n):
            rec = _noisy_record(ent, rng.choice(SOURCES), rng, cfg)
            rec["record_id"] = f"R{rid:06d}"
            rows.append(rec)
            truth.append({"record_id": rec["record_id"], "entity_id": ent["entity_id"]})
            rid += 1
    order = list(range(len(rows)))
    rng.shuffle(order)
    # ids are assigned after shuffling so they carry no hint of which records belong together
    for new_id, i in enumerate(order):
        rows[i]["record_id"] = truth[i]["record_id"] = f"R{new_id:06d}"
    cols = ["record_id", "source", "first_name", "last_name", "email", "phone",
            "address", "city", "postcode", "dob", "updated_at"]
    records = pd.DataFrame([rows[i] for i in order])[cols].reset_index(drop=True)
    truth_df = pd.DataFrame([truth[i] for i in order]).reset_index(drop=True)
    return records, truth_df


if __name__ == "__main__":  # pragma: no cover
    import pathlib
    out = pathlib.Path(__file__).resolve().parent.parent / "data"
    out.mkdir(exist_ok=True)
    for name, n, seed in [("train", 800, 11), ("production", 2000, 2026)]:
        r, t = generate(n, seed)
        r.to_csv(out / f"{name}_records.csv", index=False)
        t.to_csv(out / f"{name}_truth.csv", index=False)
        print(name, len(r), "records")
