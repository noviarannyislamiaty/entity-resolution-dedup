import pandas as pd
import pytest

from erdedup.clustering import UnionFind, cluster, clusters_as_groups
from erdedup.golden import build_golden_record, build_golden_records
from erdedup.metrics import bcubed, cluster_metrics, pairs_from_labels, pairwise_from_pairs, prf
from erdedup.normalize import normalize_records


def test_union_find_transitivity():
    labels = cluster(6, [(0, 1), (1, 2), (4, 5)])
    assert labels[0] == labels[1] == labels[2]
    assert labels[3] not in (labels[0], labels[4])
    assert labels[4] == labels[5]
    assert labels == [0, 0, 0, 1, 2, 2]


def test_union_find_union_return():
    uf = UnionFind(3)
    assert uf.union(0, 1) is True
    assert uf.union(1, 0) is False


def test_cluster_no_edges_and_groups():
    assert cluster(3, []) == [0, 1, 2]
    assert clusters_as_groups([0, 1, 0]) == {0: [0, 2], 1: [1]}


def test_prf_and_pairwise():
    assert prf(0, 0, 0)["f1"] == 0.0
    m = pairwise_from_pairs({(0, 1), (2, 3)}, {(0, 1)})
    assert m["precision"] == 0.5 and m["recall"] == 1.0


def test_pairs_from_labels():
    assert pairs_from_labels([0, 0, 1, 0]) == {(0, 1), (0, 3), (1, 3)}


def test_bcubed_perfect_and_all_merged():
    assert bcubed([0, 0, 1], [5, 5, 7])["f1"] == pytest.approx(1.0)
    b = bcubed([0, 0, 0, 0], [1, 1, 2, 2])
    assert b["recall"] == pytest.approx(1.0) and b["precision"] == pytest.approx(0.5)


def test_cluster_metrics_perfect():
    m = cluster_metrics([0, 0, 1, 2], [9, 9, 8, 7])
    assert m["exact_cluster_match_rate"] == 1.0 and m["adjusted_rand_index"] == pytest.approx(1.0)


def _cluster_rows():
    rows = [
        {"record_id": "R1", "source": "POS", "first_name": "Bill", "last_name": "Novak", "email": "",
         "phone": "555-111-2222", "address": "1 Oak Rd", "city": "Port Alder", "postcode": "10234",
         "dob": "", "updated_at": "2023-01-01"},
        {"record_id": "R2", "source": "ECOM", "first_name": "William", "last_name": "Novak",
         "email": "w.novak@mailbox.example", "phone": "5551112222", "address": "9 Heron Lane",
         "city": "Sablecrest", "postcode": "63148", "dob": "1980-02-03", "updated_at": "2025-06-01"},
        {"record_id": "R3", "source": "CRM", "first_name": "Will", "last_name": "Nowak",
         "email": "old@post.example", "phone": "(555) 111-2222", "address": "", "city": "", "postcode": "",
         "dob": "1980-02-03", "updated_at": "2026-01-01"},
    ]
    return normalize_records(pd.DataFrame(rows))


def test_survivorship_rules():
    g = build_golden_record(_cluster_rows())
    assert g["first_name"] == "William"          # nickname-canonical majority
    assert g["last_name"] == "Novak"             # majority over typo
    assert g["email"] == "w.novak@mailbox.example"  # ECOM preferred
    assert g["phone"] == "5551112222"
    assert g["address"] == "9 Heron Lane"        # newest record with an address
    assert g["postcode"] == "63148"
    assert g["dob"] == "1980-02-03"
    assert g["n_records"] == 3 and g["sources"] == "CRM|ECOM|POS"
    assert g["field_conflicts"] >= 2


def test_golden_records_one_per_cluster():
    norm = _cluster_rows()
    out = build_golden_records(norm, [0, 0, 1])
    assert len(out) == 2
    assert out["n_records"].sum() == 3
    assert out["golden_id"].is_unique


def test_golden_all_empty_fields():
    norm = normalize_records(pd.DataFrame([{"record_id": "R9", "source": "POS", "first_name": "", "last_name": "",
                                            "email": "", "phone": "", "address": "", "city": "",
                                            "postcode": "", "dob": "", "updated_at": ""}]))
    g = build_golden_record(norm)
    assert g["email"] == "" and g["phone"] == "" and g["address"] == ""
