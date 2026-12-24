"""Evaluation metrics: pairwise and cluster level."""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations

from sklearn.metrics import adjusted_rand_score


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn}


def pairwise_from_pairs(predicted: set, truth: set) -> dict:
    tp = len(predicted & truth)
    return prf(tp, len(predicted) - tp, len(truth) - tp)


def pairs_from_labels(labels) -> set:
    groups = defaultdict(list)
    for i, lab in enumerate(labels):
        groups[lab].append(i)
    return {(a, b) for g in groups.values() for a, b in combinations(g, 2)}


def bcubed(pred_labels, true_labels) -> dict:
    pred_groups, true_groups = defaultdict(set), defaultdict(set)
    for i, (p, t) in enumerate(zip(pred_labels, true_labels)):
        pred_groups[p].add(i)
        true_groups[t].add(i)
    n = len(pred_labels)
    if n == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    prec = rec = 0.0
    for i, (p, t) in enumerate(zip(pred_labels, true_labels)):
        inter = len(pred_groups[p] & true_groups[t])
        prec += inter / len(pred_groups[p])
        rec += inter / len(true_groups[t])
    prec, rec = prec / n, rec / n
    return {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}


def cluster_metrics(pred_labels, true_labels) -> dict:
    pred_sets = {frozenset(g) for g in _groups(pred_labels)}
    true_sets = {frozenset(g) for g in _groups(true_labels)}
    exact = len(pred_sets & true_sets)
    b3 = bcubed(pred_labels, true_labels)
    return {
        "predicted_entities": len(pred_sets),
        "true_entities": len(true_sets),
        "exact_cluster_match_rate": exact / len(true_sets) if true_sets else 0.0,
        "bcubed_precision": b3["precision"],
        "bcubed_recall": b3["recall"],
        "bcubed_f1": b3["f1"],
        "adjusted_rand_index": float(adjusted_rand_score(true_labels, pred_labels)),
        "largest_predicted_cluster": max(Counter(pred_labels).values()) if pred_labels else 0,
    }


def _groups(labels):
    g = defaultdict(list)
    for i, lab in enumerate(labels):
        g[lab].append(i)
    return list(g.values())
