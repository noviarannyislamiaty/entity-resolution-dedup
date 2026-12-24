"""End-to-end deduplication pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .blocking import blocking_stats, generate_candidates, true_match_pairs
from .clustering import cluster
from .features import build_features
from .golden import build_golden_records
from .matcher import (FellegiSunter, LogisticMatcher, best_f1_threshold, oof_probabilities,
                      threshold_for_precision, threshold_for_recall)
from .metrics import cluster_metrics, pairs_from_labels, pairwise_from_pairs
from .normalize import normalize_records


@dataclass
class Config:
    window: int = 5
    max_block: int = 60
    precision_target: float = 0.99   # auto-merge band
    recall_target: float = 0.995     # lower edge of review band
    n_splits: int = 5


@dataclass
class TrainedModel:
    matcher: LogisticMatcher
    t_best: float
    t_high: float
    t_low: float
    train_info: dict = field(default_factory=dict)


def _labels_for(feat: pd.DataFrame, entity_ids: list[str]) -> np.ndarray:
    e = np.asarray(entity_ids)
    return (e[feat["i"].to_numpy()] == e[feat["j"].to_numpy()]).astype(int)


def prepare(records: pd.DataFrame, cfg: Config):
    norm = normalize_records(records.reset_index(drop=True))
    cands, passes = generate_candidates(norm, cfg.window, cfg.max_block)
    feat = build_features(norm, cands)
    return norm, cands, passes, feat


def train(records: pd.DataFrame, truth: pd.DataFrame, cfg: Config | None = None) -> TrainedModel:
    """Fit the matcher on a labelled sample and tune thresholds on out-of-fold scores."""
    cfg = cfg or Config()
    records = records.reset_index(drop=True)
    ent = records["record_id"].map(dict(zip(truth["record_id"], truth["entity_id"]))).tolist()
    norm, cands, _, feat = prepare(records, cfg)
    y = _labels_for(feat, ent)
    groups = np.asarray(ent)[feat["i"].to_numpy()]
    oof = oof_probabilities(feat, y, groups, cfg.n_splits)
    t_best = best_f1_threshold(y, oof)
    t_high = max(threshold_for_precision(y, oof, cfg.precision_target), t_best)
    t_low = min(threshold_for_recall(y, oof, cfg.recall_target), t_best)
    matcher = LogisticMatcher().fit(feat, y)
    info = {"train_records": len(records), "train_pairs": int(len(y)), "train_matches": int(y.sum()),
            "oof_pairwise_at_t_best": pairwise_from_pairs(
                set(map(tuple, feat.loc[oof >= t_best, ["i", "j"]].to_numpy().tolist())),
                set(map(tuple, feat.loc[y == 1, ["i", "j"]].to_numpy().tolist()))),
            "oof_scores": oof, "oof_labels": y}
    return TrainedModel(matcher, t_best, t_high, t_low, info)


def review_queue(norm: pd.DataFrame, feat: pd.DataFrame, probs: np.ndarray, t_low: float, t_high: float) -> pd.DataFrame:
    mask = (probs >= t_low) & (probs < t_high)
    q = feat.loc[mask, ["i", "j"]].copy()
    q["match_probability"] = probs[mask].round(4)
    show = ["record_id", "source", "first_name", "last_name", "email", "phone", "address", "dob"]
    left = norm.loc[q["i"], show].reset_index(drop=True).add_prefix("a_")
    right = norm.loc[q["j"], show].reset_index(drop=True).add_prefix("b_")
    out = pd.concat([q[["match_probability"]].reset_index(drop=True), left, right], axis=1)
    out["suggested_action"] = np.where(out["match_probability"] >= (t_low + t_high) / 2, "likely merge", "likely keep apart")
    out["reviewer_decision"] = ""
    return out.sort_values("match_probability", ascending=False, kind="mergesort").reset_index(drop=True)


def run(records: pd.DataFrame, model: TrainedModel, cfg: Config | None = None,
        truth: pd.DataFrame | None = None) -> dict:
    """Deduplicate `records`. If `truth` is given, evaluation metrics are added."""
    cfg = cfg or Config()
    records = records.reset_index(drop=True)
    norm, cands, passes, feat = prepare(records, cfg)
    probs = model.matcher.predict_proba(feat)
    ij = feat[["i", "j"]].to_numpy()
    auto_edges = [tuple(x) for x in ij[probs >= model.t_high]]
    best_edges = [tuple(x) for x in ij[probs >= model.t_best]]
    labels_auto = cluster(len(norm), auto_edges)
    golden = build_golden_records(norm, labels_auto)
    queue = review_queue(norm, feat, probs, model.t_low, model.t_high)
    res = {"normalized": norm, "features": feat, "probabilities": probs, "candidates": cands,
           "passes": passes, "labels": labels_auto, "golden": golden, "review_queue": queue,
           "thresholds": {"t_low": model.t_low, "t_best": model.t_best, "t_high": model.t_high}}
    if truth is not None:
        ent = records["record_id"].map(dict(zip(truth["record_id"], truth["entity_id"]))).tolist()
        tp_pairs = true_match_pairs(ent)
        y = _labels_for(feat, ent)
        res["labels_true"] = y
        res["blocking"] = blocking_stats(cands, tp_pairs, len(norm))
        res["blocking_by_pass"] = {k: blocking_stats(v, tp_pairs, len(norm)) for k, v in passes.items()}
        res["pairwise_classifier_t_best"] = pairwise_from_pairs(set(best_edges), tp_pairs)
        res["pairwise_classifier_t_high"] = pairwise_from_pairs(set(auto_edges), tp_pairs)
        labels_best = cluster(len(norm), best_edges)
        res["labels_best"] = labels_best
        res["pairwise_clusters_t_best"] = pairwise_from_pairs(pairs_from_labels(labels_best), tp_pairs)
        res["pairwise_clusters_auto"] = pairwise_from_pairs(pairs_from_labels(labels_auto), tp_pairs)
        # ceiling: reviewers resolve every queued pair correctly
        qmask = (probs >= model.t_low) & (probs < model.t_high)
        reviewed = [tuple(x) for x in ij[qmask & (y == 1)]]
        labels_rev = cluster(len(norm), auto_edges + reviewed)
        res["pairwise_clusters_after_review"] = pairwise_from_pairs(pairs_from_labels(labels_rev), tp_pairs)
        true_lab = pd.factorize(pd.Series(ent))[0].tolist()
        res["cluster_t_best"] = cluster_metrics(labels_best, true_lab)
        res["cluster_auto"] = cluster_metrics(labels_auto, true_lab)
        res["cluster_after_review"] = cluster_metrics(labels_rev, true_lab)
        fs = FellegiSunter().fit(feat)
        fs_p = fs.predict_proba(feat)
        res["fs_model"] = fs
        res["fs_probabilities"] = fs_p
        res["pairwise_fellegi_sunter_p50"] = pairwise_from_pairs(
            {tuple(x) for x in ij[fs_p >= 0.5]}, tp_pairs)
    return res
