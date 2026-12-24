"""Pairwise matchers: supervised logistic regression and unsupervised Fellegi-Sunter (EM)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES, feature_matrix


class LogisticMatcher:
    """StandardScaler + LogisticRegression over the comparison features."""

    def __init__(self, seed: int = 0):
        # default L2 strength (C=1.0); not passed explicitly because newer scikit-learn deprecates `C`
        self.model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed))
        self.fitted = False

    def fit(self, feat: pd.DataFrame, y) -> "LogisticMatcher":
        y = np.asarray(y, dtype=int)
        if len(set(y)) < 2:
            raise ValueError("training labels need both matches and non-matches")
        self.model.fit(feature_matrix(feat), y)
        self.fitted = True
        return self

    def predict_proba(self, feat: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("call fit() first")
        if len(feat) == 0:
            return np.zeros(0)
        return self.model.predict_proba(feature_matrix(feat))[:, 1]

    def coefficients(self) -> dict[str, float]:
        lr = self.model[-1]
        return dict(zip(FEATURES, lr.coef_[0].round(4).tolist()))


def oof_probabilities(feat: pd.DataFrame, y, groups, n_splits: int = 5) -> np.ndarray:
    """Out-of-fold probabilities, grouped so a customer never sits in both train and validation."""
    y = np.asarray(y, dtype=int)
    oof = np.zeros(len(y))
    for tr, va in GroupKFold(n_splits=n_splits).split(feat, y, groups):
        m = LogisticMatcher().fit(feat.iloc[tr], y[tr])
        oof[va] = m.predict_proba(feat.iloc[va])
    return oof


def _sweep(y: np.ndarray, p: np.ndarray):
    order = np.argsort(-p, kind="mergesort")
    ys, ps = y[order], p[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    precision = tp / (tp + fp)
    recall = tp / max(ys.sum(), 1)
    return ps, precision, recall


def best_f1_threshold(y, p) -> float:
    ps, prec, rec = _sweep(np.asarray(y), np.asarray(p))
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    return float(ps[int(np.argmax(f1))])


def threshold_for_precision(y, p, target: float = 0.99) -> float:
    """Lowest threshold whose precision (on scores >= t) is still >= target."""
    ps, prec, _ = _sweep(np.asarray(y), np.asarray(p))
    ok = np.where(prec >= target)[0]
    return float(ps[ok.max()]) if len(ok) else 1.0


def threshold_for_recall(y, p, target: float = 0.99) -> float:
    """Highest threshold that still reaches the recall target."""
    ps, _, rec = _sweep(np.asarray(y), np.asarray(p))
    ok = np.where(rec >= target)[0]
    return float(ps[ok.min()]) if len(ok) else float(ps[-1])


# ---------------------------------------------------------------- Fellegi-Sunter
FS_FIELDS = ["name", "email", "phone", "address", "postcode", "dob"]


def agreement_levels(feat: pd.DataFrame) -> np.ndarray:
    """Per field: 1 agree, 0 disagree, -1 missing."""
    name = ((feat["jw_first"] >= 0.88) & (feat["jw_last"] >= 0.88)) | (feat["jw_swapped"] > 0.2)
    cols = [
        name.astype(int).to_numpy(),
        np.where(feat["email_missing"] == 1, -1, feat["email_eq"]),
        np.where(feat["phone_missing"] == 1, -1, feat["phone_eq"]),
        np.where(feat["addr_missing"] == 1, -1, (feat["addr_token_set"] >= 0.85).astype(int)),
        np.where(feat["addr_missing"] == 1, -1, feat["postcode_eq"]),
        np.where(feat["dob_missing"] == 1, -1, feat["dob_eq"]),
    ]
    return np.column_stack(cols).astype(int)


@dataclass
class FellegiSunter:
    """Unsupervised Fellegi-Sunter model fitted by EM (conditional independence, missing = no evidence)."""
    n_iter: int = 100
    tol: float = 1e-7
    m: np.ndarray = field(default=None)
    u: np.ndarray = field(default=None)
    lam: float = 0.1

    def fit(self, feat: pd.DataFrame) -> "FellegiSunter":
        g = agreement_levels(feat)
        k = g.shape[1]
        m, u, lam = np.full(k, 0.9), np.full(k, 0.1), self.lam
        obs = g >= 0
        agree = g == 1
        for _ in range(self.n_iter):
            lm = np.where(obs, np.where(agree, np.log(m), np.log(1 - m)), 0).sum(1)
            lu = np.where(obs, np.where(agree, np.log(u), np.log(1 - u)), 0).sum(1)
            a = np.log(lam) + lm
            b = np.log(1 - lam) + lu
            w = 1 / (1 + np.exp(np.clip(b - a, -50, 50)))
            new_lam = float(np.clip(w.mean(), 1e-6, 1 - 1e-6))
            new_m = np.clip((w[:, None] * agree).sum(0) / np.maximum((w[:, None] * obs).sum(0), 1e-12), 1e-4, 1 - 1e-4)
            new_u = np.clip(((1 - w)[:, None] * agree).sum(0) / np.maximum(((1 - w)[:, None] * obs).sum(0), 1e-12), 1e-4, 1 - 1e-4)
            delta = max(abs(new_lam - lam), np.abs(new_m - m).max(), np.abs(new_u - u).max())
            m, u, lam = new_m, new_u, new_lam
            if delta < self.tol:
                break
        self.m, self.u, self.lam = m, u, lam
        return self

    def match_weights(self, feat: pd.DataFrame) -> np.ndarray:
        g = agreement_levels(feat)
        wa, wd = np.log2(self.m / self.u), np.log2((1 - self.m) / (1 - self.u))
        return np.where(g == 1, wa, np.where(g == 0, wd, 0.0)).sum(1)

    def predict_proba(self, feat: pd.DataFrame) -> np.ndarray:
        logit = self.match_weights(feat) * np.log(2) + np.log(self.lam / (1 - self.lam))
        return 1 / (1 + np.exp(-np.clip(logit, -50, 50)))

    def parameters(self) -> pd.DataFrame:
        return pd.DataFrame({"field": FS_FIELDS, "m": self.m.round(4), "u": self.u.round(4),
                             "agree_weight": np.log2(self.m / self.u).round(3),
                             "disagree_weight": np.log2((1 - self.m) / (1 - self.u)).round(3)})
