"""Charts and Excel summary."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402

MATCH, NONMATCH, ACCENT = "#2a6fdb", "#c9772b", "#555555"


def score_distribution_png(probs, labels, thresholds: dict, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120)
    bins = np.linspace(0, 1, 41)
    y = np.asarray(labels)
    ax.hist(probs[y == 0], bins=bins, color=NONMATCH, alpha=0.8, label=f"non-match pairs (n={int((y == 0).sum())})")
    ax.hist(probs[y == 1], bins=bins, color=MATCH, alpha=0.8, label=f"true match pairs (n={int((y == 1).sum())})")
    ax.set_yscale("log")
    for name, style in [("t_low", ":"), ("t_best", "--"), ("t_high", "-")]:
        ax.axvline(thresholds[name], color=ACCENT, linestyle=style, linewidth=1.2,
                   label=f"{name} = {thresholds[name]:.3f}")
    ax.axvspan(thresholds["t_low"], thresholds["t_high"], color="#999999", alpha=0.12, label="manual review band")
    ax.set_xlabel("Match probability (logistic regression)")
    ax.set_ylabel("Candidate pairs (log scale)")
    ax.set_title("Score distribution of blocked candidate pairs (production set)")
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def precision_recall_png(labels, probs_lr, probs_fs, path: Path, thresholds: dict | None = None) -> Path:
    fig, ax = plt.subplots(figsize=(6.5, 5), dpi=120)
    y = np.asarray(labels)
    for p, name, color in [(probs_lr, "Logistic regression", MATCH), (probs_fs, "Fellegi-Sunter (EM, unsupervised)", NONMATCH)]:
        pr, rc, _ = precision_recall_curve(y, p)
        ax.plot(rc, pr, color=color, linewidth=2, label=f"{name} (AP={average_precision_score(y, p):.3f})")
    if thresholds:
        for name, marker in [("t_best", "o"), ("t_high", "s")]:
            pred = probs_lr >= thresholds[name]
            tp = int((pred & (y == 1)).sum())
            ax.plot(tp / max(y.sum(), 1), tp / max(pred.sum(), 1), marker=marker, color=ACCENT,
                    linestyle="none", label=f"LR at {name}")
    ax.set_xlabel("Recall (within blocked candidates)")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.01)
    ax.set_title("Precision-recall: pairwise matching")
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def blocking_png(by_pass: dict, union: dict, path: Path) -> Path:
    names = list(by_pass) + ["UNION"]
    comp = [by_pass[n]["pair_completeness"] for n in by_pass] + [union["pair_completeness"]]
    cand = [by_pass[n]["candidate_pairs"] for n in by_pass] + [union["candidate_pairs"]]
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120)
    colors = [MATCH] * len(by_pass) + [ACCENT]
    bars = ax.barh(names, comp, color=colors)
    for b, c in zip(bars, cand):
        ax.text(b.get_width() + 0.01, b.get_y() + b.get_height() / 2, f"{c:,} pairs", va="center", fontsize=8)
    ax.set_xlim(0, 1.2)
    ax.set_xlabel("Pair completeness (share of true matches kept)")
    ax.set_title("Blocking passes: recall vs. candidate volume")
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def _metric_rows(section: str, d: dict) -> list[dict]:
    return [{"section": section, "metric": k, "value": round(v, 4) if isinstance(v, float) else v}
            for k, v in d.items()]


def excel_summary(res: dict, train_info: dict, path: Path, coefficients: dict) -> Path:
    rows = []
    rows += _metric_rows("thresholds", res["thresholds"])
    rows += _metric_rows("blocking", res["blocking"])
    for key in ["pairwise_classifier_t_best", "pairwise_classifier_t_high", "pairwise_clusters_t_best",
                "pairwise_clusters_auto", "pairwise_clusters_after_review", "pairwise_fellegi_sunter_p50",
                "cluster_t_best", "cluster_auto", "cluster_after_review"]:
        rows += _metric_rows(key, res[key])
    rows += _metric_rows("review_queue", {"pairs_to_review": len(res["review_queue"])})
    rows += _metric_rows("training", {k: v for k, v in train_info.items() if not isinstance(v, (dict, np.ndarray))})
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        pd.DataFrame(rows).to_excel(xw, sheet_name="metrics", index=False)
        pd.DataFrame([{"pass": k, **v} for k, v in res["blocking_by_pass"].items()]).to_excel(
            xw, sheet_name="blocking_passes", index=False)
        pd.DataFrame(list(coefficients.items()), columns=["feature", "lr_coefficient"]).to_excel(
            xw, sheet_name="lr_coefficients", index=False)
        res["fs_model"].parameters().to_excel(xw, sheet_name="fellegi_sunter_mu", index=False)
        size_dist = res["golden"]["n_records"].value_counts().sort_index().rename_axis("records_per_golden").reset_index(name="golden_records")
        size_dist.to_excel(xw, sheet_name="cluster_sizes", index=False)
        res["golden"].head(200).to_excel(xw, sheet_name="golden_sample", index=False)
        res["review_queue"].head(200).to_excel(xw, sheet_name="review_sample", index=False)
        for ws in xw.book.worksheets:
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 45)
    return path
