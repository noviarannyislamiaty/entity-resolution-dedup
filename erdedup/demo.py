"""One-command demo: python -m erdedup.demo [--small]"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from .generator import generate
from .pipeline import Config, run, train
from .report import blocking_png, excel_summary, precision_recall_png, score_distribution_png

ROOT = Path(__file__).resolve().parent.parent


def load_or_generate(data_dir: Path, name: str, n: int, seed: int, regenerate: bool):
    rp, tp = data_dir / f"{name}_records.csv", data_dir / f"{name}_truth.csv"
    if regenerate or not rp.exists() or not tp.exists():
        r, t = generate(n, seed)
        data_dir.mkdir(parents=True, exist_ok=True)
        r.to_csv(rp, index=False)
        t.to_csv(tp, index=False)
    return (pd.read_csv(rp, dtype=str, keep_default_na=False),
            pd.read_csv(tp, dtype=str, keep_default_na=False))


def _clean(d: dict) -> dict:
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


def main(argv=None, out_dir: Path | None = None, data_dir: Path | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--small", action="store_true", help="tiny fresh dataset (fast smoke run)")
    ap.add_argument("--regenerate", action="store_true", help="rebuild the bundled CSVs from the seeded generator")
    args = ap.parse_args(argv)
    out_dir = out_dir or ROOT / "outputs"
    data_dir = data_dir or ROOT / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.small:
        tr_r, tr_t = generate(250, 11)
        pr_r, pr_t = generate(300, 2026)
    else:
        tr_r, tr_t = load_or_generate(data_dir, "train", 800, 11, args.regenerate)
        pr_r, pr_t = load_or_generate(data_dir, "production", 2000, 2026, args.regenerate)
    cfg = Config()
    model = train(tr_r, tr_t, cfg)
    res = run(pr_r, model, cfg, truth=pr_t)
    elapsed = time.time() - t0

    res["golden"].to_csv(out_dir / "golden_records.csv", index=False)
    res["review_queue"].to_csv(out_dir / "review_queue.csv", index=False)
    score_distribution_png(res["probabilities"], res["labels_true"], res["thresholds"], out_dir / "score_distribution.png")
    precision_recall_png(res["labels_true"], res["probabilities"], res["fs_probabilities"],
                         out_dir / "precision_recall.png", res["thresholds"])
    blocking_png(res["blocking_by_pass"], res["blocking"], out_dir / "blocking_passes.png")
    excel_summary(res, model.train_info, out_dir / "dedup_summary.xlsx", model.matcher.coefficients())

    summary = {
        "input_records": len(pr_r),
        "sources": pr_r["source"].value_counts().to_dict(),
        "true_entities": int(pr_t["entity_id"].nunique()),
        "golden_records": len(res["golden"]),
        "review_queue_pairs": len(res["review_queue"]),
        "thresholds": _clean(res["thresholds"]),
        "blocking": _clean(res["blocking"]),
        "pairwise_classifier_t_best": _clean(res["pairwise_classifier_t_best"]),
        "pairwise_classifier_t_high": _clean(res["pairwise_classifier_t_high"]),
        "pairwise_clusters_t_best": _clean(res["pairwise_clusters_t_best"]),
        "pairwise_clusters_auto": _clean(res["pairwise_clusters_auto"]),
        "pairwise_clusters_after_review": _clean(res["pairwise_clusters_after_review"]),
        "pairwise_fellegi_sunter_p50": _clean(res["pairwise_fellegi_sunter_p50"]),
        "cluster_t_best": _clean(res["cluster_t_best"]),
        "cluster_auto": _clean(res["cluster_auto"]),
        "cluster_after_review": _clean(res["cluster_after_review"]),
        "train": {"records": model.train_info["train_records"], "pairs": model.train_info["train_pairs"],
                  "matches": model.train_info["train_matches"],
                  "oof_pairwise_at_t_best": _clean(model.train_info["oof_pairwise_at_t_best"])},
        "lr_coefficients": model.matcher.coefficients(),
        "runtime_seconds": round(elapsed, 2),
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    b, c, ca = summary["blocking"], summary["pairwise_clusters_auto"], summary["cluster_auto"]
    print(f"records={summary['input_records']} true_entities={summary['true_entities']} golden={summary['golden_records']}")
    print(f"blocking: candidates={b['candidate_pairs']} RR={b['reduction_ratio']:.4f} PC={b['pair_completeness']:.4f}")
    print(f"thresholds: {summary['thresholds']}")
    print(f"classifier@t_best: {summary['pairwise_classifier_t_best']}")
    print(f"clusters auto-merge: P={c['precision']:.4f} R={c['recall']:.4f} F1={c['f1']:.4f} | review pairs={summary['review_queue_pairs']}")
    print(f"clusters after review: {summary['pairwise_clusters_after_review']}")
    print(f"cluster metrics auto: {ca}")
    print(f"Fellegi-Sunter p>=0.5: {summary['pairwise_fellegi_sunter_p50']}")
    print(f"outputs written to {out_dir} in {elapsed:.1f}s")
    return summary


if __name__ == "__main__":  # pragma: no cover
    main()
