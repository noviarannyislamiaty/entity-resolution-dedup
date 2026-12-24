import json

import pandas as pd

from erdedup import demo


def test_pipeline_quality_small(small_result):
    _, res, pr_r, pr_t = small_result
    assert res["pairwise_classifier_t_best"]["f1"] > 0.9
    assert res["cluster_auto"]["bcubed_f1"] > 0.95
    assert res["pairwise_clusters_after_review"]["recall"] >= res["pairwise_clusters_auto"]["recall"]


def test_golden_covers_every_record(small_result):
    _, res, pr_r, _ = small_result
    ids = "|".join(res["golden"]["source_record_ids"]).split("|")
    assert sorted(ids) == sorted(pr_r["record_id"])


def test_golden_fewer_than_records(small_result):
    _, res, pr_r, pr_t = small_result
    assert len(res["golden"]) < len(pr_r)
    assert abs(len(res["golden"]) - pr_t["entity_id"].nunique()) / pr_t["entity_id"].nunique() < 0.1


def test_review_queue_within_band(small_result):
    model, res, _, _ = small_result
    q = res["review_queue"]
    assert ((q["match_probability"] >= round(model.t_low, 4) - 1e-4) &
            (q["match_probability"] < model.t_high + 1e-4)).all()
    assert set(q["suggested_action"]) <= {"likely merge", "likely keep apart"}
    assert (q["a_record_id"] != q["b_record_id"]).all()


def test_run_without_truth(small_data, small_result):
    model, _, _, _ = small_result
    (_, _), (pr_r, _) = small_data
    from erdedup.pipeline import run
    res = run(pr_r.head(80), model)
    assert "blocking" not in res and len(res["golden"]) <= 80


def test_demo_small_end_to_end(tmp_path):
    summary = demo.main(["--small"], out_dir=tmp_path / "out", data_dir=tmp_path / "data")
    out = tmp_path / "out"
    for f in ["golden_records.csv", "review_queue.csv", "dedup_summary.xlsx", "metrics.json",
              "score_distribution.png", "precision_recall.png", "blocking_passes.png"]:
        assert (out / f).exists() and (out / f).stat().st_size > 0
    assert json.loads((out / "metrics.json").read_text())["golden_records"] == summary["golden_records"]
    xl = pd.ExcelFile(out / "dedup_summary.xlsx")
    assert {"metrics", "blocking_passes", "lr_coefficients", "fellegi_sunter_mu"} <= set(xl.sheet_names)


def test_bundled_csvs_match_generator():
    from erdedup.generator import generate
    r, t = generate(800, 11)
    bundled = pd.read_csv(demo.ROOT / "data" / "train_records.csv", dtype=str, keep_default_na=False)
    assert bundled.equals(r.astype(str))
    bt = pd.read_csv(demo.ROOT / "data" / "train_truth.csv", dtype=str, keep_default_na=False)
    assert bt.equals(t)
