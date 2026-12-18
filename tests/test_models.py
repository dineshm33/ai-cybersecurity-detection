import joblib
import numpy as np

from threatdetect.data import generate_synthetic
from threatdetect.models import select_threshold


def test_select_threshold_respects_fpr_budget():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(20000), np.ones(2000)]
    score = np.r_[rng.beta(1, 8, 20000), rng.beta(6, 2, 2000)]
    for budget in (0.001, 0.01, 0.05):
        t = select_threshold(y, score, budget)
        fpr = (score[y == 0] >= t).mean()
        assert fpr <= budget + 1e-9


def test_looser_budget_never_lowers_recall():
    rng = np.random.default_rng(1)
    y = np.r_[np.zeros(10000), np.ones(1000)]
    score = np.r_[rng.beta(1, 6, 10000), rng.beta(4, 2, 1000)]
    recalls = []
    for budget in (0.001, 0.01, 0.05):
        t = select_threshold(y, score, budget)
        recalls.append((score[y == 1] >= t).mean())
    assert recalls == sorted(recalls)


def test_trained_model_meets_quality_bar(trained):
    _, metrics, _ = trained
    t = metrics["test"]
    assert t["recall"] > 0.95
    assert t["precision"] > 0.90
    assert t["false_positive_rate"] < 0.01
    assert t["roc_auc"] > 0.99


def test_threshold_was_set_on_validation_not_test(trained):
    cfg, metrics, _ = trained
    # Validation FPR respects the budget by construction; test FPR should be close to it
    assert metrics["validation"]["false_positive_rate"] <= cfg["threshold"]["max_fpr"] + 1e-9


def test_disposition_values_and_ordering(trained):
    _, _, path = trained
    det = joblib.load(path)["detector"]
    df = generate_synthetic(2000, seed=99)
    comp = det.score_components(df)
    disp = det.disposition(comp)
    assert set(disp) <= {"alert", "review", "benign"}
    assert ((comp["score"] >= det.threshold) == (disp == "alert")).all()
    assert (comp["score"] >= 0).all() and (comp["score"] <= 1).all()


def test_zero_day_review_tier_adds_coverage(trained):
    _, metrics, _ = trained
    z = metrics["zero_day"]
    assert z["recall_classifier_only"] < 0.05  # supervised model cannot see an unseen family
    assert z["recall_alert_or_review"] > z["recall_alert_tier"]
    assert z["recall_alert_or_review"] > 0.3


def test_artifacts_written(trained):
    cfg, _, path = trained
    art = joblib.load(path)
    assert {"detector", "drift_reference", "meta"} <= set(art)
    from pathlib import Path

    assert (Path(cfg["paths"]["report_dir"]) / "metrics.json").exists()
    assert (Path(cfg["paths"]["report_dir"]) / "report.md").exists()
