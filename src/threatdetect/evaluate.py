"""Evaluation: headline metrics, per-family recall, alert volume, zero-day recall, latency."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .data import BENIGN
from .models import ThreatDetector


def evaluate(det: ThreatDetector, df: pd.DataFrame) -> dict:
    comp = det.score_components(df)
    y = df["is_attack"].to_numpy()
    score = comp["score"]
    pred = (score >= det.threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    per_family = {}
    for fam in sorted(df["label"].unique()):
        if fam == BENIGN:
            continue
        m = (df["label"] == fam).to_numpy()
        per_family[fam] = {"n": int(m.sum()), "recall": round(float(pred[m].mean()), 4)}
    disp = det.disposition(comp)
    review_rate_benign = float((disp[y == 0] == "review").mean())
    tpr, fpr = tp / max(tp + fn, 1), fp / max(fp + tn, 1)
    # Precision depends on prevalence. Project what an analyst would see on real traffic,
    # where attack flows are a small share of the total.
    projected = {
        f"{prev:.1%}": round(float(tpr * prev / max(tpr * prev + fpr * (1 - prev), 1e-12)), 4)
        for prev in (0.05, 0.01, 0.001)
    }
    return {
        "n": len(df),
        "attack_rate": round(float(y.mean()), 4),
        "projected_precision_at_prevalence": projected,
        "threshold": round(det.threshold, 4),
        "review_threshold": round(det.review_threshold, 4),
        "review_queue_rate_benign": round(review_rate_benign, 5),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred)), 4),
        "f1": round(float(f1_score(y, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y, score)), 4),
        "pr_auc": round(float(average_precision_score(y, score)), 4),
        "false_positive_rate": round(float(fp / max(fp + tn, 1)), 5),
        "false_alarms_per_100k_benign": round(float(fp / max(fp + tn, 1) * 100_000), 1),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "per_family_recall": per_family,
    }


def evaluate_zero_day(det: ThreatDetector, novel: pd.DataFrame) -> dict:
    """Recall on an attack family absent from training, for the blend and for each stage."""
    comp = det.score_components(novel)
    disp = det.disposition(comp)
    return {
        "family": "infiltration",
        "n": len(novel),
        "recall_alert_tier": round(float((disp == "alert").mean()), 4),
        "recall_alert_or_review": round(float((disp != "benign").mean()), 4),
        "recall_classifier_only": round(float((comp["p_attack"] >= 0.5).mean()), 4),
    }


def measure_latency(
    det: ThreatDetector, df: pd.DataFrame, batch: int = 1000, repeats: int = 5
) -> dict:
    sample = df.head(batch)
    det.score_components(sample)  # warm-up
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        det.score_components(sample)
        times.append(time.perf_counter() - t0)
    best = min(times)
    return {
        "batch_size": batch,
        "ms_per_batch": round(best * 1000, 1),
        "flows_per_second": int(batch / best),
    }


def top_features(det: ThreatDetector, k: int = 10) -> list[dict]:
    imp = det.clf.feature_importances_
    cols = det.featurizer.columns_
    order = np.argsort(imp)[::-1][:k]
    return [{"feature": cols[i], "importance": round(float(imp[i]), 4)} for i in order]
