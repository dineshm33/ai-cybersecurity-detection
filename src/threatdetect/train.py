"""End-to-end training pipeline: split -> fit -> calibrate threshold -> evaluate -> persist."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from . import __version__
from .data import generate_novel_attacks, load_data
from .drift import build_reference
from .evaluate import evaluate, evaluate_zero_day, measure_latency, top_features
from .models import ThreatDetector, select_threshold

log = logging.getLogger("threatdetect.train")


def split(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    seed = cfg["seed"]
    d = cfg["data"]
    rest, test = train_test_split(
        df, test_size=d["test_size"], stratify=df["label"], random_state=seed
    )
    val_rel = d["val_size"] / (1 - d["test_size"])
    train, val = train_test_split(
        rest, test_size=val_rel, stratify=rest["label"], random_state=seed
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def train(cfg: dict) -> dict:
    seed = cfg["seed"]
    df = load_data(cfg)
    train_df, val_df, test_df = split(df, cfg)
    log.info("rows: train=%d val=%d test=%d", len(train_df), len(val_df), len(test_df))

    det = ThreatDetector(cfg, seed).fit(train_df)

    # Operating point is chosen on validation data only, never on the test set.
    val_score = det.score_components(val_df)["score"]
    det.threshold = select_threshold(
        val_df["is_attack"].to_numpy(), val_score, cfg["threshold"]["max_fpr"]
    )
    det.review_threshold = select_threshold(
        val_df["is_attack"].to_numpy(),
        det.score_components(val_df)["anomaly"],
        cfg["threshold"]["review_fpr"],
    )
    log.info(
        "calibrated alert threshold=%.4f review threshold=%.4f", det.threshold, det.review_threshold
    )

    metrics = {
        "version": __version__,
        "data_source": cfg["data"]["source"],
        "split_sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "test": evaluate(det, test_df),
        "validation": evaluate(det, val_df),
        "latency": measure_latency(det, test_df),
        "top_features": top_features(det),
    }
    if cfg["data"]["source"] == "synthetic":
        metrics["zero_day"] = evaluate_zero_day(det, generate_novel_attacks(seed=seed + 1))

    model_dir = Path(cfg["paths"]["model_dir"])
    report_dir = Path(cfg["paths"]["report_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    artifact = {
        "detector": det,
        "drift_reference": build_reference(train_df),
        "drift_thresholds": cfg["monitoring"],
        "meta": {
            "version": __version__,
            "threshold": det.threshold,
            "review_threshold": det.review_threshold,
            "classes": det.classes_,
            "metrics_test": metrics["test"],
        },
    }
    joblib.dump(artifact, model_dir / "detector.joblib", compress=3)
    (report_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (report_dir / "report.md").write_text(render_report(metrics))
    return metrics


def render_report(m: dict) -> str:
    t = m["test"]
    lines = [
        "# Model evaluation report",
        "",
        (
            f"Data source: **{m['data_source']}**; held-out test flows: **{t['n']:,}** "
            f"(attack rate {t['attack_rate']:.1%})."
        ),
        "",
        "## Headline metrics (test set)",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Precision | {t['precision']:.4f} |",
        f"| Recall | {t['recall']:.4f} |",
        f"| F1 | {t['f1']:.4f} |",
        f"| ROC-AUC | {t['roc_auc']:.4f} |",
        f"| PR-AUC | {t['pr_auc']:.4f} |",
        f"| False-positive rate | {t['false_positive_rate']:.4%} |",
        f"| False alarms per 100k benign flows | {t['false_alarms_per_100k_benign']:.0f} |",
        f"| Operating threshold (set on validation) | {t['threshold']:.4f} |",
        "",
        (
            "Precision depends on how common attacks are. At the same recall and false-positive "
            "rate, projected precision on traffic with a lower attack share is:"
        ),
        "",
        "| Attack share of flows | Projected precision |",
        "|---|---|",
        *[f"| {k} | {v:.4f} |" for k, v in t["projected_precision_at_prevalence"].items()],
        "",
        "## Recall by attack family",
        "",
        "| Family | Flows | Recall |",
        "|---|---|---|",
    ]
    for fam, v in t["per_family_recall"].items():
        lines.append(f"| {fam} | {v['n']:,} | {v['recall']:.4f} |")
    lines += [
        "",
        "## Two-tier output",
        "",
        "- **Alert tier**: high-fidelity detections, calibrated to the false-positive budget above.",
        (
            "- **Review tier**: flows the anomaly detector finds unusual that did not alert. They go "
            "to an analyst or threat-hunting queue, not a pager."
        ),
        "",
        (
            f"Review-queue load: **{t['review_queue_rate_benign']:.2%}** of benign flows "
            f"(anomaly threshold {t['review_threshold']:.4f}, set on validation)."
        ),
    ]
    if "zero_day" in m:
        z = m["zero_day"]
        lines += [
            "",
            "## Zero-day check (attack family never seen in training)",
            "",
            f"Family: **infiltration** ({z['n']:,} flows)",
            "",
            "| Detector / tier | Recall |",
            "|---|---|",
            f"| Supervised classifier alone | {z['recall_classifier_only']:.4f} |",
            f"| Alert tier | {z['recall_alert_tier']:.4f} |",
            f"| Alert + review tier | {z['recall_alert_or_review']:.4f} |",
        ]
    c = t["confusion"]
    lat = m["latency"]
    lines += [
        "",
        "## Confusion matrix (test)",
        "",
        "| | Predicted benign | Predicted attack |",
        "|---|---|---|",
        f"| Actual benign | {c['tn']:,} | {c['fp']:,} |",
        f"| Actual attack | {c['fn']:,} | {c['tp']:,} |",
        "",
        "## Serving performance",
        "",
        (
            f"About **{lat['flows_per_second']:,} flows/second** on this machine "
            f"({lat['ms_per_batch']} ms per {lat['batch_size']:,}-flow batch)."
        ),
        "",
        "## Most influential features",
        "",
        "| Feature | Importance |",
        "|---|---|",
    ]
    for f in m["top_features"]:
        lines.append(f"| {f['feature']} | {f['importance']:.4f} |")
    return "\n".join(lines) + "\n"
