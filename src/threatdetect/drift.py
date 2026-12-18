"""Data-drift monitoring with the Population Stability Index (PSI).

Network traffic shifts constantly (new services, seasonality, attacker tooling). PSI per
feature compares live traffic to the training reference and tells you when to retrain.
Rule of thumb: <0.10 stable, 0.10-0.25 moderate shift, >0.25 significant shift.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import FEATURES


def build_reference(df: pd.DataFrame, bins: int = 10) -> dict[str, dict[str, list[float]]]:
    """Store decile edges and expected bin proportions for each feature."""
    ref: dict[str, dict[str, list[float]]] = {}
    for col in FEATURES:
        x = df[col].to_numpy(dtype=float)
        edges = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))
        if len(edges) < 3:  # near-constant feature
            edges = np.array([-np.inf, float(np.median(x)), np.inf])
        edges[0], edges[-1] = -np.inf, np.inf
        counts, _ = np.histogram(x, bins=edges)
        ref[col] = {"edges": edges.tolist(), "expected": (counts / counts.sum()).tolist()}
    return ref


def psi(expected: np.ndarray, actual: np.ndarray, eps: float = 1e-4) -> float:
    e = np.clip(expected, eps, None)
    a = np.clip(actual, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def drift_report(ref: dict, live: pd.DataFrame, warn: float = 0.10, alert: float = 0.25) -> dict:
    """PSI per feature plus an overall status for a batch of live flows."""
    if len(live) < 200:
        return {"status": "insufficient_data", "n": len(live), "features": {}}
    per_feature = {}
    for col, spec in ref.items():
        counts, _ = np.histogram(live[col].to_numpy(dtype=float), bins=np.array(spec["edges"]))
        actual = counts / max(counts.sum(), 1)
        per_feature[col] = round(psi(np.array(spec["expected"]), actual), 4)
    worst = max(per_feature.values())
    n_alert = sum(v >= alert for v in per_feature.values())
    status = "alert" if worst >= alert else "warn" if worst >= warn else "ok"
    top = dict(sorted(per_feature.items(), key=lambda kv: kv[1], reverse=True)[:5])
    return {
        "status": status,
        "n": len(live),
        "max_psi": worst,
        "features_in_alert": n_alert,
        "top_drifting": top,
        "features": per_feature,
        "recommendation": {
            "ok": "No action needed.",
            "warn": "Investigate drifting features; schedule a retrain.",
            "alert": "Significant drift: retrain on recent traffic and re-validate thresholds.",
        }[status],
    }
