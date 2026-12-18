"""Two-stage detector: supervised family classifier + unsupervised anomaly detector.

* The classifier recognises known attack families (high precision on what it has seen).
* The Isolation Forest is trained on benign traffic only, so it flags behaviour unlike
  anything normal, which gives some coverage of novel / zero-day attacks.
* The risk score is max(classifier attack probability, anomaly_weight * anomaly score), so either
  detector can raise an alert. The operating threshold is calibrated on held-out validation data
  against a false-positive budget (see `select_threshold`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import roc_curve

from .data import BENIGN
from .features import FlowFeaturizer


class ThreatDetector:
    def __init__(self, cfg: dict, seed: int = 42):
        self.cfg = cfg
        self.seed = seed
        self.featurizer = FlowFeaturizer()
        mc, ma = cfg["model"]["classifier"], cfg["model"]["anomaly"]
        self.clf = RandomForestClassifier(
            n_estimators=mc["n_estimators"],
            max_depth=mc["max_depth"],
            min_samples_leaf=mc["min_samples_leaf"],
            class_weight=mc["class_weight"],
            n_jobs=-1,
            random_state=seed,
        )
        self.iso = IsolationForest(
            n_estimators=ma["n_estimators"],
            contamination=ma["contamination"],
            n_jobs=-1,
            random_state=seed,
        )
        self.anomaly_weight = cfg["model"]["anomaly_weight"]
        self.threshold = 0.5
        self.review_threshold = 1.0
        self.benign_raw_sorted_: np.ndarray | None = None

    # ------------------------------------------------------------------ fit
    def fit(self, df: pd.DataFrame) -> ThreatDetector:
        X = self.featurizer.fit(df).transform(df)
        self.clf.fit(X, df["label"])
        self.classes_ = list(self.clf.classes_)
        benign_X = X[df["label"] == BENIGN]
        self.iso.fit(benign_X)
        # Calibrate: where does each benign sample fall in the raw anomaly distribution?
        raw = -self.iso.score_samples(benign_X)
        self.benign_raw_sorted_ = np.sort(raw)
        return self

    # --------------------------------------------------------------- scoring
    def _anomaly(self, X: pd.DataFrame) -> np.ndarray:
        """0 for ordinary traffic, rising to 1 for flows more unusual than 99.9% of benign."""
        raw = -self.iso.score_samples(X)
        ecdf = np.searchsorted(self.benign_raw_sorted_, raw, side="right") / len(
            self.benign_raw_sorted_
        )
        return np.clip((ecdf - 0.95) / 0.05, 0.0, 1.0)

    def score_components(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        X = self.featurizer.transform(df)
        proba = self.clf.predict_proba(X)
        benign_idx = self.classes_.index(BENIGN)
        p_attack = 1.0 - proba[:, benign_idx]
        anomaly = self._anomaly(X)
        score = np.maximum(p_attack, self.anomaly_weight * anomaly)
        attack_cols = [i for i, c in enumerate(self.classes_) if c != BENIGN]
        fam_idx = np.array(attack_cols)[proba[:, attack_cols].argmax(axis=1)]
        family = np.array(self.classes_, dtype=object)[fam_idx]
        # Attribute the alert to whichever detector drove the score
        family = np.where(p_attack >= self.anomaly_weight * anomaly, family, "unknown_anomaly")
        return {"score": score, "p_attack": p_attack, "anomaly": anomaly, "family": family}

    def disposition(self, comp: dict[str, np.ndarray]) -> np.ndarray:
        """'alert' (high-fidelity), 'review' (unusual, needs a human look) or 'benign'."""
        alert = comp["score"] >= self.threshold
        review = ~alert & (comp["anomaly"] >= self.review_threshold)
        return np.where(alert, "alert", np.where(review, "review", "benign"))

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (self.score_components(df)["score"] >= self.threshold).astype(int)


def select_threshold(y_true: np.ndarray, score: np.ndarray, max_fpr: float) -> float:
    """Lowest threshold (highest recall) whose false-positive rate stays within `max_fpr`.

    A false-positive budget is what a SOC actually staffs against, and unlike a precision
    floor it does not change when the share of attack traffic changes.
    """
    fpr, _, thr = roc_curve(y_true, score)
    ok = np.where(fpr <= max_fpr)[0]
    best = ok[-1]  # fpr is non-decreasing, so the last admissible point has the highest recall
    t = float(thr[best])
    return t if np.isfinite(t) else float(score.max() + 1e-6)
