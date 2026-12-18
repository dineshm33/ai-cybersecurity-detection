"""Feature engineering shared by training and serving (so there is no train/serve skew)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .data import FEATURES

# Heavy-tailed columns that behave better on a log scale
_LOG_COLS = [
    "duration",
    "fwd_packets",
    "bwd_packets",
    "fwd_bytes",
    "bwd_bytes",
    "flow_bytes_per_s",
    "flow_pkts_per_s",
    "iat_mean",
    "iat_std",
    "active_mean",
    "idle_mean",
]
_WELL_KNOWN = {80, 443, 53, 22, 25, 110, 143, 3389, 8080, 445, 123, 21}


class FlowFeaturizer(BaseEstimator, TransformerMixin):
    """Turns raw flow records into model-ready numeric features."""

    def fit(self, X: pd.DataFrame, y=None):
        self.columns_ = self._build(X).columns.tolist()
        return self

    @staticmethod
    def _build(X: pd.DataFrame) -> pd.DataFrame:
        df = X[FEATURES].astype(float).copy()
        eps = 1e-6
        out = pd.DataFrame(index=df.index)
        for c in FEATURES:
            out[c] = np.log1p(df[c].clip(lower=0)) if c in _LOG_COLS else df[c]
        total_pkts = df["fwd_packets"] + df["bwd_packets"]
        out["pkt_ratio"] = df["fwd_packets"] / (df["bwd_packets"] + 1.0)
        out["byte_ratio"] = np.log1p(df["fwd_bytes"]) - np.log1p(df["bwd_bytes"])
        out["syn_per_pkt"] = df["syn_flags"] / (total_pkts + 1.0)
        out["rst_per_pkt"] = df["rst_flags"] / (total_pkts + 1.0)
        out["iat_cv"] = df["iat_std"] / (df["iat_mean"] + eps)  # regularity (beaconing => low)
        out["idle_share"] = df["idle_mean"] / (df["duration"] + df["idle_mean"] + eps)
        out["is_well_known_port"] = df["dst_port"].isin(_WELL_KNOWN).astype(float)
        out["is_ephemeral_port"] = (df["dst_port"] >= 49152).astype(float)
        out["avg_pkt_size"] = (df["fwd_bytes"] + df["bwd_bytes"]) / (total_pkts + 1.0)
        return out.replace([np.inf, -np.inf], 0.0).fillna(0.0)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = self._build(X)
        return out.reindex(columns=self.columns_, fill_value=0.0)
